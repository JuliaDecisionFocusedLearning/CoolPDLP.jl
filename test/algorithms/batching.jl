using CoolPDLP
using CoolPDLP: KKTErrors, Scratch, batched_any, initialize, instance, kkt_errors!,
    nbinstances, prog_showvalues, relative, restart!, restart_check!, save_last!, step!,
    termination_status
using Random
using Test

const NBATCH = 3
const NSTEPS = 50

"Return every subset of `BATCHABLE`, from nothing batched to everything batched."
function all_combinations()
    # bit k of the mask selects `BATCHABLE[k]`
    return map(0:(2^length(BATCHABLE) - 1)) do mask
        Tuple(field for (k, field) in enumerate(BATCHABLE) if isodd(mask >> (k - 1)))
    end
end

combination_name(batched) = isempty(batched) ? "nothing" : join(batched, " + ")

"""
    paired_bounds(batched)

Return whether each pair of bounds is batched as a whole.

The full solve pipeline is only compared against single solves on such a combination: it
starts from a batch of identical instances, where splitting a pair changes nothing but costs
a specialization of the whole solver.
"""
function paired_bounds(batched)
    return (:lv in batched) == (:uv in batched) && (:lc in batched) == (:uc in batched)
end

function make_batch(batched)
    rng = Xoshiro(0)
    milps, milp_batch = random_milp_batch(rng, 20, 30, 0.4, NBATCH; batched)
    # start from a different point in every instance, so that no two columns ever coincide
    xs = [randn(rng, nbvar(milp_batch)) for _ in 1:NBATCH]
    ys = [randn(rng, nbcons(milp_batch)) for _ in 1:NBATCH]
    sols = map(PrimalDualSolution, xs, ys)
    return milps, sols, milp_batch, PrimalDualSolution(stack(xs), stack(ys))
end

@testset verbose = true "Batching $(combination_name(batched))" for batched in all_combinations()
    milps, sols, milp_batch, sol_batch = make_batch(batched)
    nbinst = isempty(batched) ? 1 : NBATCH

    @testset "Batch iteration" begin
        @test nbinstances(milp_batch) == nbinst
        @test nbinstances(PrimalDualSolution(milp_batch)) == nbinst
        for i in 1:nbinst
            @test same_instance(instance(milp_batch, i), milps[i])
        end
    end

    @testset "KKT errors per instance" begin
        err_batch = kkt_errors!(KKTErrors(sol_batch), Scratch(sol_batch), sol_batch, milp_batch, L2Norm())
        @test err_batch.primal isa Vector{Float64}
        @test length(err_batch.primal) == NBATCH
        # guard against a vacuous comparison: the instances must not all be the same problem
        @test allunique(err_batch.primal)
        for i in 1:NBATCH
            err = kkt_errors!(KKTErrors(sols[i]), Scratch(sols[i]), sols[i], milps[i], L2Norm())
            @test instance(err_batch, i) ≈ err
            @test relative(err_batch)[i] ≈ relative(err)
        end
    end

    @testset "Step sizes per instance" begin
        algo = PDLP()
        state_batch = initialize(milp_batch, copy(sol_batch), algo; starting_time = time())
        states = map(1:NBATCH) do i
            initialize(milps[i], copy(sols[i]), algo; starting_time = time())
        end
        (; η, ω) = state_batch.step_sizes
        @test length(η) == length(ω) == NBATCH
        for i in 1:NBATCH
            @test η[i] ≈ states[i].step_sizes.η
            @test ω[i] ≈ states[i].step_sizes.ω
            @test instance(state_batch, i).step_sizes.ω ≈ states[i].step_sizes.ω
        end

        # the initial primal weight can be trivial, so also compare after a restart moved it
        ω_init = copy(state_batch.step_sizes.ω)
        for _ in 1:NSTEPS
            step!(state_batch, milp_batch)
            foreach(step!, states, milps)
        end
        # restart every instance, whatever the check decides
        restart_check!(state_batch, milp_batch, algo)
        restart!(state_batch, fill(true, NBATCH), algo)
        for i in 1:NBATCH
            restart_check!(states[i], milps[i], algo)
            restart!(states[i], true, algo)
            @test instance(state_batch, i).step_sizes.ω ≈ states[i].step_sizes.ω
        end
        # guard against a vacuous comparison: the restart must actually move the weights
        @test !(state_batch.step_sizes.ω ≈ ω_init)
    end

    @testset "Iterates match single solves" begin
        @testset "$alg" for alg in (PDHG, PDLP)
            algo = alg(; record_error_history = false)
            state_batch = initialize(milp_batch, copy(sol_batch), algo; starting_time = time())
            states = map(1:NBATCH) do i
                initialize(milps[i], copy(sols[i]), algo; starting_time = time())
            end
            for _ in 1:NSTEPS
                step!(state_batch, milp_batch)
                for i in 1:NBATCH
                    step!(states[i], milps[i])
                end
            end
            # guard against a vacuous comparison: no two instances should coincide
            @test allunique(eachcol(state_batch.sol.x))
            for i in 1:NBATCH
                @test instance(state_batch, i).sol ≈ states[i].sol
            end
        end
    end

    paired_bounds(batched) && @testset "Identical batch matches single solve" begin
        # same shapes as `milp_batch`, but every instance holds the first problem of the batch
        repeat_batch(v) = size(v, 2) == 1 ? v : repeat(view(v, :, 1), 1, NBATCH)
        milp_id = MILP(;
            c = repeat_batch(milp_batch.c),
            lv = repeat_batch(milp_batch.lv),
            uv = repeat_batch(milp_batch.uv),
            A = milps[1].A,
            lc = repeat_batch(milp_batch.lc),
            uc = repeat_batch(milp_batch.uc),
            milp_batch.int_var,
        )
        sol_id = PrimalDualSolution(
            repeat(view(sol_batch.x, :, 1), 1, NBATCH),
            repeat(view(sol_batch.y, :, 1), 1, NBATCH),
        )
        @testset "$alg" for alg in (PDHG, PDLP)
            algo = alg(; max_kkt_passes = 200)
            sol, stats = solve(milp_id, sol_id, algo)
            sol_single, stats_single = solve(milps[1], sols[1], algo)
            @test stats.kkt_passes == stats_single.kkt_passes
            @test termination_status(stats) == termination_status(stats_single)
            for i in 1:NBATCH
                @test sol.x[:, i] ≈ sol_single.x
                @test stats.err.primal[i] ≈ stats_single.err.primal
            end
        end
    end
end

"""
    run_checks!(state, milp, algo, nchecks)

Run the PDLP loop of `solve!` for `nchecks` restart checks, without ever terminating.

Return the restart decision taken at each check.
"""
function run_checks!(state, milp, algo, nchecks)
    return map(1:nchecks) do _
        for _ in 1:(algo.generic.check_every - 1)
            step!(state, milp)
        end
        save_last!(state)
        step!(state, milp)
        restart = restart_check!(state, milp, algo)
        decision = copy(restart)
        batched_any(restart) && restart!(state, restart, algo)
        decision
    end
end

"Turn a single MILP into a batch of one instance."
function one_column_batch(milp::MILP)
    column(v) = reshape(v, :, 1)
    return MILP(;
        c = column(milp.c), milp.c0, lv = column(milp.lv), uv = column(milp.uv), milp.A,
        lc = column(milp.lc), uc = column(milp.uc), milp.int_var,
    )
end

@testset verbose = true "Instances restart on their own" begin
    nbatch, nchecks = 4, 80
    milps, milp_batch = random_milp_batch(Xoshiro(0), 20, 30, 0.4, nbatch)
    algo = PDLP(; check_every = 5, record_error_history = false)
    init(milp) = initialize(milp, PrimalDualSolution(milp), algo; starting_time = time())

    state_batch = init(milp_batch)
    decisions = stack(run_checks!(state_batch, milp_batch, algo, nchecks))
    # guard against a vacuous comparison: at some checks, only part of the batch must restart
    @test count(d -> any(d) && !all(d), eachcol(decisions)) > 1
    @test !allequal(state_batch.iteration.outer)
    @test state_batch.iteration.outer == vec(count(decisions; dims = 2))

    # a batch of one instance goes through the same reductions as a larger batch, so an
    # instance must follow there exactly the trajectory it follows in the larger batch
    @testset "Instance $i alone in a batch" for i in 1:nbatch
        milp = one_column_batch(milps[i])
        state = init(milp)
        @test decisions[i, :] == only.(run_checks!(state, milp, algo, nchecks))
        state_i = instance(state_batch, i)
        for name in (:sol, :sol_avg, :sol_last, :sol_avg_last, :sol_restart)
            sol_i, sol = getfield(state_i, name), getfield(state, name)
            @test sol_i.x == vec(sol.x)
            @test sol_i.y == vec(sol.y)
        end
        @test state_i.step_sizes.η_sum == only(state.step_sizes.η_sum)
        @test state_i.step_sizes.ω == only(state.step_sizes.ω)
        @test state_i.iteration.outer == only(state.iteration.outer)
        @test state_i.iteration.last_restart == only(state.iteration.last_restart)
        @test isapprox(
            state_i.restart_stats.err_restart, instance(state.restart_stats, 1).err_restart;
            atol = 0, rtol = 0,
        )
    end

    # `colnorm!!` reduces the vectors of a single solve with `LinearAlgebra.norm` and the
    # columns of a batch with `sqrt(sum(abs2, ...))`, so the iterates only match up to rounding
    @testset "Instance $i solved alone" for i in 1:nbatch
        state = init(milps[i])
        @test decisions[i, :] == run_checks!(state, milps[i], algo, nchecks)
        state_i = instance(state_batch, i)
        for name in (:sol, :sol_avg, :sol_last, :sol_avg_last, :sol_restart)
            @test getfield(state_i, name) ≈ getfield(state, name)
        end
        @test state_i.step_sizes.η_sum ≈ state.step_sizes.η_sum
        @test state_i.step_sizes.ω ≈ state.step_sizes.ω
        @test state_i.iteration.outer == state.iteration.outer
        @test state_i.iteration.last_restart == state.iteration.last_restart
        @test state_i.restart_stats.err_restart ≈ state.restart_stats.err_restart
    end
end

@testset "Restarting part of a batch leaves the rest untouched" begin
    milps, milp_batch = random_milp_batch(Xoshiro(0), 20, 30, 0.4, 3)
    algo = PDLP(; record_error_history = false)
    state = initialize(milp_batch, PrimalDualSolution(milp_batch), algo; starting_time = time())
    for _ in 1:NSTEPS
        step!(state, milp_batch)
    end
    restart_check!(state, milp_batch, algo)
    # one restarting instance takes its average as candidate, the other its current iterate
    state.restart_stats.restart_from_avg .= [true, true, false]
    before = deepcopy(state)
    restart!(state, [true, false, true], algo)

    same(sol1, sol2) = sol1.x == sol2.x && sol1.y == sol2.y
    kept, kept_before = instance(state, 2), instance(before, 2)
    @test same(kept.sol, kept_before.sol)
    @test same(kept.sol_avg, kept_before.sol_avg)
    @test same(kept.sol_restart, kept_before.sol_restart)
    @test kept.step_sizes.η_sum == kept_before.step_sizes.η_sum
    @test kept.step_sizes.ω == kept_before.step_sizes.ω
    @test isapprox(
        kept.restart_stats.err_restart, kept_before.restart_stats.err_restart;
        atol = 0, rtol = 0,
    )
    @test (kept.iteration.outer, kept.iteration.last_restart) == (0, 0)

    @testset "Instance $i restarts" for i in (1, 3)
        restarted, restarted_before = instance(state, i), instance(before, i)
        (; restart_from_avg, err_avg, err_current) = restarted_before.restart_stats
        candidate = restart_from_avg ? restarted_before.sol_avg : restarted_before.sol
        # guard against a vacuous comparison: the two candidates must differ
        @test !same(restarted_before.sol_avg, restarted_before.sol)
        @test same(restarted.sol, candidate)
        @test same(restarted.sol_restart, candidate)
        @test isapprox(
            restarted.restart_stats.err_restart, restart_from_avg ? err_avg : err_current;
            atol = 0, rtol = 0,
        )
        @test iszero(restarted.sol_avg.x) && iszero(restarted.sol_avg.y)
        @test iszero(restarted.step_sizes.η_sum)
        @test restarted.step_sizes.ω != restarted_before.step_sizes.ω
        @test (restarted.iteration.outer, restarted.iteration.last_restart) == (1, NSTEPS)
    end
end

@testset "Progress values summarize the batch" begin
    @test CoolPDLP.progress_value(2.5) === 2.5
    # fixed-width values, so `min` sits at the same column on every row
    @test CoolPDLP.progress_value([1.0, 2.0, 3.0]) == "max 3.000e+00, min 1.000e+00"

    milps, milp_batch = random_milp_batch(Xoshiro(0), 20, 30, 0.4, NBATCH; batched = (:c,))
    algo = PDLP()
    @testset "batch size $(nbinstances(milp))" for milp in (milps[1], milp_batch)
        state = initialize(milp, PrimalDualSolution(milp), algo; starting_time = time())
        kkt_errors!(state.stats.err, state.scratch, state.sol, milp, L2Norm())
        values = prog_showvalues(state)
        @test map(first, values) == ("primal", "dual", "gap")
        for (_, value) in values
            if nbinstances(state) == 1
                @test value isa Real && isfinite(value)
            else
                # a batch shows two summary numbers rather than one value per column
                @test value isa String
                @test occursin("max ", value) && occursin("min ", value)
            end
        end
    end
end
