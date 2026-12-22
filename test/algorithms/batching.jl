using CoolPDLP
using CoolPDLP: KKTErrors, Scratch, initialize, instance, kkt_errors!,
    nbinstances, prog_showvalues, relative, restart!, restart_check!, step!,
    termination_status
import MathOptInterface as MOI
using MathOptBenchmarkInstances: Netlib, read_instance
using Random
using SparseArrays: sparse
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
            step!(state_batch, milp_batch, algo)
            foreach((state, milp) -> step!(state, milp, algo), states, milps)
        end
        restart_check!(state_batch, milp_batch, algo)
        restart!(state_batch, milp_batch, algo)
        for i in 1:NBATCH
            restart_check!(states[i], milps[i], algo)
            restart!(states[i], milps[i], algo)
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
                step!(state_batch, milp_batch, algo)
                for i in 1:NBATCH
                    step!(states[i], milps[i], algo)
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

@testset "Progress values summarize the batch" begin
    @test CoolPDLP.progress_value(2.5) === 2.5
    # fixed-width values, so `mean` sits at the same column on every row
    @test CoolPDLP.progress_value([1.0, 2.0, 3.0]) == "max 3.000e+00, mean 2.000e+00"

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
                @test occursin("max ", value) && occursin("mean ", value)
            end
        end
    end
end

@testset verbose = true "Terminated instances are frozen" begin
    # instances of very different difficulty: the objective of afiro, scaled per instance
    base = MILP(read_instance(Netlib, "afiro")[1])
    rng = Xoshiro(1)
    scales = (1.0, 1.0e-3, 30.0, 0.5)
    C = stack([s * base.c .* (1 .+ 0.05 .* randn(rng, length(base.c))) for s in scales])
    batch = MILP(; c = C, lv = base.lv, uv = base.uv, A = base.A, lc = base.lc, uc = base.uc)
    B = length(scales)
    @testset "$alg" for alg in (HPDLP, HPRLP)
        algo = alg(; termination_reltol = 1.0e-6, max_kkt_passes = 20_000)
        sol, stats = solve(batch, algo)
        @test termination_status(stats) == CoolPDLP.MOI.OPTIMAL
        passes = [instance(stats, i).kkt_passes for i in 1:B]
        # the batch only ran as long as its slowest instance, the others stopped earlier
        @test maximum(passes) == stats.kkt_passes
        @test minimum(passes) < stats.kkt_passes
        @test !any(stats.active)
        for i in 1:B
            milp_i = MILP(; c = C[:, i], lv = base.lv, uv = base.uv, A = base.A, lc = base.lc, uc = base.uc)
            sol_i, stats_i = solve(milp_i, algo)
            # every instance stops where it would on its own, with the same solution: only the
            # rounding of the batched reductions differs from an unbatched solve
            @test instance(stats, i).kkt_passes == stats_i.kkt_passes
            @test termination_status(instance(stats, i)) == termination_status(stats_i)
            @test sol.x[:, i] ≈ sol_i.x rtol = 1.0e-9
            @test stats.err.primal[i] ≈ stats_i.err.primal rtol = 1.0e-6 atol = 1.0e-12
        end
    end
end

"""
    spread_batch(nb; m = 6, n = 9)

Batch of `nb` small feasible LPs, whose costs have such different scales that they need very different
numbers of KKT passes.
"""
function spread_batch(nb; m = 6, n = 9)
    rng = Xoshiro(1)
    A = sparse(randn(rng, m, n) .* (rand(rng, m, n) .< 0.6))
    Ax0 = A * rand(rng, n)
    c = stack(exp(2 * randn(rng)) .* randn(rng, n) for _ in 1:nb)
    return MILP(; c, lv = zeros(n), uv = fill(2.0, n), A, lc = Ax0 .- 0.1, uc = Ax0 .+ 0.1)
end

"Set the arrays inside the state `x` to values which are all different, and return `name => array` pairs."
function fill_leaves!(x, name = "", leaves = Pair{String, Any}[])
    if x isa AbstractArray{<:Number}
        x .= eltype(x) == Bool ? isodd.(1:length(x)) : reshape(1:length(x), size(x)) .+ 1000 * length(leaves)
        push!(leaves, name => x)
    elseif !(x isa Union{AbstractArray, Number, Nothing})
        foreach(f -> fill_leaves!(getfield(x, f), "$name.$f", leaves), fieldnames(typeof(x)))
    end
    return leaves
end

leaves(x, name = "") = x isa AbstractArray{<:Number} ? [name => x] :
    x isa Union{AbstractArray, Number, Nothing} ? Pair{String, Any}[] :
    reduce(vcat, [leaves(getfield(x, f), "$name.$f") for f in fieldnames(typeof(x))]; init = Pair{String, Any}[])

@testset verbose = true "Batch compaction" begin
    algorithms = (PDHG, PDLP, HPDLP, HPRLP)
    compaction = CompactBatch(; min_batch = 2, max_active_fraction = 0.8)

    # also with as many instances as constraints (6) or variables (9): sizes do not tell the arrays apart
    @testset "$alg: instances $idx of $nb" for alg in algorithms, (nb, idx) in ((5, [2, 4]), (6, [1, 6]), (9, [3]))
        algo = alg(; bound_objective_rescaling = CoolPDLP.BoundObjectiveRescaling())
        milp, sol = preprocess(spread_batch(nb), PrimalDualSolution(spread_batch(nb)), algo)
        state = initialize(milp, sol, algo; starting_time = 0.0)
        fill_leaves!(state)
        sub, sub_milp = instance(state, idx), instance(milp, idx)
        @test typeof(sub) == typeof(state)
        @test typeof(sub_milp) == typeof(milp)
        @test nbinstances(sub_milp) == length(idx)
        @test sub_milp.c == milp.c[:, idx]
        @test sub_milp.lv === milp.lv
        @test sub_milp.obj_scale == milp.obj_scale[idx]
        @testset "$name" for ((name, x), (_, x_sub)) in zip(leaves(state), leaves(sub))
            @test x_sub == (x isa AbstractVector ? x[idx] : x[:, idx])
            @test !Base.mightalias(x_sub, x)
        end
    end

    @testset "should_compact" begin
        active(n, nb) = (1:nb) .<= n
        @test !CoolPDLP.should_compact(CompactBatch(), active(5, 8))
        @test CoolPDLP.should_compact(CompactBatch(), active(4, 8))
        @test !CoolPDLP.should_compact(CompactBatch(), active(1, 3))
        @test !CoolPDLP.should_compact(CompactBatch(), active(0, 8))
        # there must be an instance to leave out
        @test !CoolPDLP.should_compact(CompactBatch(; max_active_fraction = 1.0), active(8, 8))
        @test CoolPDLP.should_compact(CompactBatch(; max_active_fraction = 1.0), active(7, 8))
    end

    # PDLP restarts the whole batch at once, from an average over its instances, so its iterates depend
    # on the compaction
    @testset "$alg, iteration limit: $limited" for alg in algorithms, limited in (false, true)
        batch = spread_batch(8)
        options = (; termination_reltol = 1.0e-6, max_kkt_passes = 20_000, check_every = 20)
        if limited
            # stop just before the slowest instance terminates
            _, stats = solve(batch, alg(; options..., batch_compaction = compaction))
            options = (; options..., max_kkt_passes = stats.kkt_passes - 20)
        end
        sol0, stats0 = solve(batch, alg(; options...))
        sol1, stats1 = solve(batch, alg(; options..., batch_compaction = compaction))
        passes = sort(stats1.instance_kkt_passes)
        # the batch was compacted more than once: some instances terminated well before others
        @test length(unique(passes)) >= 3 && passes[2] < passes[end - 1]
        @test termination_status(stats1) == (limited ? MOI.ITERATION_LIMIT : MOI.OPTIMAL)
        # fewer columns went through the products, but every check is still in the history
        @test length(stats1.error_history) == stats1.kkt_passes ÷ 20 + 1
        @test issorted(first.(stats1.error_history))
        @test last(stats1.error_history)[2] ≈ stats1.err
        errs = CoolPDLP.kkt_errors!(KKTErrors(sol1), Scratch(sol1), sol1, batch, L2Norm())
        for i in 1:8
            status = termination_status(instance(stats1, i))
            @test (status == MOI.OPTIMAL) == !stats1.active[i]
            status == MOI.OPTIMAL && @test relative(instance(errs, i)) <= 1.0e-5
        end
        if alg != PDLP
            @test stats1.instance_status_code == stats0.instance_status_code
            @test stats1.instance_kkt_passes == stats0.instance_kkt_passes
            @test CoolPDLP.matrix_products(stats1) == CoolPDLP.matrix_products(stats0)
            @test sol1 ≈ sol0
            @test all(e1[2] ≈ e0[2] for (e1, e0) in zip(stats1.error_history, stats0.error_history))
        end
    end

    @testset "Certificates of instances which terminate at different times" begin
        # optimal, primal infeasible, dual infeasible, twice each with other costs
        batch = MILP(;
            c = [1.0 1.0 -1.0 5.0 2.0 -7.0; 1.0 1.0 0.0 0.1 3.0 0.0], lv = zeros(2), uv = fill(Inf, 2),
            A = sparse([1.0 1.0; 1.0 -1.0]),
            lc = [1.0 -Inf 1.0 1.0 -Inf 1.0; -Inf -Inf -Inf -Inf -Inf -Inf],
            uc = [Inf -1.0 Inf Inf -1.0 Inf; 1.0 Inf Inf 1.0 Inf Inf],
        )
        @testset "$alg" for alg in algorithms
            sol, stats = solve(batch, alg(; check_every = 5, max_kkt_passes = 10_000, batch_compaction = compaction))
            @test allequal(stats.active) && !allequal(stats.instance_kkt_passes)
            @test termination_status(stats) == MOI.INFEASIBLE
            statuses = [termination_status(instance(stats, i)) for i in 1:6]
            @test statuses == repeat([MOI.OPTIMAL, MOI.INFEASIBLE, MOI.DUAL_INFEASIBLE], 2)
            for (i, status) in enumerate(statuses)
                @test iszero(stats.ray.x[:, i]) == (status != MOI.DUAL_INFEASIBLE)
                @test iszero(stats.ray.y[:, i]) == (status != MOI.INFEASIBLE)
            end
        end
    end

    @testset "Without a batch" begin
        milp = instance(spread_batch(2), 1)
        sol0, stats0 = solve(milp, PDLP())
        sol1, stats1 = solve(milp, PDLP(; batch_compaction = CompactBatch()))
        @test sol1.x == sol0.x && stats1.kkt_passes == stats0.kkt_passes
    end
end
