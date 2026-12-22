using CoolPDLP
using CoolPDLP: KKTErrors, Scratch, initialize, instance, kkt_errors!,
    nbinstances, preprocess, relative, step!, termination_status
using GPUArraysCore: @allowscalar
import MathOptInterface as MOI
using Random
using SparseArrays: sprandn
using Test

"""
    test_batching(matrix_type, backend, T=Float64; nbatch=3)

Check that a batch of problems living on `backend` behaves like the same problems handled one at a time.

Solving happens in the float type `T`, which a backend like Metal restricts to `Float32`.
"""
function test_batching(
        matrix_type, backend, ::Type{T} = Float64; nbatch = 3
    ) where {T <: AbstractFloat}
    rng = Xoshiro(0)
    milps, milp_batch = random_milp_batch(rng, 20, 30, 0.4, nbatch)
    # this might be too strict for Float32, but we can always relax it
    iterate_rtol = 1.0e-6

    algo = PDHG(T, Int, matrix_type; backend)
    # the preconditioner only depends on `A`, so the batch and the single problems share it
    to_device(milp) = preprocess(milp, PrimalDualSolution(milp), algo)
    milp_dev, sol_dev = to_device(milp_batch)
    singles = map(to_device, milps)

    @testset "Instance iteration" begin
        @test nbinstances(milp_dev) == nbatch
        for i in 1:nbatch
            milp_i = instance(milp_dev, i)
            milp_single = singles[i][1]
            @test Array(milp_i.c) == Array(milp_single.c)
            @test Array(milp_i.lv) == Array(milp_single.lv)
            @test Array(milp_i.uv) == Array(milp_single.uv)
            @test Array(milp_i.lc) == Array(milp_single.lc)
            @test Array(milp_i.uc) == Array(milp_single.uc)
        end
    end

    @testset "KKT errors per instance" begin
        err_batch = kkt_errors!(KKTErrors(sol_dev), Scratch(sol_dev), sol_dev, milp_dev, L2Norm())
        @test length(err_batch.primal) == nbatch
        rel_batch = Array(relative(err_batch))
        for i in 1:nbatch
            milp_single, sol_single = singles[i]
            err = kkt_errors!(
                KKTErrors(sol_single), Scratch(sol_single), sol_single, milp_single, L2Norm()
            )
            @test Array(err_batch.primal)[i] ≈ err.primal
            @test Array(err_batch.dual)[i] ≈ err.dual
            @test Array(err_batch.gap)[i] ≈ err.gap
            @test rel_batch[i] ≈ relative(err)
            @allowscalar @test instance(err_batch, i) ≈ err
        end
    end

    @testset "Iterates match single solves" begin
        state_batch = initialize(milp_dev, copy(sol_dev), algo; starting_time = time())
        states = map(singles) do (milp_single, sol_single)
            initialize(milp_single, copy(sol_single), algo; starting_time = time())
        end
        for _ in 1:50
            step!(state_batch, milp_dev, algo)
            for (i, state) in enumerate(states)
                step!(state, singles[i][1], algo)
            end
        end
        for i in 1:nbatch
            @test Array(state_batch.sol.x[:, i]) ≈ Array(states[i].sol.x) rtol = iterate_rtol
            @test Array(state_batch.sol.y[:, i]) ≈ Array(states[i].sol.y) rtol = iterate_rtol
            @allowscalar @test instance(state_batch, i).step_sizes.ω ≈
                states[i].step_sizes.ω
        end
    end

    # every instance of this batch holds the first problem, so it must solve like it alone
    repeat_batch(v) = repeat(v, 1, nbatch)
    milp_id = MILP(;
        c = repeat_batch(milps[1].c),
        lv = repeat_batch(milps[1].lv),
        uv = repeat_batch(milps[1].uv),
        milps[1].A,
        lc = repeat_batch(milps[1].lc),
        uc = repeat_batch(milps[1].uc),
        milps[1].int_var,
    )
    @testset "Identical batch matches single solve" begin
        @testset "$alg" for alg in (PDHG, PDLP, HPDLP, HPRLP)
            algo_solve = alg(T, Int, matrix_type; backend, max_kkt_passes = 200)
            sol, stats = solve(milp_id, algo_solve)
            sol_single, stats_single = solve(milps[1], algo_solve)
            @test termination_status(stats) == termination_status(stats_single)
            x, x_single = Array(sol.x), Array(sol_single.x)
            obj_single = objective_value(x_single, milps[1])
            for i in 1:nbatch
                @test objective_value(x[:, i], milps[1]) ≈ obj_single rtol = 1.0e-3
                @test Array(stats.err.primal)[i] ≈ stats_single.err.primal rtol = 1.0e-3
            end
        end
    end

    @testset "Compaction" begin
        # the costs have different scales, hence the instances terminate after different numbers of passes
        m, n = 6, 9
        A = sprandn(rng, m, n, 0.6)
        x0 = rand(rng, n)
        c = rand(rng, n) .* 100.0 .^ range(-1, 1, 8)'
        batch = MILP(; c, lv = zeros(n), uv = fill(Inf, n), A, lc = A * x0, uc = A * x0 .+ 1)
        options = (; backend, max_kkt_passes = 10^5, check_every = 20)
        batch_compaction = CompactBatch(; min_batch = 2, max_active_fraction = 0.8)
        for alg in (PDLP, HPRLP)
            sol0, stats0 = solve(batch, alg(T, Int, matrix_type; options...))
            sol1, stats1 = solve(batch, alg(T, Int, matrix_type; options..., batch_compaction))
            @test termination_status(stats0) == termination_status(stats1) == MOI.OPTIMAL
            @test length(unique(Array(stats1.instance_kkt_passes))) >= 3
            @test !any(Array(stats1.active))
            x, x_compact = Array(sol0.x), Array(sol1.x)
            for i in 1:8
                milp_i = instance(batch, i)
                @test objective_value(x_compact[:, i], milp_i) ≈ objective_value(x[:, i], milp_i) rtol = 1.0e-2
            end
        end
    end

    @testset "Bound and objective rescaling" begin
        # a feasible and bounded LP, whose bounds and objective have a different norm in each instance
        (; A) = milps[1]
        m, n = size(A)
        x0, c = rand(rng, n), rand(rng, n)
        lp(s) = MILP(;
            c = c .* s, lv = zeros(n), uv = fill(Inf, n), A, lc = A * x0 .* s, uc = (A * x0 .+ 1) .* s,
        )
        s = [1.0, 10.0, 100.0][mod1.(1:nbatch, 3)]
        milp_scaled = lp(s')
        algo_solve = PDLP(
            T, Int, matrix_type; backend, max_kkt_passes = 10^5,
            bound_objective_rescaling = CoolPDLP.BoundObjectiveRescaling(),
        )
        sol, stats = solve(milp_scaled, algo_solve)
        @test termination_status(stats) == MOI.OPTIMAL
        sol_single, stats_single = solve(lp(1.0), algo_solve)
        @test termination_status(stats_single) == MOI.OPTIMAL
        obj = objective_value(Array(sol_single.x), lp(1.0))
        x = Array(sol.x)
        for i in 1:nbatch
            @test objective_value(x[:, i], instance(milp_scaled, i)) ≈ s[i]^2 * obj rtol = 1.0e-2
        end
    end

    return nothing
end
