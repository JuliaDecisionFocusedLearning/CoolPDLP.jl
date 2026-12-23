using CoolPDLP
using CoolPDLP: KKTErrors, Scratch, initialize, instance, kkt_errors!,
    nbinstances, preprocess, relative, solve!, step!, termination_status
using GPUArraysCore: @allowscalar
using Random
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
            step!(state_batch, milp_dev)
            for (i, state) in enumerate(states)
                step!(state, singles[i][1])
            end
        end
        for i in 1:nbatch
            @test Array(state_batch.sol.x[:, i]) ≈ Array(states[i].sol.x) rtol = iterate_rtol
            @test Array(state_batch.sol.y[:, i]) ≈ Array(states[i].sol.y) rtol = iterate_rtol
            @allowscalar @test instance(state_batch, i).step_sizes.ω ≈
                states[i].step_sizes.ω
        end
    end

    @testset "Instances restart on their own" begin
        # a zero tolerance is never met, so every solve uses up the same budget of KKT passes
        algo_restart = PDLP(
            T, Int, matrix_type;
            backend, check_every = 5, termination_reltol = 0, max_kkt_passes = 200,
            record_error_history = false,
        )
        function run(milp)
            milp_run, sol_run = preprocess(milp, PrimalDualSolution(milp), algo_restart)
            state = initialize(milp_run, sol_run, algo_restart; starting_time = time())
            return solve!(state, milp_run, algo_restart)
        end
        # a batch of its own, in which one instance restarts more often than the others
        milps_restart, milp_batch_restart = random_milp_batch(Xoshiro(0), 20, 30, 0.4, 4)
        state_batch = run(milp_batch_restart)
        outer = Array(state_batch.iteration.outer)
        # guard against a vacuous comparison: the instances must not all restart together
        @test !allequal(outer)
        # the rounding of a reduction depends on the backend and on the shape it reduces
        rtol = sqrt(eps(T))
        for (i, milp) in enumerate(milps_restart)
            state = run(milp)
            @test outer[i] == state.iteration.outer
            @test Array(state_batch.sol.x[:, i]) ≈ Array(state.sol.x) rtol = rtol
            @test Array(state_batch.sol.y[:, i]) ≈ Array(state.sol.y) rtol = rtol
            @allowscalar @test instance(state_batch, i).step_sizes.ω ≈ state.step_sizes.ω rtol = rtol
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
        @testset "$alg" for alg in (PDHG, PDLP)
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

    return nothing
end
