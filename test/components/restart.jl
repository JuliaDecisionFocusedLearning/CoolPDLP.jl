using CoolPDLP
using CoolPDLP: IterationCounter, KKTErrors, RestartParameters, RestartStats, Scratch,
    absolute!!, batched_mean, batched_similar, initialize, kkt_errors!, nbinstances,
    restart_check!, save_last!, should_restart, solve!, step!
using Random: Random, Xoshiro
using Test

@testset "Recorded errors match their names" begin
    Random.seed!(0)
    milps, milp_batch = random_milp_batch(20, 30, 0.4, 3)
    algo = PDLP()

    @testset "batch size $(nbinstances(milp))" for milp in (milps[1], milp_batch)
        state = initialize(milp, PrimalDualSolution(milp), algo; starting_time = time())
        for _ in 1:19
            step!(state, milp, algo)
        end
        save_last!(state)
        step!(state, milp, algo)
        restart_check!(state, milp, algo)

        (; restart_stats) = state
        fresh(sol) = kkt_errors!(KKTErrors(sol), Scratch(sol), sol, milp, L2Norm())
        @test restart_stats.err_current ≈ fresh(state.sol)
        @test restart_stats.err_avg ≈ fresh(state.sol_avg)
        @test restart_stats.err_last ≈ fresh(state.sol_last)
        @test restart_stats.err_avg_last ≈ fresh(state.sol_avg_last)
        @test restart_stats.err_restart ≈ fresh(state.sol_restart)

        (; ω) = state.step_sizes
        abs_err(err) = absolute!!(batched_similar(restart_stats.abs_candidate), err, ω)
        @test restart_stats.abs_candidate ≈
            min.(abs_err(restart_stats.err_current), abs_err(restart_stats.err_avg))
        @test restart_stats.abs_restart ≈ abs_err(restart_stats.err_restart)
    end
end

@testset "Parametrizable batch aggregation" begin
    sol = PrimalDualSolution(zeros(6, 3), zeros(4, 3))
    stats = RestartStats(sol)
    stats.abs_candidate .= [0.1, 0.1, 1.0]
    stats.abs_candidate_last .= 2.0
    stats.abs_restart .= 1.0
    iteration = IterationCounter(0, 1, 10)

    params(f) = RestartParameters(;
        sufficient_decay = 0.5, necessary_decay = 0.8, artificial_decay = 1.0,
        batch_aggregation = f,
    )
    # the mean of the candidate errors has decayed enough, their maximum has not
    @test should_restart(stats, iteration, params(batched_mean))
    @test !should_restart(stats, iteration, params(maximum))

    # an instance that is no longer active does not count, whatever its errors
    stats.abs_candidate .= [0.6, 0.6, 1.0e6]
    stats.abs_restart .= [1.0, 1.0, 1.0e6]
    @test !should_restart(stats, iteration, params(batched_mean))
    stats.abs_candidate .= [0.4, 0.4, 1.0e6]
    @test should_restart(stats, iteration, params(batched_mean), [true, true, false])

    # the aggregation reaches the restart parameters through the algorithm constructor
    @test PDLP(; restart_batch_aggregation = maximum).restart.batch_aggregation === maximum
end

@testset "Restarts do not depend on the termination norm" begin
    milp, _ = CoolPDLP.random_milp_and_sol(Xoshiro(0), 20, 30, 0.4)
    function run(norm)
        algo = PDLP(; termination_reltol = 0.0, termination_norm = norm, max_kkt_passes = 500)
        state = initialize(milp, PrimalDualSolution(milp), algo; starting_time = time())
        return solve!(state, milp, algo)
    end
    state2, stateinf = run(L2Norm()), run(LInfNorm())
    @test state2.iteration.outer > 0  # restarts happened
    @test state2.iteration.outer == stateinf.iteration.outer
    @test state2.sol.x == stateinf.sol.x
    @test state2.sol.y == stateinf.sol.y
    @test isapprox(state2.restart_stats.err_restart, stateinf.restart_stats.err_restart; atol = 0, rtol = 0)
end

@testset "A frozen instance does not change the restarts of the others" begin
    milp, _ = CoolPDLP.random_milp_and_sol(Xoshiro(1), 15, 25, 0.3)
    (; c, c0, lv, uv, A, lc, uc) = milp
    # the second instance has crossed bounds, so it is frozen from the start
    lc2, uc2 = copy(lc), copy(uc)
    lc2[1], uc2[1] = 1.0, -1.0
    batch = MILP(; c, c0, lv, uv, A, lc = [lc lc2], uc = [uc uc2])
    algo = PDLP(; termination_reltol = 1.0e-6, max_kkt_passes = 10^5)
    _, stats = solve(MILP(; c, c0, lv, uv, A, lc, uc), algo)
    _, stats_batch = solve(batch, algo)
    @test instance(stats_batch, 1).kkt_passes == stats.kkt_passes
end
