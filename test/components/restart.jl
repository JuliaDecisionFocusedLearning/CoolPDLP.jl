using CoolPDLP
using CoolPDLP: IterationCounter, KKTErrors, RestartParameters, RestartStats, Scratch,
    absolute!!, batched_similar, initialize, kkt_errors!, nbinstances,
    restart_check!, save_last!, should_restart!!, solve!, step!
using Random: Random, Xoshiro
using Test

@testset "Recorded errors match their names" begin
    Random.seed!(0)
    milps, milp_batch = random_milp_batch(20, 30, 0.4, 3)
    algo = PDLP()

    @testset "batch size $(nbinstances(milp))" for milp in (milps[1], milp_batch)
        state = initialize(milp, PrimalDualSolution(milp), algo; starting_time = time())
        for _ in 1:19
            step!(state, milp)
        end
        save_last!(state)
        step!(state, milp)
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

@testset "Restart decision per instance" begin
    params = RestartParameters(;
        sufficient_decay = 0.2, necessary_decay = 0.8, artificial_decay = 0.5,
    )
    # one column per case: sufficient decay, necessary decay without local progress,
    # necessary decay with local progress, no decay, long inner loop
    abs_candidate = [0.1, 0.5, 0.5, 0.9, 0.9]
    abs_candidate_last = [2.0, 0.4, 0.6, 0.8, 2.0]
    last_restart = [8, 8, 8, 8, 5]
    expected = [true, true, false, false, true]

    sol = PrimalDualSolution(zeros(6, 5), zeros(4, 5))
    stats = RestartStats(sol)
    stats.abs_candidate .= abs_candidate
    stats.abs_candidate_last .= abs_candidate_last
    stats.abs_restart .= 1.0
    iteration = IterationCounter([0, 0, 0, 0, 0], last_restart, 10)
    restart = should_restart!!(stats.restart, stats, iteration, params)
    @test restart === stats.restart
    @test restart == expected

    # each column decides like the same instance on its own
    sol_single = PrimalDualSolution(zeros(6), zeros(4))
    for i in eachindex(expected)
        stats_single = RestartStats(sol_single)
        stats_single.abs_candidate = abs_candidate[i]
        stats_single.abs_candidate_last = abs_candidate_last[i]
        stats_single.abs_restart = 1.0
        iteration_single = IterationCounter(0, last_restart[i], 10)
        @test should_restart!!(false, stats_single, iteration_single, params) === expected[i]
    end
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
