using CoolPDLP
using CoolPDLP: fixed_point_error!!, initialize, nbinstances, termination_status
import MathOptInterface as MOI
using StableRNGs
using Test

@testset "Products alone: same iterates as the MILP" begin
    rng = StableRNG(0)
    milps, milp_batch = random_milp_batch(rng, 20, 30, 0.4, 3)
    @testset "batch size $(nbinstances(milp))" for milp in (milps[1], milp_batch)
        algo = HPDLP(; max_kkt_passes = 5000)
        p = CountingLP(milp)
        sol_ref, stats_ref = solve(milp, algo)
        sol, stats = solve(p, algo)
        @test sol.x == sol_ref.x
        @test sol.y == sol_ref.y
        @test stats.kkt_passes == stats_ref.kkt_passes
        @test stats.err ≈ stats_ref.err rtol = 0
        @test termination_status(stats) == termination_status(stats_ref)
        @test p.products[] > CoolPDLP.matrix_products(stats)
    end
end

@testset "Update steps with diagonal step sizes" begin
    p = random_equality_lp(StableRNG(0), 8, 15)
    milp = scaled_milp(p)
    d1, d2 = sqrt.(p.s), sqrt.(p.t)
    algo = HPDLP()
    start(q) = initialize(q, PrimalDualSolution(q), algo; starting_time = time())
    state, state_ref = start(p), start(milp)
    @test state.step_sizes.ω ≈ state_ref.step_sizes.ω
    # the power method of the reference is only accurate to its tolerance
    state_ref.step_sizes.η = state.step_sizes.η

    @testset "Fixed-point residual" begin
        rng = StableRNG(1)
        randpoint() = PrimalDualSolution(randn(rng, 15), randn(rng, 8))
        scaled(z) = PrimalDualSolution(z.x ./ d2, z.y ./ d1)
        z, w = randpoint(), randpoint()
        fpe = fixed_point_error!!(0.0, state.scratch, z, w, p, state.step_sizes)
        fpe_ref = fixed_point_error!!(
            0.0, state_ref.scratch, scaled(z), scaled(w), milp, state_ref.step_sizes
        )
        @test fpe > 0
        @test fpe ≈ fpe_ref
    end

    @testset "Solve" begin
        solve!(state, p, algo)
        solve!(state_ref, milp, algo)
        @test termination_status(state.stats) == MOI.OPTIMAL
        @test state.halpern.restarts > 0
        @test state.halpern.restarts == state_ref.halpern.restarts
        @test state.stats.kkt_passes == state_ref.stats.kkt_passes
        @test state.step_sizes.ω ≈ state_ref.step_sizes.ω rtol = 1.0e-6
        @test state.sol.x ≈ d2 .* state_ref.sol.x rtol = 1.0e-6
        @test state.sol.y ≈ d1 .* state_ref.sol.y rtol = 1.0e-6
        @test state.stats.err ≈ state_ref.stats.err rtol = 1.0e-6
    end
end
