using CoolPDLP
using CoolPDLP: fixed_stepsize, initialize, primal_weight_update!!, termination_status
using LinearAlgebra
import MathOptInterface as MOI
using SparseArrays
using Random
using Test

@testset "Fixed step size stays finite for a zero spectral norm" begin
    # no constraint rows: spectral_norm(A) == 0, so the old `invnorm_scaling / norm` would
    # divide by zero and produce Inf, corrupting the very first primal step (see #96)
    milp_no_rows = MILP(;
        c = [1.0, -1.0], lv = [0.0, 0.0], uv = [1.0, 1.0],
        A = spzeros(0, 2), lc = Float64[], uc = Float64[],
    )
    @test isfinite(fixed_stepsize(milp_no_rows, PDLP().step_size))

    # an all-zero `A` with actual rows has the same zero spectral norm
    milp_zero_A = MILP(;
        c = [1.0, -1.0], lv = [0.0, 0.0], uv = [1.0, 1.0],
        A = spzeros(2, 2), lc = [-Inf, -Inf], uc = [Inf, Inf],
    )
    @test isfinite(fixed_stepsize(milp_zero_A, PDLP().step_size))
end

@testset "Primal weight left alone without movement" begin
    Random.seed!(0)
    milps, milp_batch = random_milp_batch(20, 30, 0.4, 3)
    algo = PDLP()
    @testset "batch size $(CoolPDLP.nbinstances(milp))" for milp in (milps[1], milp_batch)
        state = initialize(milp, PrimalDualSolution(milp), algo; starting_time = time())
        ω = copy(state.step_sizes.ω)
        # the candidate sits exactly on the restart point, so there is nothing to learn from it
        updated = primal_weight_update!!(
            state.scratch, state.step_sizes, state.sol, state.sol, algo.step_size
        )
        @test updated == ω
    end
end

@testset "Spectral norm options accept any integer type" begin
    params = PDLP(; spectral_norm_maxiter = Int32(500)).step_size
    @test params.spectral_norm_maxiter === 500
    @test params.spectral_norm_restart === 32
end

@testset "Initialize with linear operators" begin
    A = sparse([1.0 2.0 0.0; 0.0 1.0 1.0])
    c, lv, uv = [1.0, -1.0, 2.0], zeros(3), ones(3)
    lc, uc = [1.0, -Inf], [1.0, 0.75]
    explicit = MILP(; c, lv, uv, A, lc, uc)
    lazy = MILP(; c, lv, uv, A = OpaqueOperator(A), At = OpaqueOperator(explicit.At), lc, uc)
    @test occursin("nonzeros: 4", string(explicit))
    @test !occursin("nonzeros", string(lazy))
    @testset for alg in (PDHG, PDLP)
        algo = alg(; check_every = 5, max_kkt_passes = 1000, show_progress = false)
        init(p) = initialize(p, PrimalDualSolution(p), algo; starting_time = time())
        state, reference = init(lazy), init(explicit)
        @test state.step_sizes.η ≈ reference.step_sizes.η
        @test state.stats.err ≈ reference.stats.err
        solve!(state, lazy, algo)
        solve!(reference, explicit, algo)
        @test termination_status(state.stats) == termination_status(reference.stats) == MOI.OPTIMAL
        @test state.stats.kkt_passes == reference.stats.kkt_passes
        @test state.sol ≈ reference.sol
    end
end
