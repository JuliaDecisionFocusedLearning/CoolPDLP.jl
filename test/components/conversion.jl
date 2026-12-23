using CoolPDLP
using CoolPDLP: termination_status
using JLArrays
using Adapt: adapt
using KernelAbstractions: get_backend
using LinearAlgebra: mul!
using MathOptBenchmarkInstances: Netlib, read_instance
import MathOptInterface as MOI
using SparseArrays
using Test

milp, sol = CoolPDLP.random_milp_and_sol(10, 20, 0.4)

"KKT errors of `sol` on the original `milp`."
function errors_on(milp, sol)
    sol = PrimalDualSolution(Array(sol.x), Array(sol.y))
    return CoolPDLP.kkt_errors!(CoolPDLP.KKTErrors(sol), CoolPDLP.Scratch(sol), sol, milp, L2Norm())
end

params = CoolPDLP.ConversionParameters(Float32, Int32, GPUSparseMatrixCSR; backend = JLBackend())

milp_gpu = CoolPDLP.perform_conversion(milp, params)
@test milp_gpu isa MILP{Float32}
@test milp_gpu.A isa GPUSparseMatrixCSR{Float32, Int32, JLVector{Float32}, JLVector{Int32}}
@test get_backend(milp_gpu) == JLBackend()

sol_gpu = CoolPDLP.perform_conversion(sol, params)
@test sol_gpu isa PrimalDualSolution{Float32, JLVector{Float32}}

@testset "No conversion" begin
    params_none = CoolPDLP.ConversionParameters()
    @test params_none isa CoolPDLP.ConversionParameters{Nothing, Nothing, Nothing}
    @test isnothing(params_none.backend)
    # nothing is converted, so the arrays are passed through as they are
    @test CoolPDLP.perform_conversion(milp, params_none).A === milp.A
    @test CoolPDLP.perform_conversion(sol, params_none).x === sol.x
end

@testset "Mixed precision $M" for M in (
        SparseArrays.SparseMatrixCSC, GPUSparseMatrixCSR, GPUSparseMatrixCOO, GPUSparseMatrixELL,
    )
    backend = M === SparseArrays.SparseMatrixCSC ? CoolPDLP.CPU() : JLBackend()
    params_mixed = CoolPDLP.ConversionParameters(Float64, Int, M, Float32; backend)
    milp_mixed = CoolPDLP.perform_conversion(milp, params_mixed)
    @test milp_mixed isa MILP{Float64}
    @test eltype(milp_mixed.A) === eltype(milp_mixed.At) === Float32
    @test eltype(milp_mixed.c) === Float64
    @test occursin("matrices Float32", string(milp_mixed))
    # the products read `Float32` values but accumulate in `Float64`: they match a `Float64`
    # product by the rounded matrix, not one in `Float32`
    A32 = SparseArrays.SparseMatrixCSC{Float64}(SparseArrays.SparseMatrixCSC{Float32}(milp.A))
    x = randn(size(milp.A, 2))
    xb = randn(size(milp.A, 2), 3)
    @test Array(mul!(adapt(backend, zeros(size(milp.A, 1))), milp_mixed.A, adapt(backend, x))) ≈ A32 * x rtol = 1.0e-14
    @test Array(mul!(adapt(backend, zeros(size(milp.A, 1), 3)), milp_mixed.A, adapt(backend, xb))) ≈ A32 * xb rtol = 1.0e-14
    # whatever the type of `α`
    y = randn(size(milp.A, 1))
    @test Array(mul!(adapt(backend, copy(y)), milp_mixed.A, adapt(backend, x), 3, 2)) ≈ 3 * A32 * x + 2 * y rtol = 1.0e-14
    @test Array(mul!(adapt(backend, [y y y]), milp_mixed.A, adapt(backend, xb), 3, 2)) ≈ 3 * A32 * xb + 2 * [y y y] rtol = 1.0e-14
    afiro = MILP(read_instance(Netlib, "afiro")[1])
    # a matrix wider than the vectors is rejected from the start
    @test_throws "does not promote" PDLP(Float32, Int, M, Float64; backend)
    algo = PDLP(Float64, Int, M, Float32; backend, termination_reltol = 1.0e-6)
    sol_mixed, stats = solve(afiro, algo)
    @test CoolPDLP.termination_status(stats) == CoolPDLP.MOI.OPTIMAL
    @test eltype(sol_mixed.x) === Float64
    @test objective_value(Array(sol_mixed.x), afiro) ≈ -464.75314286 rtol = 1.0e-5
    @test errors_on(afiro, sol_mixed) ≈ stats.err rtol = 1.0e-6
end

@testset "Final errors of a mixed precision solve" begin
    # the solution is so large that rounding the matrix costs more than the tolerance
    milp_large = MILP(;
        c = [1.0, 0.0], lv = [-Inf, 1.0e6], uv = [Inf, 2.0e6],
        A = sparse([1 / 3 -1 / 7]), lc = [1.0], uc = [1.0],
    )
    kwargs = (; termination_reltol = 1.0e-6, max_kkt_passes = 10^6)
    _, stats = solve(milp_large, PDLP(; kwargs...))
    @test termination_status(stats) == MOI.OPTIMAL
    algo = PDLP(Float64, Int, SparseMatrixCSC, Float32; kwargs...)
    sol, stats = @test_logs (:warn, r"rounded to Float32") solve(milp_large, algo)
    @test termination_status(stats) == MOI.ALMOST_OPTIMAL
    @test errors_on(milp_large, sol) ≈ stats.err
    @test maximum(CoolPDLP.relative(stats.err)) > 1.0e-6
    # the last check of the solve itself only saw the rounded matrix
    @test maximum(CoolPDLP.relative(last(stats.error_history)[2])) <= 1.0e-6

    # in a batch, one instance is enough
    (; c, lv, uv, A, lc, uc) = milp_large
    batch = MILP(; c, lv = [lv [-Inf, 1.0]], uv = [uv [Inf, 2.0]], A, lc, uc)
    algo = PDLP(Float64, Int, GPUSparseMatrixCSR, Float32; backend = JLBackend(), kwargs...)
    sol, stats = @test_logs (:warn, r"rounded to Float32") solve(batch, algo)
    @test termination_status(stats) == MOI.ALMOST_OPTIMAL
    rel = Array(CoolPDLP.relative(stats.err))
    @test rel[1] > 1.0e-6 >= rel[2]
end

@testset "Tolerance below the precision" begin
    # nothing forbids them, whatever the default tolerance
    @test PDLP(Float16) isa CoolPDLP.Algorithm
    @test PDLP(Float64, Int, SparseMatrixCSC, Float16) isa CoolPDLP.Algorithm
    @test PDLP(Float32; termination_reltol = 1.0e-8, termination_abstol = 1.0e-3) isa CoolPDLP.Algorithm
    @test PDLP(Float32).conversion isa CoolPDLP.ConversionParameters{Float32, Int, <:Any, <:Any, Float32}
end

@testset "Solve with matrices narrower than the vectors" begin
    # `At` stays the transpose of `A` after the preconditioning
    (; c, lv, uv, A, lc, uc) = milp
    milp32 = MILP(; c, lv, uv, A = Float32.(A), lc, uc)
    milp_p, _ = CoolPDLP.preprocess(milp32, sol, PDLP())
    @test milp_p.A ≈ transpose(milp_p.At) rtol = 1.0e-14
    # an integer matrix, with an empty row
    milp_int = MILP(;
        c = [1.0, 2.0], lv = [0.0, 0.0], uv = [Inf, Inf],
        A = sparse([1 1; 0 0]), lc = [1.0, 0.0], uc = [Inf, 0.0],
    )
    sol_int, stats = solve(milp_int, PDLP())
    @test termination_status(stats) == MOI.OPTIMAL
    @test sol_int.x ≈ [1, 0] atol = 1.0e-3
    @test CoolPDLP.set_eltype(Float32, milp_int) isa MILP{Float32}
end
