using CoolPDLP
using CoolPDLP: KKTErrors, Scratch, kkt_errors!, termination_status
using Random
using SparseArrays
using Test

Random.seed!(0)

milp, _ = CoolPDLP.random_milp_and_sol(10, 20, 0.4)

@testset "$alg parameters" for alg in (PDHG, PDLP, HPDLP, HPRLP, HSDPDLP)
    algo = alg(Float64, Int, SparseMatrixCSC; check_every = 42, max_kkt_passes = 314)
    str = sprint(show, algo)

    @test occursin("$(nameof(alg)) algorithm", str)
    @test occursin("ConversionParameters", str)
    @test occursin("PreconditioningParameters", str)
    @test occursin("StepSizeParameters", str)
    @test occursin("RestartParameters", str)
    @test occursin("GenericParameters", str)
    @test occursin("TerminationParameters", str)
    @test occursin(sprint(show, algo.specific), str)
    # the settings above must survive into the printed configuration
    @test occursin("types=(Float64, Int64, SparseMatrixCSC)", str)
    @test occursin("check_every=42", str)
    @test occursin("max_kkt_passes=314", str)
end

@testset "$alg rejects unknown keywords" for alg in (PDHG, PDLP)
    @test PDHG().specific === CoolPDLP.NoParameters()
    @test_throws MethodError alg(; not_a_parameter = 1)
end

module ExternalAlgorithm
    using CoolPDLP: CoolPDLP, AbstractAlgorithmKind, Algorithm
    abstract type MyAlgo <: AbstractAlgorithmKind end
    CoolPDLP.specific_parameters(::Type{MyAlgo}, ::Type{T}; my_param = 1) where {T} = (; my_param = T(my_param))
end

@testset "Algorithm defined in another module" begin
    algo = CoolPDLP.Algorithm{ExternalAlgorithm.MyAlgo}(Float32; my_param = 2)
    @test algo.specific === (; my_param = 2.0f0)
    @test occursin("MyAlgo algorithm", sprint(show, algo))
    @test_throws MethodError CoolPDLP.Algorithm{ExternalAlgorithm.MyAlgo}(; not_a_parameter = 1)
end

@testset "KKT errors" begin
    sol = PrimalDualSolution(milp)
    err = kkt_errors!(KKTErrors(sol), Scratch(sol), sol, milp, L2Norm())
    str = sprint(show, err)
    @test occursin("KKT relative errors", str)
    @test occursin("primal", str) && occursin("dual", str) && occursin("gap", str)
end

@testset "Convergence stats" begin
    _, stats = solve(milp, PDLP(; max_kkt_passes = 200))
    str = sprint(show, stats)
    @test occursin("Convergence stats", str)
    @test occursin(string(termination_status(stats)), str)
    @test occursin("KKT passes: $(stats.kkt_passes)", str)
    @test occursin("KKT relative errors", str)
    @test isnothing(stats.algorithm)
end
