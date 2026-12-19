using CUDA
using Test

@info "Running CUDA tests"
@test CUDA.functional()
CUDA.versioninfo()

@testset "Matrices" begin
    include("matrices.jl")
end
@testset verbose = true "Batching" begin
    import cuSPARSE
    using CoolPDLP: GPUSparseMatrixCSR
    include("../batching.jl")
    @testset "$M" for M in (GPUSparseMatrixCSR, cuSPARSE.CuSparseMatrixCSR)
        test_batching(M, CUDABackend())
    end
    test_batching(GPUSparseMatrixCSR, CUDABackend(), Float32; kkt_type = Float64)
end
@testset "MOI" begin
    import cuSPARSE
    include("../moi.jl")
    test_moi(cuSPARSE.CuSparseMatrixCSR, CUDABackend())
end
