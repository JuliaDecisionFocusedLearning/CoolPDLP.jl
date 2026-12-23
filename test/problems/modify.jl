using Adapt
using CoolPDLP
using JLArrays
using KernelAbstractions: CPU, get_backend
using SparseArrays: nnz, sparse
using Test

milp, sol = CoolPDLP.random_milp_and_sol(10, 20, 0.4)

@testset "Set types" begin
    milp_f32 = CoolPDLP.set_eltype(Float32, milp)
    @test milp_f32 isa MILP{Float32}
    @test milp_f32.A isa SparseMatrixCSC{Float32, Int}

    milp_i32 = CoolPDLP.set_indtype(Int32, milp)
    @test milp_i32 isa MILP{Float64}
    @test milp_i32.A isa SparseMatrixCSC{Float64, Int32}

    milp_dense = CoolPDLP.set_matrix_type(Matrix, milp)
    @test milp_dense isa MILP{Float64}
    @test milp_dense.A isa Matrix{Float64}

    # names are metadata, carried over untouched
    for milp_modified in (milp_f32, milp_i32, milp_dense)
        @test milp_modified.var_names == milp.var_names
        @test milp_modified.con_names == milp.con_names
    end

    # the objective constant follows the element type
    @test milp_f32.c0 === Float32(milp.c0)
    @test milp_i32.c0 === milp.c0
    @test milp_dense.c0 === milp.c0

    sol_f32 = CoolPDLP.set_eltype(Float32, sol)
    @test sol_f32 isa PrimalDualSolution{Float32, Vector{Float32}}
end

@testset "Set matrix element type" begin
    milp_f32 = CoolPDLP.set_matrix_eltype(Float32, milp)
    @test milp_f32 isa MILP{Float64}
    @test milp_f32.A isa SparseMatrixCSC{Float32, Int}
    # an entry above `floatmax(Float16)` overflows to `Inf`
    A = copy(milp.A)
    A.nzval[1] = 1.0e5
    milp_big = MILP(; milp.c, milp.lv, milp.uv, A, milp.lc, milp.uc)
    @test_throws "overflows" CoolPDLP.set_matrix_eltype(Float16, milp_big)
    # an entry that was already infinite is left to the rest of the solver
    A.nzval[1] = Inf
    milp_inf = MILP(; milp.c, milp.lv, milp.uv, A, milp.lc, milp.uc)
    @test CoolPDLP.set_matrix_eltype(Float16, milp_inf).A isa SparseMatrixCSC{Float16, Int}
    # even after one which underflows, and is dropped from the matrix
    milp_tiny = MILP(; c = ones(3), lv = zeros(3), uv = ones(3), A = sparse([1.0e-30 Inf 1.0]), lc = [0.0], uc = [1.0])
    @test nnz(CoolPDLP.set_matrix_eltype(Float16, milp_tiny).A) == 2
end

@testset "Relax" begin
    milp_int = MILP(;
        milp.c, milp.lv, milp.uv, milp.A, milp.lc, milp.uc,
        int_var = fill(true, nbvar(milp)),
    )
    milp_relaxed = CoolPDLP.relax(milp_int)
    @test nbvar_int(milp_relaxed) == 0
    @test nbvar_cont(milp_relaxed) == nbvar(milp_int)
    @test typeof(milp_relaxed) === typeof(milp_int)
    @test milp_relaxed.c === milp_int.c  # everything but integrality is shared, not copied
    @test milp_relaxed.A === milp_int.A
    @test milp_relaxed.c0 === milp_int.c0
    @test nbvar_int(milp_int) == nbvar(milp_int)  # the original is untouched
end

@testset "Change backend" begin
    milp_flexible = CoolPDLP.set_matrix_type(GPUSparseMatrixCSR, milp)
    @test milp_flexible.A isa GPUSparseMatrixCSR{Float64, Int, Vector{Float64}, Vector{Int}}
    @test get_backend(milp_flexible) == CPU()

    milp_gpu = adapt(JLBackend(), milp_flexible)
    @test milp_gpu.A isa GPUSparseMatrixCSR{Float64, Int, JLVector{Float64}, JLVector{Int}}
    @test milp_gpu.c isa JLVector{Float64}
    @test milp_gpu.int_var isa JLVector{Bool}
    @test get_backend(milp_gpu) == JLBackend()
    @test milp_gpu.c0 === milp.c0

    sol_gpu = adapt(JLBackend(), sol)
    @test sol_gpu isa PrimalDualSolution{Float64, JLVector{Float64}}
end
