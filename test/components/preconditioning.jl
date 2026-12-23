using CoolPDLP
using LinearAlgebra
using SparseArrays
using Random: Xoshiro
using Test

@testset "Composition" begin
    A = sprand(10, 20, 0.4)
    cons = CoolPDLP.ConstraintMatrix(A, sparse(transpose(A)))
    prec_in = CoolPDLP.Preconditioner(Diagonal(rand(10)), Diagonal(rand(20)))
    prec_out = CoolPDLP.Preconditioner(Diagonal(rand(10)), Diagonal(rand(20)))
    prec = prec_out * prec_in
    cons_p1 = CoolPDLP.precondition(cons, prec)
    cons_p2 = CoolPDLP.precondition(CoolPDLP.precondition(cons, prec_in), prec_out)
    @test cons_p1.A ≈ cons_p2.A
    @test cons_p1.At ≈ cons_p2.At
end

@testset "Sparse row and column scaling" for T in (Float32, Float64)
    A = sparse(T[1 0 -2; 0 4 0])
    cons = CoolPDLP.ConstraintMatrix(copy(A), sparse(transpose(A)))
    prec = CoolPDLP.Preconditioner(Diagonal(T[2, 3]), Diagonal(T[5, 7, 11]))
    scaled = CoolPDLP.precondition(cons, prec)
    expected = sparse(T[10 0 -44; 0 84 0])

    @test scaled.A isa SparseMatrixCSC{T}
    @test scaled.At isa SparseMatrixCSC{T}
    @test scaled.A == expected
    @test scaled.At == transpose(expected)
    @test cons.A == A
    @test cons.At == transpose(A)
end

@testset "Involution" begin
    prec = CoolPDLP.Preconditioner(Diagonal(rand(10)), Diagonal(rand(20)))
    @test (inv(prec) * prec).D1 ≈ I
    @test (inv(prec) * prec).D2 ≈ I
    @test (prec * inv(prec)).D1 ≈ I
    @test (prec * inv(prec)).D2 ≈ I
end

@testset "Preconditioner types" begin
    rng = Xoshiro(42)
    A = sprand(rng, 10, 20, 0.4)
    cons = CoolPDLP.ConstraintMatrix(A, sparse(transpose(A)))
    @testset "Identity" begin
        id_prec = CoolPDLP.identity_preconditioner(cons)
        @test id_prec.D1 == I
        @test id_prec.D2 == I
    end
    @testset "Ruiz" begin
        ruiz_prec = CoolPDLP.ruiz_preconditioner(cons; iterations = 10000)
        cons_p = CoolPDLP.precondition(cons, ruiz_prec)
        @test all(≈(1; rtol = 1.0e-2), map(col -> norm(col, Inf), eachcol(cons_p.A)))
        @test all(≈(1; rtol = 1.0e-2), map(col -> norm(col, Inf), eachcol(cons_p.At)))
    end
end

@testset "Effect on MILP" begin
    m, n, p = 10, 20, 0.4

    c = rand(n)
    lv = rand(n)
    uv = lv + rand(n)
    A = sprand(m, n, p)
    lc = rand(m)
    uc = lc + rand(m)
    milp = MILP(; c, lv, uv, A, lc, uc)
    x = randn(n)
    y = randn(m)
    sol = PrimalDualSolution(x, y)

    params = CoolPDLP.PreconditioningParameters(; chambolle_pock_alpha = 1, ruiz_iter = 10)
    prec = CoolPDLP.pdlp_preconditioner(milp, params)

    milp_p = CoolPDLP.precondition(milp, prec)
    milp_unp = CoolPDLP.precondition(milp_p, inv(prec))
    @test isapprox(milp, milp_unp)
    @test !isapprox(milp, milp_p)

    sol_p = CoolPDLP.precondition(sol, prec)
    sol_unp = CoolPDLP.unprecondition(sol_p, prec)
    @test isapprox(sol, sol_unp)
    @test !isapprox(sol, sol_p)

    @test objective_value(sol.x, milp) ≈ objective_value(sol_p.x, milp_p)
    @test dot(sol.y, milp.A, sol.x) ≈ dot(sol_p.y, milp_p.A, sol_p.x)
    @test CoolPDLP.clamp.(sol.x, milp.lv, milp.uv) ≈ prec.D2 * CoolPDLP.clamp.(sol_p.x, milp_p.lv, milp_p.uv)
    @test CoolPDLP.clamp.(milp.A * sol.x, milp.lc, milp.uc) ≈ prec.D1 \ CoolPDLP.clamp.(milp_p.A * sol_p.x, milp_p.lc, milp_p.uc)
end

@testset "Pock-Chambolle exponents" begin
    rng = Xoshiro(7)
    A = sprand(rng, 10, 20, 0.5)
    cons = CoolPDLP.ConstraintMatrix(A, sparse(transpose(A)))
    @testset "α = $alpha" for alpha in (0.0, 0.5, 1.0, 1.5, 2.0)
        prec = CoolPDLP.chambolle_pock_preconditioner(cons; alpha = alpha)
        At_csc = sparse(transpose(A))
        for j in axes(A, 2)
            ref = sum(
                x -> iszero(x) ? zero(x) : abs(x)^(alpha),
                nonzeros(A)[nzrange(A, j)]; init = 0.0
            )
            expected = iszero(ref) ? 1.0 : inv(sqrt(ref))
            @test prec.D2.diag[j] ≈ expected
        end
        for i in axes(A, 1)
            ref = sum(
                x -> iszero(x) ? zero(x) : abs(x)^(2 - alpha),
                nonzeros(At_csc)[nzrange(At_csc, i)]; init = 0.0
            )
            expected = iszero(ref) ? 1.0 : inv(sqrt(ref))
            @test prec.D1.diag[i] ≈ expected
        end
        @test opnorm(Matrix(prec.D1 * A * prec.D2)) <= 1 + 1.0e-10
    end
end

@testset "Preconditioner with bound and objective factors" begin
    rng = Xoshiro(3)
    m, n = 8, 12
    A = sprand(rng, m, n, 0.5)
    lv, uv = -rand(rng, n), rand(rng, n)
    lc = randn(rng, m)
    milp = MILP(; c = randn(rng, n), lv, uv, A, lc, uc = lc + rand(rng, m))
    sol = PrimalDualSolution(randn(rng, n), randn(rng, m))
    params = CoolPDLP.PreconditioningParameters(;
        chambolle_pock_alpha = 1, ruiz_iter = 10,
        bound_objective_rescaling = CoolPDLP.BoundObjectiveRescaling(),
    )
    prec = CoolPDLP.pdlp_preconditioner(milp, params)
    @test 0 < prec.bound_scale < 1 && 0 < prec.obj_scale < 1
    milp_p = CoolPDLP.precondition(milp, prec)
    # the problem records the whole preconditioner, factors included
    @test milp_p.bound_scale == prec.bound_scale && milp_p.obj_scale == prec.obj_scale
    @test isapprox(CoolPDLP.precondition(milp_p, inv(prec)), milp)
    sol_p = CoolPDLP.precondition(sol, prec)
    @test sol_p.x ≈ prec.bound_scale * (prec.D2 \ sol.x)
    @test sol_p.y ≈ prec.obj_scale * (prec.D1 \ sol.y)
    @test isapprox(CoolPDLP.unprecondition(sol_p, CoolPDLP.Preconditioner(milp_p)), sol)
    # composing with a diagonal stage keeps the factors
    prec_d = CoolPDLP.Preconditioner(Diagonal(rand(rng, m)), Diagonal(rand(rng, n)))
    @test (prec_d * prec).bound_scale == prec.bound_scale
    @test (prec_d * prec).obj_scale == prec.obj_scale
end
