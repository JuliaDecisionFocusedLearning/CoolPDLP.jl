using CoolPDLP
using CoolPDLP: instance, termination_status
using HiGHS: HiGHS
using JuMP: JuMP, MOI
using LinearAlgebra
using MathOptBenchmarkInstances
using SparseArrays
using Random: Xoshiro
using Test

"Spread of the nonzero magnitudes of `A`, as the ratio of the largest to the smallest."
nz_spread(A) = (v = abs.(nonzeros(A)); maximum(v) / minimum(v))
"Curtis–Reid objective: sum of squared logs of the nonzero magnitudes of `A`."
log_sq(A) = sum(abs2 ∘ log ∘ abs, nonzeros(A))

@testset "Matrix scalings" begin
    rng = Xoshiro(0)
    A = sprand(rng, 30, 50, 0.2)
    A = Diagonal(exp.(4 .* randn(rng, 30))) * A * Diagonal(exp.(4 .* randn(rng, 50)))
    cons = CoolPDLP.ConstraintMatrix(A, sparse(transpose(A)))
    @testset "Curtis–Reid" begin
        prec = CoolPDLP.curtis_reid_preconditioner(cons; iterations = 20)
        A_p = CoolPDLP.precondition(cons, prec).A
        @test all(>(0), prec.D1.diag) && all(>(0), prec.D2.diag)
        @test log_sq(A_p) < log_sq(A) / 10
        # more iterations never increase the least-squares objective (block coordinate descent)
        prec_more = CoolPDLP.curtis_reid_preconditioner(cons; iterations = 40)
        @test log_sq(CoolPDLP.precondition(cons, prec_more).A) <= log_sq(A_p) * (1 + 1.0e-10)
    end
    @testset "Curtis–Reid skips stored zeros, in $T" for T in (Float64, Float32)
        B = sparse(T[2 4; 0 8])
        # the same matrix with an explicitly stored zero at (2, 1)
        Bz = SparseMatrixCSC(2, 2, [1, 3, 5], [1, 2, 1, 2], T[2, 0, 4, 8])
        @test nnz(Bz) == 4
        cons_z = CoolPDLP.ConstraintMatrix(Bz, sparse(transpose(Bz)))
        cons_b = CoolPDLP.ConstraintMatrix(dropzeros(B), sparse(transpose(dropzeros(B))))
        prec_z = CoolPDLP.curtis_reid_preconditioner(cons_z; iterations = 20)
        prec_b = CoolPDLP.curtis_reid_preconditioner(cons_b; iterations = 20)
        @test eltype(prec_z.D1.diag) == T
        @test all(isfinite, prec_z.D1.diag) && all(isfinite, prec_z.D2.diag)
        @test prec_z.D1.diag ≈ prec_b.D1.diag
        @test prec_z.D2.diag ≈ prec_b.D2.diag
    end
    @testset "Curtis–Reid with empty rows and columns, in $T" for T in (Float64, Float32)
        # row 2 and column 3 are empty
        B = sparse(T[2 4 0; 0 0 0; 1 8 0])
        cons_e = CoolPDLP.ConstraintMatrix(B, sparse(transpose(B)))
        prec_e = CoolPDLP.curtis_reid_preconditioner(cons_e; iterations = 20)
        @test eltype(prec_e.D1.diag) == T
        @test all(isfinite, prec_e.D1.diag) && all(isfinite, prec_e.D2.diag)
        @test prec_e.D1.diag[2] == 1 && prec_e.D2.diag[3] == 1
        E = spzeros(T, 0, 3)
        prec_0 = CoolPDLP.curtis_reid_preconditioner(
            CoolPDLP.ConstraintMatrix(E, sparse(transpose(E))); iterations = 20
        )
        @test isempty(prec_0.D1.diag) && all(==(1), prec_0.D2.diag)
    end
    @testset "Defaults" begin
        # both stages are opt-in
        @test PDLP().preconditioning.curtis_reid_iter == 0
        @test CoolPDLP.Algorithm{PDLP}().preconditioning.curtis_reid_iter == 0
        @test PDHG().preconditioning.curtis_reid_iter == 0
        @test PDLP().preconditioning.bound_objective_rescaling isa CoolPDLP.NoRescaling
        @test PDHG().preconditioning.bound_objective_rescaling isa CoolPDLP.NoRescaling
    end
end

"Precondition with every stage, the bound and objective rescaling included, like `preprocess`."
function full_scaling(milp, sol)
    params = CoolPDLP.PreconditioningParameters(;
        chambolle_pock_alpha = 1.0, ruiz_iter = 10,
        curtis_reid_iter = 20, bound_objective_rescaling = CoolPDLP.BoundObjectiveRescaling(),
    )
    prec = CoolPDLP.pdlp_preconditioner(milp, params)
    return CoolPDLP.precondition(milp, prec), CoolPDLP.precondition(sol, prec),
        prec.bound_scale, prec.obj_scale
end

# a single `unprecondition` undoes the diagonal scaling and the rescaling
unscale(sol, milp) = CoolPDLP.unprecondition(sol, CoolPDLP.Preconditioner(milp))
kkt(sol, milp) = CoolPDLP.kkt_errors!(CoolPDLP.KKTErrors(sol), CoolPDLP.Scratch(sol), sol, milp, CoolPDLP.L2Norm())

@testset "Bound and objective rescaling round trip" begin
    milp, sol = CoolPDLP.random_milp_and_sol(40, 60, 0.3)
    milp_s, sol_s, β, γ = full_scaling(milp, sol)
    @test 0 < β < 1 && 0 < γ < 1
    @test milp_s.bound_scale == β
    @test milp_s.obj_scale == γ
    @test unscale(sol_s, milp_s).x ≈ sol.x
    @test unscale(sol_s, milp_s).y ≈ sol.y
    # the rescaled bounds and objective have norm below one
    @test norm(CoolPDLP.combine.(milp_s.lc, milp_s.uc)) < 1
    @test norm(milp_s.c) < 1
    # errors, relative scales included, are those of the original problem
    @test kkt(sol_s, milp_s) ≈ kkt(sol, milp)
    @test objective_value(sol_s.x, milp_s) ≈ objective_value(sol.x, milp)
end

@testset "Options of any integer type" begin
    @test PDLP(; ruiz_iter = Int32(5)).preconditioning.ruiz_iter == 5
    @test PDLP(; curtis_reid_iter = Int32(5)).preconditioning.curtis_reid_iter == 5
end

@testset "Batched rescaling is per instance" begin
    milp, sol = CoolPDLP.random_milp_and_sol(40, 60, 0.3)
    (; c, c0, lv, uv, A, At, lc, uc) = milp
    factors = [1.0, 10.0, 1000.0]
    milp_batch = MILP(;
        c = c .* factors', c0, lv, uv, A, At,
        lc = lc .* reverse(factors)', uc = uc .* reverse(factors)',
    )
    sol_batch = PrimalDualSolution(repeat(sol.x, 1, 3), repeat(sol.y, 1, 3))
    milp_s, sol_s, β, γ = full_scaling(milp_batch, sol_batch)
    @test β isa Vector && length(β) == 3 && allunique(β)
    @test γ isa Vector && length(γ) == 3 && allunique(γ)
    @test unscale(sol_s, milp_s).x ≈ sol_batch.x
    @test unscale(sol_s, milp_s).y ≈ sol_batch.y
    @test objective_value(sol_s.x, milp_s) ≈ objective_value(sol_batch.x, milp_batch)
    @test_throws DimensionMismatch MILP(; c = milp_batch.c, lv, uv, A, lc, uc, obj_scale = [1.0, 2.0])
    err_batch = kkt(sol_s, milp_s)
    for i in 1:3
        milp_i = instance(milp_batch, i)
        milp_si, _, βi, γi = full_scaling(milp_i, sol)
        @test βi ≈ β[i]
        @test γi ≈ γ[i]
        @test instance(milp_s, i).bound_scale ≈ βi
        @test isapprox(instance(milp_s, i), milp_si)
        @test instance(err_batch, i) ≈ kkt(sol, milp_i)
    end
end

@testset "Disabled rescaling leaves shared variable bounds untouched" begin
    milp, sol = CoolPDLP.random_milp_and_sol(40, 60, 0.3)
    (; c, c0, lv, uv, A, At, lc, uc) = milp
    factors = [1.0, 10.0, 1000.0]
    milp_batch = MILP(; c = c .* factors', c0, lv, uv, A, At, lc = lc .* factors', uc = uc .* factors')
    sol_batch = PrimalDualSolution(repeat(sol.x, 1, 3), repeat(sol.y, 1, 3))
    milp_off, _ = CoolPDLP.preprocess(milp_batch, sol_batch, PDLP(; bound_objective_rescaling = CoolPDLP.NoRescaling()))
    @test milp_off.lv isa Vector && milp_off.uv isa Vector
    @test milp_off.bound_scale == 1 && milp_off.obj_scale == 1
    milp_on, _ = CoolPDLP.preprocess(milp_batch, sol_batch, PDLP(; bound_objective_rescaling = CoolPDLP.BoundObjectiveRescaling()))
    @test milp_on.lv isa Matrix && size(milp_on.lv) == (size(lv, 1), 3)
end

@testset "Solve with the new stages" begin
    for name in ["afiro", "sc50a"]
        qps, path = read_instance(Netlib, name)
        milp = MILP(qps; dataset = Netlib, path)
        jump_model = JuMP.read_from_file(path; format = MOI.FileFormats.FORMAT_MPS)
        JuMP.set_optimizer(jump_model, HiGHS.Optimizer)
        JuMP.set_silent(jump_model)
        JuMP.optimize!(jump_model)
        obj_highs = JuMP.objective_value(jump_model)
        sol_ref, _ = solve(milp, PDLP(; termination_reltol = 1.0e-6))
        @testset "$name $kw" for kw in [
                (; curtis_reid_iter = 20),
                (; bound_objective_rescaling = CoolPDLP.BoundObjectiveRescaling()),
                (; curtis_reid_iter = 20, bound_objective_rescaling = CoolPDLP.BoundObjectiveRescaling()),
            ]
            sol, stats = solve(milp, PDLP(; termination_reltol = 1.0e-6, kw...))
            @test termination_status(stats) == MOI.OPTIMAL
            @test objective_value(sol.x, milp) ≈ obj_highs rtol = 1.0e-4
            @test objective_value(sol.x, milp) ≈ objective_value(sol_ref.x, milp) rtol = 1.0e-4
            @test is_feasible(sol.x, milp; cons_tol = 1.0e-3)
            # the reported errors are those of the returned (original-scale) solution
            @test CoolPDLP.relative(kkt(sol, milp)) ≈ CoolPDLP.relative(stats.err) rtol = 1.0e-6
        end
    end
end

@testset "Batched solve with rescaling" begin
    milp = MILP(read_instance(Netlib, "afiro")[1])
    (; c, c0, lv, uv, A, At, lc, uc) = milp
    # scaling the constraint bounds of afiro (whose variables are only bounded below by zero)
    # scales its feasible set, so each instance gets its own β as well as its own γ
    factors = [1.0, 100.0]
    milp_batch = MILP(;
        c = c .* factors', c0, lv, uv, A, At,
        lc = lc .* reverse(factors)', uc = uc .* reverse(factors)',
    )
    algo = PDLP(; termination_reltol = 1.0e-6, bound_objective_rescaling = CoolPDLP.BoundObjectiveRescaling())
    milp_s, _ = CoolPDLP.preprocess(milp_batch, PrimalDualSolution(milp_batch), algo)
    @test allunique(milp_s.bound_scale) && allunique(milp_s.obj_scale)
    sol_batch, stats = solve(milp_batch, algo)
    for i in 1:2
        milp_i = instance(milp_batch, i)
        @test termination_status(instance(stats, i)) == MOI.OPTIMAL
        sol_i, _ = solve(milp_i, algo)
        @test objective_value(sol_batch.x[:, i], milp_i) ≈ objective_value(sol_i.x, milp_i) rtol = 1.0e-4
        # the returned primal and dual are those of the original instance, rescaling undone
        sol_batch_i = PrimalDualSolution(sol_batch.x[:, i], sol_batch.y[:, i])
        @test CoolPDLP.relative(kkt(sol_batch_i, milp_i)) <= 1.0e-5
    end
end

@testset "Solve with an empty row and an empty column" begin
    # min x₁ + x₂ + x₃ s.t. x₁ + x₂ ≥ 1, 0 ∈ [-1, 1], 0 ≤ x ≤ 10: x₃ appears in no constraint
    A = sparse([1.0 1.0 0.0; 0.0 0.0 0.0])
    milp = MILP(;
        c = [1.0, 1.0, 1.0], lv = zeros(3), uv = fill(10.0, 3),
        A, lc = [1.0, -1.0], uc = [Inf, 1.0],
    )
    sol, stats = solve(milp, PDLP(; termination_reltol = 1.0e-6))
    @test termination_status(stats) == MOI.OPTIMAL
    @test all(isfinite, sol.x) && all(isfinite, sol.y)
    @test objective_value(sol.x, milp) ≈ 1 rtol = 1.0e-4
    @test is_feasible(sol.x, milp; cons_tol = 1.0e-4)
end
