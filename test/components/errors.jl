using CoolPDLP
using LinearAlgebra
using SparseArrays: sparse
using Test

function p(y, l, u)
    y⁺ = CoolPDLP.positive_part.(y)
    y⁻ = CoolPDLP.negative_part.(y)
    u_noinf = CoolPDLP.safe.(u)
    l_noinf = CoolPDLP.safe.(l)
    return dot(y⁺, l_noinf) - dot(y⁻, u_noinf)
end

milp, sol = CoolPDLP.random_milp_and_sol(100, 200, 0.4)
(; c, c0, lv, uv, A, At, lc, uc, D1, D2) = milp
(; x, y) = sol
r = CoolPDLP.proj_multiplier.(c - At * y, lv, uv)
scratch = CoolPDLP.Scratch(sol)

params = CoolPDLP.PreconditioningParameters(; chambolle_pock_alpha = 1.0, ruiz_iter = 10)
prec = CoolPDLP.pdlp_preconditioner(milp, params)
milp_p = CoolPDLP.precondition(milp, prec)
sol_p = CoolPDLP.precondition(sol, prec)

err = CoolPDLP.kkt_errors!(CoolPDLP.KKTErrors(sol), scratch, sol, milp, L2Norm())
err_p = CoolPDLP.kkt_errors!(CoolPDLP.KKTErrors(sol_p), scratch, sol_p, milp_p, L2Norm())

@testset "Correct KKT errors" begin
    @test err.primal ≈ norm(A * x - CoolPDLP.clamp.(A * x, lc, uc))
    @test err.dual ≈ norm(c - At * y - r)
    @test err.gap ≈ abs(dot(c, x) - (p(y, lc, uc) + p(r, lv, uv)))
    @test err.primal_scale ≈ 1 + norm(CoolPDLP.combine.(lc, uc))
    @test err.dual_scale ≈ 1 + norm(c)
    # the objective constant shifts both objectives: it cancels in the gap but not in its scale
    @test !iszero(c0)
    @test err.gap_scale ≈ 1 + abs(dot(c, x) + c0) + abs(p(y, lc, uc) + p(r, lv, uv) + c0)
end

@testset "Invariance by preconditioning" begin
    @test err_p ≈ err
end

@testset "Warm start violating the multiplier invariant" begin
    # `safeprod_left` assumes that the multiplier paired with an infinite bound is exactly
    # zero: PDHG's own `y`-update and `proj_multiplier` maintain this invariant, but a
    # user-supplied warm start need not. Here `uc == Inf`, so the dual-feasible sign for `y`
    # is nonnegative (only `y⁺` may be nonzero); we deliberately warm-start with `y = -0.1`,
    # a negative (invariant-violating) value, and check that `initialize` — which calls
    # `kkt_errors!` on the warm start (see issue #97) — does not silently leak the raw
    # multiplier into the dual objective/gap.
    milp = MILP(; c = [1.0], lv = [-Inf], uv = [Inf], A = ones(1, 1), lc = [0.0], uc = [Inf])
    sol = PrimalDualSolution([1.0], [-0.1])

    state = initialize(milp, sol, PDLP(); starting_time = time())
    gap = state.restart_stats.err_restart.gap

    # dual objective should ignore the invariant-violating entry entirely (contribute 0),
    # not leak `negative_part(y) == 0.1` into it as the pre-fix implementation did
    cx = dot(milp.c, sol.x)
    dobj_correct = 0.0
    dobj_buggy = -CoolPDLP.negative_part(sol.y[1])
    @test gap ≈ abs(cx - dobj_correct)
    @test !(gap ≈ abs(cx - dobj_buggy))
end

@testset "Error display" begin
    nbatch = 3
    batch(v) = repeat(v, 1, nbatch)
    milp_batch = MILP(; c = batch(c), lv, uv, A, At, lc, uc)
    sol_batch = PrimalDualSolution(batch(x), batch(y))
    err_batch = CoolPDLP.kkt_errors!(
        CoolPDLP.KKTErrors(sol_batch), CoolPDLP.Scratch(sol_batch), sol_batch, milp_batch, L2Norm()
    )

    str, str_batch = sprint(show, err), sprint(show, err_batch)
    @test startswith(str, "KKT relative errors: ")
    @test startswith(str_batch, "KKT relative errors: ")
    # a single value per error without batching, one per instance with it
    @test !occursin('[', str)
    lists = [m.match for m in eachmatch(r"\[[^\]]*\]", str_batch)]
    @test length(lists) == 3
    @test all(list -> count(==(','), list) == nbatch - 1, lists)
end

@testset "Objective constant beyond the resolution of the iterates" begin
    # min x₁ + x₂ + 1e9  s.t.  x₁ + x₂ ≥ 1, x ≥ 0
    milp = MILP(;
        c = Float32[1, 1], c0 = 1.0f9, lv = Float32[0, 0], uv = Float32[Inf, Inf],
        A = sparse(Float32[1 1]), lc = Float32[1], uc = Float32[Inf],
    )
    # a feasible primal-dual pair with objectives 4 + 1e9 and 0.5 + 1e9
    sol = PrimalDualSolution(Float32[2, 2], Float32[0.5])
    params = CoolPDLP.TerminationParameters(;
        termination_reltol = 0.0, termination_abstol = 1.0e-3, max_kkt_passes = 10,
        infeasibility_tol = nothing,
    )
    errors(K) = CoolPDLP.kkt_errors!(CoolPDLP.KKTErrors(K, sol), CoolPDLP.Scratch(K, sol), sol, milp, L2Norm())

    # consecutive `Float32` values are 64 apart at 1e9: both objectives round to the constant
    @test errors(Float32).gap == 0
    @test CoolPDLP.termination_margin!!(0.0f0, errors(Float32), params) <= 0
    @test errors(Float64).gap == 3.5
    @test CoolPDLP.termination_margin!!(0.0, errors(Float64), params) > 0

    @test_throws "The KKT errors have type Float64 but the scratch space was allocated for Float32" CoolPDLP.kkt_errors!(
        CoolPDLP.KKTErrors(Float64, sol), CoolPDLP.Scratch(sol), sol, milp, L2Norm()
    )
end
