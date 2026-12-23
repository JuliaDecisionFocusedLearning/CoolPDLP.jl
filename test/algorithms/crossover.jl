using CoolPDLP
using CoolPDLP: termination_status
import MathOptInterface as MOI
using LinearAlgebra
using MathOptBenchmarkInstances
using SparseArrays
using Test

const PDLP_OPTS = (; termination_reltol = 1.0e-6, max_kkt_passes = 200_000, show_progress = false)
# the crossover is opt-in
const PDLP_XOVER = (; PDLP_OPTS..., crossover = SpiralCrossover{Float64}())

# min −x₁ − x₂  s.t.  x₁ + x₂ ≤ 1, x ≥ 0  → vertices (1, 0) / (0, 1)
toy_lp() = MILP(;
    c = [-1.0, -1.0],
    lv = [0.0, 0.0],
    uv = [1.0e6, 1.0e6],
    A = sparse([1.0 1.0]),
    lc = [-Inf],
    uc = [1.0],
)

"""Test double: shifts `x` by `s`."""
struct OffsetCrossover <: CoolPDLP.AbstractCrossover
    s::Float64
end
function CoolPDLP.crossover!(sol, milp, cx::OffsetCrossover; kwargs...)
    sol.x .+= cx.s
    return :vertex
end

@testset "a crossover point that is not OPTIMAL, or has a larger KKT error, is not returned" begin
    milp = toy_lp()
    sol0, stats0 = solve(milp, PDLP(; PDLP_OPTS...))
    # PDLP ends near 1e-16 on this LP: a 1e-9 shift stays OPTIMAL at 1e-6, a shift of 10 does not
    for s in (10.0, 1.0e-9)
        sol1, stats1 = @test_logs (:warn, r"rejected") solve(milp, PDLP(; PDLP_OPTS..., crossover = OffsetCrossover(s)))
        @test termination_status(stats1) == MOI.OPTIMAL
        @test sol1.x == sol0.x
        @test stats1.err ≈ stats0.err
    end
    # an unchanged point is not worse, so it is kept without a warning
    @test_logs solve(milp, PDLP(; PDLP_OPTS..., crossover = OffsetCrossover(0)))
end

@testset "no time left keeps the PDLP point" begin
    milp = toy_lp()
    # OPTIMAL is decided before the clock, so a spent limit can still be optimal.
    sol0, _ = solve(milp, PDLP(; PDLP_OPTS..., time_limit = 0.0))
    sol1, stats1 = solve(milp, PDLP(; PDLP_XOVER..., time_limit = 0.0))
    @test termination_status(stats1) == MOI.OPTIMAL
    @test sol1.x == sol0.x
end

@testset "a non-optimal solve skips the crossover" begin
    sol, stats = solve(toy_lp(), PDLP(; PDLP_XOVER..., termination_reltol = 1.0e-12, max_kkt_passes = 1, check_every = 1))
    @test termination_status(stats) != MOI.OPTIMAL
    @test all(isfinite, sol.x)
end

@testset "an infeasible basic solution is not written" begin
    # x₁ + x₂ = 1, 0 ≤ x₂ ≤ 0.2. Basis {x₂} solves to x₂ = 1, outside the box.
    milp = MILP(;
        c = [0.0, 0.0],
        lv = [0.0, 0.0],
        uv = [10.0, 0.2],
        A = sparse([1.0 1.0]),
        lc = [1.0],
        uc = [1.0],
    )
    st = CoolPDLP._lift_boxed(milp, [0.9, 0.1], [0.0])
    st.zero_tol = 1.0e-8
    st.basis .= CoolPDLP._AT_LB
    st.basis[2] = CoolPDLP._BASIC
    st.x[1] = 0.0
    st.x[3] = 1.0
    CoolPDLP._improve_primal!(st)
    x_before = copy(st.x)
    @test CoolPDLP._solve_basic!(st) == false
    @test st.x == x_before
    @test st.x[2] == 0.1
end

@testset "a rank-deficient least-squares solve is min-norm" begin
    # Rank 1: a basic solution would put one coordinate at zero, the min-norm
    # one does not.
    A = sparse([1.0 2.0 3.0; 2.0 4.0 6.0])
    b = [1.0, 2.0]
    u = zeros(3)
    CoolPDLP.ols!(u, A, b)
    @test u ≈ pinv(Matrix(A)) * b
    @test all(!iszero, u)
end

@testset "Netlib afiro: dual pushes and the basis completion reach a vertex" begin
    # the primal pushes stop short of m basics here, so the dual pushes and the
    # completion on the orthogonal complement run
    qps, path = read_instance(Netlib, "afiro")
    milp = MILP(qps; path, name = "afiro", dataset = Netlib)
    sol, _ = solve(milp, PDLP(; PDLP_OPTS...))
    @test crossover!(sol, milp, NoCrossover()) == :skipped
    @test crossover!(sol, milp, SpiralCrossover{Float64}()) == :vertex
    @test is_feasible(Array(sol.x), milp; cons_tol = 1.0e-8, verbose = false)
end

@testset "the residual is projected out with a ratio test" begin
    # x₁ + x₂ = 1.2 > 1: the lift clamps the slack to its upper bound 1, leaving a residual.
    # The least-squares step would raise the slack past 1, so the ratio test makes it
    # nonbasic there, and the next step absorbs the residual on x₁, x₂.
    st = CoolPDLP._lift_boxed(toy_lp(), [0.6, 0.6], [0.0])
    st.zero_tol = 1.0e-8
    CoolPDLP._improve_primal!(st)
    CoolPDLP._project_residual!(st)
    @test st.basis[3] == CoolPDLP._AT_UB
    @test st.x ≈ [0.5, 0.5, 1.0]
    @test norm(st.A * st.x, Inf) <= 1.0e-12
end

@testset "a push point that moves the objective is refused" begin
    # (0.3, 0.3) is feasible, not a vertex, with objective -0.6
    milp = toy_lp()
    st = CoolPDLP._lift_boxed(milp, [0.3, 0.3], [0.0])
    accept(drift) = CoolPDLP._accept_candidate(st, 2, false; obj0 = -1.0, drift)
    @test (@test_logs (:warn, r"objective") accept(0.1)) == :rejected
    @test accept(1.0) == :push_point
    @test CoolPDLP._accept_candidate(st, 2, true; obj0 = -1.0, drift = 0.1) == :vertex
    st.x[1] = NaN
    @test (@test_logs (:warn, r"non-finite") accept(1.0)) == :rejected
    # the duality gap of the optimal vertex is zero
    @test CoolPDLP._duality_gap(milp, [0.0, 1.0], [-1.0]) ≈ 0 atol = 1.0e-12
end

@testset "no factorization is started that would end past the deadline" begin
    st = CoolPDLP._lift_boxed(toy_lp(), [0.3, 0.3], [0.0])
    st.deadline = CoolPDLP.current_time() + 1.0
    @test !CoolPDLP._time_up(st)
    st.last_qr = 10.0
    @test CoolPDLP._time_up(st)
end

@testset "dual activity keeps the bound x sits on" begin
    # x₁ is at its lower bound, but its reduced cost is negative, so
    # `_bound_side` would retag it upper. The ratio test must keep the lower side.
    milp = toy_lp()
    st = CoolPDLP._lift_boxed(milp, [0.0, 0.4], [0.0])
    st.zero_tol = 1.0e-8
    st.basis[1] = CoolPDLP._AT_LB
    CoolPDLP._update_reduced_costs!(st)
    @test st.z[1] < 0
    @test CoolPDLP._bound_side(st.z[1], st.lv[1], st.uv[1]) == CoolPDLP._AT_UB
    CoolPDLP._cal_dual_active!(st)
    @test st.basis[1] == CoolPDLP._AT_LB
end

@testset "stats describe the point after the crossover, in the $norm norm" for norm in (L2Norm(), LInfNorm())
    milp = toy_lp()
    algo = PDLP(; PDLP_XOVER..., termination_norm = norm)
    sol, stats = solve(milp, algo)
    @test termination_status(stats) == MOI.OPTIMAL
    @test Array(sol.x) ≈ [0, 1] || Array(sol.x) ≈ [1, 0]
    milp_s, sol_s = preprocess(milp, PrimalDualSolution(Array(sol.x), Array(sol.y)), algo)
    err = CoolPDLP.KKTErrors(sol_s)
    CoolPDLP.kkt_errors!(err, CoolPDLP.Scratch(sol_s), sol_s, milp_s, norm)
    @test err ≈ stats.err
    @test stats.time_elapsed > 0
end

@testset "a batch shares one time budget" begin
    milp = toy_lp()
    # Within `zero_tol` of the lower bound: entering the crossover snaps it there,
    # even when the budget is already spent. A second instance must not be entered.
    x = [1.0e-12, 0.3]
    y = [0.0]
    sol1 = PrimalDualSolution(copy(x), copy(y))
    # no time for the basis: the snapped push point, which is not a vertex
    @test crossover!(sol1, milp, SpiralCrossover{Float64}(); time_limit = 0.0, zero_tol = 1.0e-8) == :push_point
    @test sol1.x[1] == 0.0

    nbatch = 2
    milp_b = MILP(;
        c = repeat(milp.c, 1, nbatch),
        lv = repeat(milp.lv, 1, nbatch),
        uv = repeat(milp.uv, 1, nbatch),
        A = milp.A,
        lc = repeat(milp.lc, 1, nbatch),
        uc = repeat(milp.uc, 1, nbatch),
    )
    sol = PrimalDualSolution(repeat(x, 1, nbatch), repeat(y, 1, nbatch))
    @test crossover!(sol, milp_b, SpiralCrossover{Float64}(); time_limit = 0.0, zero_tol = 1.0e-8) == [:skipped, :skipped]
    @test sol.x[:, 2] == x
    @test sol.y[:, 2] == y
end

@testset "crossover keeps the eltype asked of PDLP" begin
    # `uv = 10`, not 1e6: the gap term `uv · z⁻` would turn a Float32 rounding of the reduced
    # cost into a ~0.1 KKT error, and the crossover point would be rejected.
    m64 = toy_lp()
    milp = CoolPDLP.set_eltype(Float32, MILP(; m64.c, m64.lv, uv = [10.0, 10.0], m64.A, m64.lc, m64.uc))
    st = CoolPDLP._lift_boxed(milp, fill(Float32(0.5), 2), Float32[1.5])
    @test eltype(st.A) == Float32
    @test eltype(st.x) == Float32
    sol, stats = @test_logs solve(milp, PDLP(Float32; PDLP_XOVER..., crossover = SpiralCrossover{Float32}(), termination_reltol = 1.0f-4))
    @test termination_status(stats) == MOI.OPTIMAL
    @test eltype(sol.x) == Float32
    @test eltype(sol.y) == Float32
    # the crossover point, a vertex, is returned
    @test Array(sol.x) ≈ [0, 1] || Array(sol.x) ≈ [1, 0]
end

"""Test double: a crossover parameter whose conversion is interrupted, as by a Ctrl-C."""
struct InterruptingParam <: Real end
Base.Float64(::InterruptingParam) = throw(InterruptException())

@testset "a Ctrl-C during the crossover is not swallowed" begin
    milp = toy_lp()
    sol, _ = solve(milp, PDLP(; PDLP_OPTS...))
    # the pushes read `gamma` when they fix the first nonbasic columns, after the lift
    p = InterruptingParam()
    cx = SpiralCrossover{InterruptingParam}(; eta = p, omega = p, delta = p, gamma = p)
    @test_throws InterruptException crossover!(sol, milp, cx)
end
