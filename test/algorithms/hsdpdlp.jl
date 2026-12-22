using CoolPDLP
using CoolPDLP: HSDPoint, boxcone_root!, hsd_operator!, initialize, instance, termination_status
using GPUArraysCore: @allowscalar
using JLArrays
using KernelAbstractions
using LinearAlgebra
using MathOptBenchmarkInstances
using JuMP: MOI
using Random
using SparseArrays
using Test

@testset "check_every" begin
    milp = CoolPDLP.random_milp_and_sol(Xoshiro(0), 5, 8, 0.5)[1]
    @test_throws ArgumentError solve(milp, HSDPDLP(; check_every = 1))
end

@testset "PI controller" begin
    @test_throws MethodError HSDPDLP(; pid_kd = 0.5)

    # one update by hand, from an anchor at the origin: δp² = ‖x‖² + λ²/ν τ², δd² = ‖y‖² + α²
    milp = MILP(;
        c = [1.0, 1.0], lv = zeros(2), uv = fill(Inf, 2), A = sparse([1.0 1.0]), lc = [1.0], uc = [Inf],
    )
    algo = HSDPDLP()
    (; pid_kp, pid_ki, pid_integral_discount) = algo.specific
    ν = algo.step_size.invnorm_scaling
    function update(x, y, τ, α; ω = 2.0, s = 0.5, restart = true)
        state = initialize(milp, PrimalDualSolution(milp), algo; starting_time = time())
        (; halpern, step_sizes, ws, scratch, z_anchor, hsd) = state
        halpern.restart, halpern.pid_error_sum, step_sizes.ω = restart, s, ω
        z_anchor.τ = z_anchor.α = 0.0
        Tz = HSDPoint(PrimalDualSolution(x, y), τ, α)
        CoolPDLP.hsd_primal_weight_update!(halpern, step_sizes, ws, scratch, Tz, z_anchor, hsd, algo)
        return step_sizes.ω, halpern.pid_error_sum, ws.ρ, step_sizes.η
    end
    x, y, τ, α = [0.3, 0.4], [1.0e-6], 1.0, 1.0e-6
    ω, s, ρ, λ = update(x, y, τ, α)
    e = log(hypot(y[1], α) / (2 * sqrt(sum(abs2, x) + λ^2 / ν * τ^2)))
    @test ρ < 0.9
    @test s ≈ pid_integral_discount * 0.5 + e
    @test ω ≈ 2 * exp(pid_kp * e + pid_ki * s)
    @test ω < 1.0e-4  # the weight is not kept in a window
    # held without a restart
    @test update(x, y, τ, α; restart = false)[1:2] == (2.0, 0.5)
    # held, with the integral reset, in the certificate regime: τ = 0 and κ = lc y > 0
    ω, s, ρ, _ = update([0.0, 0.0], [1.0], 0.0, 0.0)
    @test ρ == 1
    @test (ω, s) == (2.0, 0.0)
    # held, with the integral kept, when the dual block did not move
    @test update(x, [0.0], τ, 0.0)[1:2] == (2.0, 0.5)
end

@testset "Restart point" begin
    rng = Xoshiro(2)
    n, m = 12, 9
    lv, uv = -abs.(randn(rng, n)), abs.(randn(rng, n))
    milp = MILP(; c = randn(rng, n), lv, uv, A = sprandn(rng, m, n, 0.5), lc = -ones(m), uc = ones(m))
    algo = HSDPDLP()
    function restarted(scale, τ; restart = true)
        state = initialize(milp, PrimalDualSolution(milp), algo; starting_time = time())
        (; Tz, halpern) = state
        Tz.xy.x .= scale .* range(-1, 1, n)
        Tz.xy.y .= scale .* range(-1, 2, m)
        Tz.τ, Tz.α = τ, scale * 0.5
        state.ws.warm = 1.0
        halpern.restart = restart
        point = copy(Tz)
        CoolPDLP.hsd_restart!(state, algo)
        return state, point
    end
    same(p, q, s) = p.xy.x ≈ s * q.xy.x && p.xy.y ≈ s * q.xy.y && p.τ ≈ s * q.τ && p.α ≈ s * q.α
    magnitude(p) = max(norm(p.xy.x), norm(p.xy.y), abs(p.α), p.τ)
    # eq. 56: normalized to τ = 1 when τ is outside [0.1, 10] without being negligible, to
    # magnitude 1 when the point is extreme, unchanged otherwise
    for (scale, τ, factor) in (
            (1.0, 0.05, p -> 20.0), (1.0, 50.0, p -> 0.02), (1.0, 0.5, p -> 1.0),
            (1.0, 1.0e-9, p -> 1.0), (1.0e13, 1.0, p -> inv(magnitude(p))),
            (1.0e-13, 1.0e-13, p -> inv(magnitude(p))),
        )
        state, point = restarted(scale, τ)
        @test same(state.z, point, factor(point))
        @test same(state.z_anchor, point, factor(point))
        # the warm start of the primal projection follows
        @test state.Tz.τ ≈ factor(point) * point.τ
        @test state.ws.warm ≈ factor(point)
        @test state.halpern.inner == 0
        @test state.halpern.restarts == 1
    end
    state, point = restarted(1.0, 0.05; restart = false)
    @test state.z.τ == state.z_anchor.τ == 1
    @test state.halpern.restarts == 0

    # the roots of the operator scale with the point, so a rescaled warm start is still a root
    state, _ = restarted(1.0, 0.5)
    (; ws, hsd, step_sizes) = state
    z = HSDPoint(PrimalDualSolution(randn(rng, n), randn(rng, m)), 0.8, 0.3)
    scaled(p, s) = HSDPoint(PrimalDualSolution(s * p.xy.x, s * p.xy.y), s * p.τ, s * p.α)
    Tz = hsd_operator!(copy(z), z, ws, hsd, step_sizes, algo)
    warm = ws.warm
    Tz20 = hsd_operator!(scaled(Tz, 20.0), scaled(z, 20.0), ws, hsd, step_sizes, algo)
    @test same(Tz20, Tz, 20.0)
    @test ws.warm ≈ 20 * warm
end

@testset "Choice of the optimality candidate" begin
    sol = PrimalDualSolution(zeros(2, 2), zeros(1, 2))
    params = HSDPDLP(; termination_abstol = 1.0e-3, termination_reltol = 1.0e-6).termination
    function errors(primal, primal_scale, dual)
        e = CoolPDLP.KKTErrors(sol)
        e.primal .= primal
        e.primal_scale .= primal_scale
        e.dual .= dual
        e.dual_scale .= 1
        e.gap .= 0
        e.gap_scale .= 1
        return e
    end
    # in the first instance, the first candidate has the smaller relative error (2e-4 against 9e-4)
    # but only the second one meets the tolerances; in the second one, the first candidate is closer
    err = errors(2.0, 1.0e4, 1.0e-4)
    alt = errors([5.0e-3, 3.0], 1.0e4, 9.0e-4)
    CoolPDLP.keep_better_errors!(err, alt, CoolPDLP.Scratch(sol), params)
    @test err.primal == [5.0e-3, 2.0]
    @test err.dual == [9.0e-4, 1.0e-4]
end

"""
    random_bounds(rng, k)

Random bounds mixing every kind of interval: free, one-sided, two-sided and equalities.
"""
function random_bounds(rng, k)
    l, u = randn(rng, k), randn(rng, k)
    l, u = min.(l, u), max.(l, u)
    kind = rand(rng, 1:5, k)
    l[kind .== 1] .= -Inf
    u[kind .== 1] .= Inf
    l[kind .== 2] .= -Inf
    u[kind .== 3] .= Inf
    u[kind .== 4] .= l[kind .== 4]
    return l, u
end

@testset "Box-cone projection" begin
    # the Euclidean projection onto K[l, u] minimizes the strongly convex φ(τ) of eq. 35, which
    # a ternary search on a wide bracket finds independently of the Newton method
    rng = Xoshiro(0)
    m = 30
    lc, uc = random_bounds(rng, m)
    milp = MILP(; c = randn(rng, 4), lv = fill(-Inf, 4), uv = fill(Inf, 4), A = sprandn(rng, m, 4, 0.5), lc, uc)
    state = initialize(milp, PrimalDualSolution(milp), HSDPDLP(); starting_time = time())
    ws = state.ws
    params = HSDPDLP().specific
    clip(w, l, u, τ) = CoolPDLP.box_clip(w, l, u, τ)
    φ(τ, t̂, ŵ) = (τ - t̂)^2 / 2 + sum(abs2, clip.(ŵ, lc, uc, τ) .- ŵ) / 2
    for trial in 1:50
        t̂ = 3 * randn(rng)
        ŵ = 3 * randn(rng, m)
        ws.wt .= ŵ
        ws.tt = t̂
        warm = trial % 2 == 0 ? 0.0 : abs(randn(rng))
        τ = boxcone_root!(ws, (lc, uc), warm, 1.0, params)
        a, b = 0.0, 100.0
        for _ in 1:200
            m1, m2 = a + (b - a) / 3, b - (b - a) / 3
            φ(m1, t̂, ŵ) < φ(m2, t̂, ŵ) ? (b = m2) : (a = m1)
        end
        @test τ >= 0
        @test τ ≈ (a + b) / 2 atol = 1.0e-5 rtol = 1.0e-5
    end
end

@testset "Frozen instances skip the Newton method" begin
    # a frozen instance of a batch keeps its warm start and must not hold up the loop of the
    # others: it counts no residual evaluation
    rng = Xoshiro(1)
    m = 30
    lc, uc = random_bounds(rng, m)
    c = randn(rng, 4, 2)
    milp = MILP(; c, lv = fill(-Inf, 4), uv = fill(Inf, 4), A = sprandn(rng, m, 4, 0.5), lc, uc)
    state = initialize(milp, PrimalDualSolution(milp), HSDPDLP(); starting_time = time())
    ws = state.ws
    ws.wt .= 3 .* randn(rng, m, 2)
    ws.tt .= 3 .* randn(rng, 2)
    ws.newton_iters .= 0
    warm = [0.5, 0.7]
    params = HSDPDLP().specific
    τ = copy(boxcone_root!(ws, (lc, uc), warm, 1.0, params, [true, false]))
    @test τ[2] == warm[2]
    @test ws.newton_iters[2] == 0
    @test ws.newton_iters[1] > 0
    # the running instance gets the root it would get on its own
    τ_alone = boxcone_root!(ws, (lc, uc), warm, 1.0, params, [true, true])
    @test τ[1] == τ_alone[1]
end

"""
    P_inner(a, b, A, μ, η, σ)

`⟨a, P b⟩` in the metric `P` of the HSD operator (eq. 28).
"""
function P_inner(a::HSDPoint, b::HSDPoint, A, μ, η, σ)
    return a.τ * (b.τ / μ - b.α) + dot(a.xy.x, b.xy.x / η - A' * b.xy.y) +
        a.α * (b.α / σ - b.τ) + dot(a.xy.y, b.xy.y / σ - A * b.xy.x)
end

randpoint(rng, n, m) = HSDPoint(PrimalDualSolution(randn(rng, n), randn(rng, m)), abs(randn(rng)), randn(rng))
diffpoint(a, b) = HSDPoint(PrimalDualSolution(a.xy.x - b.xy.x, a.xy.y - b.xy.y), a.τ - b.τ, a.α - b.α)

@testset "Matrix-product and Newton accounting" begin
    milp = MILP(read_instance(Netlib, "afiro")[1]; dataset = Netlib, name = "afiro")
    algo = HSDPDLP(; check_every = 50, max_kkt_passes = 500, infeasibility_tol = nothing)
    sol, stats = solve(milp, algo)
    checks = stats.kkt_passes ÷ 50
    # per check of 50 steps: 2 residual products, 2 + 2 for the two optimality candidates, 1 for
    # the certificate regime; plus 2 for the initial KKT errors
    @test CoolPDLP.matrix_products(stats) == 2 * stats.kkt_passes + 7 * checks + 2
    @test stats.algorithm.newton_iterations >= 2 * stats.kkt_passes
end

@testset "Active-set reduced cost" begin
    arc = CoolPDLP.active_reduced_cost
    # at its lower bound with a positive reduced cost: kept; inactive or wrong sign: dropped
    @test arc(2.0, 0.0, 0.0, Inf, 1.0) == 2.0
    @test arc(2.0, 0.5, 0.0, Inf, 1.0) == 0.0
    @test arc(-2.0, 0.0, 0.0, Inf, 1.0) == 0.0
    @test arc(-2.0, 2.0, 0.0, 1.0, 2.0) == -2.0
    @test arc(-2.0, 2.0, -Inf, Inf, 2.0) == 0.0
end

@testset "Newton stops at machine precision" begin
    # grow7: the Newton step underflows (g / d below the ulp of t) while |g| stays above the
    # d_min-based threshold of the paper; the iteration must stop instead of looping
    t, g, d, dmin = 0.6374158698452873, 4.735914617139937e-9, 6.954478284283043e8, 1.0
    t2, lo2, hi2, Δ2, done2 = CoolPDLP.newton_update(t, g, d, 0.0, t, t, 1.0, false, dmin, 1.0e-9)
    @test done2
    @test t2 == t
    # a step which still moves is taken
    t2, _, _, _, done2 = CoolPDLP.newton_update(1.0, 0.5, 1.0, 0.0, 1.0, 1.0, Inf, false, 1.0, 1.0e-9)
    @test !done2
    @test t2 == 0.5
end

@testset "Operator" begin
    rng = Xoshiro(1)
    n, m = 12, 9
    lv, uv = random_bounds(rng, n)
    lc, uc = random_bounds(rng, m)
    milp = MILP(; c = randn(rng, n), lv, uv, A = sprandn(rng, m, n, 0.5), lc, uc)
    algo = HSDPDLP()
    state = initialize(milp, PrimalDualSolution(milp), algo; starting_time = time())
    (; ws, hsd, step_sizes) = state
    step_sizes.ω = 1.7
    T(z) = hsd_operator!(copy(z), z, ws, hsd, step_sizes, algo)
    lv, uv, lc, uc = hsd.lv, hsd.uv, hsd.lc, hsd.uc
    for _ in 1:20
        z, w = randpoint(rng, n, m), randpoint(rng, n, m)
        Tz, Tw = T(z), T(w)
        μ, η, σ = ws.μ, ws.ηx, ws.σ
        # the image lies in K = K[lv, uv] × K[lc, uc]*
        @test Tz.τ >= 0
        @test all(@. ifelse(isfinite(lv), Tz.xy.x >= lv * Tz.τ - 1.0e-9, true))
        @test all(@. ifelse(isfinite(uv), Tz.xy.x <= uv * Tz.τ + 1.0e-9, true))
        p = sum(@. CoolPDLP.safeprod_left(uc, CoolPDLP.negative_part(Tz.xy.y)) - CoolPDLP.safeprod_left(lc, CoolPDLP.positive_part(Tz.xy.y)))
        @test Tz.α >= p - 1.0e-9
        # firm nonexpansiveness in the P-norm, which pins down the whole operator
        ΔT, Δ = diffpoint(Tz, Tw), diffpoint(z, w)
        @test P_inner(ΔT, ΔT, hsd.A, μ, η, σ) <= P_inner(ΔT, Δ, hsd.A, μ, η, σ) + 1.0e-6
    end
    # a solution of the embedding is a fixed point: an optimal pair with τ = 1 and α = p(-y)
    feasible = MILP(; c = [1.0, 1.0], lv = [0.0, 0.0], uv = [Inf, Inf], A = sparse([1.0 1.0]), lc = [1.0], uc = [Inf])
    state = initialize(feasible, PrimalDualSolution(feasible), algo; starting_time = time())
    (; ws, hsd, step_sizes) = state
    γb, γc = ws.γb, ws.γc
    zstar = HSDPoint(PrimalDualSolution([γb, 0.0], [γc]), 1.0, -γb * γc)
    Tz = hsd_operator!(copy(zstar), zstar, ws, hsd, step_sizes, algo)
    @test Tz.xy.x ≈ zstar.xy.x atol = 1.0e-9
    @test Tz.xy.y ≈ zstar.xy.y atol = 1.0e-9
    @test Tz.τ ≈ 1 atol = 1.0e-9
    @test Tz.α ≈ zstar.α atol = 1.0e-9
end

@testset "Convergence on Netlib" begin
    names = ["afiro", "adlittle", "blend", "sc50a"]
    configs = [(SparseMatrixCSC, CPU()), (CoolPDLP.GPUSparseMatrixCSR, JLBackend())]
    @testset "$name on $M" for name in names, (M, backend) in configs
        milp = MILP(read_instance(Netlib, name)[1]; dataset = Netlib, name)
        algo = HSDPDLP(Float64, Int, M; backend, termination_reltol = 1.0e-6, max_kkt_passes = 10^6)
        sol, stats = solve(milp, algo)
        @test termination_status(stats) == MOI.OPTIMAL
        @test is_feasible(Array(sol.x), milp; cons_tol = 1.0e-3)
        sol_ref, _ = solve(milp, PDLP(; termination_reltol = 1.0e-6, max_kkt_passes = 10^6))
        @test objective_value(Array(sol.x), milp) ≈ objective_value(sol_ref.x, milp) rtol = 1.0e-4
    end
end

@testset "Float32 and matrix formats" begin
    milp = MILP(read_instance(Netlib, "afiro")[1]; dataset = Netlib, name = "afiro")
    obj = objective_value(solve(milp, PDLP(; termination_reltol = 1.0e-6))[1].x, milp)
    configs = [
        (Float32, SparseMatrixCSC, CPU()), (Float64, Matrix, CPU()),
        (Float64, CoolPDLP.GPUSparseMatrixCSR, JLBackend()),
        (Float64, CoolPDLP.GPUSparseMatrixELL, JLBackend()),
        (Float64, CoolPDLP.GPUSparseMatrixCOO, JLBackend()),
    ]
    @testset "$T with $M" for (T, M, backend) in configs
        algo = HSDPDLP(T, Int, M; backend, termination_reltol = 1.0e-4, max_kkt_passes = 10^5)
        sol, stats = solve(milp, algo)
        @test termination_status(stats) == MOI.OPTIMAL
        @test eltype(sol.x) == T
        @test objective_value(Float64.(Array(sol.x)), milp) ≈ obj rtol = 1.0e-2
    end
end

@testset "Batch matches per-instance solves" begin
    milp = MILP(read_instance(Netlib, "afiro")[1]; dataset = Netlib, name = "afiro")
    scales = [1.0, 1.3, 0.7]
    nbatch = length(scales)
    rep(v) = repeat(v, 1, nbatch)
    milp_batch = MILP(;
        c = stack(scale * milp.c for scale in scales), lv = rep(milp.lv), uv = rep(milp.uv),
        milp.A, lc = rep(milp.lc), uc = rep(milp.uc), milp.int_var,
    )
    milps = [instance(milp_batch, i) for i in 1:nbatch]
    # an unreachable tolerance, so that every solve runs for the same number of iterations
    algo = HSDPDLP(; check_every = 10, termination_reltol = 0.0, max_kkt_passes = 400)
    state_batch = initialize(milp_batch, PrimalDualSolution(milp_batch), algo; starting_time = time())
    solve!(state_batch, milp_batch, algo)
    states = map(1:nbatch) do i
        state = initialize(milps[i], PrimalDualSolution(milps[i]), algo; starting_time = time())
        solve!(state, milps[i], algo)
    end
    @test allunique(eachcol(state_batch.sol.x))
    for i in 1:nbatch
        state_i = instance(state_batch, i)
        @test state_i.stats.kkt_passes == states[i].stats.kkt_passes
        @test state_i.sol ≈ states[i].sol
        @test state_i.z.xy ≈ states[i].z.xy
        @test state_i.z.τ ≈ states[i].z.τ
        @test state_i.step_sizes.ω ≈ states[i].step_sizes.ω
        @test state_i.halpern.restarts == states[i].halpern.restarts
    end
end

@testset "Batch mixing outcomes matches per-instance solves" begin
    A = sparse([1.0 1.0; 1.0 -1.0])
    c = [1.0 1.0 -1.0; 1.0 1.0 0.0]
    lc = [1.0 -Inf 1.0; -Inf -Inf -Inf]
    uc = [Inf -1.0 Inf; 1.0 Inf Inf]
    milp_batch = MILP(; c, lv = zeros(2), uv = fill(Inf, 2), A, lc, uc)
    # few steps per check, so that the instances stop at different checks
    algo = HSDPDLP(; check_every = 10, termination_reltol = 1.0e-6, max_kkt_passes = 10^5)
    sol_batch, stats_batch = solve(milp_batch, algo)
    expected = (MOI.OPTIMAL, MOI.INFEASIBLE, MOI.DUAL_INFEASIBLE)
    for i in 1:3
        sol, stats = solve(instance(milp_batch, i), algo)
        stats_i = instance(stats_batch, i)
        @test termination_status(stats_i) == termination_status(stats) == expected[i]
        @test stats_i.kkt_passes == stats.kkt_passes
        @test instance(sol_batch, i) ≈ sol
        @test stats_i.ray ≈ stats.ray
        # the last block counts, although the instance is frozen when it is recorded
        @test stats_i.algorithm.newton_iterations == stats.algorithm.newton_iterations > 0
    end
    @test !allequal(stats_batch.instance_kkt_passes)
end

@testset "Warm start" begin
    milp = MILP(read_instance(Netlib, "afiro")[1]; dataset = Netlib, name = "afiro")
    sol, stats = solve(milp, HSDPDLP(; termination_reltol = 1.0e-9, max_kkt_passes = 10^6))
    _, stats_warm = solve(milp, sol, HSDPDLP(; termination_reltol = 1.0e-6))
    @test stats.kkt_passes > 200
    @test stats_warm.kkt_passes == 200  # the first check
    # the default start keeps the anchor of the paper
    state = initialize(milp, PrimalDualSolution(milp), HSDPDLP(); starting_time = time())
    @test state.z.τ == state.z.α == 1
end

@testset "Large Float32 bound" begin
    # the square of the bound overflows
    milp = MILP(;
        c = [1.0, 1.0], lv = zeros(2), uv = fill(Inf, 2), A = sparse([1.0 1.0]), lc = [1.0], uc = [1.0e25],
    )
    for milp in (milp, MILP(; c = [1.0 1.0; 1.0 2.0], milp.lv, milp.uv, milp.A, milp.lc, milp.uc))
        algo = HSDPDLP(Float32; max_kkt_passes = 1000)
        sol, _ = solve(milp, algo)
        @test all(isfinite, sol.x) && all(isfinite, sol.y)
    end
end

@testset "Type stability" begin
    milp = MILP(read_instance(Netlib, "afiro")[1]; dataset = Netlib, name = "afiro")
    algo = HSDPDLP(; record_error_history = false)
    state = initialize(milp, PrimalDualSolution(milp), algo; starting_time = time())
    @inferred CoolPDLP.hsd_step!(state, algo, Val(true))
    @inferred CoolPDLP.hsd_restart!(state, algo)
    @inferred instance(state, 1)
end
