using CoolPDLP
using CoolPDLP: ConversionParameters, KKTErrors, Scratch, StepSizes, dual_update!,
    initialize, isbatched, kkt_errors!, mul_A!, mul_At!, nbinstances,
    operator_norm, original_solution, pdhg_update!, perform_conversion, primal_update!,
    restart!, restart_check!, save_last!, step!, termination_check!, termination_status
using JLArrays: JLArray, JLBackend
using LinearAlgebra
import MathOptInterface as MOI
using Random
using SparseArrays
using StableRNGs
using Test

"A problem type that implements nothing."
struct EmptyLP <: AbstractMILP{Float64} end

"`EqualityLP` with the whole PDHG update in one method."
struct FusedLP{T, P <: EqualityLP{T}} <: AbstractMILP{T}
    lp::P
end
for f in (
        :nbvar, :nbcons, :objective_vector, :variable_lower, :variable_upper,
        :constraint_lower, :constraint_upper,
    )
    @eval CoolPDLP.$f(p::FusedLP) = CoolPDLP.$f(p.lp)
end
CoolPDLP.mul_A!(out, p::FusedLP, x) = mul_A!(out, p.lp, x)
CoolPDLP.mul_At!(out, p::FusedLP, y) = mul_At!(out, p.lp, y)
function CoolPDLP.pdhg_update!(
        sol::PrimalDualSolution, scratch::Scratch, step_sizes::StepSizes, p::FusedLP, ::Bool,
    )
    (; c, A, b, t, s) = p.lp
    (; x, y) = sol
    τ, σ = step_sizes.η / step_sizes.ω, step_sizes.η * step_sizes.ω
    (; xp, At_y, A_xdiff) = scratch.extra
    mul!(At_y, transpose(A), y)
    @. xp = max(x - τ * t * (c - At_y), 0)
    mul!(A_xdiff, A, (@. x = 2xp - x))
    @. y += σ * s * (b - A_xdiff)
    x .= xp
    return sol
end
function CoolPDLP.Scratch(::Type{K}, sol::PrimalDualSolution, ::FusedLP) where {K}
    extra = (; xp = similar(sol.x), At_y = similar(sol.x), A_xdiff = similar(sol.y))
    return Scratch(K, sol; extra)
end

"`EqualityLP` with its own residuals, norms and objectives for the KKT errors."
struct ResidualLP{T, P <: EqualityLP{T}} <: AbstractMILP{T}
    lp::P
end
for f in (
        :nbvar, :nbcons, :objective_vector, :variable_lower, :variable_upper,
        :constraint_lower, :constraint_upper, :PrimalDualSolution,
    )
    @eval CoolPDLP.$f(p::ResidualLP) = CoolPDLP.$f(p.lp)
end
CoolPDLP.mul_A!(out, p::ResidualLP, x) = mul_A!(out, p.lp, x)
CoolPDLP.mul_At!(out, p::ResidualLP, y) = mul_At!(out, p.lp, y)
function CoolPDLP.primal_residual!(out, sol::PrimalDualSolution, p::ResidualLP)
    mul!(out, p.lp.A, sol.x)
    out .-= p.lp.b
    return out
end
function CoolPDLP.dual_residual!(
        out, z, sol::PrimalDualSolution, p::ResidualLP{T}, rule::CoolPDLP.BoundMultiplier,
    ) where {T}
    mul!(out, transpose(p.lp.A), sol.y)
    multiplier = CoolPDLP.reduced_cost_rule(rule)
    @. out = p.lp.c - out
    @. z = multiplier(out, sol.x, zero(T), T(Inf))
    @. out = out - z
    return out
end
CoolPDLP.constraint_bound_norm!!(dest, _, p::ResidualLP, ::L2Norm) = oftype(dest, norm(p.lp.b))
CoolPDLP.constraint_bound_norm!!(dest, _, p::ResidualLP, ::LInfNorm) = oftype(dest, norm(p.lp.b, Inf))
CoolPDLP.objective_norm!!(dest, _, p::ResidualLP, ::L2Norm) = oftype(dest, norm(p.lp.c))
CoolPDLP.objective_norm!!(dest, _, p::ResidualLP, ::LInfNorm) = oftype(dest, norm(p.lp.c, Inf))
# the bounds `x ≥ 0` contribute nothing to the dual objective
function CoolPDLP.dual_objective!!(dest, ::Scratch, sol::PrimalDualSolution, _, p::ResidualLP)
    return oftype(dest, dot(p.lp.b, sol.y))
end
function CoolPDLP.primal_objective!!(dest, ::Scratch, sol::PrimalDualSolution, p::ResidualLP)
    return oftype(dest, dot(p.lp.c, sol.x))
end

"`EqualityLP` whose PDLP and HPDLP steps each update the iterates in one method."
struct FusedStepLP{T, P <: EqualityLP{T}} <: AbstractMILP{T}
    lp::P
    calls::Base.RefValue{Int}
end
FusedStepLP(lp::EqualityLP) = FusedStepLP(lp, Ref(0))
for f in (
        :nbvar, :nbcons, :objective_vector, :variable_lower, :variable_upper,
        :constraint_lower, :constraint_upper, :PrimalDualSolution,
    )
    @eval CoolPDLP.$f(p::FusedStepLP) = CoolPDLP.$f(p.lp)
end
for f in (:operator_norm, :primal_weight_init)
    @eval CoolPDLP.$f(p::FusedStepLP, params::CoolPDLP.StepSizeParameters) = CoolPDLP.$f(p.lp, params)
end
for f in (:mul_A!, :mul_At!)
    @eval CoolPDLP.$f(out, p::FusedStepLP, v) = CoolPDLP.$f(out, p.lp, v)
end
CoolPDLP.primal_step_norm!!(dest::Number, Δx, p::FusedStepLP) = CoolPDLP.primal_step_norm!!(dest, Δx, p.lp)
CoolPDLP.dual_step_norm!!(dest::Number, Δy, p::FusedStepLP) = CoolPDLP.dual_step_norm!!(dest, Δy, p.lp)
CoolPDLP.primal_update!(xp, x, At_y, τ, p::FusedStepLP) = primal_update!(xp, x, At_y, τ, p.lp)
CoolPDLP.dual_update!(y, A_xdiff, σ, p::FusedStepLP, active::Bool) = dual_update!(y, A_xdiff, σ, p.lp, active)

"The PDHG image of `(x, y)` for an `EqualityLP`, as new arrays."
function pdhg_image(lp::EqualityLP, x, y, step_sizes::StepSizes)
    (; c, A, b, t, s) = lp
    τ, σ = step_sizes.η / step_sizes.ω, step_sizes.η * step_sizes.ω
    xp = max.(x .- τ .* t .* (c .- transpose(A) * y), 0)
    yp = y .+ σ .* s .* (b .- A * (2 .* xp .- x))
    return xp, yp
end
function CoolPDLP.averaged_pdhg_update!(
        sol::PrimalDualSolution, sol_avg::PrimalDualSolution, ::Scratch, step_sizes::StepSizes,
        p::FusedStepLP, ::Bool,
    )
    p.calls[] += 1
    (; η, η_sum) = step_sizes
    xp, yp = pdhg_image(p.lp, sol.x, sol.y, step_sizes)
    sol.x .= xp
    sol.y .= yp
    @. sol_avg.x = (η * xp + η_sum * sol_avg.x) / (η + η_sum)
    @. sol_avg.y = (η * yp + η_sum * sol_avg.y) / (η + η_sum)
    return sol
end
function CoolPDLP.halpern_pdhg_update!(
        z::PrimalDualSolution, sol::PrimalDualSolution, z_anchor::PrimalDualSolution, ::Scratch,
        step_sizes::StepSizes, inner::Number, γ::Number, p::FusedStepLP, ::Bool,
    )
    p.calls[] += 1
    Tx, Ty = pdhg_image(p.lp, z.x, z.y, step_sizes)
    w = (inner + 1) / (inner + 2)
    @. z.x = w * (γ * (2Tx - z.x) + (1 - γ) * z.x) + (1 - w) * z_anchor.x
    @. z.y = w * (γ * (2Ty - z.y) + (1 - γ) * z.y) + (1 - w) * z_anchor.y
    # the work space holds no specified value after the step
    fill!(sol.x, NaN)
    fill!(sol.y, NaN)
    return z
end

same(sol1, sol2) = sol1.x == sol2.x && sol1.y == sol2.y

@testset "Missing methods are reported" begin
    p = EmptyLP()
    sol = PrimalDualSolution(zeros(2), zeros(1))
    @testset "$f" for f in (
            nbvar, nbcons, CoolPDLP.objective_vector, CoolPDLP.variable_lower,
            CoolPDLP.variable_upper, CoolPDLP.constraint_lower, CoolPDLP.constraint_upper,
        )
        @test_throws "`$f` is not implemented for `EmptyLP`" f(p)
    end
    @test_throws "`mul_A!` is not implemented for `EmptyLP`" mul_A!(zeros(1), p, zeros(2))
    @test_throws "`mul_At!` is not implemented for `EmptyLP`" mul_At!(zeros(2), p, zeros(1))
    @test_throws "must define it" solve(p, sol, PDLP())
    @test_throws ArgumentError nbvar(p)
end

@testset "Kernels for the methods of a problem type" begin
    kernels = (
        :dual_update, :reduced_cost_rule, :proj_multiplier, :proj_multiplier_active,
        :safeprod_left, :positive_part, :negative_part, :combine, :colnorm!!, :colsum!!,
        :masked_broadcast!, :masked_copyto!, :power_method_norm!,
        :Scratch, :StepSizes, :StepSizeParameters, :BatchedNumber,
    )
    @static if VERSION >= v"1.11"
        @test all(name -> Base.ispublic(CoolPDLP, name), kernels)
    end
    @test all(name -> haskey(Docs.meta(CoolPDLP), Docs.Binding(CoolPDLP, name)), kernels)
    @test CoolPDLP.dual_update(1.0, 0.5, 2.0, 3.0, 3.0) == 1.0 + 0.5 * (3.0 - 2.0)
    @test CoolPDLP.positive_part(-2.0) == 0.0
    @test CoolPDLP.negative_part(-2.0) == 2.0
    @test CoolPDLP.safeprod_left(Inf, 0.0) == 0.0
    @test CoolPDLP.reduced_cost_rule(ActiveBounds())(1.5, 0.0, 0.0, Inf) == 1.5
    @test CoolPDLP.reduced_cost_rule(ActiveBounds())(1.5, 1.0, 0.0, Inf) == 0.0
    @test CoolPDLP.reduced_cost_rule(FiniteBounds())(1.5, 1.0, 0.0, Inf) == 1.5
end

@testset "Defaults of the optional accessors" begin
    p = random_equality_lp(StableRNG(0), 4, 7)
    @test CoolPDLP.objective_constant(p) === 0.0
    @test CoolPDLP.row_scaling(p) === 1.0
    @test CoolPDLP.column_scaling(p) === 1.0
    @test CoolPDLP.bound_scaling(p) === 1.0
    @test CoolPDLP.objective_scaling(p) === 1.0
    @test eltype(p) === Float64
    @test !isbatched(p)
    @test nbinstances(p) == 1
end

@testset "Products alone: same iterates as the MILP" begin
    rng = StableRNG(0)
    milps, milp_batch = random_milp_batch(rng, 20, 30, 0.4, 3)
    @testset "$name, batch size $(nbinstances(milp))" for (name, alg) in (
                "PDHG" => () -> PDHG(; max_kkt_passes = 1000),
                "PDLP" => () -> PDLP(; max_kkt_passes = 5000),
                "PDLP, Float64 KKT errors of Float32 iterates" =>
                    () -> PDLP(Float32; kkt_type = Float64, max_kkt_passes = 5000),
            ),
            milp in (milps[1], milp_batch)
        algo = alg()
        p = CountingLP(milp)
        @test isbatched(p) == isbatched(milp)
        @test nbinstances(p) == nbinstances(milp)
        sol_ref, stats_ref = solve(milp, algo)
        sol, stats = solve(p, algo)
        @test same(sol, sol_ref)
        @test stats.kkt_passes == stats_ref.kkt_passes
        @test stats.err ≈ stats_ref.err rtol = 0
        @test eltype(stats.err.gap) === algo.generic.kkt_type
        @test termination_status(stats) == termination_status(stats_ref)
        # every product of the solve went through the two methods of the problem type, on top of
        # the two per iteration of the power method behind the default `operator_norm`
        @test p.products[] > CoolPDLP.matrix_products(stats)
        @test iseven(p.products[] - CoolPDLP.matrix_products(stats))
    end
end

@testset "Default operator norm" begin
    milp, _ = CoolPDLP.random_milp_and_sol(StableRNG(1), 20, 30, 0.4)
    params = PDLP().step_size
    @test operator_norm(CountingLP(milp), params) == operator_norm(milp, params)
    @test operator_norm(milp, params) ≈ opnorm(Matrix(milp.A)) rtol = 1.0e-2
    p = random_equality_lp(StableRNG(1), 6, 9)
    scaled = Diagonal(sqrt.(p.s)) * p.A * Diagonal(sqrt.(p.t))
    @test operator_norm(p, params) ≈ opnorm(scaled)
end

@testset "Zero solution" begin
    milp, _ = CoolPDLP.random_milp_and_sol(StableRNG(1), 5, 8, 0.4)
    sol = PrimalDualSolution(CountingLP(milp))
    @test sol.x == zeros(8)
    @test sol.y == zeros(5)
    fused = FusedLP(random_equality_lp(StableRNG(1), 5, 8))
    @test_throws "define `PrimalDualSolution(::FusedLP)`" PrimalDualSolution(fused)
end

@testset "Preprocessing without a method of the problem type" begin
    p = random_equality_lp(StableRNG(0), 4, 7)
    sol = PrimalDualSolution(p)
    @testset "$(nameof(typeof(algo)))" for algo in (PDHG(), PDLP(), HPDLP(), CoolPDLP.Algorithm{PDLP}())
        p_out, sol_out = preprocess(p, sol, algo)
        @test p_out === p
        @test sol_out.x == sol.x
        @test sol_out.y == sol.y
    end
    p_jl, sol_jl = preprocess(p, sol, PDLP(; backend = JLBackend()))
    @test p_jl.A isa JLArray{Float64}
    @test sol_jl.x isa JLArray{Float64}
    @test_throws "`EqualityLP` does not use the following settings of the algorithm" preprocess(
        p, sol, PDLP(; ruiz_iter = 3)
    )
    @test_throws "ruiz_iter = 3, curtis_reid_iter = 5. Leave them at their defaults." preprocess(
        p, sol, PDLP(; ruiz_iter = 3, curtis_reid_iter = 5)
    )
    @test_throws "index type Int32, matrix type" solve(
        p, PDLP(Float64, Int32, CoolPDLP.GPUSparseMatrixCSR)
    )
    @test_throws "asks for values of type Float32 but `EqualityLP` holds Float64" solve(p, PDLP(Float32))
    @test CoolPDLP.require_default_preprocessing(p, HPDLP(; termination_reltol = 1.0e-8)) === nothing
end

@testset "Conversion" begin
    p = random_equality_lp(StableRNG(0), 4, 7)
    params(T, backend) = ConversionParameters(T, Int, SparseMatrixCSC; backend)
    @test perform_conversion(p, params(Float64, nothing)) === p
    p_jl = perform_conversion(p, params(Float64, JLBackend()))
    @test p_jl.c isa JLArray{Float64}
    @test p_jl.A isa JLArray{Float64}
    @test Array(p_jl.b) == p.b
    @test_throws "asks for values of type Float32 but `EqualityLP` holds Float64" perform_conversion(
        p, params(Float32, nothing)
    )
end

@testset "Residuals, norms and objectives of the KKT errors" begin
    rng = StableRNG(5)
    @testset "$T iterates, $K errors, $norm, $rule" for (T, K) in
            ((Float64, Float64), (Float32, Float32), (Float32, Float64)),
            norm in (L2Norm(), LInfNorm()), rule in (FiniteBounds(), ActiveBounds())
        lp = random_equality_lp(StableRNG(0), 8, 15)
        lp = EqualityLP(map(a -> T.(a), (lp.c, lp.A, lp.b, lp.t, lp.s))...)
        p = ResidualLP(lp)
        sol = PrimalDualSolution(T.(rand(rng, 15) .* (rand(rng, 15) .< 0.5)), randn(rng, T, 8))
        err = kkt_errors!(KKTErrors(K, sol), Scratch(K, sol), sol, p, norm, rule)
        err_ref = kkt_errors!(KKTErrors(K, sol), Scratch(K, sol), sol, lp, norm, rule)
        # the test type rounds its objectives and norms to `T` before they are converted to `K`
        @test err ≈ err_ref rtol = sqrt(eps(T))
        @test err.gap isa K
        @test err.primal isa K
        @test !iszero(err.primal)
        @test !iszero(err.dual)
    end
end

@testset "Update steps with diagonal step sizes" begin
    p = random_equality_lp(StableRNG(0), 8, 15)
    milp = scaled_milp(p)
    d1, d2 = sqrt.(p.s), sqrt.(p.t)

    @testset "Adjoint products" begin
        rng = StableRNG(2)
        x, y = randn(rng, 15), randn(rng, 8)
        @test dot(mul_A!(zeros(8), p, x), y) ≈ dot(x, mul_At!(zeros(15), p, y))
    end

    @testset "KKT errors are those of the original problem" begin
        rng = StableRNG(3)
        sol = PrimalDualSolution(rand(rng, 15), randn(rng, 8))
        sol_scaled = PrimalDualSolution(sol.x ./ d2, sol.y ./ d1)
        @testset "$norm, $rule" for (norm, rule) in (
                (L2Norm(), FiniteBounds()), (LInfNorm(), FiniteBounds()), (L2Norm(), ActiveBounds()),
            )
            err = kkt_errors!(KKTErrors(sol), Scratch(sol), sol, p, norm, rule)
            err_ref = kkt_errors!(KKTErrors(sol), Scratch(sol), sol_scaled, milp, norm, rule)
            @test err ≈ err_ref
            (; x, y) = sol
            @test err.gap ≈ abs(dot(p.c, x) - dot(p.b, y))
            @test !iszero(err.primal)
            @test !iszero(err.dual)
        end
    end

    @testset "$name" for (name, alg) in (
            "PDHG" => () -> PDHG(; max_kkt_passes = 10^5),
            "PDLP" => () -> PDLP(),
        )
        algo = alg()
        start(q) = initialize(q, PrimalDualSolution(q), algo; starting_time = time())
        state, state_ref = start(p), start(milp)
        @test state.step_sizes.η ≈ state_ref.step_sizes.η rtol = 1.0e-2
        @test state.step_sizes.ω ≈ state_ref.step_sizes.ω
        # the power method of the reference is only accurate to its tolerance
        state_ref.step_sizes.η = state.step_sizes.η
        @testset "Steps" begin
            for _ in 1:50
                step!(state, p)
                step!(state_ref, milp)
            end
            @test !iszero(state.sol.x)
            @test state.sol.x ≈ d2 .* state_ref.sol.x
            @test state.sol.y ≈ d1 .* state_ref.sol.y
        end
        @testset "Solve" begin
            solve!(state, p, algo)
            solve!(state_ref, milp, algo)
            @test termination_status(state.stats) == MOI.OPTIMAL
            @test state.stats.kkt_passes == state_ref.stats.kkt_passes
            @test state.sol.x ≈ d2 .* state_ref.sol.x rtol = 1.0e-6
            @test state.stats.err ≈ state_ref.stats.err rtol = 1.0e-6
            sol = CoolPDLP.get_solution(state, p, algo)
            sol_ref = CoolPDLP.get_solution(state_ref, milp, algo)
            @test sol.x ≈ sol_ref.x rtol = 1.0e-6
            @test sol.y ≈ sol_ref.y rtol = 1.0e-6
            @test objective_value(sol.x, p) ≈ dot(p.c, sol.x)
        end
    end

    @testset "Whole solve, $name" for (name, algo) in ("PDHG" => PDHG(), "PDLP" => PDLP())
        sol, stats = solve(p, algo)
        @test termination_status(stats) == MOI.OPTIMAL
        @test p.A * sol.x ≈ p.b rtol = 1.0e-3
        @test all(>=(0), sol.x)
    end

    @testset "Whole update in one method" begin
        fused = FusedLP(p)
        algo = PDLP()
        sol0 = PrimalDualSolution(p)
        state = initialize(p, copy(sol0), algo; starting_time = time())
        (; step_sizes, scratch) = state
        @test scratch.extra === nothing
        scratch_fused = Scratch(Float64, sol0, fused)
        @test scratch_fused.extra.A_xdiff isa Vector{Float64}
        @test CoolPDLP.instance(scratch_fused, 1).extra === scratch_fused.extra
        sol, sol_fused = copy(sol0), copy(sol0)
        for _ in 1:20
            pdhg_update!(sol, scratch, step_sizes, p, true)
            pdhg_update!(sol_fused, scratch_fused, step_sizes, fused, true)
        end
        @test !iszero(sol.x)
        @test sol_fused.x ≈ sol.x
        @test sol_fused.y ≈ sol.y
    end
end

@testset "Whole step in one method, $name" for (name, algo) in ("PDLP" => PDLP(), "HPDLP" => HPDLP())
    lp = random_equality_lp(StableRNG(0), 8, 15)
    fused = FusedStepLP(lp)
    start(q) = initialize(q, PrimalDualSolution(q), algo; starting_time = time())
    state, state_ref = start(fused), start(lp)
    solve!(state, fused, algo)
    solve!(state_ref, lp, algo)
    @test termination_status(state.stats) == MOI.OPTIMAL
    @test fused.calls[] > 0
    @test state.stats.kkt_passes == state_ref.stats.kkt_passes
    @test state.sol.x ≈ state_ref.sol.x rtol = 1.0e-6
    @test state.sol.y ≈ state_ref.sol.y rtol = 1.0e-6
    @test state.stats.err ≈ state_ref.stats.err rtol = 1.0e-6
end

@testset "Solution of the original problem" begin
    milp_init, sol_init = CoolPDLP.random_milp_and_sol(StableRNG(4), 10, 15, 0.4)
    algo = PDLP()
    milp, sol = preprocess(milp_init, sol_init, algo)
    p = CountingLP(milp)
    # the method for any problem type against the one of `MILP`
    generic = invoke(
        original_solution, Tuple{PrimalDualSolution, AbstractMILP}, sol, p
    )
    @test generic.x ≈ original_solution(sol, milp).x
    @test generic.y ≈ original_solution(sol, milp).y
    @test generic.x ≈ sol_init.x
    @test generic.y ≈ sol_init.y
    @test !(sol.x ≈ sol_init.x)
end

@testset "Crossed bounds" begin
    milp, _ = CoolPDLP.random_milp_and_sol(StableRNG(5), 5, 8, 0.4)
    crossed = MILP(;
        milp.c, lv = milp.uv .+ 1, uv = milp.uv, milp.A, milp.lc, milp.uc,
    )
    sol, stats = solve(CountingLP(crossed), PDLP())
    @test termination_status(stats) == MOI.INFEASIBLE
end

"`EqualityLP` with one method that breaks the property named by `S`."
struct BrokenLP{S, T, P <: EqualityLP{T}} <: AbstractMILP{T}
    lp::P
end
BrokenLP{S}(lp::EqualityLP{T}) where {S, T} = BrokenLP{S, T, typeof(lp)}(lp)
for f in (
        :nbvar, :nbcons, :objective_vector, :variable_lower, :variable_upper,
        :constraint_lower, :constraint_upper, :PrimalDualSolution,
    )
    @eval CoolPDLP.$f(p::BrokenLP) = CoolPDLP.$f(p.lp)
end
CoolPDLP.mul_A!(out, p::BrokenLP, x) = mul_A!(out, p.lp, x)
CoolPDLP.mul_At!(out, p::BrokenLP, y) = mul_At!(out, p.lp, y)
CoolPDLP.mul_At!(out, p::BrokenLP{:adjoint}, y) = 2 .* mul_At!(out, p.lp, y)
function CoolPDLP.operator_norm(p::BrokenLP{:norm}, params::CoolPDLP.StepSizeParameters)
    return operator_norm(p.lp, params) / 2
end
function CoolPDLP.primal_residual!(out, sol::PrimalDualSolution, p::BrokenLP{:residual})
    return fill!(out, 0)
end
function CoolPDLP.halpern_pdhg_update!(
        z::PrimalDualSolution, sol::PrimalDualSolution, ::PrimalDualSolution, scratch::Scratch,
        step_sizes::StepSizes, ::Number, ::Number, p::BrokenLP{:halpern}, active::Bool,
    )
    copy!(sol, z)
    pdhg_update!(sol, scratch, step_sizes, p, active)
    return copy!(z, sol)
end

"A batch seen through the accessors of its `MILP`, whose dual update ignores the mask."
struct UnmaskedLP{T, P <: MILP{T}} <: AbstractMILP{T}
    milp::P
end
for f in (
        :nbvar, :nbcons, :objective_vector, :objective_constant, :variable_lower,
        :variable_upper, :constraint_lower, :constraint_upper, :PrimalDualSolution,
    )
    @eval CoolPDLP.$f(p::UnmaskedLP) = CoolPDLP.$f(p.milp)
end
CoolPDLP.mul_A!(out, p::UnmaskedLP, x) = mul_A!(out, p.milp, x)
CoolPDLP.mul_At!(out, p::UnmaskedLP, y) = mul_At!(out, p.milp, y)
function CoolPDLP.dual_update!(y, A_xdiff, σ, p::UnmaskedLP, _)
    return dual_update!(y, A_xdiff, σ, p.milp, true)
end

@testset "Interface check" begin
    failed(report) = [check.name for check in report.checks if !check.passed]
    lp = random_equality_lp(StableRNG(0), 8, 15)
    milps, milp_batch = random_milp_batch(StableRNG(1), 20, 30, 0.4, 3)

    @testset "$(nameof(typeof(p)))" for p in (
            milps[1], milp_batch, CountingLP(milps[1]), CountingLP(milp_batch), lp,
            ResidualLP(lp), FusedStepLP(lp),
        )
        report = CoolPDLP.check_problem_interface(p; rng = StableRNG(2))
        @test CoolPDLP.passed(report)
        @test isempty(failed(report))
        @test length(report.checks) >= 11
    end

    @testset "Reference" begin
        unscaled = MILP(;
            c = lp.c, lv = zero(lp.c), uv = fill(Inf, length(lp.c)), A = sparse(lp.A),
            lc = lp.b, uc = lp.b,
        )
        report = CoolPDLP.check_problem_interface(lp; rng = StableRNG(2), reference = unscaled)
        @test CoolPDLP.passed(report)
        @test any(check -> occursin("reference", check.name), report.checks)
        report = CoolPDLP.check_problem_interface(
            lp; rng = StableRNG(2), reference = unscaled, same_steps = true,
        )
        @test failed(report) == ["pdhg_update! equals that of the reference"]
        report = CoolPDLP.check_problem_interface(
            CountingLP(milps[1]); rng = StableRNG(2), reference = milps[1], same_steps = true,
        )
        @test CoolPDLP.passed(report)
    end

    @testset "Device arrays" begin
        params = ConversionParameters(Float64, Int, CoolPDLP.GPUSparseMatrixCSR; backend = JLBackend())
        milp_jl = perform_conversion(milps[1], params)
        @test milp_jl.c isa JLArray
        @test CoolPDLP.passed(CoolPDLP.check_problem_interface(milp_jl; rng = StableRNG(2)))
    end

    @testset "Float64 KKT errors of Float32 iterates" begin
        lp32 = EqualityLP(map(a -> Float32.(a), (lp.c, lp.A, lp.b, lp.t, lp.s))...)
        report = CoolPDLP.check_problem_interface(
            ResidualLP(lp32); rng = StableRNG(2), kkt_type = Float64,
        )
        @test CoolPDLP.passed(report)
    end

    @testset "Violations are reported" begin
        check(p) = CoolPDLP.check_problem_interface(p; rng = StableRNG(2))
        @test "mul_A! and mul_At! are adjoint" in failed(check(BrokenLP{:adjoint}(lp)))
        @test failed(check(BrokenLP{:norm}(lp))) ==
            ["operator_norm bounds the norm of the scaled operator"]
        @test all(startswith("kkt_errors! equals the generic evaluation"), failed(check(BrokenLP{:residual}(lp))))
        @test length(failed(check(BrokenLP{:residual}(lp)))) == 4
        @test failed(check(BrokenLP{:halpern}(lp))) ==
            ["halpern_pdhg_update! equals pdhg_update! then the combination"]
        @test failed(check(UnmaskedLP(milp_batch))) ==
            ["the updates leave inactive instances unchanged"]
        report = check(EmptyLP())
        @test !CoolPDLP.passed(report)
        @test occursin("FAIL", sprint(show, report))
        @test occursin("is not implemented for `EmptyLP`", sprint(show, report))
        @test occursin("11 of 11 checks passed", sprint(show, check(lp)))
    end
end
