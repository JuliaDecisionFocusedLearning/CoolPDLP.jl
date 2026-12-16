"""
    StepSizeParameters

# Fields

$(TYPEDFIELDS)
"""
@kwdef struct StepSizeParameters{T <: Number, I <: Number}
    "scaling of the inverse spectral norm of `A` when defining the non-adaptive step size"
    invnorm_scaling::T
    "primal weight update damping"
    primal_weight_damping::T
    "tolerance in absolute comparisons to zero"
    zero_tol::T
    "absolute tolerance in iterative spectral norm computation"
    spectral_norm_tol::T
    "maximum number of power method iterations in iterative spectral norm computation"
    spectral_norm_maxiter::I
end

function Base.show(io::IO, params::StepSizeParameters)
    (; invnorm_scaling, primal_weight_damping, zero_tol, spectral_norm_tol, spectral_norm_maxiter) = params
    return print(io, "StepSizeParameters: invnorm_scaling=$invnorm_scaling, primal_weight_damping=$primal_weight_damping, zero_tol=$zero_tol, spectral_norm_tol=$spectral_norm_tol, spectral_norm_maxiter=$spectral_norm_maxiter")
end

"""
    fixed_stepsize(milp, params)

Return the step size `η = invnorm_scaling / ‖A‖₂` of the algorithms, from the norm given by
[`operator_norm`](@ref).
"""
function fixed_stepsize(milp::AbstractMILP{T}, params::StepSizeParameters) where {T}
    (; invnorm_scaling) = params
    norm = operator_norm(milp, params)
    # a zero spectral norm (no constraint rows, or an all-zero `A`) means `A'y` never
    # contributes to the primal step regardless of `η`, so any finite step size is safe;
    # `inv(norm)` would otherwise be `Inf` and corrupt the first primal step
    η = iszero(norm) ? one(T) : T(invnorm_scaling) * inv(norm)
    return η
end

"""
    operator_norm(milp, params)

Return the spectral norm `‖A‖₂` of the constraint matrix of `milp`, or an upper bound on it.

The method for any [`AbstractMILP`](@ref) runs the power method on `Aᵀ * A` through
[`mul_A!`](@ref) and [`mul_At!`](@ref), with tolerance `params.spectral_norm_tol` and at most
`params.spectral_norm_maxiter` iterations, on vectors allocated by `PrimalDualSolution(milp)`.
A problem type whose norm, or a bound on it, is known in closed form returns it instead.

The iterations converge when the primal and dual steps `τ` and `σ` satisfy `τ σ ‖A‖₂² < 1`.
With `τ σ = η²` and `η = invnorm_scaling / operator_norm(milp, params)`, a value below `‖A‖₂`
by more than the factor `invnorm_scaling` can make them diverge. A type whose
[`primal_update!`](@ref) and [`dual_update!`](@ref) use diagonal steps `τ * t` and `σ * s`
must return (a bound on) the norm of `Diagonal(sqrt.(s)) * A * Diagonal(sqrt.(t))`.
"""
function operator_norm(milp::AbstractMILP, params::StepSizeParameters)
    (; spectral_norm_tol, spectral_norm_maxiter) = params
    sol = PrimalDualSolution(milp)
    gram = GramOperator(milp, similar(sol.y, nbcons(milp)))
    x0 = similar(sol.x, nbvar(milp))
    return power_method_norm!(x0, gram; tol = spectral_norm_tol, maxiter = spectral_norm_maxiter)
end

function operator_norm(milp::MILP, params::StepSizeParameters)
    (; A, At) = milp
    (; spectral_norm_tol, spectral_norm_maxiter) = params
    return spectral_norm(A, At; tol = spectral_norm_tol, maxiter = spectral_norm_maxiter)
end

"""
    GramOperator

Represent `Aᵀ * A` lazily for the constraint matrix `A` of a problem, through
[`mul_A!`](@ref) and [`mul_At!`](@ref).
"""
struct GramOperator{T <: Number, P <: AbstractMILP{T}, V <: AbstractVector{T}}
    milp::P
    scratch::V
end

Base.eltype(::GramOperator{T}) where {T} = T
Base.size(gram::GramOperator) = (n = nbvar(gram.milp); (n, n))
Base.size(gram::GramOperator, d::Int) = d in (1, 2) ? nbvar(gram.milp) : 1

function LinearAlgebra.mul!(y, gram::GramOperator, x)
    mul_A!(gram.scratch, gram.milp, x)
    mul_At!(y, gram.milp, gram.scratch)
    return y
end

"""
    primal_weight_init(milp, params)

Return the initial primal weight `ω = ‖c‖₂ / ‖b‖₂`, one per instance of a batch, where `b`
combines the finite constraint bounds (see [`combine`](@ref)), or one when either norm is
below `params.zero_tol`.

The method for any [`AbstractMILP`](@ref) needs [`objective_vector`](@ref),
[`constraint_lower`](@ref) and [`constraint_upper`](@ref) to be arrays.
"""
function primal_weight_init(milp::AbstractMILP{T}, params::StepSizeParameters) where {T}
    c, lc, uc = objective_vector(milp), constraint_lower(milp), constraint_upper(milp)
    (; zero_tol) = params
    c_norm = colnorm(c)
    # a broadcast rather than a `map`, because one bound may be batched and the other shared
    combined_bounds = combine.(lc, uc)
    combined_norm = colnorm(combined_bounds)
    return broadcast(c_norm, combined_norm) do c_norm, combined_norm
        if c_norm > zero_tol && combined_norm > zero_tol
            c_norm / combined_norm
        else
            one(T)
        end
    end
end

"""
    StepSizes

# Fields

$(TYPEDFIELDS)
"""
@kwdef mutable struct StepSizes{T <: BatchedNumber}
    "step size"
    η::T
    "cumulated step size since last restart"
    η_sum::T = zero(η)
    "primal weight"
    ω::T
end

instance(step_sizes::StepSizes, i::Int) = StepSizes(
    instance_num(step_sizes.η, i),
    instance_num(step_sizes.η_sum, i),
    instance_num(step_sizes.ω, i),
)

function add_stepsize!(step_sizes::StepSizes, ::Bool)
    (; η, η_sum) = step_sizes
    step_sizes.η_sum = add!!(η_sum, η)
    return nothing
end
function add_stepsize!(step_sizes::StepSizes, active::AbstractVector)
    (; η, η_sum) = step_sizes
    step_sizes.η_sum = masked_apply!!(+, η_sum, active, η_sum, η)
    return nothing
end

function reset_stepsize!(step_sizes::StepSizes)
    (; η_sum) = step_sizes
    step_sizes.η_sum = broadcast!!(zero, η_sum, η_sum)
    return nothing
end

"""
    primal_step_norm!!(dest, Δx, milp)

Compute the norm of the primal displacement `Δx`, or one norm per column if `Δx` is batched,
into `dest`, without modifying `Δx`.

The primal weight updates and the fixed-point residual of [`HPDLP`](@ref) measure distances
between iterates with this function and [`dual_step_norm!!`](@ref). The Euclidean norm is the
one that matches the scalar steps of [`primal_update!`](@ref). A type whose update uses a
diagonal primal step `τ * t` returns the norm of `Δx ./ sqrt.(t)` instead.
"""
primal_step_norm!!(dest::BatchedNumber, Δx, ::AbstractMILP) = colnorm!!(dest, Δx)

"""
    dual_step_norm!!(dest, Δy, milp)

Compute the norm of the dual displacement `Δy`, or one norm per column if `Δy` is batched,
into `dest`, without modifying `Δy`.

See [`primal_step_norm!!`](@ref): a type whose [`dual_update!`](@ref) uses a diagonal dual
step `σ * s` returns the norm of `Δy ./ sqrt.(s)`.
"""
dual_step_norm!!(dest::BatchedNumber, Δy, ::AbstractMILP) = colnorm!!(dest, Δy)

"""
    primal_weight_update!!(scratch, step_sizes, sol_cand, sol_restart, milp, params)

Compute the new primal weight, column by column, into `step_sizes.ω`.
"""
function primal_weight_update!!(
        scratch::Scratch,
        step_sizes::StepSizes,
        sol_cand::PrimalDualSolution,
        sol_restart::PrimalDualSolution,
        milp::AbstractMILP,
        params::StepSizeParameters
    )
    (; ω) = step_sizes
    (; primal_weight_damping, zero_tol) = params
    Δx = primal_step_norm!!(scratch.b1, (@. scratch.x = sol_cand.x - sol_restart.x), milp)
    Δy = dual_step_norm!!(scratch.b2, (@. scratch.y = sol_cand.y - sol_restart.y), milp)
    θ = primal_weight_damping
    return broadcast!!(ω, Δx, Δy, ω) do Δx, Δy, w
        ifelse(
            (Δx > zero_tol) & (Δy > zero_tol),
            exp(θ * log(Δy / Δx) + (1 - θ) * log(w)),
            w
        )
    end
end
