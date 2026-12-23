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
    "relative tolerance of the iterative spectral norm estimate"
    spectral_norm_reltol::T
    "maximum number of iterations of the iterative spectral norm estimate"
    spectral_norm_maxiter::I
    "number of Golub–Kahan steps between restarts of the iterative spectral norm estimate"
    spectral_norm_restart::I
end

function Base.show(io::IO, params::StepSizeParameters)
    (; invnorm_scaling, primal_weight_damping, zero_tol, spectral_norm_reltol, spectral_norm_maxiter, spectral_norm_restart) = params
    return print(io, "StepSizeParameters: invnorm_scaling=$invnorm_scaling, primal_weight_damping=$primal_weight_damping, zero_tol=$zero_tol, spectral_norm_reltol=$spectral_norm_reltol, spectral_norm_maxiter=$spectral_norm_maxiter, spectral_norm_restart=$spectral_norm_restart")
end

"""
    spectral_norm(K, Kᵀ, params::StepSizeParameters)

Estimate `‖K‖₂` with the tolerance and the budget given by `params`.
"""
function spectral_norm(K::AbstractMatrix, Kᵀ::AbstractMatrix, params::StepSizeParameters)
    (; spectral_norm_reltol, spectral_norm_maxiter, spectral_norm_restart) = params
    return spectral_norm(
        K, Kᵀ;
        reltol = spectral_norm_reltol, maxiter = spectral_norm_maxiter, restart = spectral_norm_restart,
    )
end

"""
    quadratic_norm(Q, params)

Return the spectral norm `‖Q‖₂` of the objective matrix, `0` for a [`ZeroMatrix`](@ref) and one
value per instance for a [`BatchScaledMatrix`](@ref).
"""
quadratic_norm(::ZeroMatrix{T}, ::StepSizeParameters) where {T} = zero(T)
quadratic_norm(S::BatchScaledMatrix, params::StepSizeParameters) = S.scale .* quadratic_norm(S.Q, params)
function quadratic_norm(Q::AbstractMatrix, params::StepSizeParameters)
    isquadratic(Q) || return zero(eltype(Q))
    return spectral_norm(Q, Q, params)
end

"""
    quadratic_stepsize(norm_A, norm_Q, ω, scaling)

Return the largest step size `η` such that the primal and dual steps `τ = η / ω`, `σ = η ω` of
the PDHG linearized in `Q` satisfy `1/τ - ‖Q‖ ≥ σ ‖A‖²`, scaled by `scaling`:

    η = 2 / (‖Q‖/ω + √(‖Q‖²/ω² + 4‖A‖²))

This is the step size of PDQP (Lu & Yang, 2023) at the start of a restart cycle, which reduces to
`1 / ‖A‖` for a linear program. The condition makes the metric `[I/τ - Q  -Aᵀ; -A  I/σ]` of the
proximal point form of PDHG positive semidefinite (the sign of the off-diagonal blocks, `+` with
the dual sign convention of this package, does not matter for the condition).
"""
function quadratic_stepsize(norm_A, norm_Q, ω, scaling)
    q = norm_Q / ω
    denominator = q + sqrt(q^2 + 4 * norm_A^2)
    return ifelse(iszero(denominator), one(ω), scaling * 2 / denominator)
end

"""
    initial_stepsize(milp, ω, params)

Return the [`StepSizes`](@ref) of `milp` for the primal weight `ω`, one per instance if `ω` is
batched. With `raise_weight`, `ω` is first raised by [`quadratic_primal_weight!!`](@ref).
"""
function initial_stepsize(
        milp::MILP, ω::BatchedNumber, params::StepSizeParameters; raise_weight::Bool = false
    )
    (; A, At, Q) = milp
    norm_A = spectral_norm(A, At, params)
    norm_Q = quadratic_norm(Q, params)
    if raise_weight
        ω = quadratic_primal_weight!!(ω, Q, norm_A, norm_Q)
    end
    η = initial_stepsize(Q, ω, norm_A, norm_Q, params)
    return StepSizes(; η, ω, norm_A, norm_Q)
end

"""
    quadratic_primal_weight!!(ω, Q, norm_A, norm_Q)

Raise the initial primal weight `ω` of a quadratic program to at least `‖Q‖₂ / ‖A‖₂`, column by
column. A no-op for a linear program.

The weights of a linear program (`‖c‖ / ‖b‖`, or one after the bound and objective rescaling) ignore
the part `Q x` of the gradient. Below that threshold, `‖Q‖` rather than `‖A‖` limits the step size of
[`quadratic_stepsize`](@ref), and the dual step `σ = η ω ≈ ω² / ‖Q‖` vanishes: the iterates then hardly
move and the weight never recovers. Like `ω`, the threshold follows the units of `x` and `y`.
"""
quadratic_primal_weight!!(ω::BatchedNumber, ::ZeroMatrix, _, _) = ω
function quadratic_primal_weight!!(ω::BatchedNumber, Q::AbstractMatrix, norm_A, norm_Q)
    (isquadratic(Q) && !iszero(norm_A)) || return ω
    return broadcast!!((ω, q) -> max(ω, q / norm_A), ω, ω, norm_Q)
end

function initial_stepsize(
        ::ZeroMatrix, ω::BatchedNumber, norm_A::T, norm_Q, params::StepSizeParameters
    ) where {T}
    # a zero spectral norm (no constraint rows, or an all-zero `A`) means `A'y` never
    # contributes to the primal step regardless of `η`, so any finite step size is safe;
    # `inv(norm_A)` would otherwise be `Inf` and corrupt the first primal step
    η = iszero(norm_A) ? one(T) : T(params.invnorm_scaling) * inv(norm_A)
    return broadcast!!((_, η) -> η, batched_similar(ω), ω, η)
end

function initial_stepsize(
        Q::AbstractMatrix, ω::BatchedNumber, norm_A, norm_Q, params::StepSizeParameters
    )
    # an empty sparse `Q` gets exactly the step size of a linear program
    isquadratic(Q) || return initial_stepsize(ZeroMatrix{eltype(Q)}(size(Q, 1)), ω, norm_A, norm_Q, params)
    scaling = params.invnorm_scaling
    return broadcast!!(batched_similar(ω), ω, norm_Q) do ω, norm_Q
        quadratic_stepsize(norm_A, norm_Q, ω, scaling)
    end
end

function primal_weight_init(milp::MILP{T}, params::StepSizeParameters) where {T}
    (; c, lc, uc) = milp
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
@kwdef mutable struct StepSizes{T <: BatchedNumber, N <: Number, NQ <: BatchedNumber}
    "step size"
    η::T
    "cumulated step size since last restart"
    η_sum::T = zero(η)
    "primal weight"
    ω::T
    "spectral norm of the constraint matrix (only read by the step size of a quadratic program)"
    norm_A::N = zero(eltype(η))
    "spectral norm of the quadratic objective matrix (zero for a linear program), one per instance if they differ"
    norm_Q::NQ = zero(eltype(η))
end

instance(step_sizes::StepSizes, i::InstanceIndex) = StepSizes(
    instance_num(step_sizes.η, i),
    instance_num(step_sizes.η_sum, i),
    instance_num(step_sizes.ω, i),
    step_sizes.norm_A,
    instance_num(step_sizes.norm_Q, i),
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
    primal_weight_update!!(scratch, step_sizes, sol_cand, sol_restart, params)

Compute the new primal weight, column by column, into `step_sizes.ω`.
"""
function primal_weight_update!!(
        scratch::Scratch,
        step_sizes::StepSizes,
        sol_cand::PrimalDualSolution,
        sol_restart::PrimalDualSolution,
        params::StepSizeParameters
    )
    (; ω) = step_sizes
    (; primal_weight_damping, zero_tol) = params
    Δx = colnorm!!(scratch.b1, @. scratch.x = sol_cand.x - sol_restart.x)
    Δy = colnorm!!(scratch.b2, @. scratch.y = sol_cand.y - sol_restart.y)
    θ = primal_weight_damping
    return broadcast!!(ω, Δx, Δy, ω) do Δx, Δy, w
        ifelse(
            (Δx > zero_tol) & (Δy > zero_tol),
            exp(θ * log(Δy / Δx) + (1 - θ) * log(w)),
            w
        )
    end
end

"""
    refresh_stepsize!(step_sizes, Q, params)

Recompute the step size of a quadratic program after its primal weight changed, since the
condition of [`quadratic_stepsize`](@ref) depends on it. A no-op for a linear program.
"""
refresh_stepsize!(::StepSizes, ::ZeroMatrix, ::StepSizeParameters) = nothing
function refresh_stepsize!(step_sizes::StepSizes, Q::AbstractMatrix, params::StepSizeParameters)
    isquadratic(Q) || return nothing
    (; norm_A, norm_Q) = step_sizes
    scaling = params.invnorm_scaling
    step_sizes.η = broadcast!!(step_sizes.η, step_sizes.ω, norm_Q) do ω, norm_Q
        quadratic_stepsize(norm_A, norm_Q, ω, scaling)
    end
    return nothing
end
