"""
    KKTErrors

Mutable so that [`kkt_errors!`](@ref) can refill it without allocating.

# Fields

$(TYPEDFIELDS)
"""
@kwdef mutable struct KKTErrors{B <: BatchedNumber}
    "primal feasibility error"
    primal::B
    "characteristic scale of the primal constraint RHS"
    primal_scale::B
    "dual feasibility error"
    dual::B
    "characteristic scale of the dual constraint RHS"
    dual_scale::B
    "primal-dual gap"
    gap::B
    "characteristic scale of the gap"
    gap_scale::B
end

format_error(e::Number) = @sprintf("%.3e", e)
function format_error(e::AbstractVector)
    return "[" * join((@sprintf("%.3e", eᵢ) for eᵢ in adapt(CPU(), e)), ", ") * "]"
end

function Base.show(io::IO, err::KKTErrors)
    (; primal, primal_scale, dual, dual_scale, gap, gap_scale) = err
    rel_primal = format_error(primal ./ primal_scale)
    rel_dual = format_error(dual ./ dual_scale)
    rel_gap = format_error(gap ./ gap_scale)
    return print(
        io, """KKT relative errors: primal $rel_primal, dual $rel_dual, gap $rel_gap"""
    )
end

function Base.isapprox(err1::KKTErrors, err2::KKTErrors; kwargs...)
    return (
        isapprox(err1.primal, err2.primal; kwargs...) &&
            isapprox(err1.dual, err2.dual; kwargs...) &&
            isapprox(err1.gap, err2.gap; kwargs...) &&
            isapprox(err1.primal_scale, err2.primal_scale; kwargs...) &&
            isapprox(err1.dual_scale, err2.dual_scale; kwargs...) &&
            isapprox(err1.gap_scale, err2.gap_scale; kwargs...)
    )
end

"""
    KKTErrors([K,] sol)

KKT errors of type `K` (default: that of `sol`), filled with `NaN`.
"""
KKTErrors(sol::PrimalDualSolution{T}) where {T} = KKTErrors(T, sol)
function KKTErrors(::Type{K}, sol::PrimalDualSolution) where {K}
    nan() = batched_expand(sol.x, convert(K, NaN))
    return KKTErrors(nan(), nan(), nan(), nan(), nan(), nan())
end

instance(err::KKTErrors, i::Int) = KKTErrors(
    instance_num(err.primal, i),
    instance_num(err.primal_scale, i),
    instance_num(err.dual, i),
    instance_num(err.dual_scale, i),
    instance_num(err.gap, i),
    instance_num(err.gap_scale, i),
)

Base.copy(err::KKTErrors) = KKTErrors(
    copy(err.primal),
    copy(err.primal_scale),
    copy(err.dual),
    copy(err.dual_scale),
    copy(err.gap),
    copy(err.gap_scale),
)

"""
    select_errors!!(dest, cond, err_true, err_false)

Fill `dest`, column by column, with the errors of `err_true` where `cond` holds and those of `err_false` elsewhere.
"""
function select_errors!!(
        dest::KKTErrors, cond::BatchedNumber,
        err_true::KKTErrors, err_false::KKTErrors,
    )
    dest.primal = broadcast!!(ifelse, dest.primal, cond, err_true.primal, err_false.primal)
    dest.primal_scale = broadcast!!(
        ifelse, dest.primal_scale, cond, err_true.primal_scale, err_false.primal_scale
    )
    dest.dual = broadcast!!(ifelse, dest.dual, cond, err_true.dual, err_false.dual)
    dest.dual_scale = broadcast!!(
        ifelse, dest.dual_scale, cond, err_true.dual_scale, err_false.dual_scale
    )
    dest.gap = broadcast!!(ifelse, dest.gap, cond, err_true.gap, err_false.gap)
    dest.gap_scale = broadcast!!(
        ifelse, dest.gap_scale, cond, err_true.gap_scale, err_false.gap_scale
    )
    return dest
end

"""
    relative!!(dest, err)

Compute the largest relative KKT error, column by column, into `dest`.
"""
function relative!!(dest::BatchedNumber, err::KKTErrors)
    (; primal, primal_scale, dual, dual_scale, gap, gap_scale) = err
    return broadcast!!(
        dest, primal, primal_scale, dual, dual_scale, gap, gap_scale
    ) do p, ps, d, ds, g, gs
        max(p / ps, d / ds, g / gs)
    end
end

"""
    relative(err)

Compute the largest relative KKT error, column by column.
"""
relative(err::KKTErrors) = relative!!(batched_similar(err.primal), err)

"""
    absolute!!(dest, err, ω)

Compute the absolute KKT error for primal weight `ω`, column by column, into `dest`.
"""
function absolute!!(dest::BatchedNumber, err::KKTErrors, ω::BatchedNumber)
    (; primal, dual, gap) = err
    return broadcast!!(dest, primal, dual, gap, ω) do p, d, g, w
        sqrt(w^2 * p^2 + inv(w^2) * d^2 + g^2)
    end
end

"""
    kkt_errors!(err, scratch, sol, milp, norm, rule = FiniteBounds())

Fill `err` with the KKT errors of `sol`, one value per column of the batch.

The [`BoundMultiplier`](@ref) `rule` splits the reduced cost into the multiplier of the variable bounds and the dual residual.

The errors are those of the original problem, before preconditioning and bound and objective
rescaling.

The method for any [`AbstractMILP`](@ref) owns the conventions of the errors and takes the
quantities they are made of from six functions of the problem, each of which a problem type can
specialize on its own:

| field of `err` | value | from |
|---|---|---|
| `primal` | norm of the primal residual | [`primal_residual!`](@ref) |
| `primal_scale` | one plus the norm of the constraint bounds | [`constraint_bound_norm!!`](@ref) |
| `dual` | norm of the dual residual | [`dual_residual!`](@ref) |
| `dual_scale` | one plus the norm of the objective | [`objective_norm!!`](@ref) |
| `gap` | `abs(pobj - dobj)` | [`primal_objective!!`](@ref), [`dual_objective!!`](@ref) |
| `gap_scale` | `1 + abs(pobj) + abs(dobj)` | the same two |

The residuals and the norms of the bounds and the objective are measured in the [`TerminationNorm`](@ref) `norm`.

The float type of `err` must be that of `scratch.e1` and may be wider than that of `sol` and
`milp`: the entries of the residuals and the terms of the objectives are computed in the type of
`sol`, their norms and sums and everything derived from them in the type of `err`.

A problem type may also replace this method as a whole. It must then fill every field of `err`
as in the table, with values of the float type of `err` ([`colnorm!!`](@ref) and
[`colsum!!`](@ref) reduce the entries of an array into a destination of another float type, such
as a field of `err`, `scratch.e1` or `scratch.e2`). It may overwrite every field of `scratch`,
and must honor `norm` and `rule`: the restart criterion of [`PDLP`](@ref) calls it with
[`L2Norm`](@ref) and [`FiniteBounds`](@ref), the termination check with
[`termination_rule`](@ref).
"""
function kkt_errors!(
        err::KKTErrors,
        scratch::Scratch,
        sol::PrimalDualSolution,
        milp::AbstractMILP{T},
        norm::TerminationNorm,
        rule::BoundMultiplier = FiniteBounds(),
    ) where {T}
    primal_diff = primal_residual!(scratch.y, sol, milp)
    err.primal = colnorm!!(err.primal, primal_diff, norm)
    err.primal_scale = constraint_bound_norm!!(err.primal_scale, scratch.y, milp, norm)
    err.primal_scale = broadcast!!(+, err.primal_scale, one(T), err.primal_scale)

    dual_diff = dual_residual!(scratch.x, scratch.z, sol, milp, rule)
    err.dual = colnorm!!(err.dual, dual_diff, norm)
    err.dual_scale = objective_norm!!(err.dual_scale, scratch.x, milp, norm)
    err.dual_scale = broadcast!!(+, err.dual_scale, one(T), err.dual_scale)

    # `scratch.z` holds the bound multipliers until the dual objective has read them
    dobj = dual_objective!!(scratch.e1, scratch, sol, scratch.z, milp)
    pobj = primal_objective!!(scratch.e2, scratch, sol, milp)

    # the objective constant cancels out in the gap, but not in its scale
    err.gap = broadcast!!((a, b) -> abs(a - b), err.gap, pobj, dobj)
    err.gap_scale = broadcast!!((a, b) -> one(T) + abs(a) + abs(b), err.gap_scale, dobj, pobj)
    return err
end

"""
    primal_residual!(out, sol, milp)

Write the primal residual of `sol` into `out`, an array shaped like `sol.y`, and return it: the
violation `A x - clamp.(A x, lc, uc)` of the constraints of the original problem, entry by
entry.

The method for any [`AbstractMILP`](@ref) calls [`mul_A!`](@ref) once and divides the violation
of the constraints of `milp` by [`row_scaling`](@ref) and [`bound_scaling`](@ref). A method for a
problem type must only write into `out`.
"""
function primal_residual!(out, sol::PrimalDualSolution, milp::AbstractMILP)
    lc, uc = constraint_lower(milp), constraint_upper(milp)
    d1, βr = row_scaling(milp), transpose(bound_scaling(milp))
    A_x = mul_A!(out, milp, sol.x)
    @. out = inv(d1) * (A_x - clamp(A_x, lc, uc)) / βr
    return out
end

"""
    constraint_bound_norm!!(dest, buffer, milp, norm)

Compute the norm `norm` of the constraint bounds of the original problem, where each
constraint counts by the bound(s) that [`combine`](@ref) keeps, into `dest`: one value per
instance of a batch, in the type of `dest`. [`kkt_errors!`](@ref) adds one to it to get the
scale of the primal residual.

`buffer` is an array shaped like the dual iterate that the method may overwrite. A problem type
whose norms are known when it is built returns them instead.
"""
function constraint_bound_norm!!(dest, buffer, milp::AbstractMILP, norm::TerminationNorm)
    lc, uc = constraint_lower(milp), constraint_upper(milp)
    d1, βr = row_scaling(milp), transpose(bound_scaling(milp))
    @. buffer = inv(d1) * combine(lc, uc) / βr
    return colnorm!!(dest, buffer, norm)
end

"""
    dual_residual!(out, z, sol, milp, rule)

Write the dual residual of `sol` into `out` and the multipliers of the variable bounds into `z`,
two arrays shaped like `sol.x`, and return `out`.

With the reduced cost `λ = c - Aᵀ y` of `milp`, the multipliers are
`z = reduced_cost_rule(rule).(λ, x, lv, uv)` (see [`reduced_cost_rule`](@ref)), in the scaling
of `milp`: [`dual_objective!!`](@ref) reads them. The residual is `λ - z` for the original
problem, entry by entry.

The method for any [`AbstractMILP`](@ref) calls [`mul_At!`](@ref) once and divides `λ - z` by
[`column_scaling`](@ref) and [`objective_scaling`](@ref). A method for a problem type must only
write into `out` and `z`.
"""
function dual_residual!(out, z, sol::PrimalDualSolution, milp::AbstractMILP, rule::BoundMultiplier)
    c, lv, uv = objective_vector(milp), variable_lower(milp), variable_upper(milp)
    d2, γr = column_scaling(milp), transpose(objective_scaling(milp))
    At_y = mul_At!(out, milp, sol.y)
    c_At_y = @. out = c - At_y
    multiplier = reduced_cost_rule(rule)
    @. z = multiplier(c_At_y, sol.x, lv, uv)
    @. out = inv(d2) * (c_At_y - z) / γr
    return out
end

"""
    objective_norm!!(dest, buffer, milp, norm)

Compute the norm `norm` of the objective vector of the original problem into `dest`: one value
per instance of a batch, in the type of `dest`. [`kkt_errors!`](@ref) adds one to it to get the
scale of the dual residual.

`buffer` is an array shaped like the primal iterate that the method may overwrite. A problem
type whose norms are known when it is built returns them instead.
"""
function objective_norm!!(dest, buffer, milp::AbstractMILP, norm::TerminationNorm)
    c = objective_vector(milp)
    d2, γr = column_scaling(milp), transpose(objective_scaling(milp))
    @. buffer = inv(d2) * c / γr
    return colnorm!!(dest, buffer, norm)
end

"""
    dual_objective!!(dest, scratch, sol, z, milp)

Compute the dual objective of the original problem at `sol.y` with the multipliers `z` of the
variable bounds (as [`dual_residual!`](@ref) writes them) into `dest`: one value per instance of
a batch, in the type of `dest`, objective constant included.

    lcᵀ y⁺ - ucᵀ y⁻ + lvᵀ z⁺ - uvᵀ z⁻ + c0

where an infinite bound contributes nothing (see [`safeprod_left`](@ref)).

`dest` is `scratch.e1`. A method may overwrite `scratch.y`, `scratch.z` (which `z` is) and
`scratch.e2`, and nothing else. The method for any [`AbstractMILP`](@ref) divides the objective
of `milp` by [`bound_scaling`](@ref) and [`objective_scaling`](@ref).
"""
function dual_objective!!(dest, scratch::Scratch, sol::PrimalDualSolution, z, milp::AbstractMILP)
    (; y) = sol
    c0 = objective_constant(milp)
    lv, uv = variable_lower(milp), variable_upper(milp)
    lc, uc = constraint_lower(milp), constraint_upper(milp)
    # the rescaled problem has bounds `β b`, objective `γ c` and solution `(β x, γ y)`
    β, γ = bound_scaling(milp), objective_scaling(milp)
    pc = @. scratch.y = (
        safeprod_left(lc, positive_part(y)) - safeprod_left(uc, negative_part(y))
    )
    pv = @. scratch.z = (
        safeprod_left(lv, positive_part(z)) - safeprod_left(uv, negative_part(z))
    )
    pc_sum = colsum!!(dest, pc)
    pv_sum = colsum!!(scratch.e2, pv)
    return broadcast!!((p, v, b, g, k) -> (p + v) / (b * g) + k, dest, pc_sum, pv_sum, β, γ, c0)
end

"""
    primal_objective!!(dest, scratch, sol, milp)

Compute the objective `cᵀ x + c0` of the original problem at `sol.x` into `dest`: one value per
instance of a batch, in the type of `dest`.

`dest` is `scratch.e2`. A method may overwrite `scratch.x` and nothing else: `scratch.e1` holds
the dual objective. The method for any [`AbstractMILP`](@ref) divides the objective of `milp` by
[`bound_scaling`](@ref) and [`objective_scaling`](@ref).
"""
function primal_objective!!(dest, scratch::Scratch, sol::PrimalDualSolution, milp::AbstractMILP)
    c, c0 = objective_vector(milp), objective_constant(milp)
    β, γ = bound_scaling(milp), objective_scaling(milp)
    cx = colsum!!(dest, @. scratch.x = c * sol.x)
    return broadcast!!((cx, b, g, k) -> cx / (b * g) + k, dest, cx, β, γ, c0)
end
