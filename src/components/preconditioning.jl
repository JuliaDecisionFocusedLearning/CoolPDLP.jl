"""
    Preconditioner

# Fields

$(TYPEDFIELDS)
"""
struct Preconditioner{T <: Number, V <: DenseVector{T}}
    "left preconditioner"
    D1::Diagonal{T, V}
    "right preconditioner"
    D2::Diagonal{T, V}
end

Preconditioner(milp::MILP) = Preconditioner(milp.D1, milp.D2)

function Base.:*(prec_out::Preconditioner, prec_in::Preconditioner)
    return Preconditioner(prec_out.D1 * prec_in.D1, prec_in.D2 * prec_out.D2)
end

Base.inv(prec::Preconditioner) = Preconditioner(inv(prec.D1), inv(prec.D2))

# Preconditioning effect

"""
    ConstraintMatrix

# Fields

$(TYPEDFIELDS)
"""
struct ConstraintMatrix{T <: Number, Ti <: Integer, M <: AbstractSparseMatrix{T, Ti}}
    A::M
    At::M
end

function precondition(cons::ConstraintMatrix, prec::Preconditioner)
    (; A, At) = cons
    (; D1, D2) = prec
    A_p = D1 * A * D2
    At_p = D2 * At * D1
    return ConstraintMatrix(A_p, At_p)
end

function precondition(sol::PrimalDualSolution, prec::Preconditioner)
    (; x, y) = sol
    (; D1, D2) = prec
    x_p = D2 \ x
    y_p = D1 \ y
    return PrimalDualSolution(x_p, y_p)
end

function unprecondition(sol::PrimalDualSolution, prec::Preconditioner)
    x_p, y_p = sol.x, sol.y
    (; D1, D2) = prec
    x = D2 * x_p
    y = D1 * y_p
    return PrimalDualSolution(x, y)
end

function precondition(milp::MILP, prec::Preconditioner)
    (;
        c, c0, lv, uv, A, At, lc, uc, bound_scale, obj_scale,
        int_var, var_names, con_names, dataset, name, path,
    ) = milp
    (; D1, D2) = prec
    cons = ConstraintMatrix(A, At)
    cons_p = precondition(cons, prec)
    c_p = D2 * c
    lv_p, uv_p = D2 \ lv, D2 \ uv
    A_p, At_p = cons_p.A, cons_p.At
    lc_p, uc_p = D1 * lc, D1 * uc
    new_prec = prec * Preconditioner(milp)
    milp_p = MILP(;
        c = c_p,
        c0,  # the objective value is the same in both scales
        lv = lv_p,
        uv = uv_p,
        A = A_p,
        At = At_p,
        lc = lc_p,
        uc = uc_p,
        D1 = new_prec.D1,
        D2 = new_prec.D2,
        bound_scale,
        obj_scale,
        int_var,
        var_names,
        con_names,
        dataset,
        name,
        path
    )
    return milp_p
end

# Preconditioner construction

function identity_preconditioner(cons::ConstraintMatrix{T}) where {T}
    (; A) = cons
    d1 = ones(T, size(A, 1))
    d2 = ones(T, size(A, 2))
    return Preconditioner(Diagonal(d1), Diagonal(d2))
end

function diagonal_norm_preconditioner(
        cons::ConstraintMatrix{T}; p_row::Number, p_col::Number
    ) where {T}
    (; A, At) = cons
    col_norms = map(j -> column_norm(A, j, p_col), axes(A, 2))
    row_norms = map(i -> column_norm(At, i, p_row), axes(A, 1))
    d1 = map(rn -> iszero(rn) ? one(T) : inv(sqrt(rn)), row_norms)
    d2 = map(cn -> iszero(cn) ? one(T) : inv(sqrt(cn)), col_norms)
    return Preconditioner(Diagonal(d1), Diagonal(d2))
end

"""
    chambolle_pock_preconditioner(cons; alpha)

Diagonal preconditioner from Lemma 2 of:

> Pock, Thomas, and Antonin Chambolle. "Diagonal preconditioning for first order
> primal-dual algorithms in convex optimization." 2011 International Conference
> on Computer Vision. IEEE, 2011. doi:10.1109/ICCV.2011.6126441

For matrix `K` of size m×n and `α ∈ [0, 2]`, the variable-side factor for
column `j` is `(sum_i |K[i,j]|^α)^{-1/2}` and the constraint-side factor for
row `i` is `(sum_j |K[i,j]|^(2-α))^{-1/2}`. With these, `‖Σ^{1/2} K T^{1/2}‖ ≤ 1`
where `T, Σ` are the diagonals built from those factors.

Note that CoolPDLP uses `2-α` for the row and `α` for the column, to be aligned with
the 2021 paper "Practical large-scale linear programming using primal-dual hybrid gradient"
of Applegate et al. - this is the opposite of the convention used in
the original Pock-Chambolle paper referenced above.
"""
function chambolle_pock_preconditioner(cons::ConstraintMatrix{T}; alpha::Number) where {T}
    (; A, At) = cons
    α_row = T(2 - alpha)
    α_col = T(alpha)
    col_sums = map(j -> column_power_sum(A, j, α_col), axes(A, 2))
    row_sums = map(i -> column_power_sum(At, i, α_row), axes(A, 1))
    d1 = map(s -> iszero(s) ? one(T) : inv(sqrt(s)), row_sums)
    d2 = map(s -> iszero(s) ? one(T) : inv(sqrt(s)), col_sums)
    return Preconditioner(Diagonal(d1), Diagonal(d2))
end

"""
    ruiz_preconditioner(cons; iterations)

Ruiz equilibration: for `iterations` rounds, rescale each row and column of `A`
(inside `cons`) by the square root of its inf norm.
"""
function ruiz_preconditioner(cons::ConstraintMatrix; iterations::Integer)
    prec = identity_preconditioner(cons)
    for _ in 1:iterations
        prec_next = diagonal_norm_preconditioner(cons; p_col = Inf, p_row = Inf)
        cons = precondition(cons, prec_next)
        prec = prec_next * prec
    end
    return prec
end

"""
    SCALING_FACTOR_BOUNDS

Range `(lo, hi)` to which the Curtis–Reid factors are clamped.
"""
const SCALING_FACTOR_BOUNDS = (1.0e-20, 1.0e20)

"""
    curtis_reid_preconditioner(cons; iterations)

Curtis–Reid least-squares scaling by `iterations` rounds of block coordinate descent (see the
math page of the documentation): the scaled matrix is `Diagonal(exp.(r)) * A * Diagonal(exp.(s))`.
It reads the entries column by column, so `A` and `At` must be `SparseMatrixCSC`s, as in
[`preprocess`](@ref), which preconditions on the CPU.

Reference: A. R. Curtis and J. K. Reid, "On the automatic scaling of matrices for Gaussian
elimination", IMA Journal of Applied Mathematics 10 (1972), 118–124.
"""
function curtis_reid_preconditioner(cons::ConstraintMatrix{T}; iterations::Integer) where {T}
    (; A, At) = cons
    m, n = size(A)
    r = zeros(T, m)
    s = zeros(T, n)
    for _ in 1:iterations
        for i in 1:m
            r[i] = curtis_reid_mean(At, i, s)
        end
        for j in 1:n
            s[j] = curtis_reid_mean(A, j, r)
        end
    end
    lo, hi = SCALING_FACTOR_BOUNDS
    d1 = clamp.(exp.(r), T(lo), T(hi))
    d2 = clamp.(exp.(s), T(lo), T(hi))
    return Preconditioner(Diagonal(d1), Diagonal(d2))
end

# mean of `-log|aᵢⱼ| - otherᵢ` over the finite nonzeros of column `j`, or zero if there are none.
# Stored zeros are skipped: their `-Inf` logarithm would send the factor to its clamp
function curtis_reid_mean(A::AbstractMatrix{T}, j::Integer, other::AbstractVector{T}) where {T}
    vals, idx = column_entries(A, j)
    acc, k = zero(T), 0
    for t in eachindex(vals, idx)
        v = abs(vals[t])
        (v > 0 && isfinite(v)) || continue
        acc += -log(v) - other[idx[t]]
        k += 1
    end
    return k == 0 ? zero(T) : acc / k
end

function column_entries(A::SparseMatrixCSC, j::Integer)
    rg = nzrange(A, j)
    return view(nonzeros(A), rg), view(rowvals(A), rg)
end

"""
    AbstractRescaling

Rescaling of the bounds and the objective applied after preconditioning, see
[`NoRescaling`](@ref) and [`BoundObjectiveRescaling`](@ref).
"""
abstract type AbstractRescaling end

"""
    NoRescaling()

Leave the bounds and the objective as they are after preconditioning. This is the default.
"""
struct NoRescaling <: AbstractRescaling end

"""
    BoundObjectiveRescaling()

Multiply the preconditioned bounds by `β = 1 / (1 + ‖b‖₂)` and the objective by
`γ = 1 / (1 + ‖c‖₂)`, see [`bound_objective_factors`](@ref). It is off by default here, but on
by default in cuPDLPx, cuOpt and HPR-LP.
"""
struct BoundObjectiveRescaling <: AbstractRescaling end

"""
    PreconditioningParameters

# Fields

$(TYPEDFIELDS)
"""
@kwdef struct PreconditioningParameters{T <: Number, I <: Number, R <: AbstractRescaling}
    "norm parameter in the Chambolle-pock preconditioner"
    chambolle_pock_alpha::T
    "iteration parameter in the Ruiz preconditioner"
    ruiz_iter::I
    "number of Curtis–Reid rounds before Ruiz (zero turns it off)"
    curtis_reid_iter::I = 0
    "rescaling of the bounds and the objective after preconditioning"
    bound_objective_rescaling::R = NoRescaling()
end

function Base.show(io::IO, params::PreconditioningParameters)
    (; chambolle_pock_alpha, ruiz_iter, curtis_reid_iter, bound_objective_rescaling) = params
    return print(io, "PreconditioningParameters: chambolle_pock_alpha=$chambolle_pock_alpha, ruiz_iter=$ruiz_iter, curtis_reid_iter=$curtis_reid_iter, bound_objective_rescaling=$bound_objective_rescaling")
end

function pdlp_preconditioner(milp::MILP, params::PreconditioningParameters)
    (; A, At) = milp
    (; chambolle_pock_alpha, ruiz_iter, curtis_reid_iter) = params
    cons = ConstraintMatrix(A, At)
    prec_cr = curtis_reid_preconditioner(cons; iterations = curtis_reid_iter)
    cons = precondition(cons, prec_cr)
    prec_r = ruiz_preconditioner(cons; iterations = ruiz_iter)
    cons_r = precondition(cons, prec_r)
    prec_cp = chambolle_pock_preconditioner(cons_r; alpha = chambolle_pock_alpha)
    prec = prec_cp * prec_r * prec_cr
    return prec
end

"""
    bound_objective_factors(milp)

Return the factors `(β, γ) = (1 / (1 + ‖b‖₂), 1 / (1 + ‖c‖₂))`, with `bᵢ = combine(lcᵢ, ucᵢ)` as
in the relative primal error, one per instance when the bounds or the objective are batched.
"""
function bound_objective_factors(milp::MILP{T}) where {T}
    (; c, lc, uc) = milp
    β = inv.(one(T) .+ colnorm(combine.(lc, uc)))
    γ = inv.(one(T) .+ colnorm(c))
    return β, γ
end

# multiply each column of `x` by its per-instance factor in `s` (a number or a vector)
scale_columns(x::AbstractVecOrMat, s::BatchedNumber) = x .* transpose(s)

"""
    rescale_bounds_objective(milp, β, γ)

Return `milp` with bounds multiplied by `β` and objective by `γ`, factors recorded in
`milp.bound_scale` and `milp.obj_scale`. A solution `(x, y)` of `milp` becomes `(β x, γ y)`.
"""
function rescale_bounds_objective(milp::MILP, β::BatchedNumber, γ::BatchedNumber)
    (;
        c, c0, lv, uv, A, At, lc, uc, D1, D2, bound_scale, obj_scale,
        int_var, var_names, con_names, dataset, name, path,
    ) = milp
    return MILP(;
        c = scale_columns(c, γ),
        c0,
        lv = scale_columns(lv, β),
        uv = scale_columns(uv, β),
        A,
        At,
        lc = scale_columns(lc, β),
        uc = scale_columns(uc, β),
        D1,
        D2,
        bound_scale = bound_scale .* β,
        obj_scale = obj_scale .* γ,
        int_var,
        var_names,
        con_names,
        dataset,
        name,
        path
    )
end

function rescale_bounds_objective(sol::PrimalDualSolution, β::BatchedNumber, γ::BatchedNumber)
    return PrimalDualSolution(scale_columns(sol.x, β), scale_columns(sol.y, γ))
end

"""
    rescale_bounds_objective(milp, sol, rescaling)

Return `(milp, sol)` with bounds and objective rescaled as prescribed by `rescaling`.
"""
rescale_bounds_objective(milp::MILP, sol::PrimalDualSolution, ::NoRescaling) = milp, sol

function rescale_bounds_objective(milp::MILP, sol::PrimalDualSolution, ::BoundObjectiveRescaling)
    β, γ = bound_objective_factors(milp)
    return rescale_bounds_objective(milp, β, γ), rescale_bounds_objective(sol, β, γ)
end

"""
    unrescale_bounds_objective(sol, milp)

Undo [`rescale_bounds_objective`](@ref) on a solution `sol` of the rescaled `milp`, with the
factors stored in `milp` (both one if it was not rescaled).
"""
function unrescale_bounds_objective(sol::PrimalDualSolution, milp::MILP)
    (; bound_scale, obj_scale) = milp
    return PrimalDualSolution(sol.x ./ transpose(bound_scale), sol.y ./ transpose(obj_scale))
end
