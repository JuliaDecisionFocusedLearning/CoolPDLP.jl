"""
    AbstractMILP{T}

Supertype of the problems that the algorithms of this package solve: linear programs

    min cᵀx + c0   s.t.   lv ≤ x ≤ uv
                          lc ≤ A * x ≤ uc

with values of float type `T`. [`MILP`](@ref) stores the problem data explicitly. Another
subtype can represent a structured problem without storing `A`, or even `c` and the bounds,
and specialize individual steps of the algorithms by adding methods to the functions listed
on the "Custom problem types" page of the documentation.

The algorithms never read the fields of a problem. They only call

- the data accessors [`nbvar`](@ref), [`nbcons`](@ref), [`objective_vector`](@ref),
  [`objective_constant`](@ref), [`variable_lower`](@ref), [`variable_upper`](@ref),
  [`constraint_lower`](@ref), [`constraint_upper`](@ref), [`row_scaling`](@ref),
  [`column_scaling`](@ref), [`bound_scaling`](@ref) and [`objective_scaling`](@ref);
- the products [`mul_A!`](@ref) and [`mul_At!`](@ref);
- the steps built on them, each of which can be specialized on its own:
  [`preprocess`](@ref), [`operator_norm`](@ref), [`primal_weight_init`](@ref),
  [`pdhg_update!`](@ref), [`primal_update!`](@ref), [`dual_update!`](@ref),
  [`averaged_pdhg_update!`](@ref), [`halpern_pdhg_update!`](@ref), [`kkt_errors!`](@ref) and
  the residual, norm and objective functions it calls, [`primal_step_norm!!`](@ref),
  [`dual_step_norm!!`](@ref) and [`original_solution`](@ref).

[`check_problem_interface`](@ref) verifies the properties that these methods must keep.
"""
abstract type AbstractMILP{T <: Number} end

Base.eltype(::AbstractMILP{T}) where {T} = T

"""
    missing_hook(f, milp)

Throw the error of a function `f` that the type of `milp` must implement and does not.
"""
function missing_hook(f, milp::AbstractMILP)
    throw(
        ArgumentError(
            "`$f` is not implemented for `$(nameof(typeof(milp)))`: a subtype of `AbstractMILP` must define it, see the \"Custom problem types\" page of the documentation"
        )
    )
end

# Data accessors

"""
    nbvar(milp)

Return the number of variables in `milp`.
"""
nbvar(milp::AbstractMILP) = missing_hook(nbvar, milp)

"""
    nbcons(milp)

Return the number of constraints in `milp`, not including variable bounds or integrality requirements.
"""
nbcons(milp::AbstractMILP) = missing_hook(nbcons, milp)

"""
    objective_vector(milp)

Return the objective `c` of `milp`.

Like the four bounds, it is either a vector, a matrix with one column per instance of a batch,
or a number standing for a constant vector. The algorithms only use these five quantities in
broadcasts against the iterates, except in [`primal_weight_init`](@ref),
[`objective_value`](@ref) and `PrimalDualSolution(milp)`, which need arrays.
"""
objective_vector(milp::AbstractMILP) = missing_hook(objective_vector, milp)

"""
    objective_constant(milp)

Return the objective constant `c0` of `milp`, zero unless the type says otherwise.
"""
objective_constant(::AbstractMILP{T}) where {T} = zero(T)

"""
    variable_lower(milp)

Return the lower bound `lv` of the variables of `milp`, see [`objective_vector`](@ref) for its shape.
"""
variable_lower(milp::AbstractMILP) = missing_hook(variable_lower, milp)

"""
    variable_upper(milp)

Return the upper bound `uv` of the variables of `milp`, see [`objective_vector`](@ref) for its shape.
"""
variable_upper(milp::AbstractMILP) = missing_hook(variable_upper, milp)

"""
    constraint_lower(milp)

Return the lower bound `lc` of the constraints of `milp`, see [`objective_vector`](@ref) for its shape.
"""
constraint_lower(milp::AbstractMILP) = missing_hook(constraint_lower, milp)

"""
    constraint_upper(milp)

Return the upper bound `uc` of the constraints of `milp`, see [`objective_vector`](@ref) for its shape.
"""
constraint_upper(milp::AbstractMILP) = missing_hook(constraint_upper, milp)

"""
    row_scaling(milp)

Return the diagonal `d1` of the left preconditioner of `milp`, as a vector with one entry per
constraint or as a number: [`mul_A!`](@ref) applies `Diagonal(d1) * A₀ * Diagonal(d2)`, where
`A₀` is the constraint matrix of the original problem and `d2` is [`column_scaling`](@ref).

One (no scaling) unless the type says otherwise.
"""
row_scaling(::AbstractMILP{T}) where {T} = one(T)

"""
    column_scaling(milp)

Return the diagonal `d2` of the right preconditioner of `milp`, as a vector with one entry per
variable or as a number, see [`row_scaling`](@ref). The iterate `x` of `milp` stands for the
point `d2 .* x` of the original problem.

One (no scaling) unless the type says otherwise.
"""
column_scaling(::AbstractMILP{T}) where {T} = one(T)

"""
    bound_scaling(milp)

Return the factor `β` by which the bounds of the original problem were multiplied to give
those of `milp`: a number, or a vector with one entry per instance of a batch.

One (no rescaling) unless the type says otherwise.
"""
bound_scaling(::AbstractMILP{T}) where {T} = one(T)

"""
    objective_scaling(milp)

Return the factor `γ` by which the objective of the original problem was multiplied to give
that of `milp`: a number, or a vector with one entry per instance of a batch.

One (no rescaling) unless the type says otherwise.
"""
objective_scaling(::AbstractMILP{T}) where {T} = one(T)

# Products

"""
    mul_A!(out, milp, x)

Compute the product `A * x` of the constraint matrix of `milp` with `x` into `out`, and return
`out`. `x` holds one entry per variable and `out` one per constraint; both are matrices with
one column per instance when the solve is batched.

`A` is the constraint matrix of `milp` as the iterations see it: the scaled matrix
`Diagonal(d1) * A₀ * Diagonal(d2)` when [`row_scaling`](@ref) and [`column_scaling`](@ref) are
not one. `mul_A!` and [`mul_At!`](@ref) must be adjoint to each other.
"""
mul_A!(::Any, milp::AbstractMILP, ::Any) = missing_hook(mul_A!, milp)

"""
    mul_At!(out, milp, y)

Compute the product `Aᵀ * y` of the transposed constraint matrix of `milp` with `y` into
`out`, and return `out`, see [`mul_A!`](@ref).
"""
mul_At!(::Any, milp::AbstractMILP, ::Any) = missing_hook(mul_At!, milp)

# Batching

"""
    batch_sizes(c, lv, uv, lc, uc)

Return the number of instances carried by each of the quantities of a problem which can be batched, `1` meaning shared by the whole batch.
"""
function batch_sizes(c, lv, uv, lc, uc)
    return (size(c, 2), size(lv, 2), size(uv, 2), size(lc, 2), size(uc, 2))
end

function nbinstances(milp::AbstractMILP)
    return maximum(
        batch_sizes(
            objective_vector(milp), variable_lower(milp), variable_upper(milp),
            constraint_lower(milp), constraint_upper(milp),
        )
    )
end

"""
    isbatched(milp)

Return whether `milp` holds a batch of instances rather than a single one.

Unlike [`nbinstances`](@ref), this only depends on the type of `milp`, so it is a constant as
far as inference is concerned and the shape of the arrays attached to `milp` follows from it.
"""
function isbatched(milp::AbstractMILP)
    return ndims(objective_vector(milp)) > 1 ||
        ndims(variable_lower(milp)) > 1 || ndims(variable_upper(milp)) > 1 ||
        ndims(constraint_lower(milp)) > 1 || ndims(constraint_upper(milp)) > 1
end
