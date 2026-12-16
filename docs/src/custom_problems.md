# Custom problem types

The algorithms of this package solve any subtype of [`AbstractMILP`](@ref). They never read the
fields of a problem: they call the functions listed on this page, which a problem type
implements or specializes. [`MILP`](@ref) is the subtype that stores the objective, the bounds
and a constraint matrix explicitly. Another subtype can describe a structured problem (a
network flow, an assignment problem, a problem given by a linear operator) in its own terms,
and replace individual steps of the iterations by versions that use that structure.

All the functions below belong to `CoolPDLP` and take the problem as an argument, so a method
is added with

```julia
CoolPDLP.mul_A!(out, p::MyLP, x) = ...
```

## Conventions

A problem is

```math
\min_x \; c^\top x + c_0 \quad \text{s.t.} \quad \ell_v \le x \le u_v, \quad \ell_c \le A x \le u_c .
```

The iterates are a [`PrimalDualSolution`](@ref) `(x, y)`: `x` is a vector with one entry per
variable and `y` a vector with one entry per constraint. In a batched solve, they are matrices
with one column per instance. A problem whose variables form another shape (a matrix of
assignments, say) reshapes `x` inside its own methods.

The dual variable follows the sign convention of [`CoolPDLP.pdhg_update!`](@ref): at a solution,
`c - Aᵀy` is the reduced cost, so `y` has the sign of the multiplier of `A x ≥ ℓ_c`.

## What a problem type must implement

| function | meaning |
|---|---|
| [`nbvar`](@ref)`(p)`, [`nbcons`](@ref)`(p)` | number of variables and of constraints |
| [`CoolPDLP.objective_vector`](@ref)`(p)` | `c` |
| [`CoolPDLP.variable_lower`](@ref)`(p)`, [`CoolPDLP.variable_upper`](@ref)`(p)` | `ℓ_v` and `u_v` |
| [`CoolPDLP.constraint_lower`](@ref)`(p)`, [`CoolPDLP.constraint_upper`](@ref)`(p)` | `ℓ_c` and `u_c` |
| [`CoolPDLP.mul_A!`](@ref)`(out, p, x)`, [`CoolPDLP.mul_At!`](@ref)`(out, p, y)` | the products `A x` and `Aᵀ y` |

Calling one of these functions on a type that does not implement it throws an `ArgumentError`
naming the function.

The objective and the four bounds are vectors, matrices with one column per instance of a
batch, or numbers standing for constant vectors (`0` for `x ≥ 0`, `Inf` for no upper bound).
The update steps, the KKT errors and the infeasibility detection only use them in broadcasts.
[`CoolPDLP.primal_weight_init`](@ref), [`objective_value`](@ref) and `PrimalDualSolution(p)`
need arrays, and throw otherwise: a type with number-valued data defines these three as well.

With these methods, [`solve`](@ref) runs every algorithm on the type.

## Preprocessing

[`solve`](@ref) first calls [`preprocess`](@ref)`(p, sol, algo)`, which returns the problem and
the starting point that the iterations work on. `initialize` and `solve!` do not call it.

The preconditioning parameters of an algorithm (`ruiz_iter`, `curtis_reid_iter`, …) and its
index and matrix types describe how a [`MILP`](@ref) is scaled and stored. The method of
`preprocess` for any `AbstractMILP` does not apply them: it calls
[`CoolPDLP.require_default_preprocessing`](@ref), which throws an `ArgumentError` naming the
settings that were changed from the defaults of the algorithm, and then
[`CoolPDLP.perform_conversion`](@ref) on the problem and on the starting point.
`perform_conversion` moves the arrays to the backend of the algorithm with `Adapt.adapt` and
throws if the float type of the algorithm is not that of the problem.
In particular, the rescaling of the bounds and the objective that `PDLP()` applies to a
[`MILP`](@ref) by default is not applied to another problem type.

A type with a preconditioner of its own defines `preprocess`, see "Scaled and original
variables" below. Unless that method reads the preconditioning parameters, it should call
`require_default_preprocessing` as well, so that a setting without effect is reported.

## What a problem type can specialize

Each step has a method for any `AbstractMILP`, written with the functions of the previous
section, and calls the finer steps below it:

| step | default | calls |
|---|---|---|
| [`CoolPDLP.pdhg_update!`](@ref) | one PDHG update of `(x, y)` | `mul_At!`, `primal_update!`, `mul_A!`, `dual_update!` |
| [`CoolPDLP.primal_update!`](@ref) | `clamp.(x - τ (c - Aᵀy), ℓ_v, u_v)` | accessors |
| [`CoolPDLP.dual_update!`](@ref) | step and projection onto the multipliers of `[ℓ_c, u_c]` | accessors |
| [`CoolPDLP.averaged_pdhg_update!`](@ref) | a step of [`PDLP`](@ref): the update, then the average | `pdhg_update!` |
| [`CoolPDLP.halpern_pdhg_update!`](@ref) | a step of [`HPDLP`](@ref): the update of a copy, then the combination with the anchor | `pdhg_update!` |
| [`CoolPDLP.kkt_errors!`](@ref) | norms of the residuals, gap and their scales, for the original problem | the six functions below |
| [`CoolPDLP.primal_residual!`](@ref), [`CoolPDLP.dual_residual!`](@ref) | residual vectors of the original problem | `mul_A!`, `mul_At!`, accessors |
| [`CoolPDLP.constraint_bound_norm!!`](@ref), [`CoolPDLP.objective_norm!!`](@ref) | `‖b‖` and `‖c‖` of the original problem | accessors |
| [`CoolPDLP.primal_objective!!`](@ref), [`CoolPDLP.dual_objective!!`](@ref) | the two objectives of the original problem | accessors |
| [`CoolPDLP.operator_norm`](@ref) | power method on `AᵀA` | `mul_A!`, `mul_At!`, `PrimalDualSolution(p)` |
| [`CoolPDLP.primal_weight_init`](@ref) | `‖c‖ / ‖b‖` | accessors |
| [`CoolPDLP.primal_step_norm!!`](@ref), [`CoolPDLP.dual_step_norm!!`](@ref) | Euclidean norm of a displacement | |
| [`CoolPDLP.original_solution`](@ref) | undo the scalings | scaling accessors |
| [`CoolPDLP.perform_conversion`](@ref) | check the float type, `Adapt.adapt` to the backend | |
| `PrimalDualSolution(p)` | zero iterates allocated like the bounds | accessors |
| [`CoolPDLP.Scratch`](@ref)`(K, sol, p)` | the scratch space of the state | |
| [`preprocess`](@ref) | check the settings, convert | `require_default_preprocessing`, `perform_conversion` |

The optional accessors [`CoolPDLP.objective_constant`](@ref) (zero by default),
[`CoolPDLP.row_scaling`](@ref), [`CoolPDLP.column_scaling`](@ref),
[`CoolPDLP.bound_scaling`](@ref) and [`CoolPDLP.objective_scaling`](@ref) (one by default)
describe a problem that was rescaled, see below.

The functions that drive the algorithms (`initialize`, `solve!`, `step!`,
`termination_check!`, `restart_check!`, `restart!`) are also generic functions of the problem
and of the algorithm state. A method of `initialize` for a problem type and an algorithm is the
place to allocate a state of another shape.

Buffers that a specialized step needs beyond the scratch space of the state are allocated by a
method of `CoolPDLP.Scratch(K, sol, p)`, which stores them in the field `extra` of the scratch
space:

```julia
function CoolPDLP.Scratch(::Type{K}, sol::PrimalDualSolution, p::MyLP) where {K}
    return CoolPDLP.Scratch(K, sol; extra = (; per_arc = similar(sol.x), per_node = similar(sol.y)))
end
```

Every step receives the scratch space. Its other fields keep their shapes, because the steps
that the type does not specialize use them.

## Invariants

A specialized step must keep the following properties, which the other steps rely on.

**Adjoint products.** `mul_At!` is the adjoint of `mul_A!`: `⟨A x, y⟩ = ⟨x, Aᵀ y⟩`.

**Batches and frozen instances.** In a batched solve, `x` and `y` are matrices and the steps
receive `active`, a vector of `Bool`s (`true` for a single problem). `pdhg_update!` and
`dual_update!` must leave the columns of the inactive instances unchanged. A type that only
supports single problems can restrict its methods to `active::Bool`.

**Scratch space.** `pdhg_update!`, `averaged_pdhg_update!`, `halpern_pdhg_update!` and
`kkt_errors!` may overwrite every field of the scratch space. `primal_update!` writes into its
first argument only, and the six functions behind `kkt_errors!` into the buffers that their
docstrings name. `primal_step_norm!!` and `dual_step_norm!!` do not modify the displacement.

**Whole steps.** `averaged_pdhg_update!` and `halpern_pdhg_update!` must give the iterates
that `pdhg_update!` followed by the average, or by the Halpern combination, gives: the
algorithms also call `pdhg_update!` directly (HPDLP on the two steps of every check that
evaluate the fixed-point residual). After `halpern_pdhg_update!`, the work space `sol` holds
no specified value for the active instances, so a method that computes the image and the
combination in one pass does not have to store the image.

**Errors of the original problem.** `kkt_errors!` reports the norms of the primal and dual
residuals and the gap of the original problem, with scales `1 + ‖b‖`, `1 + ‖c‖` and
`1 + |primal objective| + |dual objective|`, in the [`TerminationNorm`](@ref) and with the
[`BoundMultiplier`](@ref) it is given as its last two arguments. The termination test, the
restarts of [`PDLP`](@ref) and the primal weight of [`HPDLP`](@ref) read these numbers.
[`PDLP`](@ref) asks for [`L2Norm`](@ref) and [`FiniteBounds`](@ref) in its restart criterion
whatever the termination settings are.

The method for any `AbstractMILP` owns these conventions. A problem type normally specializes
only the functions it calls: `primal_residual!` and `dual_residual!` write the residual vectors
(and the multipliers of the variable bounds, by the rule they are given), `constraint_bound_norm!!`
and `objective_norm!!` return the norms of the data, which a type can compute once, and
`primal_objective!!` and `dual_objective!!` return the objectives.

**Float type of the errors.** With `kkt_type`, the errors have a float type `K` that may be
wider than the type `T` of the iterates. The residual vectors are computed in `T`. Everything
that is one number per instance has type `K`: the norm and objective functions return their
result in the type of their first argument `dest`, and [`CoolPDLP.colnorm!!`](@ref) and
[`CoolPDLP.colsum!!`](@ref) accumulate entries of type `T` in the type of the destination they
are given. The step norms `primal_step_norm!!` and `dual_step_norm!!` stay in `T`.

**Scaled and original variables.** There are two consistent ways to precondition a problem.

1. *Scaled variables*, as [`MILP`](@ref) does: `preprocess` returns a problem whose data is
   `D₂ c`, `D₂⁻¹ ℓ_v`, `D₁ ℓ_c`, …, whose products apply `D₁ A D₂`, and whose `row_scaling` and
   `column_scaling` return the diagonals of `D₁` and `D₂` (similarly for the scalar factors
   `bound_scaling` and `objective_scaling`). The iterates are `(D₂⁻¹ x, D₁⁻¹ y)`. The default
   `kkt_errors!` and `original_solution` undo these scalings, and every other default applies
   unchanged.
2. *Original variables with diagonal steps*: the products apply `A` itself, the scaling
   accessors keep their default of one, and `primal_update!` and `dual_update!` use the steps
   `τ D₂²` and `σ D₁²`. This is the same iteration written in the variables `(x, y)`. The type
   must then also return the norm of `D₁ A D₂` (or a bound on it) from `operator_norm`, the
   norms `‖D₂⁻¹ Δx‖` and `‖D₁⁻¹ Δy‖` from `primal_step_norm!!` and `dual_step_norm!!`, and
   `‖D₂ c‖ / ‖D₁ b‖` from `primal_weight_init` to start from the same primal weight.

**Step size.** The steps satisfy `τ σ = η²` with `η = invnorm_scaling / operator_norm(p, …)`,
and PDHG needs `τ σ ‖A‖² < 1` in the metric of the update steps. `operator_norm` may return an
upper bound, never an underestimate.

**Tracing.** Under Reactant, `solve!` is traced as a whole. A specialized step must not branch
on the values of the iterates, and must not grow or allocate state that outlives the call.

## Building blocks

The methods for any `AbstractMILP` are written with a few scalar functions and reductions,
which are public so that a method for a problem type stays consistent with them:

- [`CoolPDLP.dual_update`](@ref), the dual step of one constraint;
- [`CoolPDLP.reduced_cost_rule`](@ref), which maps a [`BoundMultiplier`](@ref) to
  [`CoolPDLP.proj_multiplier`](@ref) or [`CoolPDLP.proj_multiplier_active`](@ref);
- [`CoolPDLP.positive_part`](@ref), [`CoolPDLP.negative_part`](@ref),
  [`CoolPDLP.safeprod_left`](@ref) and [`CoolPDLP.combine`](@ref), for the terms of the dual
  objective and the norm of the bounds;
- [`CoolPDLP.colnorm!!`](@ref) and [`CoolPDLP.colsum!!`](@ref), the reductions per instance;
- [`CoolPDLP.masked_broadcast!`](@ref) and [`CoolPDLP.masked_copyto!`](@ref), which leave the
  inactive instances of a batch unchanged;
- [`CoolPDLP.power_method_norm!`](@ref), to bound the norm of an operator given by its products.

## Checking a problem type

[`CoolPDLP.check_problem_interface`](@ref) verifies the invariants above on random points and
returns a report:

```julia
using Test
report = CoolPDLP.check_problem_interface(p; rng, reference = milp)
@test CoolPDLP.passed(report)
```

Showing the report lists the checks and, for a failed one, what was compared or the error that
was thrown. `reference` is optional: another problem that states the same LP in the same
variables, typically the [`MILP`](@ref) with the explicit matrix. `kkt_type` runs the checks of
the KKT errors in a wider float type.

## Device and compilation

A problem type moves to a GPU like any other structure of arrays: it defines
`Adapt.adapt_structure`, and its methods use operations that the array type supports
(broadcasts, reductions, `mul!`).

Under Reactant, `Reactant.to_rarray` converts the fields of the problem and of the state
(the buffers in `scratch.extra` included), and `solve!` is compiled with both as arguments.
Three properties of traced arrays matter for a problem type:

- tracing the arrays changes the type parameter `T` of the problem to a traced number type, so
  a field declared as `::T` or `::Bool` that should stay a constant of the compiled program
  needs a type parameter of its own (like `c0` in [`MILP`](@ref)), and a flag that selects a
  method is best a type parameter;
- `reshape` and `view` of a traced array do not share its memory, so a method that writes
  through them (to see the primal iterate as a matrix, say) must assign the whole array
  instead, e.g. `copyto!(x, vec(X_new))`;
- the methods must not branch on values of the iterates.

## Example

A linear program in standard form with dense data, solved with matrix-free products:

```julia
using CoolPDLP, LinearAlgebra

struct StandardLP{T, V <: AbstractVector{T}, M <: AbstractMatrix{T}} <: AbstractMILP{T}
    c::V
    A::M
    b::V
end

CoolPDLP.nbvar(p::StandardLP) = length(p.c)
CoolPDLP.nbcons(p::StandardLP) = length(p.b)
CoolPDLP.objective_vector(p::StandardLP) = p.c
CoolPDLP.variable_lower(::StandardLP{T}) where {T} = zero(T)
CoolPDLP.variable_upper(::StandardLP{T}) where {T} = T(Inf)
CoolPDLP.constraint_lower(p::StandardLP) = p.b
CoolPDLP.constraint_upper(p::StandardLP) = p.b
CoolPDLP.mul_A!(out, p::StandardLP, x) = mul!(out, p.A, x)
CoolPDLP.mul_At!(out, p::StandardLP, y) = mul!(out, transpose(p.A), y)
# the variable bounds are numbers, so the zero iterates are allocated like `c` and `b`
CoolPDLP.PrimalDualSolution(p::StandardLP) = PrimalDualSolution(zero(p.c), zero(p.b))

sol, stats = solve(StandardLP(c, A, b), PDLP())
```

Since the constraints are equalities and the variables are only bounded below, the two update
steps can drop their projections:

```julia
function CoolPDLP.primal_update!(xp, x, At_y, τ, p::StandardLP)
    @. xp = max(x - τ * (p.c - At_y), 0)
    return xp
end
function CoolPDLP.dual_update!(y, A_xdiff, σ, p::StandardLP, ::Bool)
    @. y = y + σ * (p.b - A_xdiff)
    return y
end
```

The test file `test/gpu/reactant/flow.jl` of the repository holds a complete example: a
min-cost-flow problem on a batch of cost vectors, whose products are a scatter and a gather
over the arcs and whose preconditioner is in its diagonal steps, solved by a compiled `solve!`.
