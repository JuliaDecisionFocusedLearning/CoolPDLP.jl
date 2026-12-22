# The functions through which the iterations of HPRLP and HSDPDLP read the problem. They dispatch on
# the problem, so that a structured problem type can later provide its own data and products
# (a matrix-free operator, say). The checks shared with the other algorithms (`kkt_errors!`,
# `infeasibility_check!`) and the setup still read the fields of a `MILP`. The names are kept
# private: a public interface for custom problem types would replace them.

"Objective vector `c`, with one column per instance of a batch."
lp_objective(milp::MILP) = milp.c

"Variable bounds `(lv, uv)`, with one column per instance of a batch."
lp_variable_bounds(milp::MILP) = (milp.lv, milp.uv)

"Constraint bounds `(lc, uc)`, with one column per instance of a batch."
lp_constraint_bounds(milp::MILP) = (milp.lc, milp.uc)

"Product `A * x` into `out`, with the constraint matrix as the iterations see it."
lp_mul_A!(out, milp::MILP, x) = mul!(out, milp.A, x)

"Product `Aᵀ * y` into `out`, the adjoint of [`lp_mul_A!`](@ref)."
lp_mul_At!(out, milp::MILP, y) = mul!(out, milp.At, y)

"""
    lp_operators(milp)

The constraint matrix and its transpose `(A, At)`, as objects that `mul!` multiplies, for an
algorithm that keeps them in its own state (like the embedding of [`HSDPDLP`](@ref)) rather than
reaching them through `milp` at every product.
"""
lp_operators(milp::MILP) = (milp.A, milp.At)
