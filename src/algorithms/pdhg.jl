"""
    PDHG(args...; kwargs...)

Shortcut for [`Algorithm{PDHG}`](@ref) with some defaults disabled.
"""
abstract type PDHG <: AbstractAlgorithmKind end

function (::Type{PDHG})(args...; kwargs...)
    return Algorithm{PDHG}(
        args...;
        ruiz_iter = 0,
        primal_weight_damping = NaN,
        sufficient_decay = NaN,
        necessary_decay = NaN,
        artificial_decay = NaN,
        kwargs...
    )
end

"""
    PDHGState

# Fields

$(TYPEDFIELDS)
"""
@kwdef mutable struct PDHGState{
        T <: Number, V <: AbstractVecOrMat{T},
        SS <: StepSizes, Sc <: Scratch, CS <: ConvergenceStats,
        IW <: InfeasibilityWorkspace,
    } <: AbstractState{T, V}
    "current solution"
    sol::PrimalDualSolution{T, V}
    "solution before the last step, saved by [`save_last!`](@ref) for the infeasibility check"
    sol_last::PrimalDualSolution{T, V}
    "step sizes"
    step_sizes::SS
    "scratch space"
    scratch::Sc
    "convergence stats"
    stats::CS
    "infeasibility detection buffers"
    infeas::IW
end

nbinstances((; sol)::PDHGState) = nbinstances(sol)
function instance(state::PDHGState, i::Int)
    return PDHGState(
        instance(state.sol, i),
        instance(state.sol_last, i),
        instance(state.step_sizes, i),
        instance(state.scratch, i),
        instance(state.stats, i),
        instance(state.infeas, i),
    )
end

function initialize(
        milp::AbstractMILP{T},
        sol::PrimalDualSolution{T, V},
        algo::Algorithm{PDHG};
        starting_time::Float64
    ) where {T, V}
    η = batched_expand(sol.x, fixed_stepsize(milp, algo.step_size))
    ω = batched_expand(sol.x, one(T))
    step_sizes = StepSizes(; η, ω)
    K = algo.generic.kkt_type
    scratch = Scratch(K, sol, milp)
    # the error history is seeded with the starting point, so its errors must be filled already
    err = KKTErrors(K, sol)
    kkt_errors!(err, scratch, sol, milp, termination_rule(algo)...)
    stats = ConvergenceStats(err; ray = zero(sol), starting_time, extra_products = 2)
    infeas = InfeasibilityWorkspace(sol)
    # only the infeasibility check needs the previous iterate
    sol_last = zero(sol)
    state = PDHGState(; sol, sol_last, step_sizes, scratch, stats, infeas)
    return state
end

function solve!(
        state::PDHGState,
        milp::AbstractMILP,
        algo::Algorithm{PDHG}
    )
    prog = init_progress("PDHG iterations:", algo.generic.show_progress)
    must_terminate = false
    @trace while !must_terminate
        @trace for _ in 1:(algo.generic.check_every - 1)
            step!(state, milp)
            next_progress!(prog, state)
        end
        # the infeasibility check compares with the iterate before the last step, so only that
        # step needs it saved
        save_last!(state, algo.termination.infeasibility_tol)
        step!(state, milp)
        next_progress!(prog, state)
        must_terminate = termination_check!(state, milp, algo)
    end
    export_certificate!(state.stats, state.infeas, milp)
    finish_progress!(prog)
    return state
end

"""
    save_last!(state::PDHGState, infeasibility_tol)

Save the current iterate of `state` into `sol_last`, which [`infeasibility_check!`](@ref)
compares with. Does nothing when the infeasibility detection is disabled.
"""
function save_last!(state::PDHGState, ::Number)
    copy!(state.sol_last, state.sol)
    return nothing
end
save_last!(::PDHGState, ::Nothing) = nothing

"""
    ray_candidates(state)

For PDHG, the candidate directions are the last step and the current iterate itself (the
displacement since the starting point, up to a constant).
"""
ray_candidates(state::PDHGState) = ((state.sol, state.sol_last), (state.sol, nothing))

function step!(
        state::PDHGState{T, V},
        milp::AbstractMILP{T},
    ) where {T, V}
    (; sol, step_sizes, scratch) = state
    pdhg_update!(sol, scratch, step_sizes, milp, active_mask(state.stats))
    state.stats.kkt_passes += 1
    return nothing
end

"""
    dual_update(y, σ, Ax, lc, uc)

Dual PDHG step `y - σ Ax - σ clamp(y / σ - Ax, -uc, -lc)` of one entry, for a constraint
`lc ≤ (A x)ᵢ ≤ uc` with multiplier `y`, dual step size `σ` and `Ax` the entry of
`A * (2xp - x)`. For an equality constraint, this is `y + σ (lc - Ax)`.
"""
@inline dual_update(y, σ, Ax, lc, uc) = y - σ * Ax - σ * clamp(inv(σ) * y - Ax, -uc, -lc)

"""
    pdhg_update!(sol, scratch, step_sizes, milp, active)

Apply one PDHG update to the iterates `sol`, in place, for the instances flagged in `active`
only (see [`active_mask`](@ref)), with primal step `τ = η / ω` and dual step `σ = η ω`:

    xp = clamp.(x - τ * (c - Aᵀ * y), lv, uv)
    yp = y - σ * A * (2xp - x) - σ * clamp.(inv(σ) * y - A * (2xp - x), -uc, -lc)

The method for any [`AbstractMILP`](@ref) calls [`mul_At!`](@ref), [`primal_update!`](@ref),
[`mul_A!`](@ref) and [`dual_update!`](@ref) in turn. A problem type can specialize those, or
this function as a whole, e.g. to fuse a product with the update that follows it. A method may
overwrite every field of `scratch`, and must leave the columns of the inactive instances of
`sol` as they are.

The new primal iterate is formed in scratch space, used for the extrapolation `2xp - x`, then
copied into `x`. Writing it into a second buffer and swapping the two would avoid that copy in
plain Julia, but under Reactant both buffers would be carried through the compiled loop and trade
places at each step, so XLA would copy them in full every time.
"""
function pdhg_update!(
        sol::PrimalDualSolution, scratch::Scratch, step_sizes::StepSizes, milp::AbstractMILP,
        active,
    )
    (; x, y) = sol
    (; η, ω) = step_sizes

    τ = transpose(batched_apply!!(/, scratch.b1, η, ω))
    σ = transpose(batched_apply!!(*, scratch.b2, η, ω))

    At_y = mul_At!(scratch.z, milp, y)
    xp = primal_update!(scratch.x, x, At_y, τ, milp)
    xdiff = @. scratch.z = 2xp - x
    masked_copyto!(x, active, xp)

    A_xdiff = mul_A!(scratch.y, milp, xdiff)
    dual_update!(y, A_xdiff, σ, milp, active)
    return sol
end

"""
    primal_update!(xp, x, At_y, τ, milp)

Write the primal PDHG step from `x` into `xp` and return it:

    xp = clamp.(x - τ * (c - At_y), lv, uv)

where `At_y` holds `Aᵀ * y` and `τ` is the primal step size, a number or a row with one entry
per instance of a batch. `x` and `At_y` must not be modified. A method for a problem type
states the step and the projection onto the variable bounds in its own terms, e.g. with a
diagonal step size.
"""
function primal_update!(xp, x, At_y, τ, milp::AbstractMILP)
    c, lv, uv = objective_vector(milp), variable_lower(milp), variable_upper(milp)
    @. xp = clamp(x - τ * (c - At_y), lv, uv)
    return xp
end

"""
    dual_update!(y, A_xdiff, σ, milp, active)

Apply the dual PDHG step to `y` in place, for the instances flagged in `active` only, and
return it:

    y = y - σ * A_xdiff - σ * clamp.(inv(σ) * y - A_xdiff, -uc, -lc)

where `A_xdiff` holds `A * (2xp - x)` and `σ` is the dual step size, a number or a row with
one entry per instance of a batch. A method for a problem type states the step and the
projection in its own terms: for equality constraints `A * x = b`, the step is
`y + σ * (b - A_xdiff)` with no projection.
"""
function dual_update!(y, A_xdiff, σ, milp::AbstractMILP, active)
    lc, uc = constraint_lower(milp), constraint_upper(milp)
    masked_broadcast!(dual_update, y, active, y, σ, A_xdiff, lc, uc)
    return y
end
