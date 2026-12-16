"""
    PDLP(args...; kwargs...)

Shortcut for [`Algorithm{PDLP}`](@ref).
"""
abstract type PDLP <: AbstractAlgorithmKind end

function (::Type{PDLP})(args...; kwargs...)
    return Algorithm{PDLP}(
        args...;
        kwargs...
    )
end

"""
    PDLPState

# Fields

$(TYPEDFIELDS)
"""
@kwdef mutable struct PDLPState{
        T <: Number,
        V <: AbstractVecOrMat{T},
        SS <: StepSizes,
        Sc <: Scratch,
        It <: IterationCounter,
        RS <: RestartStats,
        CS <: ConvergenceStats,
    } <: AbstractState{T, V}
    "current solution"
    sol::PrimalDualSolution{T, V}
    "solution before the last step, saved by [`save_last!`](@ref) for the restart check"
    sol_last::PrimalDualSolution{T, V}
    "current average solution"
    sol_avg::PrimalDualSolution{T, V}
    "average solution before the last step, saved by [`save_last!`](@ref) for the restart check"
    sol_avg_last::PrimalDualSolution{T, V}
    "solution from last restart"
    sol_restart::PrimalDualSolution{T, V}
    "step sizes"
    step_sizes::SS
    "scratch space"
    scratch::Sc
    "iteration counter"
    iteration::It
    "restart stats"
    restart_stats::RS
    "convergence stats"
    stats::CS
end

nbinstances((; sol)::PDLPState) = nbinstances(sol)
function instance(state::PDLPState, i::Int)
    return PDLPState(
        instance(state.sol, i),
        instance(state.sol_last, i),
        instance(state.sol_avg, i),
        instance(state.sol_avg_last, i),
        instance(state.sol_restart, i),
        instance(state.step_sizes, i),
        instance(state.scratch, i),
        instance(state.iteration, i),
        instance(state.restart_stats, i),
        instance(state.stats, i),
    )
end

function initialize(
        milp::MILP{T},
        sol::PrimalDualSolution{T, V},
        algo::Algorithm{PDLP};
        starting_time::Float64
    ) where {T, V}
    sol_last = zero(sol)
    sol_avg = copy(sol)
    sol_avg_last = zero(sol)
    sol_restart = copy(sol)
    η = batched_expand(sol.x, fixed_stepsize(milp, algo.step_size))
    ω = batched_expand(sol.x, primal_weight_init(milp, algo.step_size))
    step_sizes = StepSizes(; η, ω)
    scratch = Scratch(sol)
    iteration = IterationCounter(sol)
    restart_stats = RestartStats(sol)
    # The error history is seeded with the starting point, and `restart_check!` reads the errors
    # of the restart point without recomputing them, so both must be filled already.
    # Restarts stay in L2 whatever `termination_norm` is: PDLP's decay factors in
    # `should_restart!!` assume it, and the stopping test alone must not change the iterates.
    err_restart = kkt_errors!(KKTErrors(sol), scratch, sol, milp, L2Norm())  # TODO: count this KKT pass
    restart_stats.err_restart = err_restart
    err = kkt_errors!(KKTErrors(sol), scratch, sol, milp, algo.generic.termination_norm)
    stats = ConvergenceStats(err; starting_time)
    state = PDLPState(;
        sol, sol_last, sol_avg, sol_avg_last, sol_restart,
        step_sizes, scratch, iteration, restart_stats, stats
    )
    return state
end

function solve!(
        state::PDLPState,
        milp::MILP,
        algo::Algorithm{PDLP}
    )
    prog = init_progress("PDLP iterations:", algo.generic.show_progress)
    must_terminate = false
    @trace while !must_terminate
        @trace for _ in 1:(algo.generic.check_every - 1)
            step!(state, milp)
            next_progress!(prog, state)
        end
        # the restart check compares with the iterates before the last step, so only that step
        # needs them saved
        save_last!(state)
        step!(state, milp)
        next_progress!(prog, state)
        must_terminate = termination_check!(state, milp, algo)
        @trace if !must_terminate & batched_any(restart_check!(state, milp, algo))
            restart!(state, state.restart_stats.restart, algo)
        end
    end
    finish_progress!(prog)
    return state
end

function step!(
        state::PDLPState{T, V},
        milp::MILP{T},
    ) where {T, V}
    (; sol, step_sizes, scratch) = state
    pdhg_update!(sol, scratch, step_sizes, milp)
    state.stats.kkt_passes += 1
    update_average!(state)
    add_step!(state.iteration)
    return nothing
end

function update_average!(state::PDLPState)
    (; sol, sol_avg, step_sizes, scratch) = state
    (; η, η_sum) = step_sizes
    weight_new = broadcast!!((a, b) -> a / (a + b), scratch.b1, η, η_sum)
    weight_avg = broadcast!!((a, b) -> b / (a + b), scratch.b2, η, η_sum)
    axpby!(weight_new, sol, weight_avg, sol_avg)
    add_stepsize!(step_sizes)
    return nothing
end

"""
    save_last!(state::PDLPState)

Save the current and average iterates of `state` into `sol_last` and `sol_avg_last`, which
[`restart_check!`](@ref) compares with.

Since `step!` updates the iterates in place, this must be called before the last step preceding
a restart check. Calling it before every step instead would copy both iterates each time.
"""
function save_last!(state::PDLPState)
    copy!(state.sol_last, state.sol)
    copy!(state.sol_avg_last, state.sol_avg)
    return nothing
end

"""
    restart_check!(state, milp, algo)

Refresh the restart statistics of `state` and decide which instances should restart.

Pick the better of the current and averaged iterates as the restart candidate, record which one
it was (column by column) in `state.restart_stats.restart_from_avg`, and return the decision of
[`should_restart!!`](@ref), which holds one boolean per column and is what [`restart!`](@ref)
takes. The decision is kept in `state.restart_stats.restart`.
"""
function restart_check!(
        state::PDLPState,
        milp::MILP,
        algo::Algorithm{PDLP}
    )
    (;
        sol, sol_last, sol_avg, sol_avg_last,
        step_sizes, scratch, iteration, restart_stats,
    ) = state
    (; ω) = step_sizes
    (; err_current, err_avg, err_last, err_avg_last, err_restart) = restart_stats

    restart_stats.abs_candidate, abs1, abs2 = best_error!!(
        restart_stats.abs_candidate, err_current, err_avg, scratch, sol, sol_avg, milp, ω,
    )
    restart_stats.restart_from_avg = broadcast!!(
        <=, restart_stats.restart_from_avg, abs2, abs1,
    )
    restart_stats.abs_candidate_last, _, _ = best_error!!(
        restart_stats.abs_candidate_last, err_last, err_avg_last,
        scratch, sol_last, sol_avg_last, milp, ω,
    )

    # `err_restart` stays valid between restarts, only the primal weight `ω` moves
    restart_stats.abs_restart = absolute!!(restart_stats.abs_restart, err_restart, ω)

    restart_stats.restart = should_restart!!(
        restart_stats.restart, restart_stats, iteration, algo.restart,
    )
    return restart_stats.restart
end

"""
    best_error!!(abs_err, err1, err2, scratch, sol1, sol2, milp, ω)

Fill `err1` and `err2` with the KKT errors of `sol1` and `sol2`, then keep the smaller of their absolute errors, column by column, in `abs_err`.

Return `abs_err` together with both absolute errors, which live in the scratch space and stay valid only until the next call.
"""
function best_error!!(
        abs_err::BatchedNumber, err1::KKTErrors, err2::KKTErrors,
        scratch::Scratch, sol1::PrimalDualSolution, sol2::PrimalDualSolution,
        milp::MILP, ω::BatchedNumber,
    )
    # `kkt_errors!` writes into `scratch.b1` and `b2`, so both errors come first
    kkt_errors!(err1, scratch, sol1, milp, L2Norm())
    kkt_errors!(err2, scratch, sol2, milp, L2Norm())
    abs1 = absolute!!(scratch.b1, err1, ω)
    abs2 = absolute!!(scratch.b2, err2, ω)
    return broadcast!!(min, abs_err, abs1, abs2), abs1, abs2
end

"""
    restart!(state, restart, algo)

Restart the PDLP iterations of the columns where `restart` holds, from the candidate selected by
[`restart_check!`](@ref).

The other columns keep their iterates, averages, restart point, step sizes and counters.
"""
function restart!(
        state::PDLPState{T}, restart::BatchedNumber, algo::Algorithm{PDLP}
    ) where {T}
    (;
        sol, sol_avg, sol_restart,
        step_sizes, iteration, scratch, restart_stats,
    ) = state
    (; restart_from_avg, err_restart, err_avg, err_current) = restart_stats

    # identify candidate, column by column: the average where a restarting column selected it
    from_avg(restart, restart_from_avg, avg, current) = ifelse(restart & restart_from_avg, avg, current)
    restart_row, restart_from_avg_row = transpose(restart), transpose(restart_from_avg)
    broadcast!!(from_avg, sol.x, restart_row, restart_from_avg_row, sol_avg.x, sol.x)
    broadcast!!(from_avg, sol.y, restart_row, restart_from_avg_row, sol_avg.y, sol.y)
    # the restart point is the candidate just selected, so its errors are already known
    select_errors!!(err_restart, restart, restart_from_avg, err_avg, err_current)
    # update step sizes (must be done before losing previous restart)
    reset_stepsize!(step_sizes, restart)
    step_sizes.ω = primal_weight_update!!(
        scratch, step_sizes, restart, sol, sol_restart, algo.step_size
    )
    # update solutions
    batched_zero!(sol_avg, restart)
    batched_select!(sol_restart, restart, sol)
    # update counters
    add_restart!(iteration, restart)
    return nothing
end
