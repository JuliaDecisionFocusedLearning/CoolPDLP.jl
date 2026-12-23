"""
    RestartParameters

# Fields

$(TYPEDFIELDS)
"""
@kwdef struct RestartParameters{T <: Number}
    "restart criterion: sufficient decay in normalized duality gap"
    sufficient_decay::T
    "restart criterion: necessary decay"
    necessary_decay::T
    "restart criterion: long inner loop"
    artificial_decay::T
end

function Base.show(io::IO, params::RestartParameters)
    (; sufficient_decay, necessary_decay, artificial_decay) = params
    return print(io, "RestartParameters: sufficient_decay=$sufficient_decay, necessary_decay=$necessary_decay, artificial_decay=$artificial_decay")
end

"""
    RestartStats

# Fields

$(TYPEDFIELDS)
"""
mutable struct RestartStats{T <: BatchedNumber, B <: BatchedNumber}
    "whether to restart, column by column"
    restart::B
    "whether the restart candidate is the average solution rather than the current one, column by column"
    restart_from_avg::B
    "KKT errors of the current solution"
    err_current::KKTErrors{T}
    "KKT errors of the current average solution"
    err_avg::KKTErrors{T}
    "KKT errors of the last solution"
    err_last::KKTErrors{T}
    "KKT errors of the last average solution"
    err_avg_last::KKTErrors{T}
    "KKT errors of the solution at the last restart"
    err_restart::KKTErrors{T}
    "absolute error of the restart candidate"
    abs_candidate::T
    "absolute error of the previous restart candidate"
    abs_candidate_last::T
    "absolute error at the last restart"
    abs_restart::T
end

function RestartStats(sol::PrimalDualSolution{T}) where {T}
    nan() = batched_expand(sol.x, convert(T, NaN))
    return RestartStats(
        batched_expand(sol.x, false),
        batched_expand(sol.x, false),
        KKTErrors(sol), KKTErrors(sol), KKTErrors(sol), KKTErrors(sol), KKTErrors(sol),
        nan(), nan(), nan(),
    )
end

instance(stats::RestartStats, i::Int) = RestartStats(
    instance_num(stats.restart, i),
    instance_num(stats.restart_from_avg, i),
    instance(stats.err_current, i),
    instance(stats.err_avg, i),
    instance(stats.err_last, i),
    instance(stats.err_avg_last, i),
    instance(stats.err_restart, i),
    instance_num(stats.abs_candidate, i),
    instance_num(stats.abs_candidate_last, i),
    instance_num(stats.abs_restart, i),
)

"""
    should_restart!!(dest, stats, iteration, params)

Decide whether to restart, column by column, into `dest`.

Each instance restarts when its own absolute KKT errors meet one of the three usual criteria: sufficient decay, necessary decay without local progress, or a long inner loop, counted in steps since the last restart of that instance. No criterion reads another column, so an instance restarts at the same checks whatever batch it belongs to.
"""
function should_restart!!(
        dest::BatchedNumber, stats::RestartStats, iteration::IterationCounter,
        params::RestartParameters,
    )
    (; abs_candidate, abs_candidate_last, abs_restart) = stats
    (; sufficient_decay, necessary_decay, artificial_decay) = params
    (; last_restart, total) = iteration

    return broadcast!!(
        dest, abs_candidate, abs_candidate_last, abs_restart, last_restart
    ) do candidate, candidate_last, restart, last_restart
        sufficient = candidate <= sufficient_decay * restart
        necessary = candidate <= necessary_decay * restart
        no_local_progress = candidate > candidate_last
        long_inner_loop = total - last_restart >= artificial_decay * total
        sufficient | (necessary & no_local_progress) | long_inner_loop
    end
end
