"""
    current_time()

Return the current host time in seconds, like `Base.time()`.

It is only ever called on the host: inside a Reactant-compiled solve, the clock is read by the
host callback behind [`check_time_limit!`](@ref) instead.
"""
current_time() = time()

"""
    to_nanoseconds(seconds)

Convert a time in seconds to an integer number of nanoseconds, the unit in which
[`ConvergenceStats`](@ref) stores times. A time too long for an `Int64` (292 years), in particular
an infinite one, becomes `typemax(Int64)`.
"""
function to_nanoseconds(seconds::Number)
    ns = 1.0e9 * Float64(seconds)
    return ns < Float64(typemax(Int64)) ? round(Int64, ns) : typemax(Int64)
end

"""
    to_seconds(nanoseconds)

Inverse of [`to_nanoseconds`](@ref). Only call this outside a compilation context.
"""
to_seconds(nanoseconds::Number) = Int64(nanoseconds) / 1.0e9

"""
    check_time_limit!(stats, time_limit)

Update the elapsed time in `stats` and return whether it has reached `time_limit` (in seconds),
which lives in [`GenericParameters`](@ref).

The Reactant extension overlays this, so that inside a compiled solve the clock is read by a host
callback. With an infinite `time_limit`, the compiled program does not read the clock at all, and
the elapsed time keeps its initial value.
"""
function check_time_limit!(stats, time_limit::Number)
    stats.time_elapsed_ns = to_nanoseconds(current_time()) - stats.starting_time_ns
    return stats.time_elapsed_ns >= to_nanoseconds(time_limit)
end

"""
    TerminationParameters

# Fields

$(TYPEDFIELDS)
"""
@kwdef struct TerminationParameters{T <: Number, I <: Number}
    "relative tolerance on the KKT errors to decide termination, see [`termination_margin!!`](@ref)"
    termination_reltol::T
    "absolute tolerance on the KKT errors to decide termination, see [`termination_margin!!`](@ref)"
    termination_abstol::T
    "maximum number of multiplications by both the KKT matrix `K` and its transpose `Kᵀ`"
    max_kkt_passes::I
end

function Base.show(io::IO, params::TerminationParameters)
    (; termination_reltol, termination_abstol, max_kkt_passes) = params
    return print(io, "TerminationParameters: termination_reltol=$termination_reltol, termination_abstol=$termination_abstol, max_kkt_passes=$max_kkt_passes")
end

"""
    excess(e, s, ϵₐ, ϵᵣ)

By how much the error `e` exceeds its tolerance `ϵₐ + ϵᵣ (s - 1)`, where `s` is the scale
stored in [`KKTErrors`](@ref), i.e. one plus the raw norm.
"""
@inline excess(e, s, ϵₐ, ϵᵣ) = e - (ϵₐ + ϵᵣ * (s - one(s)))

"""
    termination_margin!!(dest, err, params)

Compute, column by column into `dest`, by how much the KKT errors `err` exceed their tolerances:
the instance has converged when the result is nonpositive.

With `ϵₐ = termination_abstol` and `ϵᵣ = termination_reltol`, convergence means

    ‖primal residual‖ ≤ ϵₐ + ϵᵣ ‖b‖
    ‖dual residual‖   ≤ ϵₐ + ϵᵣ ‖c‖
    |pobj - dobj|     ≤ ϵₐ + ϵᵣ (|pobj| + |dobj|)

where `b` combines the finite constraint bounds and the norm is `termination_norm` (in [`GenericParameters`](@ref)). Since
the scales stored in [`KKTErrors`](@ref) are `1 + ‖b‖`, `1 + ‖c‖` and `1 + |pobj| + |dobj|`, the
default `ϵₐ = ϵᵣ` is the purely relative criterion `error / scale ≤ ϵᵣ`.
"""
function termination_margin!!(dest::BatchedNumber, err::KKTErrors, params::TerminationParameters)
    (; primal, primal_scale, dual, dual_scale, gap, gap_scale) = err
    (; termination_abstol, termination_reltol) = params
    return broadcast!!(
        dest, primal, primal_scale, dual, dual_scale, gap, gap_scale,
        termination_abstol, termination_reltol,
    ) do p, ps, d, ds, g, gs, ϵₐ, ϵᵣ
        max(excess(p, ps, ϵₐ, ϵᵣ), excess(d, ds, ϵₐ, ϵᵣ), excess(g, gs, ϵₐ, ϵᵣ))
    end
end


"""
    ConvergenceStats

Times are stored as integers, in nanoseconds: Reactant traces them like the other numbers, and
some accelerators (Metal, TPU) cannot hold a `Float64`. The properties `starting_time` and
`time_elapsed` give them in seconds.

# Fields

$(TYPEDFIELDS)
"""
mutable struct ConvergenceStats{T <: BatchedNumber, N <: Number, I <: Number, S <: Number, X}
    "current KKT error"
    err::KKTErrors{T}
    "time at which the algorithm started, in nanoseconds"
    starting_time_ns::N
    "time elapsed since the algorithm started, in nanoseconds"
    time_elapsed_ns::N
    "number of multiplications by both the KKT matrix and its transpose"
    kkt_passes::I
    "integer code of the termination status (should be that of `MOI.OPTIMIZE_NOT_CALLED` until the algorithm actually terminates), read with [`termination_status`](@ref)"
    termination_status_code::S
    "history of KKT errors, indexed by number of KKT passes"
    error_history::Vector{Tuple{I, KKTErrors{T}}}
    "statistics that only the algorithm in use records, or `nothing`"
    algorithm::X
end

function ConvergenceStats(
        err::KKTErrors{T};
        starting_time = current_time(),
        time_elapsed = 0.0,
        kkt_passes::I = 0,
        termination_status_code::S = status_code(MOI.OPTIMIZE_NOT_CALLED),
        error_history = [(kkt_passes, copy(err))],
        algorithm::X = nothing,
    ) where {T, I, S, X}
    return ConvergenceStats(
        err,
        to_nanoseconds(starting_time),
        to_nanoseconds(time_elapsed),
        kkt_passes,
        termination_status_code,
        error_history,
        algorithm,
    )
end

"""
    number_like(old, x)

Convert `x` to the type of `old`, which it is about to replace. The Reactant extension also puts it
on the device of `old`.
"""
number_like(old::Number, x::Number) = convert(typeof(old), x)

function Base.getproperty(stats::ConvergenceStats, name::Symbol)
    if name === :starting_time
        return to_seconds(getfield(stats, :starting_time_ns))
    elseif name === :time_elapsed
        return to_seconds(getfield(stats, :time_elapsed_ns))
    else
        return getfield(stats, name)
    end
end

function Base.setproperty!(stats::ConvergenceStats, name::Symbol, x)
    if name === :starting_time
        return setfield!(stats, :starting_time_ns, number_like(stats.starting_time_ns, to_nanoseconds(x)))
    elseif name === :time_elapsed
        return setfield!(stats, :time_elapsed_ns, number_like(stats.time_elapsed_ns, to_nanoseconds(x)))
    else
        return setfield!(stats, name, convert(fieldtype(typeof(stats), name), x))
    end
end

Base.propertynames(::ConvergenceStats) = (fieldnames(ConvergenceStats)..., :starting_time, :time_elapsed)

"""
    status_code(status)

Return the integer code of a `MOI.TerminationStatusCode`, as stored in the
`termination_status_code` field of [`ConvergenceStats`](@ref).

Unlike the enum itself, this code is an ordinary number, so Reactant can trace it: a compiled
solve can write its own status instead of freezing the trace-time one.
"""
status_code(status::MOI.TerminationStatusCode) = Int32(status)

"""
    termination_status(stats)

Return the termination status of `stats` as a `MOI.TerminationStatusCode`.

Decodes the `termination_status_code` field, which is stored as a plain number so that it
survives a Reactant-compiled solve. Only call this outside a compilation context: mid-trace the
code is a traced number with no value yet.
"""
function termination_status(stats::ConvergenceStats)
    return MOI.TerminationStatusCode(Int32(stats.termination_status_code))
end

function instance(stats::ConvergenceStats, i::Int)
    return ConvergenceStats(
        instance(stats.err, i),
        stats.starting_time_ns,
        stats.time_elapsed_ns,
        stats.kkt_passes,
        stats.termination_status_code,
        [(passes, instance(err, i)) for (passes, err) in stats.error_history],
        instance(stats.algorithm, i),
    )
end

instance(::Nothing, ::Int) = nothing

function Base.show(io::IO, stats::ConvergenceStats)
    (; err, time_elapsed, kkt_passes) = stats
    return print(
        io,
        """Convergence stats with termination status $(termination_status(stats)):
        - $err
        - time elapsed: $time_elapsed seconds
        - KKT passes: $kkt_passes""",
    )
end

"""
    set_termination_status!!(stats, dest, params, is_time_limit)

Decide how the algorithm terminates, using `dest` as scratch space for the margins computed by
[`termination_margin!!`](@ref).

Whether the time limit is reached comes from [`check_time_limit!`](@ref), since the limit lives
in [`GenericParameters`](@ref) and, inside a compiled solve, the clock is read on the host.

Set `stats.termination_status_code` and return whether the algorithm should stop.

The status is selected with nested `ifelse` calls rather than with branches, so that it survives
a Reactant-compiled solve: an assignment inside a `@trace if` only ever contributes its
trace-time value, whereas an `ifelse` over traced conditions is part of the compiled program.
The returned boolean is what the solve loops branch on, since a status code cannot drive traced
control flow.
"""
function set_termination_status!!(
        stats::ConvergenceStats,
        dest::BatchedNumber,
        params::TerminationParameters,
        is_time_limit
    )
    (; err, kkt_passes) = stats
    (; max_kkt_passes) = params
    is_optimal = batched_all(<=(0), termination_margin!!(dest, err, params))
    is_iteration_limit = kkt_passes >= max_kkt_passes
    # nested `ifelse` instead of `if`/`elseif`: it is a plain (traceable) computation, and it
    # states the priority between simultaneous criteria in one place
    stats.termination_status_code = ifelse(
        is_optimal,
        status_code(MOI.OPTIMAL),
        ifelse(
            is_time_limit,
            status_code(MOI.TIME_LIMIT),
            ifelse(
                is_iteration_limit,
                status_code(MOI.ITERATION_LIMIT),
                status_code(MOI.OPTIMIZE_NOT_CALLED),
            ),
        ),
    )
    return is_optimal | is_time_limit | is_iteration_limit
end
