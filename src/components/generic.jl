"""
    BatchCompaction

Whether a batch solves its last running instances as a smaller batch: [`NoCompaction`](@ref) (the
default) or [`CompactBatch`](@ref).
"""
abstract type BatchCompaction end

"""
    NoCompaction()

Keep every instance of a batch in the products until the whole batch stops.
"""
struct NoCompaction <: BatchCompaction end

"""
    CompactBatch(; min_batch = 4, max_active_fraction = 0.5)

Once at most `max_active_fraction` of a batch of at least `min_batch` instances is still running,
copy those instances into a smaller batch and go on with it (see [`run_checks!`](@ref)), so that the
terminated instances stop paying for their columns of the products. The smaller batch can be compacted
in turn. A compiled Reactant solve never compacts, since its array sizes are fixed.
"""
Base.@kwdef struct CompactBatch <: BatchCompaction
    "smallest batch that is compacted"
    min_batch::Int = 4
    "largest fraction of the batch still running for which it is compacted"
    max_active_fraction::Float64 = 0.5
end

"""
    GenericParameters

Parameters that shape the solve loop itself rather than the values it computes. Under
Reactant, they are compile-time constants: see the Reactant section of the README.

# Fields

$(TYPEDFIELDS)
"""
@kwdef struct GenericParameters{I <: Number, B, F <: Number, N <: TerminationNorm, R <: BoundMultiplier, C <: BatchCompaction}
    "whether to show a progress bar"
    show_progress::B
    "frequency of restart or termination checks"
    check_every::I
    "whether or not to record error evolution"
    record_error_history::B
    "whether a batch solves its last running instances as a smaller batch, see [`BatchCompaction`](@ref)"
    batch_compaction::C
    "time limit in seconds (`Inf` for none); a Reactant-compiled solve only reads the clock when it is finite"
    time_limit::F
    "norm of the termination check, see [`TerminationNorm`](@ref)"
    termination_norm::N
    "multiplier rule of the termination check, see [`BoundMultiplier`](@ref)"
    bound_multiplier::R
end

function Base.show(io::IO, params::GenericParameters)
    (; show_progress, check_every, record_error_history, batch_compaction, time_limit, termination_norm, bound_multiplier) = params
    return print(io, "GenericParameters: show_progress=$show_progress, check_every=$check_every, record_error_history=$record_error_history, batch_compaction=$batch_compaction, time_limit=$time_limit, termination_norm=$termination_norm, bound_multiplier=$bound_multiplier")
end
