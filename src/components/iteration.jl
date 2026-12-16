"""
    IterationCounter

Counts of the steps and restarts of PDLP.

The inner iteration count of an instance, its number of steps since its last restart, is `total - last_restart`. Keeping the step of the last restart instead of that count means that a step updates nothing per instance.

# Fields

$(TYPEDFIELDS)
"""
mutable struct IterationCounter{I <: Number, B <: BatchedNumber}
    "number of restarts, column by column"
    outer::B
    "value of `total` at the last restart, column by column"
    last_restart::B
    "number of steps, which every instance of the batch takes together"
    total::I
end

function IterationCounter(sol::PrimalDualSolution)
    return IterationCounter(batched_expand(sol.x, 0), batched_expand(sol.x, 0), 0)
end

instance(iteration::IterationCounter, i::Int) = IterationCounter(
    instance_num(iteration.outer, i),
    instance_num(iteration.last_restart, i),
    iteration.total,
)

function add_step!(iteration::IterationCounter)
    iteration.total += 1
    return nothing
end

"""
    add_restart!(iteration, restart)

Count a restart at the current step for the columns where `restart` holds.
"""
function add_restart!(iteration::IterationCounter, restart::BatchedNumber)
    (; outer, last_restart, total) = iteration
    iteration.outer = broadcast!!((r, o) -> ifelse(r, o + one(o), o), outer, restart, outer)
    iteration.last_restart = broadcast!!(ifelse, last_restart, restart, total, last_restart)
    return nothing
end
