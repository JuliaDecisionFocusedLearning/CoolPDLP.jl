"""
    run_checks!(batch_compaction, state, milp, algo, prog)

Main loop of the solvers: call `check_pass!(state, milp, algo, prog)` until it returns `true`.

With a [`CompactBatch`](@ref), the instances still running are copied into a smaller batch each time few
enough of them are left. Then `state` only receives what a solve reports: its `sol`, its `stats` and the
rays in `infeas`. Its other fields keep their values from the first compaction.
"""
function run_checks!(::BatchCompaction, state::AbstractState, milp::MILP, algo::Algorithm, prog)
    must_terminate = false
    @trace while !must_terminate
        must_terminate = check_pass!(state, milp, algo, prog)
    end
    return nothing
end

function run_checks!(compaction::CompactBatch, state::AbstractState, milp::MILP, algo::Algorithm, prog)
    # the array sizes of a compiled solve are fixed, and a single instance has nothing to compact
    if within_compile() || !isbatched(milp)
        return run_checks!(NoCompaction(), state, milp, algo, prog)
    end
    idx = collect(1:nbinstances(milp))
    sub, sub_milp = state, milp
    must_terminate = false
    while !must_terminate
        must_terminate = check_pass!(sub, sub_milp, algo, prog)
        if !must_terminate && should_compact(compaction, sub.stats.active)
            sub === state || write_back!(state, sub, idx)
            running = findall(Array(sub.stats.active))
            idx = idx[running]
            sub, sub_milp = instance(sub, running), instance(sub_milp, running)
        end
    end
    if sub !== state
        write_back!(state, sub, idx)
        # the status of the smaller batch ignores the instances which terminated before
        (; stats) = state
        any(stats.active) || (stats.termination_status_code = batch_status_code(stats.instance_status_code))
    end
    return nothing
end

"""
    should_compact(compaction, active)

Whether few enough instances of a batch are still running, given the mask `active` of these instances.
"""
function should_compact(compaction::CompactBatch, active::AbstractVector)
    (; min_batch, max_active_fraction) = compaction
    nb = length(active)
    nb >= min_batch || return false
    nactive = count(active)
    return 0 < nactive < nb && nactive <= max_active_fraction * nb
end

"""
    write_back!(state, sub, idx)

Write the solution, the statistics and the best rays of `sub`, a smaller batch made of the instances `idx`
of `state` (see [`instance`](@ref)), back into `state`.
"""
function write_back!(state::AbstractState, sub::AbstractState, idx::AbstractVector{Int})
    write_back!(state.sol, sub.sol, idx)
    write_back!(state.stats, sub.stats, idx)
    write_back!(state.infeas.ray, sub.infeas.ray, idx)
    return nothing
end

function write_back!(sol::PrimalDualSolution, sub::PrimalDualSolution, idx::AbstractVector{Int})
    write_back!(sol.x, sub.x, idx)
    write_back!(sol.y, sub.y, idx)
    return nothing
end

function write_back!(err::KKTErrors, sub::KKTErrors, idx::AbstractVector{Int})
    write_back!(err.primal, sub.primal, idx)
    write_back!(err.primal_scale, sub.primal_scale, idx)
    write_back!(err.dual, sub.dual, idx)
    write_back!(err.dual_scale, sub.dual_scale, idx)
    write_back!(err.gap, sub.gap, idx)
    write_back!(err.gap_scale, sub.gap_scale, idx)
    return nothing
end

function write_back!(stats::ConvergenceStats, sub::ConvergenceStats, idx::AbstractVector{Int})
    # the errors of the other instances have not changed since `stats.err` was last written
    for (passes, sub_err) in sub.error_history
        write_back!(stats.err, sub_err, idx)
        push!(stats.error_history, (passes, copy(stats.err)))
    end
    empty!(sub.error_history)
    write_back!(stats.err, sub.err, idx)
    stats.time_elapsed = sub.time_elapsed
    stats.kkt_passes = sub.kkt_passes
    stats.ray_passes = sub.ray_passes
    stats.extra_products = sub.extra_products
    stats.termination_status_code = sub.termination_status_code
    write_back!(stats.instance_status_code, sub.instance_status_code, idx)
    write_back!(stats.primal_ray_error, sub.primal_ray_error, idx)
    write_back!(stats.dual_ray_error, sub.dual_ray_error, idx)
    write_back!(stats.active, sub.active, idx)
    write_back!(stats.instance_kkt_passes, sub.instance_kkt_passes, idx)
    return nothing
end

function write_back!(dest::AbstractVector, src::AbstractVector, idx::AbstractVector{Int})
    view(dest, idx) .= src
    return nothing
end
function write_back!(dest::AbstractMatrix, src::AbstractMatrix, idx::AbstractVector{Int})
    view(dest, :, idx) .= src
    return nothing
end
