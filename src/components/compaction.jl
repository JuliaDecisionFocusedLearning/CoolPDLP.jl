#=
Batch compaction

A frozen instance of a batch (see `freeze_terminated!`) still pays for its columns of the sparse
products, so once most of a batch has terminated, the slowest instances drag the finished ones
along until the end. With `batch_compaction = CompactBatch()`, the solve loops call
`maybe_compact!` after every check: once few enough instances of a large enough
batch are still running (see `CompactBatch`), the instances still running are copied into a smaller
batch of the same type (`columns`), solved to the end (compacting again if need be), and written
back (`scatter_columns!`).

Each part of the state has its own pair of methods, next to each other below: they list which
fields hold one entry (or one column) per instance and which are shared by the whole batch.

A compiled Reactant solve never compacts, since that would change the shapes of the compiled
program: `maybe_compact!` only acts outside a compilation, on a `Bool` stop flag.
=#

## Arrays and numbers

"""
    columns(x, idx)

Return a copy of `x`, a part of the state of a batch, restricted to the instances `idx`: the
columns `idx` of a matrix and the entries `idx` of a vector of per-instance values. The structs of
the state each have their own method, which copies their per-instance fields this way and keeps
the shared ones.
"""
columns(::Nothing, ::AbstractVector{Int}) = nothing
columns(v::AbstractVector, idx::AbstractVector{Int}) = v[idx]
columns(m::AbstractMatrix, idx::AbstractVector{Int}) = m[:, idx]

"""
    scatter_columns!(dest, src, idx)

Write `src`, built by [`columns`](@ref) from `dest` and since updated, back into the instances
`idx` of `dest`.
"""
scatter_columns!(::Nothing, ::Nothing, ::AbstractVector{Int}) = nothing
function scatter_columns!(dest::AbstractVector, src::AbstractVector, idx::AbstractVector{Int})
    view(dest, idx) .= src
    return dest
end
function scatter_columns!(dest::AbstractMatrix, src::AbstractMatrix, idx::AbstractVector{Int})
    view(dest, :, idx) .= src
    return dest
end

## Components

columns(sol::PrimalDualSolution, idx::AbstractVector{Int}) = PrimalDualSolution(columns(sol.x, idx), columns(sol.y, idx))
function scatter_columns!(dest::PrimalDualSolution, src::PrimalDualSolution, idx::AbstractVector{Int})
    scatter_columns!(dest.x, src.x, idx)
    scatter_columns!(dest.y, src.y, idx)
    return dest
end

columns(err::KKTErrors, idx::AbstractVector{Int}) = KKTErrors(
    columns(err.primal, idx), columns(err.primal_scale, idx),
    columns(err.dual, idx), columns(err.dual_scale, idx),
    columns(err.gap, idx), columns(err.gap_scale, idx),
)
function scatter_columns!(dest::KKTErrors, src::KKTErrors, idx::AbstractVector{Int})
    scatter_columns!(dest.primal, src.primal, idx)
    scatter_columns!(dest.primal_scale, src.primal_scale, idx)
    scatter_columns!(dest.dual, src.dual, idx)
    scatter_columns!(dest.dual_scale, src.dual_scale, idx)
    scatter_columns!(dest.gap, src.gap, idx)
    scatter_columns!(dest.gap_scale, src.gap_scale, idx)
    return dest
end

columns(s::StepSizes, idx::AbstractVector{Int}) = StepSizes(
    columns(s.η, idx), columns(s.η_sum, idx), columns(s.ω, idx), s.norm_A, s.norm_Q,
)
function scatter_columns!(dest::StepSizes, src::StepSizes, idx::AbstractVector{Int})
    scatter_columns!(dest.η, src.η, idx)
    scatter_columns!(dest.η_sum, src.η_sum, idx)
    scatter_columns!(dest.ω, src.ω, idx)
    return dest
end

columns(s::Scratch, idx::AbstractVector{Int}) = Scratch(
    columns(s.x, idx), columns(s.y, idx), columns(s.z, idx), columns(s.b1, idx), columns(s.b2, idx),
)
# the scratch space holds nothing that outlives a step
scatter_columns!(dest::Scratch, ::Scratch, ::AbstractVector{Int}) = dest

columns(ws::InfeasibilityWorkspace, idx::AbstractVector{Int}) = InfeasibilityWorkspace(
    columns(ws.ray, idx), columns(ws.cand, idx),
    columns(ws.e, idx), columns(ws.t1, idx), columns(ws.t2, idx), columns(ws.t3, idx), columns(ws.t4, idx),
)
# the best rays are the only buffers read after a check
function scatter_columns!(dest::InfeasibilityWorkspace, src::InfeasibilityWorkspace, idx::AbstractVector{Int})
    scatter_columns!(dest.ray, src.ray, idx)
    return dest
end

# the counters are shared by the whole batch, so the smaller batch advances the same ones
columns(it::IterationCounter, ::AbstractVector{Int}) = it
scatter_columns!(dest::IterationCounter, ::IterationCounter, ::AbstractVector{Int}) = dest

columns(rs::RestartStats, idx::AbstractVector{Int}) = RestartStats(
    columns(rs.restart_from_avg, idx),
    columns(rs.err_current, idx), columns(rs.err_avg, idx), columns(rs.err_last, idx),
    columns(rs.err_avg_last, idx), columns(rs.err_restart, idx),
    columns(rs.abs_candidate, idx), columns(rs.abs_candidate_last, idx), columns(rs.abs_restart, idx),
)
function scatter_columns!(dest::RestartStats, src::RestartStats, idx::AbstractVector{Int})
    scatter_columns!(dest.restart_from_avg, src.restart_from_avg, idx)
    scatter_columns!(dest.err_current, src.err_current, idx)
    scatter_columns!(dest.err_avg, src.err_avg, idx)
    scatter_columns!(dest.err_last, src.err_last, idx)
    scatter_columns!(dest.err_avg_last, src.err_avg_last, idx)
    scatter_columns!(dest.err_restart, src.err_restart, idx)
    scatter_columns!(dest.abs_candidate, src.abs_candidate, idx)
    scatter_columns!(dest.abs_candidate_last, src.abs_candidate_last, idx)
    scatter_columns!(dest.abs_restart, src.abs_restart, idx)
    return dest
end

columns(h::HalpernStats, idx::AbstractVector{Int}) = HalpernStats(
    columns(h.inner, idx), h.total, columns(h.restarts, idx),
    columns(h.fpe, idx), columns(h.fpe_initial, idx), columns(h.fpe_last, idx),
    columns(h.fpe_pending, idx), columns(h.restart, idx),
    columns(h.pid_error_sum, idx), columns(h.pid_last_error, idx), columns(h.pid_error, idx),
    columns(h.best_ω, idx), columns(h.best_gap, idx),
)
function scatter_columns!(dest::HalpernStats, src::HalpernStats, idx::AbstractVector{Int})
    dest.total = src.total
    scatter_columns!(dest.inner, src.inner, idx)
    scatter_columns!(dest.restarts, src.restarts, idx)
    scatter_columns!(dest.fpe, src.fpe, idx)
    scatter_columns!(dest.fpe_initial, src.fpe_initial, idx)
    scatter_columns!(dest.fpe_last, src.fpe_last, idx)
    scatter_columns!(dest.fpe_pending, src.fpe_pending, idx)
    scatter_columns!(dest.restart, src.restart, idx)
    scatter_columns!(dest.pid_error_sum, src.pid_error_sum, idx)
    scatter_columns!(dest.pid_last_error, src.pid_last_error, idx)
    scatter_columns!(dest.pid_error, src.pid_error, idx)
    scatter_columns!(dest.best_ω, src.best_ω, idx)
    scatter_columns!(dest.best_gap, src.best_gap, idx)
    return dest
end

# The clock and the counters are shared by the whole batch. The error history of the sub-batch
# starts empty: `scatter_columns!` completes each of its entries with the errors of the other
# instances, which have not changed since the last entry of `dest`.
function columns(stats::ConvergenceStats, idx::AbstractVector{Int})
    return ConvergenceStats(
        columns(stats.err, idx);
        ray = columns(stats.ray, idx),
        stats.starting_time,
        stats.time_elapsed,
        stats.kkt_passes,
        stats.ray_passes,
        stats.termination_status_code,
        instance_status_code = columns(stats.instance_status_code, idx),
        primal_ray_error = columns(stats.primal_ray_error, idx),
        dual_ray_error = columns(stats.dual_ray_error, idx),
        error_history = similar(stats.error_history, 0),
        active = columns(stats.active, idx),
        instance_kkt_passes = columns(stats.instance_kkt_passes, idx),
        stats.extra_products,
        algorithm = columns(stats.algorithm, idx),
    )
end
function scatter_columns!(dest::ConvergenceStats, src::ConvergenceStats, idx::AbstractVector{Int})
    for (passes, err) in src.error_history
        push!(dest.error_history, (passes, scatter_columns!(copy(last(dest.error_history)[2]), err, idx)))
    end
    scatter_columns!(dest.err, src.err, idx)
    dest.time_elapsed = src.time_elapsed
    dest.kkt_passes = src.kkt_passes
    dest.ray_passes = src.ray_passes
    dest.extra_products = src.extra_products
    dest.termination_status_code = src.termination_status_code
    scatter_columns!(dest.instance_status_code, src.instance_status_code, idx)
    scatter_columns!(dest.primal_ray_error, src.primal_ray_error, idx)
    scatter_columns!(dest.dual_ray_error, src.dual_ray_error, idx)
    scatter_columns!(dest.ray, src.ray, idx)
    scatter_columns!(dest.active, src.active, idx)
    scatter_columns!(dest.instance_kkt_passes, src.instance_kkt_passes, idx)
    scatter_columns!(dest.algorithm, src.algorithm, idx)
    return dest
end

## States

columns(s::PDHGState, idx::AbstractVector{Int}) = PDHGState(
    columns(s.sol, idx), columns(s.sol_last, idx), columns(s.step_sizes, idx),
    columns(s.scratch, idx), columns(s.stats, idx), columns(s.infeas, idx),
)
function scatter_columns!(dest::PDHGState, src::PDHGState, idx::AbstractVector{Int})
    scatter_columns!(dest.sol, src.sol, idx)
    scatter_columns!(dest.sol_last, src.sol_last, idx)
    scatter_columns!(dest.step_sizes, src.step_sizes, idx)
    scatter_columns!(dest.stats, src.stats, idx)
    scatter_columns!(dest.infeas, src.infeas, idx)
    return dest
end

columns(s::PDLPState, idx::AbstractVector{Int}) = PDLPState(
    columns(s.sol, idx), columns(s.sol_last, idx), columns(s.sol_avg, idx),
    columns(s.sol_avg_last, idx), columns(s.sol_restart, idx), columns(s.step_sizes, idx),
    columns(s.scratch, idx), columns(s.iteration, idx), columns(s.restart_stats, idx),
    columns(s.stats, idx), columns(s.infeas, idx),
)
function scatter_columns!(dest::PDLPState, src::PDLPState, idx::AbstractVector{Int})
    scatter_columns!(dest.sol, src.sol, idx)
    scatter_columns!(dest.sol_last, src.sol_last, idx)
    scatter_columns!(dest.sol_avg, src.sol_avg, idx)
    scatter_columns!(dest.sol_avg_last, src.sol_avg_last, idx)
    scatter_columns!(dest.sol_restart, src.sol_restart, idx)
    scatter_columns!(dest.step_sizes, src.step_sizes, idx)
    scatter_columns!(dest.iteration, src.iteration, idx)
    scatter_columns!(dest.restart_stats, src.restart_stats, idx)
    scatter_columns!(dest.stats, src.stats, idx)
    scatter_columns!(dest.infeas, src.infeas, idx)
    return dest
end

columns(s::HPDLPState, idx::AbstractVector{Int}) = HPDLPState(
    columns(s.sol, idx), columns(s.z, idx), columns(s.z_anchor, idx), columns(s.step_sizes, idx),
    columns(s.scratch, idx), columns(s.halpern, idx), columns(s.stats, idx), columns(s.infeas, idx),
)
function scatter_columns!(dest::HPDLPState, src::HPDLPState, idx::AbstractVector{Int})
    scatter_columns!(dest.sol, src.sol, idx)
    scatter_columns!(dest.z, src.z, idx)
    scatter_columns!(dest.z_anchor, src.z_anchor, idx)
    scatter_columns!(dest.step_sizes, src.step_sizes, idx)
    scatter_columns!(dest.halpern, src.halpern, idx)
    scatter_columns!(dest.stats, src.stats, idx)
    scatter_columns!(dest.infeas, src.infeas, idx)
    return dest
end

columns(s::HPRLPState, idx::AbstractVector{Int}) = HPRLPState(
    columns(s.sol, idx), columns(s.z, idx), columns(s.z_anchor, idx), columns(s.z_bar, idx),
    columns(s.step_sizes, idx), columns(s.λ, idx), columns(s.best_σ, idx), columns(s.best_fpe, idx),
    columns(s.t1, idx), columns(s.t2, idx), columns(s.scratch, idx), columns(s.halpern, idx),
    columns(s.stats, idx), columns(s.infeas, idx),
)
function scatter_columns!(dest::HPRLPState, src::HPRLPState, idx::AbstractVector{Int})
    scatter_columns!(dest.sol, src.sol, idx)
    scatter_columns!(dest.z, src.z, idx)
    scatter_columns!(dest.z_anchor, src.z_anchor, idx)
    scatter_columns!(dest.z_bar, src.z_bar, idx)
    scatter_columns!(dest.step_sizes, src.step_sizes, idx)
    scatter_columns!(dest.λ, src.λ, idx)
    scatter_columns!(dest.best_σ, src.best_σ, idx)
    scatter_columns!(dest.best_fpe, src.best_fpe, idx)
    scatter_columns!(dest.halpern, src.halpern, idx)
    scatter_columns!(dest.stats, src.stats, idx)
    scatter_columns!(dest.infeas, src.infeas, idx)
    return dest
end

## Problem

"""
    columns(milp::MILP, idx)

Restrict a batched `milp` to the instances `idx`, keeping the shared data (`A`, `Q`, the
preconditioner, the bounds common to all instances) as is. A vector of `c`, `lv`, `uv`, `lc` or
`uc` is shared by all the instances and a matrix has one column per instance, whatever their
sizes; `bound_scale` and `obj_scale` are numbers when shared and vectors otherwise.
"""
function columns(milp::MILP, idx::AbstractVector{Int})
    return MILP(;
        c = milp_columns(milp.c, idx),
        c0 = milp.c0,
        lv = milp_columns(milp.lv, idx),
        uv = milp_columns(milp.uv, idx),
        A = milp.A,
        At = milp.At,
        Q = columns_quadratic(milp.Q, idx),
        lc = milp_columns(milp.lc, idx),
        uc = milp_columns(milp.uc, idx),
        D1 = milp.D1,
        D2 = milp.D2,
        bound_scale = milp_scale_columns(milp.bound_scale, idx),
        obj_scale = milp_scale_columns(milp.obj_scale, idx),
        int_var = milp.int_var,
        var_names = milp.var_names,
        con_names = milp.con_names,
        dataset = milp.dataset,
        name = milp.name,
        path = milp.path
    )
end

# a data vector of a `MILP` is shared by all the instances, a matrix has one column per instance
milp_columns(x::AbstractVector, ::AbstractVector{Int}) = x
milp_columns(x::AbstractMatrix, idx::AbstractVector{Int}) = columns(x, idx)

# `bound_scale` and `obj_scale` hold one number per instance, when they are vectors
milp_scale_columns(x::Number, ::AbstractVector{Int}) = x
milp_scale_columns(x::AbstractVector, idx::AbstractVector{Int}) = columns(x, idx)

columns_quadratic(Q::AbstractMatrix, ::AbstractVector{Int}) = Q
columns_quadratic(S::BatchScaledMatrix, idx::AbstractVector{Int}) = BatchScaledMatrix(S.Q, milp_scale_columns(S.scale, idx))

## Solve loop

"""
    batch_status_code(codes)

Status of a batch whose instances have all terminated with the status codes `codes`:
`MOI.OPTIMAL` if they are all optimal, otherwise `MOI.INFEASIBLE` if any of them is primal
infeasible, otherwise `MOI.DUAL_INFEASIBLE` (see [`set_termination_status!!`](@ref)).
"""
function batch_status_code(codes)
    optimal = status_code(MOI.OPTIMAL)
    infeasible = status_code(MOI.INFEASIBLE)
    all_optimal = batched_all(==(optimal), codes)
    any_infeasible = !batched_all(!=(infeasible), codes)
    return ifelse(all_optimal, optimal, ifelse(any_infeasible, infeasible, status_code(MOI.DUAL_INFEASIBLE)))
end

"""
    maybe_compact!(state, milp, algo, prog, must_terminate)

Called by the solve loops after every check. With `batch_compaction = CompactBatch()`, when few
enough instances of a large enough batch are still running (see [`CompactBatch`](@ref)), solve the
instances still running as a smaller batch, write them back into `state` and return `true`;
otherwise return `must_terminate`.

A compiled Reactant solve, whose stop flag is traced, never compacts.
"""
function maybe_compact!(state::AbstractState, milp::MILP, algo::Algorithm, prog, must_terminate)
    return maybe_compact!(algo.generic.batch_compaction, state, milp, algo, prog, must_terminate)
end
maybe_compact!(::NoCompaction, ::AbstractState, ::MILP, ::Algorithm, prog, must_terminate) = must_terminate
# under Reactant, `must_terminate` is a traced `Bool` rather than a `Bool`: a compiled solve
# never compacts, since its batch size is fixed when it is compiled
maybe_compact!(::CompactBatch, ::AbstractState, ::MILP, ::Algorithm, prog, must_terminate) = must_terminate
function maybe_compact!(compaction::CompactBatch, state::AbstractState, milp::MILP, algo::Algorithm, prog, must_terminate::Bool)
    (must_terminate || within_compile()) && return must_terminate
    return compact_and_finish!(compaction, state, state.stats.active, milp, algo, prog)
end

# without batching, there is nothing to compact
compact_and_finish!(::CompactBatch, ::AbstractState, ::Nothing, ::MILP, ::Algorithm, prog) = false
function compact_and_finish!(compaction::CompactBatch, state::AbstractState, active::AbstractVector, milp::MILP, algo::Algorithm, prog)
    (; min_batch, max_active_fraction) = compaction
    nb = length(active)
    idx = findall(active)
    nactive = length(idx)
    (nb >= min_batch && nactive <= max_active_fraction * nb && nactive > 0) || return false
    sub = columns(state, idx)
    sub_milp = columns(milp, idx)
    must_terminate = false
    while !must_terminate
        must_terminate = check_pass!(sub, sub_milp, algo, prog)
        must_terminate = maybe_compact!(sub, sub_milp, algo, prog, must_terminate)
    end
    scatter_columns!(state, sub, idx)
    # the status of the sub-batch ignores the instances frozen before the compaction
    stats = state.stats
    running = status_code(MOI.OPTIMIZE_NOT_CALLED)
    if batched_all(!=(running), stats.instance_status_code)
        stats.termination_status_code = batch_status_code(stats.instance_status_code)
    end
    return true
end
