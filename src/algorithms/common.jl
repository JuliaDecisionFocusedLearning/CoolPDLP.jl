"""
    AbstractAlgorithmKind

Supertype of the tags `A` in [`Algorithm{A}`](@ref), one per algorithm.

A new algorithm is an abstract subtype `A` of `AbstractAlgorithmKind`, which may add a method to [`specific_parameters`](@ref). Solving with it requires methods of `initialize` and `solve!` for `Algorithm{A}`, returning and updating a subtype of `AbstractState` with methods of `instance` and `nbinstances`.
"""
abstract type AbstractAlgorithmKind end

"""
    Algorithm{A <: AbstractAlgorithmKind}

# Fields

$(TYPEDFIELDS)
"""
struct Algorithm{
        A <: AbstractAlgorithmKind,
        C <: ConversionParameters,
        P <: PreconditioningParameters,
        S <: StepSizeParameters,
        R <: RestartParameters,
        G <: GenericParameters,
        T <: TerminationParameters,
        X,
    }
    conversion::C
    preconditioning::P
    step_size::S
    restart::R
    generic::G
    termination::T
    "parameters that only algorithm `A` reads, built by [`specific_parameters`](@ref)"
    specific::X

    function Algorithm{A}(
            conversion::C,
            preconditioning::P,
            step_size::S,
            restart::R,
            generic::G,
            termination::T,
            specific::X,
        ) where {A <: AbstractAlgorithmKind, C, P, S, R, G, T, X}
        return new{A, C, P, S, R, G, T, X}(
            conversion,
            preconditioning,
            step_size,
            restart,
            generic,
            termination,
            specific,
        )
    end
end

"""
    NoParameters

Placeholder for the specific parameters of an algorithm that has none.
"""
struct NoParameters end

"""
    specific_parameters(::Type{A}, ::Type{T}; kwargs...)

Build the parameters that only algorithm `A` reads, in float type `T`, from the keyword arguments of [`Algorithm`](@ref) that the common parameters do not take.

Algorithms without such parameters fall back on [`NoParameters`](@ref) and reject any extra keyword argument.
"""
specific_parameters(::Type{<:AbstractAlgorithmKind}, ::Type) = NoParameters()

"""
    Algorithm{A}(
        # conversion
        _T::Type{T} = Float64,
        ::Type{Ti} = Int,
        ::Type{M} = SparseMatrixCSC;
        backend::B = CPU(),
        # preconditioning
        chambolle_pock_alpha = 1.0,
        ruiz_iter = 10,
        geometric_mean_iter = 0,
        curtis_reid_iter = 0,
        bound_objective_rescaling = false,
        # step sizes
        invnorm_scaling = 0.9,
        primal_weight_damping = 0.5,
        zero_tol = 1.0e-8,
        spectral_norm_tol = 1.0e-3,
        spectral_norm_maxiter = 1000,
        # restart
        sufficient_decay = 0.2,
        necessary_decay = 0.8,
        artificial_decay = 0.36,
        restart_batch_aggregation = batched_mean,
        # generic
        show_progress = false,
        check_every = 100,
        record_error_history = true,
        batch_compaction = false,
        # termination
        termination_reltol = 1.0e-4,
        termination_abstol = termination_reltol,
        termination_norm = L2Norm(),
        bound_multiplier = FiniteBounds(),
        max_kkt_passes = 10^5,
        time_limit = Inf,
        infeasibility_tol = DEFAULT_INFEASIBILITY_TOL,
        # specific to algorithm `A`, see `specific_parameters`
        kwargs...
    )

Constructor for algorithm configs.

The algorithm stops when, for every instance, the KKT errors meet
`error ≤ termination_abstol + termination_reltol * scale` (see
[`termination_margin!!`](@ref)), with the residuals measured in the norm `termination_norm`
(a [`TerminationNorm`](@ref)) and the bound multipliers given by `bound_multiplier` (a
[`BoundMultiplier`](@ref)). The default `termination_abstol = termination_reltol`
is the purely relative criterion `error / (1 + scale) ≤ termination_reltol`.

With `infeasibility_tol` (default `1e-8`), PDHG and PDLP look for infeasibility
certificates at every termination check, and stop with `MOI.INFEASIBLE` or
`MOI.DUAL_INFEASIBLE` once a ray's error is below it (see [`infeasibility_check!`](@ref)). These
checks cost two KKT passes each, which do not count towards `max_kkt_passes`.
`infeasibility_tol = nothing` removes the detection altogether.

The preconditioning stages and the bound and objective rescaling are described on the math page
of the documentation.

With `batch_compaction`, a batch on the host (CPU arrays, not a compiled Reactant solve) of at
least four instances solves the instances still running as a smaller batch once at least half of
it has terminated, so that the frozen instances stop paying for their columns of the products
(see [`maybe_compact!`](@ref)).
"""
function Algorithm{A}(
        # conversion
        _T::Type{T} = Float64,
        ::Type{Ti} = Int,
        ::Type{M} = SparseMatrixCSC;
        backend::B = CPU(),
        # preconditioning
        chambolle_pock_alpha = 1.0,
        ruiz_iter = 10,
        geometric_mean_iter = 0,
        curtis_reid_iter = 0,
        bound_objective_rescaling = false,
        # step sizes
        invnorm_scaling = 0.9,
        primal_weight_damping = 0.5,
        zero_tol = 1.0e-8,
        spectral_norm_tol = 1.0e-3,
        spectral_norm_maxiter = 1000,
        # restart
        sufficient_decay = 0.2,
        necessary_decay = 0.8,
        artificial_decay = 0.36,
        restart_batch_aggregation = batched_mean,
        # generic
        show_progress = false,
        check_every = 100,
        record_error_history = true,
        batch_compaction = false,
        # termination
        termination_reltol = 1.0e-4,
        termination_abstol = termination_reltol,
        termination_norm = L2Norm(),
        bound_multiplier = FiniteBounds(),
        max_kkt_passes = 10^5,
        time_limit = Inf,
        infeasibility_tol = DEFAULT_INFEASIBILITY_TOL,
        kwargs...
    ) where {A <: AbstractAlgorithmKind, T, Ti, M, B}

    conversion = ConversionParameters(
        T, Ti, M; backend,
    )
    preconditioning = PreconditioningParameters(;
        chambolle_pock_alpha = _T(chambolle_pock_alpha),
        ruiz_iter,
        geometric_mean_iter,
        curtis_reid_iter,
        bound_objective_rescaling,
    )
    step_size = StepSizeParameters(;
        invnorm_scaling = _T(invnorm_scaling),
        primal_weight_damping = _T(primal_weight_damping),
        zero_tol = _T(zero_tol),
        spectral_norm_tol = _T(spectral_norm_tol),
        spectral_norm_maxiter,
    )
    restart = RestartParameters(;
        sufficient_decay = _T(sufficient_decay),
        necessary_decay = _T(necessary_decay),
        artificial_decay = _T(artificial_decay),
        batch_aggregation = restart_batch_aggregation,
    )
    generic = GenericParameters(;
        show_progress,
        check_every,
        record_error_history,
        batch_compaction = Bool(batch_compaction),
        time_limit,
        termination_norm,
        bound_multiplier,
    )
    termination = TerminationParameters(;
        termination_reltol = _T(termination_reltol),
        termination_abstol = _T(termination_abstol),
        max_kkt_passes,
        infeasibility_tol = convert_tol(_T, infeasibility_tol),
    )

    specific = specific_parameters(A, _T; kwargs...)

    return Algorithm{A}(
        conversion,
        preconditioning,
        step_size,
        restart,
        generic,
        termination,
        specific,
    )
end

function Base.show(io::IO, algo::Algorithm{A}) where {A}
    (; conversion, preconditioning, step_size, restart, generic, termination, specific) = algo
    return print(
        io, """
        $(nameof(A)) algorithm:
        - $conversion
        - $preconditioning
        - $step_size
        - $restart
        - $generic
        - $termination
        - $specific"""
    )
end

abstract type AbstractState{T, V} end

function prog_showvalues(state::AbstractState)
    err = state.stats.err
    (; primal, primal_scale, dual, dual_scale, gap, gap_scale) = err
    rel_primal = primal ./ primal_scale
    rel_dual = dual ./ dual_scale
    rel_gap = gap ./ gap_scale
    return (
        ("primal", progress_value(rel_primal)),
        ("dual", progress_value(rel_dual)),
        ("gap", progress_value(rel_gap)),
    )
end

"""
    progress_value(rel)

Format a relative error for the progress display: the value itself for a single instance, the maximum and mean over the instances for a batch.

The two summaries are printed in fixed width so that they line up across the progress rows.
"""
progress_value(rel::Number) = rel
function progress_value(rel::AbstractVector)
    return "max $(format_error(maximum(rel))), mean $(format_error(batched_mean(rel)))"
end

"""
    preprocess(milp_init, sol_init, algo)

Apply preconditioning, type conversion and device transfer to `milp_init` and `sol_init` for the algorithm defined by `algo`.

Return a tuple `(milp, sol)`.
"""
@stable default_union_limit = 2 function preprocess(
        milp_init_cpu::MILP,
        sol_init_cpu::PrimalDualSolution,
        algo::Algorithm,
    )
    # on CPU
    prec = pdlp_preconditioner(milp_init_cpu, algo.preconditioning)
    milp_cpu = precondition(milp_init_cpu, prec)
    sol_cpu = precondition(sol_init_cpu, prec)
    # per-instance factors turn shared variable bounds into batched ones, hence a small union
    if algo.preconditioning.bound_objective_rescaling
        β, γ = bound_objective_factors(milp_cpu)
        milp_cpu = rescale_bounds_objective(milp_cpu, β, γ)
        sol_cpu = rescale_bounds_objective(sol_cpu, β, γ)
    end

    # moving to GPU
    milp = perform_conversion(milp_cpu, algo.conversion)
    sol = perform_conversion(sol_cpu, algo.conversion)

    return milp, sol
end

"""
    initialize(milp, sol, algo)

Initialize the appropriate state for solving `milp` starting from `sol` with the algorithm defined by `algo`.
"""
function initialize end

"""
    supports_quadratic(algo)

Whether `algo` solves quadratic programs, `false` unless its algorithm declares otherwise.
[`solve`](@ref) throws an `ArgumentError` on a quadratic program otherwise.
"""
supports_quadratic(::Algorithm) = false
supports_quadratic(::Algorithm{PDHG}) = true
supports_quadratic(::Algorithm{PDLP}) = true
supports_quadratic(::Algorithm{HPDLP}) = true

function check_supports_quadratic(milp::MILP, algo::Algorithm{A}) where {A}
    isquadratic(milp.Q) && !supports_quadratic(algo) &&
        throw(ArgumentError("$(nameof(A)) only solves linear programs"))
    return nothing
end

"""
    solve(milp, sol, algo)
    solve(milp, algo)

Solve the continuous relaxation of `milp` starting from solution `sol` using the algorithm defined by `algo`.

Return a couple `(sol, stats)` where `sol` is the last solution and `stats` contains convergence information.
"""
function solve(
        milp_init_cpu::MILP,
        sol_init_cpu::PrimalDualSolution,
        algo::Algorithm
    )
    check_supports_quadratic(milp_init_cpu, algo)
    starting_time = current_time()
    milp, sol = preprocess(milp_init_cpu, sol_init_cpu, algo)
    state = initialize(milp, sol, algo; starting_time)
    # with a quadratic objective, the box-constrained optimum cannot be read off the data
    trivial_solve = (
        try_solve_crossed_bounds!(state, milp_init_cpu) ||
            (!isquadratic(milp.Q) && nbcons(milp) == 0 && try_solve_noconstraints!(state, milp, algo))
    )
    if !trivial_solve
        solve!(state, milp, algo)
    end
    return get_solution(state, milp), state.stats
end

"""
    convert_tol(T, tol)

Convert an optional tolerance to `T`, keeping `nothing` as is.
"""
convert_tol(::Type{T}, tol::Number) where {T} = convert(T, tol)
convert_tol(::Type, ::Nothing) = nothing

function try_solve_noconstraints!(state::AbstractState, milp::MILP, algo::Algorithm)
    (; c, lv, uv) = milp
    (; sol) = state
    # with no constraint rows, the box-constrained optimum can be read off `c` and the
    # bounds directly, as long as the box is feasible and bounded in the direction `c`
    # pushes towards (otherwise fall through to the general loop: crossed bounds have already
    # been reported by `try_solve_crossed_bounds!`, and an unbounded direction is certified by
    # the infeasibility detection)
    box_feasible = all(lv .<= uv)
    bounded_below = !any(@. (c > 0) & isinf(lv))
    bounded_above = !any(@. (c < 0) & isinf(uv))
    if box_feasible && bounded_below && bounded_above
        @. sol.x = ifelse(c > 0, lv, ifelse(c < 0, uv, clamp(zero(eltype(lv)), lv, uv)))
        kkt_errors!(state.stats.err, state.scratch, sol, milp, termination_rule(algo)...)
        state.stats.time_elapsed = current_time() - state.stats.starting_time
        state.stats.termination_status_code = status_code(MOI.OPTIMAL)
        state.stats.instance_status_code = batched_fill(
            state.stats.instance_status_code, status_code(MOI.OPTIMAL)
        )
        return true
    else
        return false
    end
end

"""
    crossed_bounds(milp)

Return whether some lower bound of `milp` exceeds the matching upper bound, for each instance.

Such an instance is trivially infeasible, but its ray certificate would need separate
multipliers for the lower and upper bounds, which [`infeasibility_check!`](@ref) does not have.
"""
function crossed_bounds(milp::MILP)
    (; lv, uv, lc, uc) = milp
    crossed_v = vec(any(lv .> uv; dims = 1))
    crossed_c = vec(any(lc .> uc; dims = 1))
    crossed = crossed_v .| crossed_c
    return isbatched(milp) ? Array(crossed) : only(crossed)
end

"""
    try_solve_crossed_bounds!(state, milp_cpu)

Terminate with `MOI.INFEASIBLE` right away if every instance of `milp_cpu` has crossed bounds,
see [`crossed_bounds`](@ref). No ray certificate is available in that case.

When only some instances of a batch have crossed bounds, those are marked `MOI.INFEASIBLE` and
frozen (see [`freeze_terminated!`](@ref)) before the batch is solved as usual, so that they
neither keep the batch running until its limit nor end up with a limit status.
"""
function try_solve_crossed_bounds!(state::AbstractState, milp_cpu::MILP)
    crossed = crossed_bounds(milp_cpu)
    if !batched_all(identity, crossed)
        mark_crossed_instances!(state.stats, crossed)
        return false
    end
    state.stats.time_elapsed = current_time() - state.stats.starting_time
    state.stats.termination_status_code = status_code(MOI.INFEASIBLE)
    state.stats.instance_status_code = batched_fill(
        state.stats.instance_status_code, status_code(MOI.INFEASIBLE)
    )
    return true
end

"""
    mark_crossed_instances!(stats, crossed)

Give the instances of a batch flagged in `crossed` the status `MOI.INFEASIBLE` and freeze them.
Does nothing without batching, or when no instance is flagged.
"""
mark_crossed_instances!(::ConvergenceStats, ::Bool) = nothing
function mark_crossed_instances!(stats::ConvergenceStats, crossed::AbstractVector{Bool})
    any(crossed) || return nothing
    codes = Array(stats.instance_status_code)
    codes[crossed] .= status_code(MOI.INFEASIBLE)
    copyto!(stats.instance_status_code, codes)
    freeze_terminated!(stats)
    return nothing
end

function solve(
        milp_init_cpu::MILP,
        algo::Algorithm
    )
    sol_init_cpu = PrimalDualSolution(milp_init_cpu)
    return solve(milp_init_cpu, sol_init_cpu, algo)
end

"""
    solve!(state, milp, algo)

Modify `state` in-place to solve the continuous relaxation of `milp` using the algorithm defined by `algo`.

Unlike [`solve`](@ref), `solve!` does not look for crossed bounds (see [`crossed_bounds`](@ref)),
a host-side check: call [`try_solve_crossed_bounds!`](@ref) first, and skip `solve!` when it
returns `true`.
"""
function solve! end

"""
    termination_rule(algo)

The [`TerminationNorm`](@ref) and [`BoundMultiplier`](@ref) in which `algo` evaluates the KKT
errors of its termination check, as a tuple to splat into [`kkt_errors!`](@ref).
"""
termination_rule(algo::Algorithm) = (algo.generic.termination_norm, algo.generic.bound_multiplier)

function termination_check!(
        state::AbstractState,
        milp::MILP,
        algo::Algorithm
    )
    (; sol, scratch, stats) = state
    update_time_elapsed!(stats, algo.generic.time_limit)
    kkt_errors!(stats.err, scratch, sol, milp, termination_rule(algo)...)
    stats.extra_products += 2
    # dispatches to a no-op when the detection is disabled (`state.infeas === nothing`): that
    # is a type-level choice, so it costs nothing and is resolved at trace time under Reactant
    infeasibility_check!(
        stats, state.infeas, scratch, ray_candidates(state)..., milp,
        algo.termination.infeasibility_tol, active_mask(stats),
    )
    record_error_history!(stats, algo.generic.record_error_history)
    return set_termination_status!!(stats, scratch.b1, algo.termination, algo.generic.time_limit)
end

"""
    record_error_history!(stats, record)

Append a snapshot of the current errors to `stats.error_history` when `record` is `true`.

Skipped inside a Reactant compilation context, where the history cannot be grown.
"""
function record_error_history!(stats::ConvergenceStats, record)
    within_compile() && return nothing
    if record
        push!(stats.error_history, (stats.kkt_passes, copy(stats.err)))
    end
    return nothing
end

"""
    NoProgress

Placeholder for the progress bar inside a Reactant compilation context.

It is a dedicated singleton rather than `nothing` because the traced loops capture it, and
ReactantCore 0.1.27 treats a captured `nothing` as an undefined variable
(https://github.com/EnzymeAD/Reactant.jl/pull/3507).
"""
struct NoProgress end

"""
    init_progress(desc, show_progress)

Build a progress bar, or a [`NoProgress`](@ref) placeholder inside a Reactant compilation context, where it cannot be updated.
"""
function init_progress(desc::String, show_progress)
    within_compile() && return NoProgress()
    return ProgressUnknown(; desc, enabled = show_progress)
end

"""
    next_progress!(prog, state)

Advance the progress bar built by [`init_progress`](@ref), unless it was skipped.
"""
next_progress!(prog, state::AbstractState) = next!(prog; showvalues = () -> prog_showvalues(state))
next_progress!(::NoProgress, ::AbstractState) = nothing

"""
    finish_progress!(prog)

Close the progress bar built by [`init_progress`](@ref), unless it was skipped.
"""
finish_progress!(prog) = finish!(prog)
finish_progress!(::NoProgress) = nothing

function get_solution(state::AbstractState, milp::MILP)
    (; bound_scale, obj_scale) = milp
    sol = rescale_bounds_objective(state.sol, inv.(bound_scale), inv.(obj_scale))
    return unprecondition(sol, Preconditioner(milp))
end
