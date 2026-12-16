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
        curtis_reid_iter = 20,
        bound_objective_rescaling = BoundObjectiveRescaling(),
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
        # termination
        termination_reltol = 1.0e-4,
        termination_abstol = termination_reltol,
        termination_norm = L2Norm(),
        bound_multiplier = FiniteBounds(),
        kkt_type = T,
        max_kkt_passes = 10^5,
        time_limit = Inf,
        infeasibility_tol = sqrt(eps(T)),
        # specific to algorithm `A`, see `specific_parameters`
        kwargs...
    )

Constructor for algorithm configs.

The algorithm stops when, for every instance, the KKT errors meet
`error ≤ termination_abstol + termination_reltol * norm` (see
[`termination_margin!!`](@ref)), with the residuals measured in the norm `termination_norm`
(a [`TerminationNorm`](@ref)) and the bound multipliers given by `bound_multiplier` (a
[`BoundMultiplier`](@ref)). The default `termination_abstol = termination_reltol`
is the purely relative criterion `error / (1 + norm) ≤ termination_reltol`.

The KKT errors and the two tolerances have the float type `kkt_type`: `T` by default, or a
wider concrete type, as in `PDLP(Float32; kkt_type = Float64)` (see the math page of the
documentation).

With `infeasibility_tol`, PDHG and PDLP look for infeasibility certificates at every termination
check, and stop with `MOI.INFEASIBLE` or
`MOI.DUAL_INFEASIBLE` once a ray's error is below it (see [`infeasibility_check!`](@ref)). These
checks cost two KKT passes each, which do not count towards `max_kkt_passes`.
`infeasibility_tol = nothing` removes the detection altogether.

The preconditioning stages and the bound and objective rescaling are described on the math page
of the documentation.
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
        curtis_reid_iter = 20,
        bound_objective_rescaling = BoundObjectiveRescaling(),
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
        # termination
        termination_reltol = 1.0e-4,
        termination_abstol = termination_reltol,
        termination_norm = L2Norm(),
        bound_multiplier = FiniteBounds(),
        kkt_type::Type{K} = _T,
        max_kkt_passes = 10^5,
        time_limit = Inf,
        infeasibility_tol = sqrt(eps(T)),
        kwargs...
    ) where {A <: AbstractAlgorithmKind, T, Ti, M, B, K}

    check_kkt_type(K, T)

    conversion = ConversionParameters(
        T, Ti, M; backend,
    )
    preconditioning = PreconditioningParameters(;
        chambolle_pock_alpha = _T(chambolle_pock_alpha),
        ruiz_iter,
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
        time_limit,
        termination_norm,
        bound_multiplier,
        kkt_type,
    )
    termination = TerminationParameters(;
        termination_reltol = K(termination_reltol),
        termination_abstol = K(termination_abstol),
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

"""
    check_kkt_type(K, T)

Throw an `ArgumentError` unless `K` is `T` or a concrete float type representing every value of `T`.
"""
function check_kkt_type(::Type{K}, ::Type{T}) where {K, T}
    K === T && return nothing
    if !(K <: AbstractFloat && isconcretetype(K))
        throw(ArgumentError("`kkt_type` must be a concrete float type, got $K"))
    elseif promote_type(K, T) !== K
        throw(
            ArgumentError(
                "`kkt_type = $K` cannot represent every value of the iterates' type $T: choose $T or a wider type"
            )
        )
    end
    return nothing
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

Return a tuple `(milp, sol)`, where `milp` is the problem that [`initialize`](@ref) and
[`solve!`](@ref) work on and `sol` the starting point in its variables.

For a [`MILP`](@ref), the stages of `algo.preconditioning` scale the stored matrix, and
`algo.conversion` sets its float, index and matrix types and its backend.

For any other [`AbstractMILP`](@ref), these stages do not apply: the method checks with
[`require_default_preprocessing`](@ref) that `algo` does not ask for them, then converts the
problem and the starting point with [`perform_conversion`](@ref), which keeps the float type
and moves the arrays to the backend. A problem type with a preconditioner of its own defines a
method that builds the scaled problem and reports the scaling through [`row_scaling`](@ref),
[`column_scaling`](@ref), [`bound_scaling`](@ref) and [`objective_scaling`](@ref) when the
iterations run in scaled variables. Unless that method reads the preconditioning parameters of
`algo`, it should call [`require_default_preprocessing`](@ref) too.
"""
function preprocess(milp::AbstractMILP, sol::PrimalDualSolution, algo::Algorithm)
    require_default_preprocessing(milp, algo)
    return perform_conversion(milp, algo.conversion), perform_conversion(sol, algo.conversion)
end

"""
    require_default_preprocessing(milp, algo)

Throw an `ArgumentError` if `algo` was built with preconditioning parameters, an index type or
a matrix type other than the defaults of its algorithm, and return `nothing` otherwise.

These settings describe how a [`MILP`](@ref) is scaled and stored. A problem type that does not
read them calls this function in its method of [`preprocess`](@ref), so that a setting which
would have no effect is reported instead of ignored. The defaults are those of `A(T)` and of
`Algorithm{A}(T)` for an `Algorithm{A}` with float type `T`, e.g. `PDLP(Float32)`.
"""
function require_default_preprocessing(milp::AbstractMILP, algo::Algorithm)
    ignored = ignored_preprocessing(algo)
    isempty(ignored) && return nothing
    throw(
        ArgumentError(
            "`$(nameof(typeof(milp)))` does not use the following settings of the algorithm, which describe the preconditioning and the storage of a `MILP`: $(join(ignored, ", ")). Leave them at their defaults."
        )
    )
end

"""
    ignored_preprocessing(algo)

List, as strings `name = value`, the preconditioning parameters and the index and matrix types
of `algo` that differ from the defaults of its algorithm.
"""
function ignored_preprocessing(algo::Algorithm{A}) where {A}
    (; conversion, preconditioning) = algo
    T, Ti, M = conversion_types(conversion)
    defaults = (A(T), Algorithm{A}(T))
    ignored = String[]
    if !any(d -> d.preconditioning == preconditioning, defaults)
        reference = first(defaults).preconditioning
        for name in fieldnames(typeof(preconditioning))
            value = getfield(preconditioning, name)
            isequal(value, getfield(reference, name)) || push!(ignored, "$name = $value")
        end
    end
    _, Ti0, M0 = conversion_types(first(defaults).conversion)
    Ti === Ti0 || push!(ignored, "index type $Ti")
    M === M0 || push!(ignored, "matrix type $M")
    return ignored
end

conversion_types(::ConversionParameters{T, Ti, M}) where {T, Ti, M} = (T, Ti, M)

function preprocess(
        milp_init_cpu::MILP,
        sol_init_cpu::PrimalDualSolution,
        algo::Algorithm,
    )
    # on CPU
    prec = pdlp_preconditioner(milp_init_cpu, algo.preconditioning)
    milp_cpu = precondition(milp_init_cpu, prec)
    sol_cpu = precondition(sol_init_cpu, prec)
    milp_cpu, sol_cpu = rescale_bounds_objective(
        milp_cpu, sol_cpu, algo.preconditioning.bound_objective_rescaling
    )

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
    solve(milp, sol, algo)
    solve(milp, algo)

Solve the continuous relaxation of `milp` starting from solution `sol` using the algorithm defined by `algo`.

Return a couple `(sol, stats)` where `sol` is the last solution and `stats` contains convergence information.
"""
function solve(
        milp_init_cpu::AbstractMILP,
        sol_init_cpu::PrimalDualSolution,
        algo::Algorithm
    )
    starting_time = current_time()
    milp, sol = preprocess(milp_init_cpu, sol_init_cpu, algo)
    state = initialize(milp, sol, algo; starting_time)
    trivial_solve = (
        try_solve_crossed_bounds!(state, milp) ||
            (nbcons(milp) == 0 && try_solve_noconstraints!(state, milp, algo))
    )
    if !trivial_solve
        solve!(state, milp, algo)
    end
    return get_solution(state, milp, algo), state.stats
end

"""
    convert_tol(T, tol)

Convert an optional tolerance to `T`, keeping `nothing` as is.
"""
convert_tol(::Type{T}, tol::Number) where {T} = convert(T, tol)
convert_tol(::Type, ::Nothing) = nothing

function try_solve_noconstraints!(state::AbstractState, milp::AbstractMILP, algo::Algorithm)
    c, lv, uv = objective_vector(milp), variable_lower(milp), variable_upper(milp)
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
    try_solve_crossed_bounds!(state, milp)

Give the instances of `milp` whose lower bound exceeds the matching upper bound somewhere the
status `MOI.INFEASIBLE`, freeze them (see [`freeze_terminated!`](@ref)), and return whether
every instance is in this case, so that the solve can be skipped.

Such an instance is trivially infeasible, but its ray certificate would need separate
multipliers for the lower and upper bounds, which [`infeasibility_check!`](@ref) does not have,
so it is reported without a certificate.
"""
function try_solve_crossed_bounds!(state::AbstractState, milp::AbstractMILP)
    lv, uv = variable_lower(milp), variable_upper(milp)
    lc, uc = constraint_lower(milp), constraint_upper(milp)
    (; stats) = state
    crossed = batched_any(lv .> uv) .| batched_any(lc .> uc)
    infeasible = status_code(MOI.INFEASIBLE)
    stats.instance_status_code = batched_apply!!(
        (cr, code) -> ifelse(cr, infeasible, code),
        stats.instance_status_code, crossed, stats.instance_status_code,
    )
    freeze_terminated!(stats)
    batched_all(identity, crossed) || return false
    stats.time_elapsed = current_time() - stats.starting_time
    stats.termination_status_code = infeasible
    return true
end

function solve(
        milp_init_cpu::AbstractMILP,
        algo::Algorithm
    )
    sol_init_cpu = PrimalDualSolution(milp_init_cpu)
    return solve(milp_init_cpu, sol_init_cpu, algo)
end

"""
    solve!(state, milp, algo)

Modify `state` in-place to solve the continuous relaxation of `milp` using the algorithm defined by `algo`.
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
        milp::AbstractMILP,
        algo::Algorithm
    )
    (; sol, scratch, stats) = state
    update_time_elapsed!(stats, algo.generic.time_limit)
    kkt_errors!(stats.err, scratch, sol, milp, termination_rule(algo)...)
    stats.extra_products += 2
    # dispatches to a no-op when the detection is disabled (`infeasibility_tol === nothing`): that
    # is a type-level choice, so it costs nothing and is resolved at trace time under Reactant
    infeasibility_check!(
        stats, state.infeas, scratch, ray_candidates(state)..., milp,
        algo.termination.infeasibility_tol, active_mask(stats),
    )
    record_error_history!(stats, algo.generic.record_error_history)
    return set_termination_status!!(stats, scratch.e1, algo.termination, algo.generic.time_limit)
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

function get_solution(state::AbstractState, milp::AbstractMILP, ::Algorithm)
    return original_solution(state.sol, milp)
end

"""
    original_solution(sol, milp)

Return the solution of the original problem that the iterate `sol` of `milp` stands for, as a
new [`PrimalDualSolution`](@ref): `x` is multiplied by [`column_scaling`](@ref) and divided by
[`bound_scaling`](@ref), `y` is multiplied by [`row_scaling`](@ref) and divided by
[`objective_scaling`](@ref).
"""
function original_solution(sol::PrimalDualSolution, milp::AbstractMILP)
    d1, d2 = row_scaling(milp), column_scaling(milp)
    βr, γr = transpose(bound_scaling(milp)), transpose(objective_scaling(milp))
    x = @. d2 * (sol.x / βr)
    y = @. d1 * (sol.y / γr)
    return PrimalDualSolution(x, y)
end

function original_solution(sol::PrimalDualSolution, milp::MILP)
    sol = unrescale_bounds_objective(sol, milp, BoundObjectiveRescaling())
    return unprecondition(sol, Preconditioner(milp))
end
