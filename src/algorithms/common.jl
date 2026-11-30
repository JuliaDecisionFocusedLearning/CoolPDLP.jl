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
        K <: SpiralCrossover,
        X,
    }
    conversion::C
    preconditioning::P
    step_size::S
    restart::R
    generic::G
    termination::T
    crossover::K
    "parameters that only algorithm `A` reads, built by [`specific_parameters`](@ref)"
    specific::X

    function Algorithm{A}(
            conversion::C,
            preconditioning::P,
            step_size::S,
            restart::R,
            generic::G,
            termination::T,
            crossover::K,
            specific::X,
        ) where {A <: AbstractAlgorithmKind, C, P, S, R, G, T, K, X}
        return new{A, C, P, S, R, G, T, K, X}(
            conversion,
            preconditioning,
            step_size,
            restart,
            generic,
            termination,
            crossover,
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
        max_kkt_passes = 10^5,
        time_limit = Inf,
        # run after an OPTIMAL solve; a non-OPTIMAL status is a no-op
        crossover::SpiralCrossover{T} = SpiralCrossover{T}(),
        # specific to algorithm `A`, see `specific_parameters`
        kwargs...
    )

Constructor for algorithm configs.

The algorithm stops when, for every instance, the KKT errors meet
`error ≤ termination_abstol + termination_reltol * norm` (see
[`termination_margin!!`](@ref)), with the residuals measured in the norm `termination_norm`
(a [`TerminationNorm`](@ref)). The default `termination_abstol = termination_reltol`
is the purely relative criterion `error / (1 + norm) ≤ termination_reltol`.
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
        max_kkt_passes = 10^5,
        time_limit = Inf,
        crossover::SpiralCrossover{T} = SpiralCrossover{T}(),
        kwargs...
    ) where {A <: AbstractAlgorithmKind, T, Ti, M, B}

    conversion = ConversionParameters(
        T, Ti, M; backend,
    )
    preconditioning = PreconditioningParameters(;
        chambolle_pock_alpha = _T(chambolle_pock_alpha),
        ruiz_iter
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
    )
    termination = TerminationParameters(;
        termination_reltol = _T(termination_reltol),
        termination_abstol = _T(termination_abstol),
        max_kkt_passes,
    )

    specific = specific_parameters(A, _T; kwargs...)

    return Algorithm{A}(
        conversion,
        preconditioning,
        step_size,
        restart,
        generic,
        termination,
        crossover,
        specific,
    )
end

function Base.show(io::IO, algo::Algorithm{A}) where {A}
    (; conversion, preconditioning, step_size, restart, generic, termination, crossover, specific) = algo
    return print(
        io, """
        $(nameof(A)) algorithm:
        - $conversion
        - $preconditioning
        - $step_size
        - $restart
        - $generic
        - $termination
        - $crossover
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
function preprocess(
        milp_init_cpu::MILP,
        sol_init_cpu::PrimalDualSolution,
        algo::Algorithm,
    )
    # on CPU
    prec = pdlp_preconditioner(milp_init_cpu, algo.preconditioning)
    milp_cpu = precondition(milp_init_cpu, prec)
    sol_cpu = precondition(sol_init_cpu, prec)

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
        milp_init_cpu::MILP,
        sol_init_cpu::PrimalDualSolution,
        algo::Algorithm
    )
    starting_time = current_time()
    milp, sol = preprocess(milp_init_cpu, sol_init_cpu, algo)
    state = initialize(milp, sol, algo; starting_time)
    trivial_solve = nbcons(milp) == 0 && try_solve_noconstraints!(state, milp, algo)
    if !trivial_solve
        solve!(state, milp, algo)
    end
    # Scaled point, before unprecondition. `solve!` stays allocation-free.
    # No constraint rows: crossover is a no-op. A Reactant trace keeps the PDLP
    # point: the host QR is not traceable, and `termination_status` must not run
    # inside a compilation.
    if !trivial_solve && !within_compile()
        remain = algo.generic.time_limit - state.stats.time_elapsed
        if termination_status(state.stats) == MOI.OPTIMAL && remain > 0
            crossover!(
                state.sol, milp, algo.crossover;
                zero_tol = algo.step_size.zero_tol,
                reltol = algo.termination.termination_reltol,
                time_limit = remain,
            )
            # The point may have moved. The clock and the residuals follow it.
            # The status stays the one that admitted the crossover.
            state.stats.time_elapsed = current_time() - state.stats.starting_time
            kkt_errors!(state.stats.err, state.scratch, state.sol, milp, algo.generic.termination_norm)
        end
    end
    return get_solution(state, milp), state.stats
end

function try_solve_noconstraints!(state::AbstractState, milp::MILP, algo::Algorithm)
    (; c, lv, uv) = milp
    (; sol) = state
    # with no constraint rows, the box-constrained optimum can be read off `c` and the
    # bounds directly, as long as the box is feasible and bounded in the direction `c`
    # pushes towards (otherwise fall through to the general loop below, same as any other
    # infeasible/unbounded problem: this package has no dedicated status for either, so it
    # relies on the iteration/time limit rather than early-exiting with a wrong `OPTIMAL`)
    box_feasible = all(lv .<= uv)
    bounded_below = !any(@. (c > 0) & isinf(lv))
    bounded_above = !any(@. (c < 0) & isinf(uv))
    if box_feasible && bounded_below && bounded_above
        @. sol.x = ifelse(c > 0, lv, ifelse(c < 0, uv, clamp(zero(eltype(lv)), lv, uv)))
        kkt_errors!(state.stats.err, state.scratch, sol, milp, algo.generic.termination_norm)
        state.stats.time_elapsed = current_time() - state.stats.starting_time
        state.stats.termination_status_code = status_code(MOI.OPTIMAL)
        return true
    else
        return false
    end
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
"""
function solve! end

function termination_check!(
        state::AbstractState,
        milp::MILP,
        algo::Algorithm
    )
    (; sol, scratch, stats) = state
    update_time_elapsed!(stats, algo.generic.time_limit)
    kkt_errors!(stats.err, scratch, sol, milp, algo.generic.termination_norm)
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
    return unprecondition(state.sol, Preconditioner(milp))
end
