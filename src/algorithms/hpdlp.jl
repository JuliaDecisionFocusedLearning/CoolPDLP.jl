"""
    HPDLP(args...; kwargs...)

Shortcut for [`Algorithm{HPDLP}`](@ref): reflected restarted Halpern PDHG (r²HPDHG) of
Lu, Peng and Yang, "cuPDLPx: A Further Enhanced GPU-Based First-Order Solver for Linear
Programming", 2025, [arXiv:2507.14051](https://arxiv.org/abs/2507.14051).

Its defaults are: step size `0.998 / ‖A‖₂` (as in the paper), reflection coefficient `1`,
restarts on the fixed-point residual with decays `0.2` (sufficient), `0.5` (necessary) and
`0.36` (artificial), PID primal weight control and a check every `200` iterations. The
preconditioning is that of the paper: `10` Ruiz passes, Pock-Chambolle with `α = 1`, then bound
and objective rescaling, without the `12` geometric-mean passes that the paper runs first.

As in the paper, the reflected step is `(1 + γ) T(z) - γ z` with `γ ∈ [0, 1]`, so
`reflection_coefficient = 1` is the fully reflected step and `0` is plain Halpern on `T`. (The
cuPDLPx code parametrizes it as `γ (2T(z) - z) + (1 - γ) z` instead, where `1/2` is plain Halpern.)

The active-set step size boost of the paper (Section 3.4) is not implemented.

Unlike [`PDLP`](@ref), every instance of a batch restarts on its own, so
`restart_batch_aggregation` is ignored.

Its default `bound_multiplier` is [`ActiveBounds`](@ref): the primal weight controller reads
the ratio of the relative dual and primal residuals, and with [`FiniteBounds`](@ref) the dual
residual is zero for every iterate of a problem whose variables are all boxed, so the primal
weight never moves there. cuPDLPx avoids this too: it takes the reduced costs from the
projection of its primal step, so they only act where a variable is on a bound, as here.
"""
abstract type HPDLP <: AbstractAlgorithmKind end

supports_quadratic(::Algorithm{HPDLP}) = true

function (::Type{HPDLP})(args...; kwargs...)
    return Algorithm{HPDLP}(
        args...;
        invnorm_scaling = 0.998,
        necessary_decay = 0.5,
        check_every = 200,
        bound_multiplier = ActiveBounds(),
        bound_objective_rescaling = BoundObjectiveRescaling(),
        kwargs...
    )
end

"""
    HalpernParameters

Parameters of [`HPDLP`](@ref) that the other algorithms do not read.

# Fields

$(TYPEDFIELDS)
"""
struct HalpernParameters{T <: Number}
    "reflection coefficient `γ` of the Halpern iteration (`1` is fully reflected, `0` is plain Halpern on the PDHG operator)"
    reflection_coefficient::T
    "proportional gain of the PID primal weight controller"
    pid_kp::T
    "integral gain of the PID primal weight controller"
    pid_ki::T
    "derivative gain of the PID primal weight controller"
    pid_kd::T
    "discount applied to the integral term of the PID primal weight controller at each restart"
    pid_integral_discount::T
end

function specific_parameters(
        ::Type{HPDLP}, ::Type{T}; reflection_coefficient = 1.0, pid_kp = 0.99, pid_ki = 0.01,
        pid_kd = 0.0, pid_integral_discount = 0.3,
    ) where {T}
    return HalpernParameters{T}(reflection_coefficient, pid_kp, pid_ki, pid_kd, pid_integral_discount)
end

"""
    HalpernStats

Per-instance bookkeeping of [`HPDLP`](@ref): Halpern counters, fixed-point residuals and the
state of the PID primal weight controller.

Every field but `total` holds one value per instance of the batch.

# Fields

$(TYPEDFIELDS)
"""
mutable struct HalpernStats{T <: BatchedNumber, B <: BatchedNumber, I <: Number}
    "Halpern iterations since the last restart"
    inner::T
    "iterations since the start"
    total::I
    "number of restarts so far"
    restarts::T
    "fixed-point residual `‖z - T(z)‖_P` at the last check"
    fpe::T
    "fixed-point residual of the anchor, right after the last restart"
    fpe_initial::T
    "fixed-point residual at the previous check since the last restart (`Inf` right after it)"
    fpe_last::T
    "whether `fpe_initial` must be refreshed at the next step, because of a restart"
    fpe_pending::B
    "whether the instance restarted at the last check"
    restart::B
    "whether the PID update applied at the last restart, rather than the fallback to `best_ω`"
    pid_valid::B
    "discounted sum of the PID errors"
    pid_error_sum::T
    "PID error at the last restart"
    pid_last_error::T
    "PID error being computed at a restart"
    pid_error::T
    "primal weight which balanced the primal and dual residuals best so far"
    best_ω::T
    "best balance `|log(rel_dual / rel_primal)|` so far"
    best_gap::T
end

function HalpernStats(sol::PrimalDualSolution{T}, ω::BatchedNumber) where {T}
    num(v) = batched_expand(sol.x, convert(T, v))
    return HalpernStats(
        num(0), 0, num(0),
        num(Inf), num(Inf), num(Inf),
        batched_expand(sol.x, true), batched_expand(sol.x, false), batched_expand(sol.x, false),
        num(0), num(0), num(0),
        copy(ω), num(Inf),
    )
end

function instance(stats::HalpernStats, i::Int)
    return HalpernStats(
        instance_num(stats.inner, i),
        stats.total,
        instance_num(stats.restarts, i),
        instance_num(stats.fpe, i),
        instance_num(stats.fpe_initial, i),
        instance_num(stats.fpe_last, i),
        instance_num(stats.fpe_pending, i),
        instance_num(stats.restart, i),
        instance_num(stats.pid_valid, i),
        instance_num(stats.pid_error_sum, i),
        instance_num(stats.pid_last_error, i),
        instance_num(stats.pid_error, i),
        instance_num(stats.best_ω, i),
        instance_num(stats.best_gap, i),
    )
end

"""
    AbstractHalpernState{T, V} <: AbstractState{T, V}

State of an algorithm that shares the outer loop of [`HPDLP`](@ref): it has a `check_pass!` method
and a `halpern::HalpernStats` field.
"""
abstract type AbstractHalpernState{T, V} <: AbstractState{T, V} end

"""
    HPDLPState

# Fields

$(TYPEDFIELDS)
"""
@kwdef mutable struct HPDLPState{
        T <: Number,
        V <: AbstractVecOrMat{T},
        SS <: StepSizes,
        Sc <: Scratch,
        HS <: HalpernStats,
        CS <: ConvergenceStats,
        IW <: InfeasibilityWorkspace,
    } <: AbstractHalpernState{T, V}
    "PDHG image `T(z)` of the Halpern iterate before the last step, which is the reported solution"
    sol::PrimalDualSolution{T, V}
    "current Halpern iterate `z`"
    z::PrimalDualSolution{T, V}
    "Halpern anchor `z⁰`, set at the last restart"
    z_anchor::PrimalDualSolution{T, V}
    "step sizes"
    step_sizes::SS
    "scratch space"
    scratch::Sc
    "Halpern and restart bookkeeping"
    halpern::HS
    "convergence stats"
    stats::CS
    "infeasibility detection buffers"
    infeas::IW
end

nbinstances((; sol)::HPDLPState) = nbinstances(sol)
function instance(state::HPDLPState, i::Int)
    return HPDLPState(
        instance(state.sol, i),
        instance(state.z, i),
        instance(state.z_anchor, i),
        instance(state.step_sizes, i),
        instance(state.scratch, i),
        instance(state.halpern, i),
        instance(state.stats, i),
        instance(state.infeas, i),
    )
end


"""
    is_rescaled(milp)

Whether the [`Preconditioner`](@ref) of `milp` rescaled its bounds or its objective (see
[`BoundObjectiveRescaling`](@ref)), for at least one instance.
"""
is_rescaled(milp::MILP) = !(all(isone, milp.bound_scale) && all(isone, milp.obj_scale))

function initialize(
        milp::MILP{T},
        sol::PrimalDualSolution{T, V},
        algo::Algorithm{HPDLP};
        starting_time::Float64
    ) where {T, V}
    z = copy(sol)
    z_anchor = copy(sol)
    # as in cuPDLPx, a problem whose bounds and objective were rescaled (both norms are then
    # below one) starts from ω = 1. This reads the problem, not the setting of `algo`, which a
    # problem built otherwise than by `preprocess` does not follow
    ω_init = if is_rescaled(milp)
        one(T)
    else
        primal_weight_init(milp, algo.step_size)
    end
    ω = batched_expand(sol.x, ω_init)
    step_sizes = initial_stepsize(milp, ω, algo.step_size; raise_weight = true)
    scratch = Scratch(sol)
    halpern = HalpernStats(sol, step_sizes.ω)
    # the error history is seeded with the starting point, so its errors must be filled already
    err = KKTErrors(sol)
    kkt_errors!(err, scratch, sol, milp, termination_rule(algo)...)
    # the initial KKT errors cost one product by `A` and one by `Aᵀ`
    stats = ConvergenceStats(
        err; ray = zero(sol), starting_time,
        extra_products = 2,
    )
    infeas = InfeasibilityWorkspace(sol)
    return HPDLPState(; sol, z, z_anchor, step_sizes, scratch, halpern, stats, infeas)
end

"""
    solve!(state::AbstractHalpernState, milp, algo)

Run a reflected restarted Halpern algorithm until termination, one `check_pass!` at a time.

Each block of `check_every` steps measures the fixed-point residual on its first step (to
seed the reference residual of the instances which just restarted) and on its last one (for
the restart decision), then checks termination and restarts the instances which need it.
"""
function solve!(
        state::AbstractHalpernState,
        milp::MILP,
        algo::Algorithm{A}
    ) where {A}
    check_every = algo.generic.check_every
    check_every >= 2 || throw(ArgumentError("$(nameof(A)) needs `check_every >= 2`, got $check_every"))
    prog = init_progress("Halpern iterations:", algo.generic.show_progress)
    must_terminate = false
    @trace while !must_terminate
        must_terminate = check_pass!(state, milp, algo, prog)
    end
    export_certificate!(state.stats, state.infeas, milp)
    finish_progress!(prog)
    return state
end

"""
    check_pass!(state::HPDLPState, milp, algo, prog = NoProgress())

Run one block of `check_every` steps, the termination check and the restarts, and return whether
to stop (see [`solve!`](@ref)).
"""
function check_pass!(
        state::HPDLPState,
        milp::MILP,
        algo::Algorithm{HPDLP},
        prog = NoProgress()
    )
    step!(state, milp, algo, Val(true))
    seed_fixed_point_error!(state.halpern)
    next_progress!(prog, state)
    @trace for _ in 1:(algo.generic.check_every - 2)
        # with an explicit `Val`: through the default argument, the call boxed `milp`
        # and `algo` at every KKT pass
        step!(state, milp, algo, Val(false))
        next_progress!(prog, state)
    end
    step!(state, milp, algo, Val(true))
    next_progress!(prog, state)
    must_terminate = termination_check!(state, milp, algo)
    # restarts are decided and applied column by column, with masks rather than branches
    restart_check!(state, algo, must_terminate)
    restart!(state, milp, algo)
    return must_terminate
end

"""
    ray_candidates(state::HPDLPState)

For HPDLP, the candidate directions are the PDHG image `T(z)` minus the anchor of the
instance's last restart, and `T(z)` itself. (`T(z) - z` would need the Halpern iterate from
before the last step to be kept.)
"""
ray_candidates(state::HPDLPState) = ((state.sol, state.z_anchor), (state.sol, nothing))

"""
    step!(state::HPDLPState, milp, algo, Val(fixed_point_error))

Apply one reflected Halpern step

    z ← (k+1)/(k+2) * ((1 + γ) T(z) - γ z) + 1/(k+2) * z⁰

where `T` is the PDHG operator, `k` the number of steps since the last restart and `z⁰` the
anchor. `T(z)` is kept in `state.sol`. With `Val(true)`, the fixed-point residual
`‖z - T(z)‖_P` is also stored in `state.halpern.fpe`.
"""
function step!(
        state::HPDLPState{T},
        milp::MILP{T},
        algo::Algorithm{HPDLP},
        ::Val{fixed_point_error},
    ) where {T, fixed_point_error}
    (; sol, z, z_anchor, step_sizes, scratch, halpern) = state
    γ = algo.specific.reflection_coefficient
    # a frozen instance keeps `T(z)` and `z` as they were when it terminated
    active = active_mask(state.stats)
    masked_copy!(sol, active, z)
    pdhg_update!(sol, scratch, step_sizes, milp, active)
    if fixed_point_error
        halpern.fpe = fixed_point_error!!(halpern.fpe, scratch, z, sol, milp, step_sizes)
        state.stats.extra_products += 1
    end
    w = batched_apply!!(k -> (k + 1) / (k + 2), scratch.b1, halpern.inner)
    halpern_combine!(z.x, w, γ, sol.x, z_anchor.x, active)
    halpern_combine!(z.y, w, γ, sol.y, z_anchor.y, active)
    halpern.inner = masked_apply!!(k -> k + 1, halpern.inner, active, halpern.inner)
    halpern.total += 1
    state.stats.kkt_passes += 1
    return nothing
end

function halpern_combine!(
        z::AbstractVecOrMat, w::BatchedNumber, γ::Number, Tz::AbstractVecOrMat, z0::AbstractVecOrMat,
        active,
    )
    wr = transpose(w)
    masked_broadcast!(z, active, wr, z, Tz, z0) do w, z, Tz, z0
        w * ((1 + γ) * Tz - γ * z) + (1 - w) * z0
    end
    return z
end

"""
    fixed_point_error!!(dest, scratch, z, Tz, milp, step_sizes)

Compute the fixed-point residual `‖z - T(z)‖_P` in the norm of the PDHG preconditioner, scaled
by the step size `η`, column by column, into `dest`:

    ω ‖Δx‖² + ‖Δy‖² / ω + 2η ⟨Δx, Aᵀ Δy⟩ - η ⟨Δx, Q Δx⟩

PDHG is a proximal point step in the metric `[I/τ - Q  Aᵀ; A  I/σ]` (with the sign convention of `y`
in this package), where `Q` is zero for a linear program, and comes from the linearization of the
objective otherwise (see [`pdhg_update!`](@ref)). The square is clamped at zero. Rounding can make it
negative near a fixed point, but so can a step size above the bound of
[`quadratic_stepsize`](@ref), for which this is no longer a norm.
"""
function fixed_point_error!!(
        dest::BatchedNumber, scratch::Scratch,
        z::PrimalDualSolution, Tz::PrimalDualSolution,
        milp::MILP, step_sizes::StepSizes,
    )
    (; At, Q) = milp
    (; η, ω) = step_sizes
    Δx = @. scratch.x = z.x - Tz.x
    Δy = @. scratch.y = z.y - Tz.y
    At_Δy = mul!(scratch.z, At, Δy)
    Δx_norm = colnorm!!(scratch.b1, Δx)
    Δy_norm = colnorm!!(scratch.b2, Δy)
    dest = batched_apply!!(dest, Δx_norm, Δy_norm, ω) do a, b, w
        w * a^2 + b^2 / w
    end
    cross = colsum!!(scratch.b1, @. At_Δy = Δx * At_Δy)
    # ⟨Δx, Aᵀ Δy⟩ - ⟨Δx, Q Δx⟩ / 2, with `scratch.z` and `scratch.b2` free again
    ΔxQΔx = quadratic_form!!(scratch.b2, scratch.z, Q, Δx)
    cross = subtract_half!!(cross, ΔxQΔx)
    return batched_apply!!(dest, dest, cross, η) do movement, cross, η
        sqrt(max(movement + 2η * cross, zero(movement)))
    end
end

"""
    seed_fixed_point_error!(halpern)

Take the fixed-point residual just measured as the reference residual of the instances which
restarted at the last check (or never did).
"""
function seed_fixed_point_error!(halpern::HalpernStats)
    halpern.fpe_initial = batched_apply!!(
        ifelse, halpern.fpe_initial, halpern.fpe_pending, halpern.fpe, halpern.fpe_initial
    )
    halpern.fpe_pending = batched_apply!!(zero, halpern.fpe_pending, halpern.fpe_pending)
    return nothing
end

"""
    restart_check!(state::HPDLPState, algo, must_terminate)

Decide, instance by instance, whether to restart: sufficient decay of the
fixed-point residual, necessary decay without local progress, or a long inner loop. The
decision is stored in `state.halpern.restart`.
"""
function restart_check!(state::HPDLPState, algo::Algorithm{HPDLP}, must_terminate)
    return halpern_restart_check!(state.halpern, algo.restart, must_terminate, active_mask(state.stats))
end

"""
    halpern_restart_check!(halpern, params, must_terminate, active)

Body of [`restart_check!`](@ref) for the Halpern algorithms, on their bookkeeping alone. The
frozen instances of a batch (see [`active_mask`](@ref)) never restart. The artificial decay may differ
from one instance to the next.
"""
function halpern_restart_check!(
        halpern::HalpernStats, params::RestartParameters, must_terminate, active,
        artificial_decay::BatchedNumber = params.artificial_decay,
    )
    (; sufficient_decay, necessary_decay) = params
    (; total) = halpern
    # `must_terminate` and `total` are traced under Reactant, so they are arguments rather than
    # captured by the closure
    halpern.restart = batched_apply!!(
        halpern.restart, halpern.fpe, halpern.fpe_initial, halpern.fpe_last, halpern.inner,
        must_terminate, total, artificial_decay,
    ) do fpe, fpe0, fpe_last, inner, stop, total, artificial_decay
        sufficient = fpe <= sufficient_decay * fpe0
        necessary = (fpe <= necessary_decay * fpe0) & (fpe > fpe_last)
        long_inner_loop = inner >= artificial_decay * total
        !stop & (sufficient | necessary | long_inner_loop)
    end
    halpern.restart = mask_and!!(halpern.restart, active)
    halpern.fpe_last = batched_apply!!(
        halpern.fpe_last, halpern.restart, halpern.fpe
    ) do restart, fpe
        ifelse(restart, oftype(fpe, Inf), fpe)
    end
    return halpern.restart
end

"""
    restart!(state::HPDLPState, milp, algo)

Restart the instances selected by [`restart_check!`](@ref): update their primal weight with
the PID controller, then move both their iterate and their anchor to `T(z)`.

For a quadratic program, the step size follows the new primal weight (see [`refresh_stepsize!`](@ref)),
which leaves it unchanged for the instances which do not restart.

The other instances are left untouched, since every update is masked column by column.
"""
function restart!(state::HPDLPState{T}, milp::MILP, algo::Algorithm{HPDLP}) where {T}
    (; sol, z, z_anchor, step_sizes, scratch, halpern, stats) = state
    (; restart) = halpern
    pid_update!(halpern, step_sizes, scratch, sol, z_anchor, stats.err, algo.specific)
    refresh_stepsize!(step_sizes, milp.Q, algo.step_size)
    batched_select!(z_anchor, restart, sol)
    batched_select!(z, restart, sol)
    finish_restart!(halpern)
    return nothing
end

"""
    finish_restart!(halpern)

Reset the Halpern counters of the instances which just restarted.
"""
function finish_restart!(halpern::HalpernStats)
    (; restart) = halpern
    halpern.inner = batched_apply!!(halpern.inner, restart, halpern.inner) do r, k
        ifelse(r, zero(k), k)
    end
    halpern.restarts = batched_apply!!(halpern.restarts, restart, halpern.restarts) do r, n
        ifelse(r, n + 1, n)
    end
    # a new value, not `restart` itself: two fields holding the same traced number confuse the
    # tracing of the loop which updates them
    halpern.fpe_pending = batched_apply!!(r -> r & true, halpern.fpe_pending, restart)
    return nothing
end

"""
    pid_update!(halpern, step_sizes, scratch, sol, z_anchor, err, params)

PID control of the primal weight in log space, for the instances which restart.

The error is `log(‖Δy‖ / (ω ‖Δx‖))` between the new restart point `sol` and the previous
anchor. When the distances or the ratio of relative residuals are degenerate, the weight falls
back to the one which balanced the residuals best so far and the controller is reset.
"""
function pid_update!(
        halpern::HalpernStats, step_sizes::StepSizes, scratch::Scratch,
        sol::PrimalDualSolution, z_anchor::PrimalDualSolution, err::KKTErrors,
        params::HalpernParameters,
    )
    (; restart) = halpern
    (; pid_kp, pid_ki, pid_kd, pid_integral_discount) = params
    (; primal, primal_scale, dual, dual_scale) = err
    Δx = colnorm!!(scratch.b1, @. scratch.x = sol.x - z_anchor.x)
    Δy = colnorm!!(scratch.b2, @. scratch.y = sol.y - z_anchor.y)

    # the logarithms are guarded so that a degenerate instance gives a finite, unused value
    safelog(a) = log(ifelse(a > zero(a), a, one(a)))

    # the guards of cuPDLPx, on the distances and on the ratio of the relative residuals
    halpern.pid_valid = batched_apply!!(
        halpern.pid_valid, restart, Δx, Δy, primal, primal_scale, dual, dual_scale,
    ) do r, Δx, Δy, p, ps, d, ds
        ratio = (d / ds) / (p / ps)
        # converted, since comparing with a `Float64` literal promotes, which some GPUs do not support
        small, large = oftype(ratio, 1.0e-16), oftype(ratio, 1.0e12)
        r & (Δx > small) & (Δy > small) & (Δx < large) & (Δy < large) &
            (ratio > oftype(ratio, 1.0e-8)) & (ratio < oftype(ratio, 1.0e8))
    end
    halpern.pid_error = batched_apply!!(
        halpern.pid_error, Δx, Δy, step_sizes.ω,
    ) do Δx, Δy, w
        safelog(Δy) - safelog(Δx) - log(w)
    end
    (; pid_valid) = halpern
    step_sizes.ω = batched_apply!!(
        step_sizes.ω, restart, pid_valid,
        step_sizes.ω, halpern.pid_error, halpern.pid_error_sum, halpern.pid_last_error, halpern.best_ω,
    ) do r, ok, w, e, s, l, best
        s_new = pid_integral_discount * s + e
        w_new = w * exp(pid_kp * e + pid_ki * s_new + pid_kd * (e - l))
        ifelse(r, ifelse(ok, w_new, best), w)
    end
    halpern.pid_error_sum = batched_apply!!(
        halpern.pid_error_sum, restart, pid_valid, halpern.pid_error, halpern.pid_error_sum,
    ) do r, ok, e, s
        ifelse(r, ifelse(ok, pid_integral_discount * s + e, zero(s)), s)
    end
    halpern.pid_last_error = batched_apply!!(
        halpern.pid_last_error, restart, pid_valid, halpern.pid_error, halpern.pid_last_error,
    ) do r, ok, e, l
        ifelse(r, ifelse(ok, e, zero(l)), l)
    end

    # remember the weight which balances the relative residuals best, for the fallback above;
    # it is recorded from the weight *after*
    # the PID update of this restart, compared with the residuals measured before it
    balance(p, ps, d, ds) = abs(log((d / ds) / (p / ps)))
    halpern.best_ω = batched_apply!!(
        halpern.best_ω, restart, primal, primal_scale, dual, dual_scale,
        halpern.best_gap, step_sizes.ω, halpern.best_ω,
    ) do r, p, ps, d, ds, gap, w, best
        ifelse(r & (balance(p, ps, d, ds) < gap), w, best)
    end
    halpern.best_gap = batched_apply!!(
        halpern.best_gap, restart, primal, primal_scale, dual, dual_scale, halpern.best_gap,
    ) do r, p, ps, d, ds, gap
        ifelse(r & (balance(p, ps, d, ds) < gap), balance(p, ps, d, ds), gap)
    end
    return nothing
end
