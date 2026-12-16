"""
    HPDLP(args...; kwargs...)

Shortcut for [`Algorithm{HPDLP}`](@ref): reflected restarted Halpern PDHG (r²HPDHG) of
Lu, Peng and Yang, "cuPDLPx: A Further Enhanced GPU-Based First-Order Solver for Linear
Programming", 2025, [arXiv:2507.14051](https://arxiv.org/abs/2507.14051).

Its defaults are: step size `0.998 / ‖A‖₂` (as in the paper), reflection coefficient `1`,
restarts on the fixed-point residual with decays `0.2` (sufficient), `0.5` (necessary) and
`0.36` (artificial), PID primal weight control, a check every `200` iterations and
`curtis_reid_iter = 20` Curtis-Reid iterations, which save KKT passes on Netlib.
`bound_objective_rescaling` stays off: it costs about 15 % more KKT passes on a Netlib sample
at `1e-6`.

The reflected step is `γ (2T(z) - z) + (1 - γ) z`, so `reflection_coefficient = 1` is the fully
reflected step and `1/2` is plain Halpern on `T`.

Unlike [`PDLP`](@ref), every instance of a batch restarts on its own, so
`restart_batch_aggregation` is ignored.

Its default `bound_multiplier` is [`ActiveBounds`](@ref): the primal weight controller reads
the ratio of the relative dual and primal residuals, and with [`FiniteBounds`](@ref) the dual
residual is zero for every iterate of a problem whose variables are all boxed, so the primal
weight never moves there. cuPDLPx avoids this too: it takes the reduced costs from the
projection of its primal step, so they only act where a variable is on a bound, as here.
"""
abstract type HPDLP <: AbstractAlgorithmKind end

function (::Type{HPDLP})(args...; kwargs...)
    return Algorithm{HPDLP}(
        args...;
        invnorm_scaling = 0.998,
        necessary_decay = 0.5,
        check_every = 200,
        curtis_reid_iter = 20,
        bound_multiplier = ActiveBounds(),
        bound_objective_rescaling = NoRescaling(),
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
    "reflection coefficient `γ` of the Halpern iteration (`1` is fully reflected, `1/2` is plain Halpern on the PDHG operator)"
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
    } <: AbstractState{T, V}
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


function initialize(
        milp::AbstractMILP{T},
        sol::PrimalDualSolution{T, V},
        algo::Algorithm{HPDLP};
        starting_time::Float64
    ) where {T, V}
    z = copy(sol)
    z_anchor = copy(sol)
    # after bound and objective rescaling, both norms are below one, so start from ω = 1
    ω_init = if algo.preconditioning.bound_objective_rescaling isa BoundObjectiveRescaling
        one(T)
    else
        primal_weight_init(milp, algo.step_size)
    end
    ω = batched_expand(sol.x, ω_init)
    η = batched_expand(sol.x, fixed_stepsize(milp, algo.step_size))
    step_sizes = StepSizes(; η, ω)
    K = algo.generic.kkt_type
    scratch = Scratch(K, sol, milp)
    halpern = HalpernStats(sol, ω)
    # the error history is seeded with the starting point, so its errors must be filled already
    err = KKTErrors(K, sol)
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
    solve!(state::HPDLPState, milp, algo)

Run reflected restarted Halpern PDHG until termination.

Each block of `check_every` steps measures the fixed-point residual on its first step (to
seed the reference residual of the instances which just restarted) and on its last one (for
the restart decision), then checks termination and restarts the instances which need it.
"""
function solve!(
        state::HPDLPState,
        milp::AbstractMILP,
        algo::Algorithm{HPDLP}
    )
    check_every = algo.generic.check_every
    check_every >= 2 || throw(ArgumentError("HPDLP needs `check_every >= 2`, got $check_every"))
    prog = init_progress("HPDLP iterations:", algo.generic.show_progress)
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
        milp::AbstractMILP,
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

    z ← (k+1)/(k+2) * (γ (2T(z) - z) + (1 - γ) z) + 1/(k+2) * z⁰

where `T` is the PDHG operator, `k` the number of steps since the last restart and `z⁰` the
anchor. With `Val(true)`, `T(z)` is kept in `state.sol` and the fixed-point residual
`‖z - T(z)‖_P` is stored in `state.halpern.fpe`: the termination check and the restart read
both. With `Val(false)`, the step is [`halpern_pdhg_update!`](@ref), after which the active
instances of `state.sol` hold no specified value.
"""
function step!(
        state::HPDLPState{T},
        milp::AbstractMILP{T},
        algo::Algorithm{HPDLP},
        ::Val{fixed_point_error},
    ) where {T, fixed_point_error}
    (; sol, z, z_anchor, step_sizes, scratch, halpern) = state
    γ = algo.specific.reflection_coefficient
    # a frozen instance keeps `T(z)` and `z` as they were when it terminated
    active = active_mask(state.stats)
    if fixed_point_error
        masked_copy!(sol, active, z)
        pdhg_update!(sol, scratch, step_sizes, milp, active)
        halpern.fpe = fixed_point_error!!(halpern.fpe, scratch, z, sol, milp, step_sizes)
        state.stats.extra_products += 1
        halpern_combination!(z, sol, z_anchor, scratch, halpern.inner, γ, active)
    else
        halpern_pdhg_update!(
            z, sol, z_anchor, scratch, step_sizes, halpern.inner, γ, milp, active,
        )
    end
    halpern.inner = masked_apply!!(k -> k + 1, halpern.inner, active, halpern.inner)
    halpern.total += 1
    state.stats.kkt_passes += 1
    return nothing
end

"""
    halpern_pdhg_update!(z, sol, z_anchor, scratch, step_sizes, inner, γ, milp, active)

Apply one reflected Halpern step to `z`, in place, for the instances flagged in `active` only:

    z = w * (γ * (2T(z) - z) + (1 - γ) * z) + (1 - w) * z_anchor,   w = (inner + 1) / (inner + 2)

where `T` is the PDHG update of [`pdhg_update!`](@ref) with the step sizes `step_sizes`, `inner`
is the number of steps since the last restart (one per instance of a batch) and `γ` the
reflection coefficient. This is the whole of what a step of [`HPDLP`](@ref) does to the iterates
when it does not evaluate the fixed-point residual.

`sol` is work space shaped like `z`: the method for any [`AbstractMILP`](@ref) copies `z` into
it, calls [`pdhg_update!`](@ref) on it and combines the result with `z` and `z_anchor`, one
pass over each. A problem type can specialize it to compute `T(z)` and the combination in the
same pass, without writing `T(z)` anywhere. A method may overwrite every field of `scratch` and
the active instances of `sol`, must leave `z_anchor` and `step_sizes` as they are, and must
leave the columns of the inactive instances of `z` and `sol` unchanged.

The steps that evaluate the fixed-point residual (two per check, see [`solve!`](@ref)) call
[`pdhg_update!`](@ref) instead, so a specialized method must give the same `z` as the method
for any [`AbstractMILP`](@ref) does with the `pdhg_update!` of the problem type.
"""
function halpern_pdhg_update!(
        z::PrimalDualSolution, sol::PrimalDualSolution, z_anchor::PrimalDualSolution,
        scratch::Scratch, step_sizes::StepSizes, inner::BatchedNumber, γ::Number,
        milp::AbstractMILP, active,
    )
    masked_copy!(sol, active, z)
    pdhg_update!(sol, scratch, step_sizes, milp, active)
    return halpern_combination!(z, sol, z_anchor, scratch, inner, γ, active)
end

"""
    halpern_combination!(z, Tz, z_anchor, scratch, inner, γ, active)

Combine `z`, its PDHG image `Tz` and the anchor into the next Halpern iterate, written into `z`
for the instances flagged in `active` (see [`halpern_pdhg_update!`](@ref) for the formula). The
weights are formed in `scratch.b1`.
"""
function halpern_combination!(
        z::PrimalDualSolution, Tz::PrimalDualSolution, z_anchor::PrimalDualSolution,
        scratch::Scratch, inner::BatchedNumber, γ::Number, active,
    )
    w = batched_apply!!(k -> (k + 1) / (k + 2), scratch.b1, inner)
    halpern_combine!(z.x, w, γ, Tz.x, z_anchor.x, active)
    halpern_combine!(z.y, w, γ, Tz.y, z_anchor.y, active)
    return z
end

function halpern_combine!(
        z::AbstractVecOrMat, w::BatchedNumber, γ::Number, Tz::AbstractVecOrMat, z0::AbstractVecOrMat,
        active,
    )
    wr = transpose(w)
    masked_broadcast!(z, active, wr, z, Tz, z0) do w, z, Tz, z0
        w * (γ * (2Tz - z) + (1 - γ) * z) + (1 - w) * z0
    end
    return z
end

"""
    fixed_point_error!!(dest, scratch, z, Tz, milp, step_sizes)

Compute the fixed-point residual `‖z - T(z)‖_P` in the norm of the PDHG preconditioner, scaled
by the step size `η`, column by column, into `dest`:

    ω ‖Δx‖² + ‖Δy‖² / ω + 2η ⟨Δx, Aᵀ Δy⟩

PDHG is a proximal point step in the metric `[I/τ  Aᵀ; A  I/σ]` (with the sign convention of `y`
in this package). The square is clamped below so that rounding cannot make it negative.

`‖Δx‖` and `‖Δy‖` are measured by [`primal_step_norm!!`](@ref) and [`dual_step_norm!!`](@ref),
and `Aᵀ Δy` comes from [`mul_At!`](@ref).
"""
function fixed_point_error!!(
        dest::BatchedNumber, scratch::Scratch,
        z::PrimalDualSolution, Tz::PrimalDualSolution,
        milp::AbstractMILP, step_sizes::StepSizes,
    )
    (; η, ω) = step_sizes
    Δx = @. scratch.x = z.x - Tz.x
    Δy = @. scratch.y = z.y - Tz.y
    At_Δy = mul_At!(scratch.z, milp, Δy)
    Δx_norm = primal_step_norm!!(scratch.b1, Δx, milp)
    Δy_norm = dual_step_norm!!(scratch.b2, Δy, milp)
    dest = batched_apply!!(dest, Δx_norm, Δy_norm, ω) do a, b, w
        w * a^2 + b^2 / w
    end
    cross = colsum!!(scratch.b1, @. At_Δy = Δx * At_Δy)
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
frozen instances of a batch (see [`active_mask`](@ref)) never restart.
"""
function halpern_restart_check!(
        halpern::HalpernStats, params::RestartParameters, must_terminate, active,
    )
    (; sufficient_decay, necessary_decay, artificial_decay) = params
    (; total) = halpern
    # `must_terminate` and `total` are traced under Reactant, so they are arguments rather than
    # captured by the closure
    halpern.restart = batched_apply!!(
        halpern.restart, halpern.fpe, halpern.fpe_initial, halpern.fpe_last, halpern.inner,
        must_terminate, total,
    ) do fpe, fpe0, fpe_last, inner, stop, total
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

The other instances are left untouched, since every update is masked column by column.
"""
function restart!(state::HPDLPState{T}, milp::AbstractMILP, algo::Algorithm{HPDLP}) where {T}
    (; sol, z, z_anchor, step_sizes, scratch, halpern, stats) = state
    (; restart) = halpern
    pid_update!(halpern, step_sizes, scratch, sol, z_anchor, stats.err, milp, algo.specific)
    batched_select!(z_anchor, restart, sol)
    batched_select!(z, restart, sol)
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
    pid_update!(halpern, step_sizes, scratch, sol, z_anchor, err, milp, params)

PID control of the primal weight in log space, for the instances which restart.

The error is `log(‖Δy‖ / (ω ‖Δx‖))` between the new restart point `sol` and the previous
anchor, in the norms of [`primal_step_norm!!`](@ref) and [`dual_step_norm!!`](@ref). When the
distances or the ratio of relative residuals are degenerate, the weight falls back to the one
which balanced the residuals best so far and the controller is reset.
"""
function pid_update!(
        halpern::HalpernStats, step_sizes::StepSizes, scratch::Scratch,
        sol::PrimalDualSolution, z_anchor::PrimalDualSolution, err::KKTErrors,
        milp::AbstractMILP, params::HalpernParameters,
    )
    (; restart) = halpern
    (; pid_kp, pid_ki, pid_kd, pid_integral_discount) = params
    (; primal, primal_scale, dual, dual_scale) = err
    Δx = primal_step_norm!!(scratch.b1, (@. scratch.x = sol.x - z_anchor.x), milp)
    Δy = dual_step_norm!!(scratch.b2, (@. scratch.y = sol.y - z_anchor.y), milp)

    # the logarithms are guarded so that a degenerate instance gives a finite, unused value
    safelog(a) = log(ifelse(a > zero(a), a, one(a)))

    # the guards of cuPDLPx, on the distances and on the ratio of the relative residuals
    halpern.pid_valid = batched_apply!!(
        halpern.pid_valid, restart, Δx, Δy, primal, primal_scale, dual, dual_scale,
    ) do r, Δx, Δy, p, ps, d, ds
        ratio = (d / ds) / (p / ps)
        r & (Δx > 1.0e-16) & (Δy > 1.0e-16) & (Δx < 1.0e12) & (Δy < 1.0e12) &
            (ratio > 1.0e-8) & (ratio < 1.0e8)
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
        ifelse(r & (balance(p, ps, d, ds) < gap), oftype(gap, balance(p, ps, d, ds)), gap)
    end
    return nothing
end
