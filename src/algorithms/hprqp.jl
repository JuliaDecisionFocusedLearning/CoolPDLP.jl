"""
    HPRQP(args...; kwargs...)

Shortcut for [`Algorithm{HPRQP}`](@ref): restarted Halpern Peaceman-Rachford method for convex
quadratic programs, after [HPR-QP](https://github.com/PolyU-IOR/HPR-QP) (Chen, Sun, Yuan, Zhang
and Zhao, 2025).

Unlike [`HPDLP`](@ref), which linearizes the objective at the current iterate and must shrink its
step size by `‖Q‖`, the objective is linearized at an auxiliary variable `w` with the proximal
term `σ (λ_Q I - Q)`, so the steps only depend on `‖A‖`, and restarts measure the fixed-point
residual in the metric of that splitting (see [`hprqp_metric_norm!!`](@ref)).

The primal step `σ = η / ω` (with `η = invnorm_scaling / ‖A‖` fixed) starts at the smaller of
`‖b‖ / ‖c‖` and about `1 / ‖Q‖`, then is set at each restart by minimizing HPR-QP's model of the convergence rate, see
[`optimal_sigma!!`](@ref). A diagonal sparse `Q` is handled exactly, with `λ_Q I` replaced by
`Diagonal(Q)` in the proximal term (see [`proximal_diagonal`](@ref)).

The defaults follow HPR-QP: eigenvalue bounds `1.05 ‖A‖²` and `1.05 ‖Q‖` (`invnorm_scaling =
1/√1.05`), decays `0.2` (sufficient), `0.8` (necessary) and `0.5` (artificial, see
[`HPRQPParameters`](@ref) for its second value), a restart at the first check, a check every `100`
iterations, and Curtis-Reid, Ruiz and Pock-Chambolle scaling. The termination test uses the relative
KKT errors of HPR-QP (`relative_kkt = Val(:pdqp)`, see [`kkt_errors!`](@ref); `Val(:pdlp)` selects
those of PDLP) with the reduced costs `z̄` of the splitting. `bound_multiplier` therefore only applies
to the initial KKT errors.

HPR-QP's variant for problems whose variables are mostly free, which leaves the term in `Aᵀ` out of
the step on `w`, is not implemented.

Of the step size options, `primal_weight_damping` has no effect, and `zero_tol` only applies to the
initial `σ`. Neither has `restart_batch_aggregation`: every instance of a batch restarts, and updates
its `σ`, on its own.
"""
abstract type HPRQP <: AbstractAlgorithmKind end

function (::Type{HPRQP})(args...; kwargs...)
    return Algorithm{HPRQP}(
        args...;
        invnorm_scaling = 1 / sqrt(1.05),
        sufficient_decay = 0.2,
        necessary_decay = 0.8,
        artificial_decay = 0.5,
        check_every = 100,
        curtis_reid_iter = 10,
        relative_kkt = Val(:pdqp),
        kwargs...
    )
end

supports_quadratic(::Algorithm{HPRQP}) = true

"""
    HPRQPParameters

Parameters of [`HPRQP`](@ref) that the other algorithms do not read. The defaults are the constants
of the released HPR-QP code.

# Fields

$(TYPEDFIELDS)
"""
struct HPRQPParameters{T <: Number}
    "reflection coefficient `γ` of the Halpern iteration, as in [`HalpernParameters`](@ref)"
    reflection_coefficient::T
    "value of `artificial_decay` once the fixed-point residual fell below `late_threshold` times that of the first check"
    late_artificial_decay::T
    "see `late_artificial_decay`"
    late_threshold::T
    "decay rate of the weight of the current estimate of `σ` against the best `σ` so far, see [`blend_sigma`](@ref)"
    sigma_blending::T
    "relative errors below which `σ` is corrected by the square root of the ratio of the dual and primal errors"
    sigma_correction_start::T
    "relative errors below which `σ` is corrected by that ratio itself"
    sigma_correction_full::T
    "largest correction of `σ`, up or down"
    sigma_correction_max::T
end

function specific_parameters(
        ::Type{HPRQP}, ::Type{T}; reflection_coefficient = 1.0, late_artificial_decay = 0.2,
        late_threshold = 0.1, sigma_blending = 0.05, sigma_correction_start = 9.0e-10,
        sigma_correction_full = 5.0e-10, sigma_correction_max = 100.0,
    ) where {T}
    return HPRQPParameters{T}(
        reflection_coefficient, late_artificial_decay, late_threshold, sigma_blending,
        sigma_correction_start, sigma_correction_full, sigma_correction_max,
    )
end

"""
    HPRQPState

The Halpern iterate is `(z, w, Aᵀy)`: carrying `Aᵀy` along saves a product by `Aᵀ` at each step, as
in HPR-QP.

# Fields

$(TYPEDFIELDS)
"""
@kwdef mutable struct HPRQPState{
        T <: Number,
        V <: AbstractVecOrMat{T},
        SS <: StepSizes,
        Sc <: Scratch,
        HS <: HalpernStats,
        CS <: ConvergenceStats,
        IW <: InfeasibilityWorkspace,
        B <: BatchedNumber,
    } <: AbstractHalpernState{T, V}
    "primal-dual part `(x̄, ȳ)` of the image of the Halpern iterate by the last step, which is the reported solution"
    sol::PrimalDualSolution{T, V}
    "primal-dual part of the Halpern iterate"
    z::PrimalDualSolution{T, V}
    "primal-dual part of the Halpern anchor"
    z_anchor::PrimalDualSolution{T, V}
    "auxiliary variable `w` of the Halpern iterate, at which the objective is linearized"
    w::V
    "image `w̄` of `w` by the last step"
    w_bar::V
    "auxiliary variable of the anchor"
    w_anchor::V
    "`Aᵀy` of the Halpern iterate"
    aty::V
    "`Aᵀȳ` of the image of the last step"
    aty_bar::V
    "`Aᵀy` of the anchor"
    aty_anchor::V
    "reduced costs `z̄` of the last measured step, read by the termination test"
    z_bar::V
    "diagonal `Λ` of the proximal operator of the `w` step, see [`proximal_diagonal`](@ref)"
    λ_Qv::V
    "primal scratch"
    buf1::V
    "primal scratch"
    buf2::V
    "primal scratch"
    buf3::V
    "step sizes, where `η / ω` is the primal step `σ` of HPR-QP and `1 / η²` its `λ_A`"
    step_sizes::SS
    "fixed-point residual of the first check, against which `late_threshold` compares"
    fpe_reference::B
    "primal step `σ` in use when the smallest fixed-point residual so far was measured"
    best_σ::B
    "smallest fixed-point residual measured at a check so far"
    best_fpe::B
    "per-column scratch"
    t1::B
    "per-column scratch"
    t2::B
    "per-column scratch"
    t3::B
    "scratch space"
    scratch::Sc
    "Halpern and restart bookkeeping (its PID fields are unused)"
    halpern::HS
    "convergence stats"
    stats::CS
    "infeasibility detection buffers"
    infeas::IW
end

nbinstances((; sol)::HPRQPState) = nbinstances(sol)
function instance(state::HPRQPState, i::Int)
    return HPRQPState(
        instance(state.sol, i),
        instance(state.z, i),
        instance(state.z_anchor, i),
        instance_vec(state.w, i),
        instance_vec(state.w_bar, i),
        instance_vec(state.w_anchor, i),
        instance_vec(state.aty, i),
        instance_vec(state.aty_bar, i),
        instance_vec(state.aty_anchor, i),
        instance_vec(state.z_bar, i),
        instance_vec(state.λ_Qv, i),
        instance_vec(state.buf1, i),
        instance_vec(state.buf2, i),
        instance_vec(state.buf3, i),
        instance(state.step_sizes, i),
        instance_num(state.fpe_reference, i),
        instance_num(state.best_σ, i),
        instance_num(state.best_fpe, i),
        instance_num(state.t1, i),
        instance_num(state.t2, i),
        instance_num(state.t3, i),
        instance(state.scratch, i),
        instance(state.halpern, i),
        instance(state.stats, i),
        instance(state.infeas, i),
    )
end

"See [`ray_candidates`](@ref) for HPDLP."
ray_candidates(state::HPRQPState) = ((state.sol, state.z_anchor), (state.sol, nothing))

"""
    termination_rule(state::HPRQPState, algo)

The termination test reads the reduced costs `z̄` of the splitting, so `bound_multiplier` is ignored.

The part of `c + Q x̄ - Aᵀȳ` that points into a finite bound is no substitute for them: the dual
residual of a problem whose variables are all bounded would then be zero at any point, and the updates
of `σ` which compare it with the primal residual would shrink `σ` until nothing moves.
"""
function termination_rule(state::HPRQPState, algo::Algorithm{HPRQP})
    return algo.termination.relative_kkt, algo.generic.termination_norm, GivenMultipliers(state.z_bar)
end

function initialize(
        milp::MILP{T},
        sol::PrimalDualSolution{T, V},
        algo::Algorithm{HPRQP};
        starting_time::Float64
    ) where {T, V}
    (; A, At, Q) = milp
    params = algo.step_size
    (; invnorm_scaling) = params
    norm_A = spectral_norm(A, At, params)
    norm_Q = quadratic_norm(Q, params)
    η0 = iszero(norm_A) ? one(T) : invnorm_scaling * inv(norm_A)
    # HPR-QP starts from σ = ‖b‖ / ‖c‖, which `primal_weight_init` inverts; here `σ ‖Q‖` also starts
    # below one, without which a large `Q` needs many restarts to correct `σ`
    ω = batched_expand(sol.x, η0 .* primal_weight_init(milp, params))
    ω = quadratic_primal_weight!!(ω, Q, norm_A, norm_Q)
    η = batched_expand(sol.x, η0)
    step_sizes = StepSizes(; η, ω, norm_A, norm_Q)
    aty = mul!(similar(sol.x), At, sol.y)
    scratch = Scratch(sol)
    halpern = HalpernStats(sol, ω)
    # the first check restarts no matter what: with no reference residual (`Inf`),
    # the sufficient decay criterion always holds
    halpern.fpe_pending = batched_apply!!(zero, halpern.fpe_pending, halpern.fpe_pending)
    # the error history is seeded with the starting point, so its errors must be filled already
    err = KKTErrors(sol)
    kkt_errors!(err, scratch, sol, milp, termination_rule(algo)...)
    # the initial KKT errors cost one product by `A` and one by `Aᵀ`, and `aty` another one
    stats = ConvergenceStats(err; ray = zero(sol), starting_time, extra_products = 3)
    num(v) = batched_expand(sol.x, convert(T, v))
    return HPRQPState(;
        sol, z = copy(sol), z_anchor = copy(sol),
        w = copy(sol.x), w_bar = copy(sol.x), w_anchor = copy(sol.x),
        aty, aty_bar = copy(aty), aty_anchor = copy(aty), z_bar = zero(sol.x),
        λ_Qv = proximal_diagonal(Q, norm_Q ./ invnorm_scaling^2, sol.x),
        buf1 = similar(sol.x), buf2 = similar(sol.x), buf3 = similar(sol.x),
        step_sizes, fpe_reference = num(Inf),
        best_σ = batched_apply!!(/, batched_similar(ω), η, ω), best_fpe = num(Inf),
        t1 = num(0), t2 = num(0), t3 = num(0),
        scratch, halpern, stats, infeas = InfeasibilityWorkspace(sol),
    )
end

"""
    proximal_diagonal(Q, λ_Q, x)

Return the diagonal of the proximal operator `Λ ⪰ Q` of the `w` step of HPR-QP, shaped like `x`:
`diag(Q)` if `Q` is a sparse matrix with entries on its diagonal only, which makes the step exact,
and `λ_Q` everywhere otherwise, including for a [`BatchScaledMatrix`](@ref).

The test runs once, on a host copy of the sparsity structure, so that the iterates are the same with
every matrix format and backend.
"""
function proximal_diagonal(Q::AbstractMatrix, λ_Q::BatchedNumber, x::AbstractVecOrMat)
    return fill!(similar(x), true) .*= transpose(λ_Q)
end
function proximal_diagonal(Q::GPUSparseMatrix, λ_Q::BatchedNumber, x::AbstractVecOrMat)
    return proximal_diagonal(SparseMatrixCSC(Q), λ_Q, x)
end
function proximal_diagonal(Q::SparseMatrixCSC, λ_Q::BatchedNumber, x::AbstractVecOrMat{T}) where {T}
    v = fill!(similar(x), true)
    if isquadratic(Q) && isdiag(Q)
        return v .*= adapt(get_backend(x), Vector{T}(diag(Q)))
    end
    return v .*= transpose(λ_Q)
end

"""
    check_pass!(state::HPRQPState, milp, algo, prog = NoProgress())

Run one block of `check_every` steps (the first and the last one measuring the fixed-point residual),
the termination check, the restarts and the update of `σ`, and return whether to stop (see
[`solve!`](@ref)).
"""
function check_pass!(
        state::HPRQPState,
        milp::MILP,
        algo::Algorithm{HPRQP},
        prog = NoProgress()
    )
    # as in HPR-QP (`main_update!`), the reference residual of a restart cycle is that of its
    # first step, not the one which triggered the restart: hence a measured first step
    step!(state, milp, algo, Val(true))
    seed_fixed_point_error!(state.halpern)
    next_progress!(prog, state)
    @trace for _ in 1:(algo.generic.check_every - 2)
        step!(state, milp, algo, Val(false))
        next_progress!(prog, state)
    end
    step!(state, milp, algo, Val(true))
    next_progress!(prog, state)
    must_terminate = termination_check!(state, milp, algo)
    restart_check!(state, algo, must_terminate)
    restart!(state, milp, algo)
    return must_terminate
end

"""
    step!(state::HPRQPState, milp, algo, Val(measured))

Apply one step of HPR-QP (`kernels.jl` of HPR-QP), with `σ = η / ω`, `σ_d = η ω = 1 / (σ λ_A)`:

    x̄ = proj_[lv, uv](x + σ (Aᵀy - c - Q w))
    x̂ = 2x̄ - x
    w̄½ = (σ Λ w + x̂) / (1 + σ Λ)
    x̃ = x̂ + σ (Q w - Q w̄½)
    ȳ = y - σ_d A x̃ - σ_d proj_[-uc, -lc](y / σ_d - A x̃)
    w̄ = w̄½ + σ (Aᵀȳ - Aᵀy) / (1 + σ Λ)

where `Λ` is the [`proximal_diagonal`](@ref) and `x̃` the symmetric Gauss-Seidel correction of HPR-QP,
followed by the reflected Halpern combination of `(x, y, w, Aᵀy)` with their images and the
anchor. A step costs one product by each of `A` and `Aᵀ`, and two by `Q`.

With `Val(true)`, the fixed-point residual is also stored in `state.halpern.fpe` (two more products by
`Q`), and the reduced costs `z̄ = (x̄ - (x + σ (Aᵀy - c - Q w))) / σ` in `state.z_bar`.
"""
function step!(
        state::HPRQPState{T}, milp::MILP{T}, algo::Algorithm{HPRQP}, ::Val{measured},
    ) where {T, measured}
    (; sol, z, z_anchor, w, w_bar, w_anchor, aty, aty_bar, aty_anchor, z_bar, λ_Qv) = state
    (; step_sizes, scratch, halpern, buf1, buf2) = state
    (; c, lv, uv, A, At, Q, lc, uc) = milp
    (; η, ω) = step_sizes
    σ = transpose(batched_apply!!(/, scratch.b1, η, ω))
    σd = transpose(batched_apply!!(*, scratch.b2, η, ω))

    # a frozen instance of a batch keeps `(x̄, ȳ)`, `z̄`, `z`, `w` and `Aᵀy` (see `active_mask`)
    active = active_mask(state.stats)
    Qw = mul_quadratic!(scratch.z, Q, w)
    masked_broadcast!(sol.x, active, z.x, σ, aty, c, Qw, lv, uv) do x, σ, aty, c, Qw, l, u
        clamp(x + σ * (aty - c - Qw), l, u)
    end
    if measured
        masked_broadcast!(z_bar, active, sol.x, z.x, σ, aty, c, Qw) do xb, x, σ, aty, c, Qw
            (xb - (x + σ * (aty - c - Qw))) / σ
        end
    end
    x_hat = @. scratch.x = 2 * sol.x - z.x
    # first half of the `w` step
    @. w_bar = (σ * λ_Qv * w + x_hat) / (1 + σ * λ_Qv)
    # symmetric Gauss-Seidel: the `y` step sees `x̂ + σ (Q w - Q w̄½)` rather than `x̂`, as in
    # `update_y_cpu!` of HPR-QP; without it, the iteration is not the one whose convergence
    # HPR-QP proves, and it oscillates (e.g. on DUAL2)
    Qw_half = mul_quadratic!(buf1, Q, w_bar)
    x_sgs = @. buf2 = x_hat + σ * (Qw - Qw_half)
    A_x_sgs = mul!(scratch.y, A, x_sgs)
    masked_broadcast!(dual_update, sol.y, active, z.y, σd, A_x_sgs, lc, uc)
    mul!(aty_bar, At, sol.y)
    # second half of the `w` step
    @. w_bar += σ * (aty_bar - aty) / (1 + σ * λ_Qv)

    if measured
        halpern.fpe = hprqp_metric_norm!!(
            halpern.fpe, state, Q, sol.x, z.x, sol.y, z.y, w_bar, w, aty_bar, aty
        )
    end
    γ = algo.specific.reflection_coefficient
    k = batched_apply!!(k -> (k + 1) / (k + 2), scratch.b1, halpern.inner)
    halpern_combine!(z.x, k, γ, sol.x, z_anchor.x, active)
    halpern_combine!(z.y, k, γ, sol.y, z_anchor.y, active)
    halpern_combine!(w, k, γ, w_bar, w_anchor, active)
    halpern_combine!(aty, k, γ, aty_bar, aty_anchor, active)
    halpern.inner = masked_apply!!(k -> k + 1, halpern.inner, active, halpern.inner)
    halpern.total += 1
    state.stats.kkt_passes += 1
    return nothing
end

"""
    hprqp_metric_norm!!(dest, state, Q, x1, x0, y1, y0, w1, w0, aty1, aty0)

Compute the norm of `Δ = (x1, y1, w1) - (x0, y0, w0)` in the metric `M` of HPR-QP (`compute_M_norm!`
in `algorithm.jl` of HPR-QP), column by column, into `dest`. With `σ` the primal step and `Λ` the
[`proximal_diagonal`](@ref):

    M₂ = ‖Δx‖² / σ - 2 ⟨Q Δw, Δx⟩ + 2 ⟨Aᵀ Δy, Δx⟩
    M₁ = σ λ_A ‖Δy‖² - 2σ ⟨Q Δw, Aᵀ Δy⟩ + σ ⟨Λ Δw, Q Δw⟩
    M₃ = σ² ⟨Aᵀ Δy, (I + σ Λ)⁻¹ Q Aᵀ Δy⟩
    ‖Δ‖_M = √(max(M₂ + max(M₁, 0), 0) + max(M₃, 0))

`Aᵀ Δy` comes from `aty1` and `aty0`, so this costs two products by `Q`.

It leaves the coefficients of the model of [`optimal_sigma!!`](@ref) for `Δ` in `state.t1` (`a`),
`state.t2` (`b`) and `state.buf3` (`q`).
"""
function hprqp_metric_norm!!(
        dest::BatchedNumber, state::HPRQPState, Q::AbstractMatrix,
        x1::AbstractVecOrMat, x0::AbstractVecOrMat, y1::AbstractVecOrMat, y0::AbstractVecOrMat,
        w1::AbstractVecOrMat, w0::AbstractVecOrMat, aty1::AbstractVecOrMat, aty0::AbstractVecOrMat,
    )
    (; buf1, buf2, buf3, λ_Qv, step_sizes, scratch) = state
    (; η, ω) = step_sizes
    # b = ‖Δx‖² and a = λ_A ‖Δy‖² - 2⟨QΔw, AᵀΔy⟩ + ⟨ΛΔw, QΔw⟩, with `λ_A = 1 / η²`
    Δw = @. buf1 = w1 - w0
    QΔw = mul_quadratic!(scratch.z, Q, Δw)
    ΛΔwQΔw = colsum!!(scratch.b2, @. buf2 = λ_Qv * Δw * QΔw)
    Δy2 = colsum!!(scratch.b1, @. scratch.y = (y1 - y0)^2)
    state.t1 = batched_apply!!((y2, l, η) -> y2 / η^2 + l, state.t1, Δy2, ΛΔwQΔw, η)
    AtΔy = @. buf3 = aty1 - aty0
    QΔwAtΔy = colsum!!(scratch.b1, @. buf2 = QΔw * AtΔy)
    state.t1 = batched_apply!!((a, q) -> a - 2q, state.t1, state.t1, QΔwAtΔy)
    Δx = @. scratch.x = x1 - x0
    # M₂ = b / σ + 2⟨AᵀΔy - QΔw, Δx⟩
    cross = colsum!!(scratch.b1, @. buf2 = (AtΔy - QΔw) * Δx)
    state.t2 = colsum!!(state.t2, @. buf2 = Δx^2)
    # M₁ = σ a
    dest = batched_apply!!(dest, state.t1, state.t2, cross, η, ω) do a, b, x, η, ω
        max(b * ω / η + 2x + max(η / ω * a, zero(a)), zero(a))
    end
    # qᵢ = (AᵀΔy)ᵢ (QAᵀΔy)ᵢ and M₃ = σ² Σᵢ qᵢ / (1 + σΛᵢ)
    QAtΔy = mul_quadratic!(scratch.z, Q, AtΔy)
    @. buf3 = AtΔy * QAtΔy
    σ = transpose(batched_apply!!(/, scratch.b2, η, ω))
    m3 = colsum!!(scratch.b1, @. buf2 = buf3 / (1 + σ * λ_Qv))
    return batched_apply!!(dest, dest, m3, η, ω) do m, m3, η, ω
        sqrt(m + max((η / ω)^2 * m3, zero(m)))
    end
end

"""
    restart_check!(state::HPRQPState, algo, must_terminate)

Decide, instance by instance, whether to restart, with the rules of HPR-QP (`check_restart` in
`algorithm.jl`): those of [`halpern_restart_check!`](@ref), with an artificial decay which drops to
`late_artificial_decay` once the residual fell below `late_threshold` times that of the first check.
"""
function restart_check!(state::HPRQPState, algo::Algorithm{HPRQP}, must_terminate)
    (; halpern) = state
    (; artificial_decay) = algo.restart
    (; late_artificial_decay, late_threshold) = algo.specific
    state.fpe_reference = batched_apply!!(state.fpe_reference, state.fpe_reference, halpern.fpe) do ref, r
        ifelse(isinf(ref), r, ref)
    end
    state.t1 = batched_apply!!(state.t1, state.fpe_reference, halpern.fpe) do ref, r
        ifelse(r > late_threshold * ref, artificial_decay, late_artificial_decay)
    end
    return halpern_restart_check!(
        halpern, algo.restart, must_terminate, active_mask(state.stats), state.t1
    )
end

"Number of iterations of [`optimal_sigma!!`](@ref), which leaves a relative error below `1e-5` on `σ`."
const SIGMA_BISECTIONS = 23

"""
    optimal_sigma!!(dest, state)

Minimize HPR-QP's model of the convergence rate, column by column, into `dest`:

    f(σ) = a σ + b / σ + σ² Σᵢ qᵢ / (1 + σ Λᵢ)    over σ ∈ [1e-12, 1e12]

The coefficients are left by [`hprqp_metric_norm!!`](@ref) in `state.t1`, `state.t2` and `state.buf3`;
`a` and `b` are at least `1e-12`, as in HPR-QP.

HPR-QP runs a golden-section search, on this function for a diagonal `Q` (`golden_Q_diag`), and on its
special case where all the `Λᵢ` are equal otherwise. Since `f` is convex, a bisection on the sign of
`f'` finds the same minimizer with fewer evaluations, and there is no need for a special case. Their
number is fixed, so that the search is a plain computation under Reactant.
"""
function optimal_sigma!!(dest::BatchedNumber, state::HPRQPState{T}) where {T}
    (; t1, t2, buf2, buf3, λ_Qv, scratch) = state
    lower, upper = log(1.0e-12), log(1.0e12)
    # converted here rather than in the closures: some GPUs, like Apple's, cannot hold a `Float64`
    center, ϵ = convert(T, (lower + upper) / 2), convert(T, 1.0e-12)
    middle = batched_apply!!(_ -> center, dest, dest)
    for i in 1:SIGMA_BISECTIONS
        # half the width of the bracket on `log σ`, once halved
        width = convert(T, (upper - lower) / 2^(i + 1))
        σ = transpose(batched_apply!!(exp, scratch.b2, middle))
        @. buf2 = buf3 * (2 + σ * λ_Qv) / (1 + σ * λ_Qv) / (1 + σ * λ_Qv)
        s = colsum!!(scratch.b1, buf2)
        middle = batched_apply!!(middle, middle, t1, t2, s) do t, a, b, s
            slope = max(a, ϵ) - max(b, ϵ) / exp(t) / exp(t) + exp(t) * s
            ifelse(slope > zero(slope), t - width, t + width)
        end
    end
    return batched_apply!!(exp, middle, middle)
end

"""
    restart!(state::HPRQPState, milp, algo)

At a check: keep track of the penalty `σ` of the smallest fixed-point residual so far (whether
or not the instance restarts), then for the instances selected by [`restart_check!`](@ref), blend
[`optimal_sigma!!`](@ref) for the difference between `T(z)` and the anchor into `σ` with
[`blend_sigma`](@ref), and move both the iterate and the anchor to `T(z)`, `w` and `Aᵀy` included.
Every update is masked column by column. Costs two products by `Q`.
"""
function restart!(state::HPRQPState, milp::MILP, algo::Algorithm{HPRQP})
    (; sol, z, z_anchor, w, w_bar, w_anchor, aty, aty_bar, aty_anchor) = state
    (; step_sizes, scratch, halpern, stats) = state
    (; restart, fpe) = halpern
    (; η, ω) = step_sizes
    (; primal, primal_scale, dual, dual_scale, gap, gap_scale) = stats.err
    params = algo.specific
    σ = batched_apply!!(/, scratch.b1, η, ω)
    state.best_σ = batched_apply!!(state.best_σ, fpe, state.best_fpe, σ, state.best_σ) do f, b, s, bs
        ifelse(f < b, s, bs)
    end
    state.best_fpe = batched_apply!!(min, state.best_fpe, state.best_fpe, fpe)

    # skip the model when nobody restarts, except inside a compilation, where `restart` is only
    # known at run time (the update is a no-op then)
    if within_compile() || !batched_all(!, restart)
        # only the coefficients of the model matter here, not the norm
        state.t3 = hprqp_metric_norm!!(
            state.t3, state, milp.Q, sol.x, z_anchor.x, sol.y, z_anchor.y,
            w_bar, w_anchor, aty_bar, aty_anchor,
        )
        state.t3 = optimal_sigma!!(state.t3, state)
        step_sizes.ω = batched_apply!!(
            step_sizes.ω, restart, state.t3, η, ω, fpe, state.best_fpe, state.best_σ,
            primal, primal_scale, dual, dual_scale, gap, gap_scale,
        ) do r, estimate, η, ω, f, bf, bs, p, ps, d, ds, g, gs
            η / blend_sigma(r, true, estimate, η / ω, f, bf, bs, p / ps, d / ds, g / gs, params)
        end
    end

    batched_select!(z_anchor, restart, sol)
    batched_select!(z, restart, sol)
    r = transpose(restart)
    broadcast!!(ifelse, w_anchor, r, w_bar, w_anchor)
    broadcast!!(ifelse, w, r, w_bar, w)
    broadcast!!(ifelse, aty_anchor, r, aty_bar, aty_anchor)
    broadcast!!(ifelse, aty, r, aty_bar, aty)
    finish_restart!(halpern)
    return nothing
end
