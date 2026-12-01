# Crossover after an OPTIMAL solve: the hook called by `solve`, and the steps of the Liu–Lu
# spiral crossover (arXiv:2409.14715, Algorithm 2). The lift, the rays, the basis and the
# linear algebra live in `components/crossover/`.

"""
    SpiralCrossover{T}(; eta = 1, omega = 1, delta = 1, gamma = 1, seed = 0, max_pushes = 10_000)

Liu–Lu spiral crossover (arXiv:2409.14715, Algorithm 2), opt-in:
`PDLP(; crossover = SpiralCrossover{Float64}())`. See [`crossover!`](@ref) and the Crossover
section of the math page.

It runs on the host, in the algorithm eltype `T`, after an `OPTIMAL` solve and within the time
left (one budget for every instance of a batch). `solve` keeps the PDLP point, with a warning,
when the crossover point is no longer `OPTIMAL` or has a larger relative KKT error.

# Fields

$(TYPEDFIELDS)
"""
@kwdef struct SpiralCrossover{T <: Real} <: AbstractCrossover
    "weight of the primal rays (divided by `omega`) and of the dual rays (multiplied by `omega`)"
    eta::T = one(T)
    "primal weight between the primal and the dual rays"
    omega::T = one(T)
    "scale of the random perturbation of the cost and of the right-hand side"
    delta::T = one(T)
    "a basic variable is fixed at a bound when its distance to it is at most `gamma` times the reduced cost"
    gamma::T = one(T)
    "seed of the perturbation (`StableRNG`); a negative seed uses the default RNG"
    seed::Int = 0
    "maximum number of pushes of each phase"
    max_pushes::Int = 10_000
end

crossover!(sol, milp, ::NoCrossover; kwargs...) = :skipped

"""
    run_crossover!(state, milp, algo, time_limit)

Run `algo.crossover` on the scaled point of an `OPTIMAL` solve, then refresh the clock, the
KKT errors and the status for the point returned to the user. Return the outcome of
[`crossover!`](@ref), `:rejected` when the PDLP point is restored (logged at debug level).

If the crossover point is no longer `OPTIMAL`, or its relative KKT error (the largest of
primal, dual and gap, as in the termination rule) is above `max(that of the PDLP point,
100 eps(T))`, warn and restore the PDLP point. A batch is restored as a whole when one instance gets worse.
"""
function run_crossover!(state::AbstractState, milp::MILP, algo::Algorithm, time_limit)
    x0, y0 = copy(state.sol.x), copy(state.sol.y)
    rel0 = relative(state.stats.err)
    outcome = crossover!(
        state.sol, milp, algo.crossover;
        zero_tol = algo.step_size.zero_tol,
        reltol = algo.termination.termination_reltol,
        time_limit,
    )
    refresh! = function ()
        state.stats.time_elapsed = current_time() - state.stats.starting_time
        kkt_errors!(state.stats.err, state.scratch, state.sol, milp, algo.generic.termination_norm)
        set_termination_status!!(state.stats, state.scratch.b1, algo.termination, algo.generic.time_limit)
        return termination_status(state.stats)
    end
    status = refresh!()
    rel1 = relative(state.stats.err)
    # below `100 eps(T)`, two errors are both rounding: neither is worse
    tiny = 100 * eps(eltype(state.sol.x))
    if status != MOI.OPTIMAL || !batched_all(identity, rel1 .<= max.(rel0, tiny))
        @warn "Crossover point rejected (status $status, relative KKT $rel1 vs $rel0 for PDLP); keeping the PDLP point"
        copyto!(state.sol.x, x0)
        copyto!(state.sol.y, y0)
        refresh!()
        outcome = :rejected
    end
    @debug "Crossover outcome" outcome
    return outcome
end

"""
    crossover!(sol, milp, cx::SpiralCrossover; zero_tol=1e-8, reltol=1e-4, time_limit=Inf)

Liu–Lu spiral crossover on `sol`, in place.

1. Lift `milp` to equality form `Ax − s = 0` with bounds on `x` and `s`.
2. Push: primal rays in `ker(A_B)` fix basic columns at a bound, then dual rays while the
   basis is short of `m` columns.
3. Basis and cleanup: snap the nonbasics, project the residual out on the basics with a
   ratio test, complete the basis (dual-active columns, then inequality slacks) and solve `A_B x_B = −A_N x_N`,
   `A_Bᵀ y = c_B`. If `x_B` leaves the bounds, keep the projected push point.
4. Accept: write the candidate when it is finite and its primal violation is at most
   `max(reltol, violation of the incoming point)`. A point that is not a vertex must also
   move the objective by at most the duality gap of `sol` (at least `reltol` relative).
   Otherwise, or on an exception, keep `sol`.

Return the outcome: `:vertex` (basic solution written), `:push_point` (a point that is not a
vertex written), `:rejected` (`sol` kept) or `:skipped` (no constraint row, or no time left in
a batch). A batched `milp` returns one outcome per instance.

`zero_tol` and `reltol` are the algorithm `zero_tol` and `termination_reltol`; the defaults
match `PDLP()`. A batched `milp` is crossed one instance at a time, and `time_limit` is one
budget for the whole batch: a later instance only sees what is left.
"""
function crossover!(
        sol::PrimalDualSolution, milp::MILP, cx::SpiralCrossover;
        zero_tol::Real = 1.0e-8,
        reltol::Real = 1.0e-4,
        time_limit::Real = Inf,
    )
    deadline = current_time() + Float64(time_limit)
    if isbatched(milp)
        # One clock for the whole batch. A spent budget keeps the later PDLP points.
        outcomes = fill(:skipped, nbinstances(milp))
        for i in 1:nbinstances(milp)
            remain = deadline - current_time()
            remain > 0 || break
            outcomes[i] = crossover!(instance(sol, i), instance(milp, i), cx; zero_tol, reltol, time_limit = remain)
        end
        return outcomes
    end
    n, m = nbvar(milp), nbcons(milp)
    m == 0 && return :skipped
    try
        allow = max(Float64(reltol), Float64(_scaled_violation(milp, sol.x)))
        # a push point may move the objective by the duality gap of the incoming point
        obj0 = Float64(dot(_host_vec(eltype(sol.x), milp.c), _host_vec(eltype(sol.x), sol.x)))
        drift = max(Float64(_duality_gap(milp, sol.x, sol.y)), Float64(reltol) * (1 + abs(obj0)))
        rng = cx.seed >= 0 ? StableRNG(cx.seed) : Random.default_rng()

        # 1. lift
        st = _new_spiral_state(milp, sol, zero_tol; deadline)
        # 2. pushes
        _spiral_pushes!(st, cx, rng, m)
        push_point = _snapshot(st)
        # 3. basis and cleanup; skipped once the budget is spent, since a dense
        #    factorization cannot be interrupted
        vertex = !_time_up(st) && _finalize_basis!(st, push_point, n)
        # 4. acceptance
        outcome = _accept_candidate!(st, push_point, milp, n, allow, vertex; obj0, drift)
        outcome == :rejected && return outcome
        copyto!(sol.x, adapt(get_backend(sol.x), st.x[1:n]))
        copyto!(sol.y, adapt(get_backend(sol.y), st.y))
        return outcome
    catch err
        @warn "SpiralCrossover failed; keeping PDLP point" exception = (err, catch_backtrace())
        return :rejected
    end
end
