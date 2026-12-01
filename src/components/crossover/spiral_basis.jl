# Basis completion and cleanup (Algo 2 finalize; host LinearAlgebra).

"""
Columns to add so `basics` reaches `m` independent columns, taken from `groups` in order.

`basics` is kept as a block. Each group is searched by a column-pivoted QR on the orthogonal
complement of the columns kept so far, the same role as the reference Schur step: a global
pivot on `vcat(basics, extra)` can demote a column the pushes just left basic. The QR
pivots on column norms, so the order of the groups is what gives one kind of column priority.
"""
function _extend_basics(
        basics::Vector{Int}, groups::Vector{Vector{Int}}, A::AbstractMatrix, m::Int;
        FB = nothing,
    )
    T = eltype(A)
    kept = copy(basics)
    for extra in groups
        length(kept) >= m && break
        isempty(extra) && continue
        if isempty(kept)
            add, _ = qr_keep(extra, A, m)
        else
            # `FB`: the pivoted QR of `A[:, basics]` when the caller already has it.
            F = length(kept) == length(basics) && !isnothing(FB) ? FB :
                qr(Matrix{T}(A[:, kept]), ColumnNorm())
            r = qr_numrank(F)
            r < length(kept) && return Int[]
            Fcomp = qr((F.Q' * Matrix{T}(A[:, extra]))[(r + 1):end, :], ColumnNorm())
            add = extra[Fcomp.p[1:min(qr_numrank(Fcomp), m - r)]]
        end
        append!(kept, add)
    end
    return length(kept) == m ? kept : Int[]
end

"""
Rank of the columns the pushes left basic. No column of that set is dropped.

More than `m` basics, or a rank-deficient set: leave the push point. The
replacement basis would pin an interior column, and its basic solution can
leave the bounds. Fewer than `m`: the current basics stay, and the completion takes the
dual-active columns, then, when they are not enough, the slacks of inequality rows (they
keep `A_B` well conditioned and have room on both sides).
"""
function _linear_independence!(st::_SpiralState)
    m = size(st.A, 1)
    _update_reduced_costs!(st)
    basics = findall(==(_BASIC), st.basis)
    # Thinning an oversized basic set is what makes `x_B` leave the box.
    length(basics) > m && return false

    # `kept` holds every current basic column (the completion only adds), so none is demoted
    function _commit!(kept::Vector{Int})
        st.basis[kept] .= _BASIC
        return _recount_basics!(st).n_basis == m
    end

    try
        FB = nothing
        if !isempty(basics)
            keep, FB = qr_keep(basics, st.A, m)
            # Replacing a dependent basic set would pin one of its columns.
            length(keep) < length(basics) && return false
            length(basics) == m && return _commit!(basics)
        end
        n = length(st.basis) - m
        free_slack(j) = j > n && st.lv[j] < st.uv[j]
        pick(f) = findall(j -> st.basis[j] != _BASIC && f(j), eachindex(st.basis))
        # Slacks before the dual-active columns lost vertices on Netlib (share2b in Float32),
        # so the inequality slacks only fill what the dual-active columns cannot.
        groups = [pick(j -> st.dual_active[j]), pick(j -> !st.dual_active[j] && free_slack(j))]
        kept = _extend_basics(basics, groups, st.A, m; FB)
        length(kept) == m || return false
        return _commit!(kept)
    catch
        return false
    end
end

"""`A_B x_B = b − A_N x_N`, then `A_Bᵀ y = c_B`, from one dense LU of `A_B`.

`x_B` is written only when it already lies within the bounds, up to
`zero_tol`. Projecting a basic solution from outside the box leaves the
nullspace of the lift.
"""
function _solve_basic!(st::_SpiralState)
    m = size(st.A, 1)
    basic = findall(==(_BASIC), st.basis)
    length(basic) == m || return false
    T = eltype(st.x)
    AB = Matrix{T}(st.A[:, basic])
    try
        F = lu(AB)
        xb = F \ Vector{T}(st.b_work)
        yb = transpose(F) \ Vector{T}(st.c[basic])
        (any(!isfinite, xb) || any(!isfinite, yb)) && return false
        ε = st.zero_tol
        for (k, j) in enumerate(basic)
            xj, l, u = xb[k], st.lv[j], st.uv[j]
            isfinite(l) && xj < l - ε && return false
            isfinite(u) && xj > u + ε && return false
        end
        st.x[basic] = xb
        st.y = yb
    catch
        return false
    end
    return true
end

"""Square solve. Basic columns already within `zero_tol` of a bound are snapped."""
function _cleanup!(st::_SpiralState)
    st.n_basis == size(st.A, 1) || return false
    _solve_basic!(st) || return false
    for j in eachindex(st.basis)
        st.basis[j] == _BASIC && (st.x[j] = clamp(st.x[j], st.lv[j], st.uv[j]))
    end
    _update_reduced_costs!(st)
    return true
end

"""Near-bound snap on structural variables `1:n`, at the algorithm `zero_tol`."""
function _snap_structural!(st::_SpiralState, n::Int)
    tol = st.zero_tol
    for j in 1:n
        l, u, xj = st.lv[j], st.uv[j], st.x[j]
        isfinite(l) && abs(xj - l) <= tol && (st.x[j] = l)
        isfinite(u) && abs(xj - u) <= tol && (st.x[j] = u)
    end
    return st
end

"""Copy of the iterate and basis after the pushes. A failed cleanup must not erase them."""
function _snapshot(st::_SpiralState)
    return (; x = copy(st.x), y = copy(st.y), basis = copy(st.basis), n_basis = st.n_basis)
end

function _restore!(st::_SpiralState, snap)
    copyto!(st.x, snap.x)
    copyto!(st.y, snap.y)
    copyto!(st.basis, snap.basis)
    st.n_basis = snap.n_basis
    return st
end

"""
Absorb the primal residual `−A_N x_N − A_B x_B` on the basic columns, nonbasics fixed.

One least-squares step `Δx_B = argmin ‖A_B Δx_B − r‖` ([`ols!`](@ref)), cut by a ratio test.
The basic column that blocks the step becomes nonbasic at that bound, and the step is
repeated, at most `maxit` times. Expects `b_work = −A_N x_N` ([`_improve_primal!`](@ref)).
"""
function _project_residual!(st::_SpiralState{T}; maxit::Int = 50) where {T}
    ε = st.zero_tol
    for _ in 1:maxit
        _time_up(st) && break
        B = findall(==(_BASIC), st.basis)
        isempty(B) && break
        AB = st.A[:, B]
        r = st.b_work - AB * st.x[B]
        norm(r, Inf) <= ε && break
        Δ = _timed_ols!(st, zeros(T, length(B)), AB, r)
        α, kb = one(T), 0
        for (k, j) in enumerate(B)
            d = Δ[k]
            bound = d > ε ? st.uv[j] : d < -ε ? st.lv[j] : T(Inf)
            isfinite(bound) || continue
            t = max((bound - st.x[j]) / d, zero(T))
            t < α && ((α, kb) = (t, k))
        end
        for (k, j) in enumerate(B)
            st.x[j] += α * Δ[k]
        end
        kb == 0 && break
        j = B[kb]
        st.basis[j] = Δ[kb] > 0 ? _AT_UB : _AT_LB
        st.x[j] = Δ[kb] > 0 ? st.uv[j] : st.lv[j]
        axpy!(-st.x[j], view(st.A, :, j), st.b_work)
        _recount_basics!(st)
    end
    return st
end

"""
Basis from the pushes, then the square cleanup. Whether the result is a vertex.

The nonbasics are snapped to their bounds and the residual is projected out first
([`_project_residual!`](@ref)), so the square solve has less to absorb. It is refused when
`x_B` is outside the bounds, and the point stays the projected push point.
"""
function _finalize_basis!(st::_SpiralState, snap, n::Int)
    _improve_primal!(st)
    _project_residual!(st)
    vertex = _linear_independence!(st)
    if vertex
        _improve_primal!(st)
        vertex = _cleanup!(st)
        # a failed square solve may have moved the basis, not the point
        vertex || _project_residual!(st)
    end
    _snap_structural!(st, n)
    return vertex
end

"""
Outcome for the structural part of `st`: `:vertex`, `:push_point` or `:rejected`.

The candidate is the current point (a vertex when `vertex`), or the push point `snap` when
the current one is too violated. It must be finite, with an absolute primal violation at most
`allow`; otherwise the outcome is `:rejected` and the incoming point stays. A point that is not
a vertex must also keep its objective within `drift` of `obj0`, the incoming objective: with an
unabsorbed residual, the pushes can trade feasibility for a lower objective.
"""
function _accept_candidate!(
        st::_SpiralState, snap, milp::MILP, n::Int, allow::Float64, vertex::Bool;
        obj0::Float64, drift::Float64,
    )
    if any(!isfinite, view(st.x, 1:n)) || any(!isfinite, st.y)
        @warn "SpiralCrossover produced non-finite values; keeping PDLP point"
        return :rejected
    end
    viol = Float64(_scaled_violation(milp, view(st.x, 1:n)))
    if !isfinite(viol) || viol > allow
        vertex = false
        _restore!(st, snap)
        _snap_structural!(st, n)
        viol = Float64(_scaled_violation(milp, view(st.x, 1:n)))
    end
    if !isfinite(viol) || viol > allow
        @warn "SpiralCrossover primal violation above the incoming point; keeping PDLP point"
        return :rejected
    end
    vertex && return :vertex
    shift = abs(Float64(dot(view(st.c, 1:n), view(st.x, 1:n))) - obj0)
    if !(shift <= drift)
        @warn "SpiralCrossover push point moves the objective by $shift, above the duality gap $drift of the incoming point; keeping PDLP point"
        return :rejected
    end
    return :push_point
end
