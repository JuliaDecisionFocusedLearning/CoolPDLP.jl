# Liu–Lu Algo 2 lift: A_aug = [A  -I], A_aug [x; s] = 0 (full_row_rank).

const _BASIC = Int8(0)
const _AT_LB = Int8(1)
const _AT_UB = Int8(2)

"""Host working set for one spiral run. `T` is the algorithm eltype."""
mutable struct _SpiralState{T <: AbstractFloat}
    A::SparseMatrixCSC{T, Int}
    c::Vector{T}
    lv::Vector{T}
    uv::Vector{T}
    x::Vector{T}
    y::Vector{T}
    z::Vector{T}                # reduced costs c − Aᵀy
    basis::Vector{Int8}
    dual_active::Vector{Bool}
    n_basis::Int
    n_dual_active::Int
    n_basis_last::Int
    n_dual_active_last::Int
    b_work::Vector{T}
    c_work::Vector{T}
    zero_tol::T                 # = Algorithm `zero_tol`
    deadline::Float64           # absolute `current_time()`; `Inf` = no limit
    last_qr::Float64            # duration of the last factorization, in seconds
end

_recount_basics!(st::_SpiralState) = (st.n_basis = count(==(_BASIC), st.basis); st)

"""
True when the next factorization would end past the deadline.

A factorization cannot be interrupted, so the next one is assumed to take as long as the last.
"""
_time_up(st::_SpiralState) = current_time() + st.last_qr >= st.deadline

"""`ols!(x, A, b)`, recording its duration for [`_time_up`](@ref)."""
function _timed_ols!(st::_SpiralState, x, A, b)
    t0 = current_time()
    ols!(x, A, b)
    st.last_qr = current_time() - t0
    return x
end

"""Map reduced cost / bounds → nonbasic side (`_BASIC` if free)."""
function _bound_side(zj, l, u)
    if isfinite(l) && isfinite(u)
        return zj >= 0 ? _AT_LB : _AT_UB
    elseif isfinite(l)
        return _AT_LB
    elseif isfinite(u)
        return _AT_UB
    else
        return _BASIC
    end
end

_finite_inf(::Type{T}, x::Real) where {T} = isfinite(x) ? T(x) : (x > 0 ? T(Inf) : T(-Inf))

# One host copy. A matching vector is copied, a matching CSC is reused, a device array is downloaded once.
_host_vec(::Type{T}, v::AbstractVector) where {T} = (
    cpu = v isa Vector{T} ? v : adapt(CPU(), v);
    cpu isa Vector{T} && cpu !== v ? cpu : Vector{T}(cpu)
)
_host_csc(::Type{T}, A::SparseMatrixCSC{T, Int}) where {T} = A
_host_csc(::Type{T}, A::AbstractMatrix) where {T} = (
    B = A isa SparseMatrixCSC ? A : SparseMatrixCSC(A);
    B isa SparseMatrixCSC{T, Int} ? B : SparseMatrixCSC{T, Int}(B)
)
_host_bounds(::Type{T}, v::AbstractVector) where {T} = _finite_inf.(T, v isa Vector ? v : adapt(CPU(), v))

"""Largest bound or row violation of structural `x` on `milp`, on the host."""
function _scaled_violation(milp::MILP, x::AbstractVector{T}) where {T <: AbstractFloat}
    A = _host_csc(T, milp.A)
    xv = _host_vec(T, x)
    lv = _host_bounds(T, milp.lv)
    uv = _host_bounds(T, milp.uv)
    lc = _host_bounds(T, milp.lc)
    uc = _host_bounds(T, milp.uc)
    Ax = A * xv
    none = typemin(T)
    bounds_err = max(maximum(xv .- uv; init = none), maximum(lv .- xv; init = none))
    cons_err = max(maximum(Ax .- uc; init = none), maximum(lc .- Ax; init = none))
    return max(bounds_err, cons_err)
end

"""
Absolute duality gap `|cᵀx − dual objective|` of `(x, y)` on `milp`, on the host.

Same dual objective as [`kkt_errors!`](@ref), without the objective constant (it cancels).
"""
function _duality_gap(milp::MILP, x::AbstractVector{T}, y::AbstractVector) where {T <: AbstractFloat}
    A = _host_csc(T, milp.A)
    c, xv, yv = _host_vec(T, milp.c), _host_vec(T, x), _host_vec(T, y)
    lv, uv = _host_bounds(T, milp.lv), _host_bounds(T, milp.uv)
    lc, uc = _host_bounds(T, milp.lc), _host_bounds(T, milp.uc)
    z = proj_multiplier.(c .- transpose(A) * yv, lv, uv)
    pc = sum(safeprod_left.(lc, positive_part.(yv)) .- safeprod_left.(uc, negative_part.(yv)); init = zero(T))
    pv = sum(safeprod_left.(lv, positive_part.(z)) .- safeprod_left.(uv, negative_part.(z)); init = zero(T))
    return abs(dot(c, xv) - (pc + pv))
end

"""Equality form `A_aug [x; s] = 0`, slack bounds `[lc, uc]`, in `eltype(x)`."""
function _lift_boxed(milp::MILP, x::AbstractVector{T}, y::AbstractVector) where {T <: AbstractFloat}
    A0 = _host_csc(T, milp.A)
    m, n = size(A0)
    xv = _host_vec(T, x)
    yv = _host_vec(T, y)
    length(xv) == n || throw(DimensionMismatch("x"))
    length(yv) == m || throw(DimensionMismatch("y"))

    A_aug = [A0 -spdiagm(0 => ones(T, m))]
    lv = [_host_bounds(T, milp.lv); _host_bounds(T, milp.lc)]
    uv = [_host_bounds(T, milp.uv); _host_bounds(T, milp.uc)]
    c = [_host_vec(T, milp.c); zeros(T, m)]
    s = clamp.(A0 * xv, view(lv, (n + 1):(n + m)), view(uv, (n + 1):(n + m)))
    x_aug = [xv; s]
    N = n + m
    return _SpiralState(
        A_aug, c, lv, uv, x_aug, yv, zeros(T, N),
        fill(_BASIC, N), fill(false, N),
        N, 0, N, 0, zeros(T, m), zeros(T, N), zero(T),
        Inf, 0.0,
    )
end

function _project_bounds!(st::_SpiralState)
    @. st.x = clamp(st.x, st.lv, st.uv)
    return st
end

function _update_reduced_costs!(st::_SpiralState)
    mul!(st.z, transpose(st.A), st.y)
    @. st.z = st.c - st.z
    return st
end

"""Fix nonbasics near a bound / reduced-cost soft test."""
function _fix_nonbasic!(st::_SpiralState, cx::SpiralCrossover)
    γ, ε = eltype(st.x)(cx.gamma), st.zero_tol
    st.n_basis_last = st.n_basis
    for j in eachindex(st.basis)
        st.basis[j] == _BASIC || continue
        l, u, xj, zj = st.lv[j], st.uv[j], st.x[j], st.z[j]
        if l == u
            st.basis[j] = _bound_side(zj, l, u)
            continue
        end
        at_lb = isfinite(l) && (xj <= l + ε || (xj - l) <= max(γ * zj, ε))
        at_ub = isfinite(u) && (xj >= u - ε || (u - xj) <= max(-γ * zj, ε))
        if at_lb ⊻ at_ub
            st.basis[j] = at_lb ? _AT_LB : _AT_UB
        elseif at_lb && at_ub
            st.basis[j] = _bound_side(zj, l, u)
        end
    end
    return _recount_basics!(st)
end

"""Snap nonbasics to finite bounds; set `b_work = −A_N x_N` (lift `b = 0`)."""
function _improve_primal!(st::_SpiralState)
    fill!(st.b_work, zero(eltype(st.b_work)))
    for j in eachindex(st.basis)
        if st.basis[j] == _AT_LB && isfinite(st.lv[j])
            st.x[j] = st.lv[j]
        elseif st.basis[j] == _AT_UB && isfinite(st.uv[j])
            st.x[j] = st.uv[j]
        elseif st.basis[j] != _BASIC
            st.basis[j] = _BASIC
        end
    end
    _recount_basics!(st)
    for j in eachindex(st.basis)
        st.basis[j] == _BASIC || axpy!(-st.x[j], view(st.A, :, j), st.b_work)
    end
    return st
end

"""
Perturbed cost of the primal rays: `c̃ = c / (‖c‖∞ + 1) + δ_c`, `δ_c ~ U[0, delta]` per column.

Liu–Lu, "Perturbation" paragraph of Section 3, and the authors' `perturb_cost!`. `c` is
normalized, so the perturbation is already relative to its magnitude: it is the same ray
direction as `c + (‖c‖∞ + 1) δ_c`. The perturbation is deliberately of the order of the
normalized cost, since it is there to draw varied directions in `ker(A_B)`, and the ratio test
sets the step. The sign is flipped on columns bounded above only, so the ray moves them toward
their bound.
"""
function _perturb_cost!(st::_SpiralState{T}, cx::SpiralCrossover, rng) where {T}
    δ, nrm = T(cx.delta), norm(st.c, Inf) + one(T)
    for j in eachindex(st.c_work)
        r = T(rand(rng)) * δ
        isfinite(st.uv[j]) && !isfinite(st.lv[j]) && (r = -r)
        st.c_work[j] = r + st.c[j] / nrm
    end
    return st
end

function _perturb_rhs!(st::_SpiralState{T}, cx::SpiralCrossover, rng) where {T}
    δ = T(cx.delta)
    for i in eachindex(st.b_work)
        st.b_work[i] = T(rand(rng)) * δ
    end
    return st
end

"""Fresh lift of `sol`. Every ray stops at the same absolute `deadline`."""
function _new_spiral_state(milp, sol, zero_tol; deadline)
    st = _lift_boxed(milp, sol.x, sol.y)
    # `zero_tol` is tuned for Float64: below ~eps(T), the rays follow rounding noise
    T = eltype(st.x)
    st.zero_tol = max(T(zero_tol), 1000 * eps(T))
    st.deadline = deadline
    _project_bounds!(st)
    return st
end
