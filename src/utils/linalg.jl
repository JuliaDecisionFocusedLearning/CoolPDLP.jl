"""
    GPUSparseMatrix

Union of the sparse formats that CoolPDLP implements with its own kernels.
"""
const GPUSparseMatrix = Union{GPUSparseMatrixCOO, GPUSparseMatrixCSR, GPUSparseMatrixELL}

# The formats are not wrappers around another array: say so, so that packages walking the
# wrapper chain (e.g. Reactant's `ancestor`) do not have to guess, and warn.
Adapt.parent_type(::Type{M}) where {M <: GPUSparseMatrix} = M

# The formats implement `sparse_mul!`, and `mul!` forwards to it. Vectors may be strided, like
# the column views that Krylov.jl multiplies: those on different backends throw an
# `ArgumentError` rather than fall back to the generic `mul!`, which reads `A` entry by entry.
for M in (:GPUSparseMatrixCOO, :GPUSparseMatrixCSR, :GPUSparseMatrixELL)
    @eval begin
        function LinearAlgebra.mul!(
                c::StridedVector{T}, A::$M{T}, b::StridedVector{T}, α::Number, β::Number
            ) where {T <: Number}
            return sparse_mul!(c, A, b, α, β)
        end
        function LinearAlgebra.mul!(
                c::DenseMatrix{T}, A::$M{T}, b::DenseMatrix{T}, α::Number, β::Number
            ) where {T <: Number}
            return sparse_mul!(c, A, b, α, β)
        end
    end
end

"""
    sametype_transpose(A::AbstractMatrix)

Return a matrix of the same type of `A` containing `transpose(A)` (as opposed to a `Transpose{...}` wrapper).

The default implementation is just `convert(typeof(A), transpose(A))` but it may need to be overloaded for certain matrix types.
"""
sametype_transpose(A::AbstractMatrix) = convert(typeof(A), transpose(A))

zero!(x::AbstractArray) = fill!(x, zero(eltype(x)))
one!(x::AbstractArray) = fill!(x, one(eltype(x)))

# helpers for `mul!` implementations
struct One <: Number end
Base.:*(::One, x::Number) = x
struct Zero <: Number end
Base.:*(::Zero, ::Number) = Zero()
Base.:+(x::Number, ::Zero) = x

"""
    colnorm(x)

Return the Euclidean norm of `x`, or one norm per column if `x` is batched.
"""
colnorm(v::AbstractVector) = norm(v)
colnorm(m::AbstractMatrix) = norm.(eachcol(m))

"""
    colnorm!!(dest, x)

Compute the Euclidean norm of `x`, or one norm per column if `x` is batched, into `dest`.

Unlike [`colnorm`](@ref), the batched (`AbstractMatrix`) method computes `sqrt(sum(abs2, ...))`
directly instead of `LinearAlgebra.norm`'s scaled, overflow-safe algorithm: it needs to stay a
single allocation-free, GPU-broadcastable reduction, since it runs every iteration on the hot
path (see [`primal_weight_update!!`](@ref) and [`kkt_errors!`](@ref)). This means `colnorm!!` can
over/underflow on badly scaled columns where `colnorm` would not; that tradeoff is intentional
here, since the values it norms are primal-dual residuals that are not expected to approach the
extremes of the floating-point range in practice.
"""
colnorm!!(::Number, v::AbstractVector) = norm(v)
function colnorm!!(dest::AbstractVector, m::AbstractMatrix)
    sum!(abs2, transpose(dest), m)
    dest .= sqrt.(dest)
    return dest
end

"""
    TerminationNorm

Norm in which the termination check measures the KKT errors: [`L2Norm`](@ref) (the default)
or [`LInfNorm`](@ref).
"""
abstract type TerminationNorm end

"Euclidean norm, see [`TerminationNorm`](@ref)."
struct L2Norm <: TerminationNorm end

"Largest absolute value, see [`TerminationNorm`](@ref)."
struct LInfNorm <: TerminationNorm end

"""
    BoundMultiplier

Rule by which the KKT errors split the reduced cost `c - Aᵀy` into the multiplier `z` of the
variable bounds and the dual residual `c - Aᵀy - z`: [`FiniteBounds`](@ref) or
[`ActiveBounds`](@ref).
"""
abstract type BoundMultiplier end

"""
    FiniteBounds()

A finite bound takes the reduced cost of the matching sign as its multiplier, wherever the
variable is (see [`proj_multiplier`](@ref)): the termination criterion of Applegate et al.
(2021). The dual residual of a problem whose variables are all boxed is then zero for every `y`,
and the complementarity violation `z (x - bound)` only enters the gap.
"""
struct FiniteBounds <: BoundMultiplier end

"""
    ActiveBounds()

A bound takes the reduced cost of the matching sign as its multiplier only where the variable
is on that bound (see [`proj_multiplier_active`](@ref)). Elsewhere, the reduced cost counts in
the dual residual, which therefore also measures complementarity. This is stricter than
[`FiniteBounds`](@ref).
"""
struct ActiveBounds <: BoundMultiplier end

"""
    GivenMultipliers(z)

The multipliers of the variable bounds are `z` itself, which is only read: [`HPRLP`](@ref) uses
the `z̄` of its splitting, so that the dual residual is `‖c - Aᵀy - z̄‖` and the dual objective
uses `z̄`.
"""
struct GivenMultipliers{Z <: AbstractVecOrMat} <: BoundMultiplier
    z::Z
end

"""
    colnorm!!(dest, x, norm::TerminationNorm)

Compute the norm `norm` of `x`, or one norm per column if `x` is batched, into
`dest`. An empty column has norm zero.
"""
colnorm!!(dest, x::AbstractVecOrMat, ::L2Norm) = colnorm!!(dest, x)
colnorm!!(::Number, v::AbstractVector{T}, ::LInfNorm) where {T} = mapreduce(abs, max, v; init = zero(T))
function colnorm!!(dest::AbstractVector, m::AbstractMatrix, ::LInfNorm)
    # the absolute values are nonnegative, so zero is a neutral starting point for `max`
    fill!(dest, zero(eltype(dest)))
    Base.mapreducedim!(abs, max, transpose(dest), m)
    return dest
end

"""
    coldot(a, b)

Return the scalar product of `a` and `b`, or one scalar product per column if either is batched.
"""
coldot(a::AbstractVector, b::AbstractVector) = dot(a, b)
coldot(a::AbstractVecOrMat, b::AbstractVecOrMat) = vec(sum(a .* b; dims = 1))

"""
    colsum!!(dest, x)

Compute the sum of `x`, or one sum per column if `x` is batched, into `dest`.
"""
colsum!!(::Number, v::AbstractVector) = sum(v)
function colsum!!(dest::AbstractVector, m::AbstractMatrix)
    sum!(transpose(dest), m)
    return dest
end

@inline positive_part(a::Number) = max(a, zero(a))
@inline negative_part(a::Number) = -min(a, zero(a))

@inline function safe(x::T) where {T <: AbstractFloat}
    if x == typemax(T)
        return prevfloat(x)
    elseif x == typemin(T)
        return nextfloat(x)
    else
        return x
    end
end

"""
    safeprod_left(left, right)

Compute `left * right`, except that `right` is forced to zero whenever `left` is infinite.

This is used to evaluate terms like `l * y⁺` in the dual objective, where `l` is a (possibly
infinite) constraint/variable bound and `y⁺` its associated Lagrange multiplier. The PDHG
update and [`proj_multiplier`](@ref) guarantee that the multiplier paired with an infinite
bound is mathematically zero, but not necessarily *exactly* zero in floating point (e.g. a
free row's multiplier is computed as a `σ`/`inv(σ)` round-trip that can leave a tiny nonzero
residual). Checking `iszero(right)` instead of always zeroing out would let such residuals
turn into `±Inf` (and, once several rows are summed, `Inf - Inf = NaN`) even though nothing
is actually wrong with the solution.
"""
@inline safeprod_left(left, right) = ifelse(isinf(left), zero(right), left * right)

"""
    proj_multiplier(λ, l, u)

Project `λ` onto the feasible space of the (double) Lagrange multiplier `λ⁺ - λ⁻` associated with the constraint `l ≤ x ≤ u`, where `l` and/or `u` might be infinite.
"""
@inline function proj_multiplier(λ::T, l::T, u::T) where {T <: Number}
    lmin = l == typemin(T)
    umax = u == typemax(T)
    return ifelse(
        lmin,
        ifelse(
            umax,
            zero(T),
            -negative_part(λ)
        ),
        ifelse(
            umax,
            positive_part(λ),
            λ
        )
    )
end

"""
    proj_multiplier_active(λ, x, l, u)

Part of the reduced cost `λ` that the bounds `l ≤ x ≤ u` absorb at the point `x`: `λ` itself
where it is positive and `x` is on (or below) its lower bound, or negative and `x` on (or
above) its upper bound, and zero elsewhere. An infinite bound is never reached, so this is
never more than [`proj_multiplier`](@ref) keeps.
"""
@inline function proj_multiplier_active(λ::T, x::T, l::T, u::T) where {T <: Number}
    return ifelse(λ > zero(T), ifelse(x <= l, λ, zero(T)), ifelse(x >= u, λ, zero(T)))
end

@inline finite_bound_multiplier(λ, x, l, u) = proj_multiplier(λ, l, u)

"""
    reduced_cost_rule(rule::BoundMultiplier)

The function `(λ, x, l, u) -> z` that [`kkt_errors!`](@ref) uses to split the reduced cost `λ`
into the bound multiplier `z` and the dual residual `λ - z`: [`proj_multiplier`](@ref), which
ignores `x`, for [`FiniteBounds`](@ref), or [`proj_multiplier_active`](@ref) for
[`ActiveBounds`](@ref).
"""
reduced_cost_rule(::FiniteBounds) = finite_bound_multiplier
reduced_cost_rule(::ActiveBounds) = proj_multiplier_active

"""
    combine(l, u)

Return the largest finite absolute value between the two bounds, or zero if neither is finite.
"""
function combine(l::Number, u::Number)
    ls = ifelse(isfinite(l), abs(l), zero(l))
    us = ifelse(isfinite(u), abs(u), zero(u))
    return max(zero(l), ls, us)
end

# `K` with its explicit transpose, since Krylov.jl multiplies by `K'`
struct KrylovOperator{M, Mt}
    K::M
    Kᵀ::Mt
end
Base.size(op::KrylovOperator) = size(op.K)
Base.eltype(op::KrylovOperator) = eltype(op.K)
Base.adjoint(op::KrylovOperator) = KrylovOperator(op.Kᵀ, op.K)
LinearAlgebra.mul!(y::AbstractVector, op::KrylovOperator, x::AbstractVector) = mul!(y, op.K, x)

"""
    spectral_norm(K, Kᵀ; reltol, maxiter, restart = 32)

Return an iterative estimate `σ` of the spectral norm `‖K‖₂`, from a deterministic start and
with at most `maxiter` products by `K` and `maxiter + cld(maxiter, restart)` by `Kᵀ`, accepted
once `K` has a singular value within `reltol * σ` of it. `maxiter ≥ 1` should be chosen
independently of the size of `K` (#95). Golub–Kahan restarts every `restart ≥ 1` steps, which
bounds its live memory to `restart + 2` vectors of length `m` and `restart + 1` of length `n`.

On non-convergence, warn and return the estimate `σ + residual`, inflated by the residual bound.
Neither estimate is a guaranteed upper bound on `‖K‖₂` (see below).

# Method

Starting from `u₁ = b / ‖b‖`, `k` steps of Golub–Kahan bidiagonalization build orthonormal
`Uₖ₊₁ = [u₁ … uₖ₊₁]` (`m × (k+1)`) and `Vₖ = [v₁ … vₖ]` (`n × k`) such that

    Kᵀ Uₖ = Vₖ Lₖᵀ    and    K Vₖ = Uₖ₊₁ L̄ₖ,

where `Lₖ` is the `k × k` lower bidiagonal matrix with diagonal `α₁ … αₖ` and subdiagonal
`β₂ … βₖ`, and `L̄ₖ` is `Lₖ` with the extra row `βₖ₊₁ eₖᵀ` below it. The singular values of
`Lₖ` (Ritz values) approach the extreme singular values of `K` first: this is Lanczos on
`K Kᵀ`, which converges much faster than the power method on the same products.

If `Lₖ = P Σ Qᵀ` and `(σ, p, q)` is its top singular triplet, then `ũ = Uₖ p` and `ṽ = Vₖ q`
satisfy `Kᵀ ũ = σ ṽ` and `K ṽ - σ ũ = βₖ₊₁ qₖ uₖ₊₁`, so the residual of the pair is
`r = βₖ₊₁ |qₖ|`. Since `(K ṽ, Kᵀ ũ)` is within `r` of `σ (ũ, ṽ)`, `K` has a singular value in
`[σ - r, σ + r]`: we stop once `r ≤ reltol * σ`, and `σ + r` is an upper bound on that singular
value otherwise. All of this holds in exact arithmetic: without reorthogonalization, `Uₖ₊₁` and
`Vₖ` slowly lose their orthogonality in floating point. The restarts keep this in check in
`Float32` and above, but in `Float16` the estimate can miss `reltol` without a warning.

This is not a bound on `‖K‖₂` itself, since the singular value found may be a smaller one. A start
orthogonal to the top singular vectors never sees them, which the pseudorandom start (drawn from
a fixed seed) makes improbable. A start with only a small component along them needs a few steps
to amplify it, so a `restart` of a few steps, which tests the residual that early, is riskier.

The cost of `k` steps is `k` products by `K` and `k + 1` by `Kᵀ`, `O(k (m + n))` storage and a
`k × k` bidiagonal SVD with singular vectors, in `O(k³)`. To keep the storage bounded, after
`restart` steps we start again (an explicit restart) from the direction of

    K ṽ = σ Uₖ p + βₖ₊₁ qₖ uₖ₊₁,

which needs no further product. This is a power step `K Kᵀ ũ` on the best direction found so far,
so every cycle makes progress, whereas `ũ` itself would give back `u₁` for `restart = 1`.
"""
function spectral_norm(
        K::AbstractMatrix{<:Number},
        Kᵀ::AbstractMatrix{<:Number};
        reltol::Number,
        maxiter::Integer,
        restart::Integer = 32,
    )
    T = eltype(K)
    m, n = size(K)
    maxiter >= 1 || throw(ArgumentError("`maxiter` must be positive, got $maxiter"))
    restart >= 1 || throw(ArgumentError("`restart` must be positive, got $restart"))
    (m == 0 || n == 0) && return zero(T)
    # the bidiagonal SVD is tiny, so it runs in a precision LAPACK supports; both it and the
    # vectors in `T` must resolve `reltol`, or the estimate could never be accepted
    S = svd_type(T)
    for P in (S, T)
        reltol >= eps(P) || throw(
            ArgumentError("`reltol = $reltol` is below the precision `eps($P)` of the spectral norm estimate of a $T matrix")
        )
    end
    b = copyto!(allocate(get_backend(K), T, m), randn(StableRNG(0), T, m))
    b′ = similar(b, min(restart, maxiter) + 1)
    σ, residual = zero(T), typemax(T)
    for start in 1:restart:maxiter
        # one cycle of `k ≤ restart` Golub–Kahan steps from `b`, which `golub_kahan` normalizes
        k = min(restart, maxiter - start + 1)
        _, U, _, L = golub_kahan(KrylovOperator(K, Kᵀ), b, k; allow_breakdown = true)
        # `L` is the `(k+1) × (k+1)` lower bidiagonal `Lₖ₊₁`, stored column by column:
        # `αᵢ = L[i, i]` and `βᵢ₊₁ = L[i + 1, i]`; its first `k` columns are `L̄ₖ`, and `αₖ₊₁` is unused
        nz = nonzeros(L)
        # SVD `Lₖ = P Σ Qᵀ` of the square part, with `F.U = P` and `F.V = Q`
        F = LinearAlgebra.svd!(Bidiagonal(S.(nz[1:2:(2k - 1)]), S.(nz[2:2:(2k - 2)]), :L))
        i = argmax(F.S)
        # top Ritz value `σ` and its residual `βₖ₊₁ |qₖ|`, with `βₖ₊₁ = nz[2k]`
        σ, residual = T(F.S[i]), nz[2k] * T(abs(F.V[k, i]))
        residual <= reltol * σ && return σ
        # restart from `K ṽ = Uₖ₊₁ L̄ₖ q`, with `L̄ₖ q = (σ p, βₖ₊₁ qₖ)` and `p` column `i` of `P`,
        # divided by `σ` to keep it of order one
        copyto!(b′, 1, T[view(F.U, :, i); nz[2k] * F.V[k, i] / σ], 1, k + 1)
        mul!(b, view(U, :, 1:(k + 1)), view(b′, 1:(k + 1)))
    end
    estimate = σ + residual
    @warn "Spectral norm estimate did not converge within $maxiter iterations (residual $residual > $(reltol * σ)), using the inflated estimate $estimate, which may still be below the norm"
    return estimate
end

"""
    svd_type(T)

Precision of the bidiagonal SVD of [`spectral_norm`](@ref) for matrices of element type `T`: `T`
itself when LAPACK supports it, `Float32` for `Float16`, which holds it exactly, and `Float64`
otherwise, which is ample for a step size.
"""
svd_type(::Type{T}) where {T <: LinearAlgebra.BlasReal} = T
svd_type(::Type{Float16}) = Float32
svd_type(::Type) = Float64

column_norm(A::AbstractMatrix, j::Integer, p) = norm(view(A, :, j), p)
column_norm(A::SparseMatrixCSC, j::Integer, p) = norm(view(nonzeros(A), nzrange(A, j)), p)

@inline _power_term(x, p) = iszero(x) ? zero(x) : abs(x)^p

"""
    column_power_sum(A, j, p)

Return `sum_i |A[i, j]|^p`. Zero entries are treated as contributing `0` (not `0^0 = 1`),
so the sparse and dense cases are aligned.
"""
column_power_sum(A::AbstractMatrix, j::Integer, p) =
    sum(x -> _power_term(x, p), view(A, :, j); init = zero(eltype(A)))
column_power_sum(A::SparseMatrixCSC, j::Integer, p) =
    sum(x -> _power_term(x, p), view(nonzeros(A), nzrange(A, j)); init = zero(eltype(A)))

mynnz(A::AbstractSparseMatrix) = nnz(A)
mynnz(A::AbstractMatrix) = prod(size(A))

indtype(::AbstractSparseMatrix{T, Ti}) where {T, Ti} = Ti

"""
    sparse_mul!(c, A, b, α, β)
    sparse_mul!(c::AbstractMatrix, A, b::AbstractMatrix, α, β; workgroupsize = nothing)

Kernel-launching body of `mul!` for the formats in [`GPUSparseMatrix`](@ref). Kept separate so
that the Reactant extension's overlay of `mul!` can reach it without calling `mul!` again.

For a batch of vectors, `workgroupsize` is passed on to the kernel launch, where `nothing` lets
KernelAbstractions choose it.
"""
function sparse_mul! end
