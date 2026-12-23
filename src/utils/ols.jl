"""
    ols!(x, A, b)

`min ‖A x − b‖₂` by a column-pivoted QR of `A`.

A square singular slice makes sparse `\\` throw `SingularException` (UMFPACK).
On a rank-deficient `A`, the pivoted factor returns the minimum-norm
least-squares solution instead (complete orthogonal factorization), as
`pinv(A) * b` would. Any least-squares solution `x` of a consistent `b = A c`
puts `c − x` in `ker(A)`.
"""
function ols!(x::AbstractVector{T}, A::AbstractMatrix, b::AbstractVector) where {T}
    m, n = size(A)
    length(x) == n || throw(DimensionMismatch("x length $(length(x)) ≠ ncols $n"))
    length(b) == m || throw(DimensionMismatch("b length $(length(b)) ≠ nrows $m"))
    (m == 0 || n == 0) && return x
    rhs = Vector{T}(b)
    copyto!(x, qr(Matrix{T}(A), ColumnNorm()) \ rhs)
    return x
end
