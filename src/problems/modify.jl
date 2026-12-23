"""
    set_eltype(T, milp)

Change the element type of numerical containers inside `milp` to `T`.
"""
set_eltype(::Type{T}, A::AbstractArray{<:Number}) where {T} = map(T, A)

function set_eltype(::Type{T}, sol::PrimalDualSolution) where {T}
    return PrimalDualSolution(set_eltype(T, sol.x), set_eltype(T, sol.y))
end

function set_eltype(::Type{T}, milp::MILP) where {T}
    (;
        c, c0, lv, uv, A, At, lc, uc, D1, D2,
        int_var, var_names, con_names, dataset, name, path,
    ) = milp
    return MILP(;
        c = set_eltype(T, c),
        c0 = T(c0),
        lv = set_eltype(T, lv),
        uv = set_eltype(T, uv),
        A = set_eltype(T, A),
        At = set_eltype(T, At),
        lc = set_eltype(T, lc),
        uc = set_eltype(T, uc),
        D1 = set_eltype(T, D1),
        D2 = set_eltype(T, D2),
        int_var,
        var_names,
        con_names,
        dataset,
        name,
        path
    )
end

"""
    set_matrix_eltype(Tm, milp)

Change the element type of the matrices `A` and `At` inside `milp` to `Tm`, leaving the
vectors alone. Throw an `ArgumentError` if rounding makes a finite stored entry infinite
(e.g. above `floatmax(Float16)`). Entries that underflow become zero, and are dropped from a
sparse matrix.
"""
function set_matrix_eltype(::Type{Tm}, milp::MILP) where {Tm}
    (;
        c, c0, lv, uv, A, At, lc, uc, D1, D2,
        int_var, var_names, con_names, dataset, name, path,
    ) = milp
    A_Tm = set_eltype(Tm, A)
    # not compared entry by entry, since those that underflow are no longer stored
    if count(!isfinite, stored_values(A_Tm)) > count(!isfinite, stored_values(A))
        throw(ArgumentError("Rounding the constraint matrix to $Tm overflows some of its entries"))
    end
    return MILP(;
        c, c0, lv, uv,
        A = A_Tm,
        At = set_eltype(Tm, At),
        lc, uc, D1, D2,
        int_var, var_names, con_names, dataset, name, path
    )
end

"""
    widen_matrices(milp)

Return `milp` with the matrices `A` and `At` in the element type of the vectors, or `milp` itself
if they already have it.
"""
function widen_matrices(milp::MILP{T}) where {T}
    return eltype(milp.A) === T ? milp : set_matrix_eltype(T, milp)
end

stored_values(A::AbstractSparseMatrix) = nonzeros(A)
stored_values(A::AbstractMatrix) = A

"""
    set_indtype(Ti, milp)

Change the element type of integer containers inside `milp` to `Ti`.
"""
set_indtype(::Type{Ti}, A::AbstractArray{<:Integer}) where {Ti} = map(Ti, A)

function set_indtype(::Type{Ti}, A::SparseMatrixCSC) where {Ti}
    return SparseMatrixCSC(
        A.m,
        A.n,
        set_indtype(Ti, A.colptr),
        set_indtype(Ti, A.rowval),
        A.nzval
    )
end

function set_indtype(::Type{Ti}, milp::MILP) where {Ti}
    (;
        c, c0, lv, uv, A, At, lc, uc, D1, D2,
        int_var, var_names, con_names, dataset, name, path,
    ) = milp
    return MILP(;
        c,
        c0,
        lv,
        uv,
        A = set_indtype(Ti, A),
        At = set_indtype(Ti, At),
        lc,
        uc,
        D1,
        D2,
        int_var,
        var_names,
        con_names,
        dataset,
        name,
        path
    )
end

"""
    set_matrix_type(::Type{M}, milp)

Convert the sparse matrices inside `milp` using constructor `M`.
"""
function set_matrix_type(::Type{M}, milp::MILP) where {M}
    (;
        c, c0, lv, uv, A, At, lc, uc, D1, D2,
        int_var, var_names, con_names, dataset, name, path,
    ) = milp
    A_M = M(A)
    At_M = M(At)
    backend = common_backend(A_M, At_M)

    return MILP(;
        c = adapt(backend, c),
        c0,
        lv = adapt(backend, lv),
        uv = adapt(backend, uv),
        A = A_M,
        At = At_M,
        lc = adapt(backend, lc),
        uc = adapt(backend, uc),
        D1 = adapt(backend, D1),
        D2 = adapt(backend, D2),
        int_var = adapt(backend, int_var),
        var_names,
        con_names,
        dataset,
        name,
        path
    )
end

function Adapt.adapt_structure(to, sol::PrimalDualSolution)
    return PrimalDualSolution(adapt(to, sol.x), adapt(to, sol.y))
end

function Adapt.adapt_structure(to, milp::MILP)
    (;
        c, c0, lv, uv, A, At, lc, uc, D1, D2,
        int_var, var_names, con_names, dataset, name, path,
    ) = milp
    return MILP(;
        c = adapt(to, c),
        c0,
        lv = adapt(to, lv),
        uv = adapt(to, uv),
        A = adapt(to, A),
        At = adapt(to, At),
        lc = adapt(to, lc),
        uc = adapt(to, uc),
        D1 = adapt(to, D1),
        D2 = adapt(to, D2),
        int_var = adapt(to, int_var),
        var_names,
        con_names,
        dataset,
        name,
        path
    )
end

"""
    relax(milp)

Return the continuous relaxation of `milp`, i.e. the same problem with its integrality
restrictions dropped.

`solve` only ever tackles that relaxation (see [`solve`](@ref)), so a tool which does apply
integer-specific transformations — a presolver, say — must be handed the relaxation rather than
`milp` itself, on pain of working on a problem nobody is solving.
"""
function relax(milp::MILP)
    (;
        c, c0, lv, uv, A, At, lc, uc, D1, D2,
        int_var, var_names, con_names, dataset, name, path,
    ) = milp
    return MILP(;
        c,
        c0,
        lv,
        uv,
        A,
        At,
        lc,
        uc,
        D1,
        D2,
        int_var = zero!(similar(int_var)),
        var_names,
        con_names,
        dataset,
        name,
        path
    )
end
