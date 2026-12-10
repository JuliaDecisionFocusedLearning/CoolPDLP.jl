@kwdef struct Scratch{
        T <: Number, V <: AbstractVecOrMat{T}, S <: BatchedNumber, E <: BatchedNumber,
    }
    "primal scratch (length `nvar`)"
    x::V
    "dual scratch (length `ncons`)"
    y::V
    "dual scratch (length `nvar`)"
    z::V
    "per-column scratch (one entry per batch column)"
    b1::S
    "per-column scratch (one entry per batch column)"
    b2::S
    "per-column scratch in the type of the KKT errors"
    e1::E
    "per-column scratch in the type of the KKT errors"
    e2::E
end

"""
    Scratch([K,] sol)

Scratch space for iterates shaped like `sol` and KKT errors of type `K` (default: that of `sol`).
"""
Scratch(sol::PrimalDualSolution{T}) where {T} = Scratch(T, sol)
function Scratch(::Type{K}, sol::PrimalDualSolution{T}) where {K, T}
    return Scratch(
        similar(sol.x),
        similar(sol.y),
        similar(sol.x),
        batched_expand(sol.x, zero(T)),
        batched_expand(sol.x, zero(T)),
        batched_expand(sol.x, zero(K)),
        batched_expand(sol.x, zero(K)),
    )
end

nbinstances((; x)::Scratch) = size(x, 2)
function instance(scratch::Scratch, i::Int)
    return Scratch(
        instance_vec(scratch.x, i),
        instance_vec(scratch.y, i),
        instance_vec(scratch.z, i),
        instance_num(scratch.b1, i),
        instance_num(scratch.b2, i),
        instance_num(scratch.e1, i),
        instance_num(scratch.e2, i),
    )
end
