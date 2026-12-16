@kwdef struct Scratch{
        T <: Number, V <: AbstractVecOrMat{T}, S <: BatchedNumber, E <: BatchedNumber, X,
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
    "buffers of the problem type, `nothing` unless its method of `Scratch(K, sol, milp)` adds some"
    extra::X
end

"""
    Scratch([K,] sol; extra = nothing)

Scratch space for iterates shaped like `sol` and KKT errors of type `K` (default: that of `sol`).
`extra` is stored in the field of that name.
"""
Scratch(sol::PrimalDualSolution{T}; extra = nothing) where {T} = Scratch(T, sol; extra)
function Scratch(::Type{K}, sol::PrimalDualSolution{T}; extra = nothing) where {K, T}
    return Scratch(
        similar(sol.x),
        similar(sol.y),
        similar(sol.x),
        batched_expand(sol.x, zero(T)),
        batched_expand(sol.x, zero(T)),
        batched_expand(sol.x, zero(K)),
        batched_expand(sol.x, zero(K)),
        extra,
    )
end

"""
    Scratch(K, sol, milp)

Allocate the scratch space with which an algorithm solves `milp`, from iterates shaped like
`sol` and KKT errors of type `K`. `initialize` calls this method.

For any [`AbstractMILP`](@ref) it is `Scratch(K, sol)`. A problem type whose steps need buffers
of other shapes or types defines

    CoolPDLP.Scratch(::Type{K}, sol::PrimalDualSolution, p::MyLP) where {K} =
        CoolPDLP.Scratch(K, sol; extra = (; flow = similar(sol.x), ...))

and reads them from `scratch.extra` in its methods, which all receive the scratch space. The
other fields keep their shapes, since the steps that the type does not specialize use them.
`extra` belongs to the state of the algorithm, so it is converted with it (to a device, or to
traced arrays), and [`instance`](@ref) hands it to every instance of a batch as it is.
"""
Scratch(::Type{K}, sol::PrimalDualSolution, ::AbstractMILP) where {K} = Scratch(K, sol)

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
        scratch.extra,
    )
end
