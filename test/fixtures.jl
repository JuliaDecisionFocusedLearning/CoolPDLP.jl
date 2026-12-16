using CoolPDLP
using Random
using SparseArrays

"MILP fields which can vary from one instance of a batch to the next"
const BATCHABLE = (:c, :lv, :uv, :lc, :uc)

"""
    random_milp_batch([rng,] m, n, p, nbatch; batched=BATCHABLE)

Build `nbatch` random single MILPs together with the batched MILP grouping them.

Only the fields listed in `batched` vary from one instance to the next: their data is stored
column-wise in the batched MILP, while everything else (including the constraint matrix)
stays shared.
"""
function random_milp_batch(rng::AbstractRNG, m, n, p, nbatch; batched = BATCHABLE)
    instances = [CoolPDLP.random_milp_and_sol(rng, m, n, p)[1] for _ in 1:nbatch]
    A = instances[1].A

    vary(field, i) = field in batched ? i : 1
    fields = map(1:nbatch) do i
        return (
            c = instances[vary(:c, i)].c,
            lv = instances[vary(:lv, i)].lv,
            uv = instances[vary(:uv, i)].uv,
            lc = instances[vary(:lc, i)].lc,
            uc = instances[vary(:uc, i)].uc,
        )
    end
    (; c0, int_var) = instances[1]  # the objective constant is shared by the whole batch
    milps = map(f -> MILP(; f.c, c0, f.lv, f.uv, A, f.lc, f.uc, int_var), fields)

    column(field, getter) = field in batched ? stack(getter, fields) : getter(fields[1])
    milp_batch = MILP(;
        c = column(:c, f -> f.c),
        c0,
        lv = column(:lv, f -> f.lv),
        uv = column(:uv, f -> f.uv),
        A,
        lc = column(:lc, f -> f.lc),
        uc = column(:uc, f -> f.uc),
        int_var,
    )
    return milps, milp_batch
end

function random_milp_batch(m, n, p, nbatch; kwargs...)
    return random_milp_batch(Random.default_rng(), m, n, p, nbatch; kwargs...)
end

"""
    same_instance(m1, m2)

Compare two MILPs which may hold their constraint matrix in different formats.
"""
function same_instance(m1::MILP, m2::MILP)
    as_csc(milp) = MILP(;
        milp.c, milp.c0, milp.lv, milp.uv,
        A = SparseMatrixCSC(milp.A), At = SparseMatrixCSC(milp.At),
        milp.lc, milp.uc, milp.D1, milp.D2, milp.int_var, milp.var_names, milp.con_names,
        milp.dataset, milp.name, milp.path,
    )
    return as_csc(m1) ≈ as_csc(m2)
end

#=
Custom problem types

`CountingLP` only implements what a subtype of `AbstractMILP` must: the data accessors and the
two products, which it forwards to a `MILP` while counting the calls. `EqualityLP` states its
update steps itself, with diagonal step sizes, for `min cᵀx  s.t.  A x = b, x ≥ 0`.
=#

using Adapt: Adapt
using LinearAlgebra: Diagonal, mul!, norm, opnorm

"A `MILP` seen through the interface of `AbstractMILP` alone, counting the products."
struct CountingLP{T, P <: MILP{T}} <: AbstractMILP{T}
    milp::P
    products::Base.RefValue{Int}
end

CountingLP(milp::MILP) = CountingLP(milp, Ref(0))

CoolPDLP.nbvar(p::CountingLP) = nbvar(p.milp)
CoolPDLP.nbcons(p::CountingLP) = nbcons(p.milp)
CoolPDLP.objective_vector(p::CountingLP) = p.milp.c
CoolPDLP.objective_constant(p::CountingLP) = p.milp.c0
CoolPDLP.variable_lower(p::CountingLP) = p.milp.lv
CoolPDLP.variable_upper(p::CountingLP) = p.milp.uv
CoolPDLP.constraint_lower(p::CountingLP) = p.milp.lc
CoolPDLP.constraint_upper(p::CountingLP) = p.milp.uc
CoolPDLP.row_scaling(p::CountingLP) = p.milp.D1.diag
CoolPDLP.column_scaling(p::CountingLP) = p.milp.D2.diag
CoolPDLP.bound_scaling(p::CountingLP) = p.milp.bound_scale
CoolPDLP.objective_scaling(p::CountingLP) = p.milp.obj_scale

function CoolPDLP.mul_A!(out, p::CountingLP, x)
    p.products[] += 1
    return mul!(out, p.milp.A, x)
end
function CoolPDLP.mul_At!(out, p::CountingLP, y)
    p.products[] += 1
    return mul!(out, p.milp.At, y)
end

function CoolPDLP.preprocess(p::CountingLP, sol::PrimalDualSolution, algo::CoolPDLP.Algorithm)
    milp, sol_p = preprocess(p.milp, sol, algo)
    return CountingLP(milp, p.products), sol_p
end

"""
    EqualityLP(c, A, b, t, s)

The problem `min cᵀx  s.t.  A x = b, x ≥ 0` in its original variables, solved with the diagonal
primal steps `τ * t` and dual steps `σ * s`. Its bounds are numbers, except for `b`.
"""
struct EqualityLP{T, V <: AbstractVector{T}, M <: AbstractMatrix{T}} <: AbstractMILP{T}
    c::V
    A::M
    b::V
    t::V
    s::V
end

CoolPDLP.nbvar(p::EqualityLP) = length(p.c)
CoolPDLP.nbcons(p::EqualityLP) = length(p.b)
CoolPDLP.objective_vector(p::EqualityLP) = p.c
CoolPDLP.variable_lower(::EqualityLP{T}) where {T} = zero(T)
CoolPDLP.variable_upper(::EqualityLP{T}) where {T} = T(Inf)
CoolPDLP.constraint_lower(p::EqualityLP) = p.b
CoolPDLP.constraint_upper(p::EqualityLP) = p.b
CoolPDLP.mul_A!(out, p::EqualityLP, x) = mul!(out, p.A, x)
CoolPDLP.mul_At!(out, p::EqualityLP, y) = mul!(out, transpose(p.A), y)

function CoolPDLP.primal_update!(xp, x, At_y, τ, p::EqualityLP)
    @. xp = max(x - τ * p.t * (p.c - At_y), 0)
    return xp
end
function CoolPDLP.dual_update!(y, A_xdiff, σ, p::EqualityLP, ::Bool)
    @. y = y + σ * p.s * (p.b - A_xdiff)
    return y
end
function CoolPDLP.operator_norm(p::EqualityLP, ::CoolPDLP.StepSizeParameters)
    return opnorm(Diagonal(sqrt.(p.s)) * p.A * Diagonal(sqrt.(p.t)))
end
function CoolPDLP.primal_weight_init(p::EqualityLP, ::CoolPDLP.StepSizeParameters)
    return norm(sqrt.(p.t) .* p.c) / norm(sqrt.(p.s) .* p.b)
end
function CoolPDLP.primal_step_norm!!(::Number, Δx, p::EqualityLP)
    return sqrt(sum(i -> abs2(Δx[i]) / p.t[i], eachindex(Δx, p.t)))
end
function CoolPDLP.dual_step_norm!!(::Number, Δy, p::EqualityLP)
    return sqrt(sum(i -> abs2(Δy[i]) / p.s[i], eachindex(Δy, p.s)))
end
function CoolPDLP.PrimalDualSolution(p::EqualityLP)
    return PrimalDualSolution(zero(p.c), zero(p.b))
end
function Adapt.adapt_structure(to, p::EqualityLP)
    return EqualityLP(map(a -> Adapt.adapt(to, a), (p.c, p.A, p.b, p.t, p.s))...)
end

"""
    scaled_milp(p::EqualityLP)

The `MILP` that states `p` in the variables `x ./ sqrt.(t)` and `y ./ sqrt.(s)`, in which the
diagonal steps of `p` are scalar ones.
"""
function scaled_milp(p::EqualityLP)
    d1, d2 = sqrt.(p.s), sqrt.(p.t)
    return MILP(;
        c = d2 .* p.c, lv = zero(p.c), uv = fill(Inf, length(p.c)),
        A = Diagonal(d1) * p.A * Diagonal(d2),
        lc = d1 .* p.b, uc = d1 .* p.b, D1 = Diagonal(d1), D2 = Diagonal(d2),
    )
end

"""
    random_equality_lp(rng, m, n)

Build a feasible and bounded [`EqualityLP`](@ref) with random diagonal steps.
"""
function random_equality_lp(rng::AbstractRNG, m, n)
    A = randn(rng, m, n)
    b = A * rand(rng, n)
    # a dual feasible point keeps the problem bounded
    c = transpose(A) * randn(rng, m) .+ rand(rng, n)
    return EqualityLP(c, A, b, 0.5 .+ rand(rng, n), 0.5 .+ rand(rng, m))
end
