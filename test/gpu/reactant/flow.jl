# A min-cost-flow LP as a problem type that stores no matrix, solved by a Reactant-compiled
# `solve!`: the products with the node × arc incidence matrix are a scatter and a gather over
# the arcs. The reference is the plain Julia solve of the `MILP` with a `SparseMatrixCSC`.
#
# This approach follows NetPDHG, as proposed by Gualandi in
# https://coral.ise.lehigh.edu/flow-challenge-2-0/files/2026/11/abs-gual.pdf

using CoolPDLP
using CoolPDLP: termination_status
import MathOptInterface as MOI
using NNlib: NNlib
using Reactant
using Reactant: to_rarray
using SparseArrays
using StableRNGs
using Test

# 24 nodes and 80 arcs `FLOW_TAIL[a] → FLOW_HEAD[a]`, from pynetgen 1.0.0:
# netgen_generate(seed=1, nodes=24, sources=4, sinks=4, density=80, mincost=1, maxcost=20,
#                 supply=100, mincap=5, maxcap=40)
const FLOW_TAIL = [
    1, 1, 1, 7, 7, 7, 7, 8, 8, 8, 13, 13, 13, 18, 18, 18, 18, 18, 2, 2, 5, 5, 5, 5, 5,
    5, 6, 6, 12, 12, 12, 12, 12, 12, 12, 16, 16, 16, 20, 20, 20, 3, 3, 3, 3, 9, 9, 9, 9,
    9, 10, 10, 10, 10, 10, 10, 10, 10, 14, 14, 14, 14, 14, 15, 15, 4, 4, 11, 11, 11, 11,
    11, 17, 17, 17, 17, 17, 19, 19, 19,
]
const FLOW_HEAD = [
    18, 16, 8, 13, 19, 11, 17, 7, 14, 20, 21, 17, 11, 8, 23, 12, 10, 21, 5, 16, 16, 13,
    7, 22, 21, 20, 24, 17, 20, 14, 13, 7, 19, 11, 9, 23, 12, 17, 6, 14, 15, 15, 10, 20,
    14, 14, 6, 5, 12, 19, 9, 23, 8, 15, 5, 6, 20, 19, 22, 24, 21, 16, 9, 10, 7, 19, 15,
    21, 16, 13, 7, 17, 11, 24, 13, 8, 10, 17, 5, 18,
]
const FLOW_COST = [
    14, 12, 14, 9, 4, 5, 9, 19, 15, 10, 10, 5, 4, 13, 18, 12, 18, 10, 18, 14, 3, 8, 12,
    19, 1, 13, 20, 6, 7, 1, 7, 5, 4, 13, 17, 1, 16, 12, 5, 16, 18, 16, 20, 2, 5, 8, 16,
    3, 12, 18, 4, 15, 10, 18, 1, 9, 17, 5, 6, 14, 14, 14, 1, 6, 18, 12, 12, 14, 15, 1,
    8, 16, 15, 15, 16, 4, 10, 14, 20, 13,
]
const FLOW_CAPACITY = [
    27, 25, 22, 27, 35, 14, 14, 27, 38, 10, 27, 38, 17, 27, 27, 14, 31, 17, 41, 5, 41,
    33, 21, 20, 7, 39, 41, 37, 41, 15, 39, 23, 32, 6, 14, 41, 41, 39, 41, 29, 10, 12, 8,
    17, 19, 12, 37, 32, 14, 29, 12, 12, 17, 33, 26, 38, 11, 38, 12, 18, 32, 5, 31, 12,
    38, 20, 10, 20, 17, 8, 35, 27, 20, 20, 14, 30, 8, 20, 7, 37,
]
const FLOW_SUPPLY = [
    27, 41, 12, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -13, -8, -50, -29,
]
# optimal value of min cᵀx s.t. A x = supply, 0 ≤ x ≤ capacity, computed with HiGHS
const FLOW_OPTIMUM = 2503

"""
    FlowLP(tail, head, cost, capacity, supply, degree)

The min-cost-flow problem `min costᵀx  s.t.  A x = supply, 0 ≤ x ≤ capacity`, where `A` is the
node × arc incidence matrix of the arcs `tail[a] → head[a]`: `+1` at the tail and `-1` at the
head of every arc. `cost` is a vector, or a matrix with one column per instance of a batch,
and `degree` counts the arcs at each node.

The iterates are the flows and the node potentials themselves. For an incidence matrix
without self loops, the preconditioner of `PDLP()` is known in closed form, `D₂ = I / √2` and
`D₁ = Diagonal(degree)^(-1/2)`: it is in the diagonal steps `τ / 2` and `σ ./ degree`, and the
products read no scaling.

A product by `A` is an `NNlib.scatter` over the arcs and a product by `Aᵀ` an indexing by
`tail` and `head`, which Reactant compiles to `stablehlo.scatter` and `stablehlo.gather`.
"""
struct FlowLP{T, Vi, Vc <: AbstractVecOrMat{T}, V <: AbstractVector{T}} <: AbstractMILP{T}
    # TODO: `Reactant.Ops.scatter` takes an update function with `Int64` indices only; with
    # https://github.com/EnzymeAD/Reactant.jl/pull/3923, these could be `Int32`
    tail::Vi
    head::Vi
    cost::Vc
    capacity::V
    supply::V
    degree::V
end

CoolPDLP.nbvar(p::FlowLP) = length(p.tail)
CoolPDLP.nbcons(p::FlowLP) = length(p.supply)
CoolPDLP.objective_vector(p::FlowLP) = p.cost
CoolPDLP.variable_lower(::FlowLP{T}) where {T} = zero(T)
CoolPDLP.variable_upper(p::FlowLP) = p.capacity
CoolPDLP.constraint_lower(p::FlowLP) = p.supply
CoolPDLP.constraint_upper(p::FlowLP) = p.supply

# the lower bound of the flows is a number, so the zero iterates are allocated like the costs
function CoolPDLP.PrimalDualSolution(p::FlowLP)
    batch = size(p.cost)[2:end]
    return PrimalDualSolution(zero(p.cost), fill!(similar(p.cost, nbcons(p), batch...), 0))
end

# Both products take a vector or a batch, a matrix with one column per instance.
function CoolPDLP.mul_A!(out, p::FlowLP, x)
    # TODO: `NNlib.scatter` indexes the last dimension and a batch has its instances along
    # the second one, hence the permutations; an instance-first layout would need none
    xt = permutedims(reshape(x, nbvar(p), :))
    Axt = NNlib.scatter(+, xt, p.tail; dstsize = (size(xt, 1), nbcons(p)))
    NNlib.scatter!(-, Axt, xt, p.head)
    out .= reshape(permutedims(Axt), size(out))
    return out
end

function CoolPDLP.mul_At!(out, p::FlowLP, y)
    ym = reshape(y, nbcons(p), :)
    Aty = ym[p.tail, :] .- ym[p.head, :]  # a `stablehlo.gather` under Reactant
    out .= reshape(Aty, size(out))
    return out
end

function CoolPDLP.primal_update!(xp, x, At_y, τ, p::FlowLP)
    @. xp = clamp(x - τ / 2 * (p.cost - At_y), 0, p.capacity)
    return xp
end

function CoolPDLP.dual_update!(y, A_xdiff, σ, p::FlowLP, active)
    CoolPDLP.masked_broadcast!(y, active, y, σ, p.degree, p.supply, A_xdiff) do y, σ, d, b, s
        y + σ / d * (b - s)
    end
    return y
end

# what the solver measures in the scaled variables `D₂⁻¹ x` and `D₁⁻¹ y`: the bound
# `‖D₁ A D₂‖ ≤ 1`, the norms of a step and the primal weight `‖D₂ c‖ / ‖D₁ b‖`
CoolPDLP.operator_norm(::FlowLP{T}, ::CoolPDLP.StepSizeParameters) where {T} = one(T)
function CoolPDLP.primal_step_norm!!(dest::CoolPDLP.BatchedNumber, Δx, ::FlowLP{T}) where {T}
    return CoolPDLP.colnorm!!(dest, sqrt(T(2)) .* Δx)
end
function CoolPDLP.dual_step_norm!!(dest::CoolPDLP.BatchedNumber, Δy, p::FlowLP)
    return CoolPDLP.colnorm!!(dest, sqrt.(p.degree) .* Δy)
end
function CoolPDLP.primal_weight_init(p::FlowLP{T}, ::CoolPDLP.StepSizeParameters) where {T}
    scaled_supply = p.supply ./ sqrt.(p.degree)
    return CoolPDLP.colnorm(p.cost) ./ (sqrt(T(2)) * CoolPDLP.colnorm(scaled_supply))
end

# every row is an equality: the primal residual needs no projection onto `[lc, uc]`
function CoolPDLP.primal_residual!(out, sol::PrimalDualSolution, p::FlowLP)
    CoolPDLP.mul_A!(out, p, sol.x)
    out .-= p.supply
    return out
end

# equality rows and zero lower bounds: the dual objective is `supplyᵀy - capacityᵀz⁻`
function CoolPDLP.dual_objective!!(
        dest, scratch::CoolPDLP.Scratch, sol::PrimalDualSolution, z, p::FlowLP,
    )
    by = CoolPDLP.colsum!!(dest, @. scratch.y = p.supply * sol.y)
    uz = CoolPDLP.colsum!!(scratch.e2, @. scratch.z = p.capacity * CoolPDLP.negative_part(z))
    return CoolPDLP.broadcast!!(-, dest, by, uz)
end

# The batch solves the instance with its costs and with the costs in reverse order. The
# mixed-precision case has `Float32` iterates and `Float64` KKT errors.
@testset "Min-cost flow with gather/scatter products, $name" for (name, alg, costs, reltol) in (
        ("single", PDLP, Float64.(FLOW_COST), 1.0e-8),
        ("batched", PDLP, Float64.(hcat(FLOW_COST, reverse(FLOW_COST))), 1.0e-8),
        ("mixed precision", PDLP, Float32.(FLOW_COST), 1.0e-4),
        ("HPDLP", HPDLP, Float64.(FLOW_COST), 1.0e-8),
    )
    T = eltype(costs)
    nv, ne = length(FLOW_SUPPLY), length(FLOW_TAIL)
    # every variable has two finite bounds, so the dual residual of `kkt_errors!` with
    # `FiniteBounds`, the default of `PDLP`, is zero whatever the dual iterate: only a tight
    # tolerance brings the objective to the optimum
    algo = alg(
        T, Int, SparseMatrixCSC;
        backend = nothing, kkt_type = Float64, termination_reltol = reltol,
        record_error_history = false,
    )

    # the reference: the `MILP` with the sparse matrix
    A = sparse(
        vcat(FLOW_TAIL, FLOW_HEAD), vcat(1:ne, 1:ne), vcat(ones(T, ne), -ones(T, ne)), nv, ne
    )
    milp_init = MILP(;
        c = costs, lv = zeros(T, ne), uv = T.(FLOW_CAPACITY),
        A, lc = T.(FLOW_SUPPLY), uc = T.(FLOW_SUPPLY),
    )
    degree = [count(==(v), FLOW_TAIL) + count(==(v), FLOW_HEAD) for v in 1:nv]
    p = FlowLP(FLOW_TAIL, FLOW_HEAD, costs, T.(FLOW_CAPACITY), T.(FLOW_SUPPLY), T.(degree))
    # the products, the update steps and the KKT errors against the accessors and the `MILP`
    report = CoolPDLP.check_problem_interface(p; rng = StableRNG(0), reference = milp_init)
    @test CoolPDLP.passed(report)

    state_p = initialize(p, PrimalDualSolution(p), algo; starting_time = time())
    state_r = to_rarray(state_p; track_numbers = true)
    p_r = to_rarray(p)
    algo_r = to_rarray(algo; track_numbers = true)
    compiled_solve! = @compile solve!(state_r, p_r, algo_r)
    compiled_solve!(state_r, p_r, algo_r)

    # the status covers all instances of a batch
    @test termination_status(state_r.stats) == MOI.OPTIMAL
    @test Reactant.unwrapped_eltype(state_r.stats.err.primal) == Float64
    # the KKT errors of the result, evaluated on the `MILP` with the sparse matrix
    sol = PrimalDualSolution(unwrap(state_r.sol.x), unwrap(state_r.sol.y))
    err = CoolPDLP.kkt_errors!(
        CoolPDLP.KKTErrors(Float64, sol), CoolPDLP.Scratch(Float64, sol), sol, milp_init,
        CoolPDLP.termination_rule(algo)...,
    )
    @test all(CoolPDLP.relative(err) .<= 1.01 * reltol)
    # the first instance of the batch has the costs of the optimal value
    @test first(objective_value(sol.x, milp_init)) ≈ FLOW_OPTIMUM rtol = 100 * reltol
end
