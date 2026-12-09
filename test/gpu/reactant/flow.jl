# A min-cost-flow LP solved by a Reactant-compiled `solve!` whose constraint operands store
# no matrix: the products with the node × arc incidence matrix are a scatter and a gather
# over the arcs. The reference is the plain Julia solve with a `SparseMatrixCSC`.
#
# This approach follows NetPDHG, as proposed by Gualandi in
# https://coral.ise.lehigh.edu/flow-challenge-2-0/files/2026/11/abs-gual.pdf

using CoolPDLP
using CoolPDLP: termination_status
using KernelAbstractions: KernelAbstractions, get_backend
using LinearAlgebra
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
    Incidence(tail, head, scale)

Matrix-free `Diagonal(scale) * A`, where `A` is the node × arc incidence matrix of the arcs
`tail[a] → head[a]`: `+1` at the tail and `-1` at the head of every arc.

A product with it is an `NNlib.scatter` over the arcs and a product with its
[`IncidenceTranspose`](@ref) an indexing by `tail` and `head`, which Reactant compiles to
`stablehlo.scatter` and `stablehlo.gather`.
"""
struct Incidence{Vi, V}
    # TODO: `Reactant.Ops.scatter` takes an update function with `Int64` indices only; with
    # https://github.com/EnzymeAD/Reactant.jl/pull/3923, these could be `Int32`
    tail::Vi
    head::Vi
    # TODO: one entry per node, read by both products. A problem type that supplies its own
    # update steps could fold this scaling into the dual step size.
    scale::V
end

"""
    IncidenceTranspose(A)

Transpose of the [`Incidence`](@ref) `A`.

`LinearAlgebra.Transpose` cannot play this role: `Reactant.to_rarray` only traces a
`Transpose` whose parent is an array.
"""
struct IncidenceTranspose{I <: Incidence}
    parent::I
end

# what the `MILP` constructor and `solve!` call on their constraint operands
Base.size(A::Incidence) = (length(A.scale), length(A.tail))
Base.eltype(A::Incidence) = eltype(A.scale)
Base.eltype(At::IncidenceTranspose) = eltype(At.parent)
KernelAbstractions.get_backend(A::Incidence) = get_backend(A.scale)
KernelAbstractions.get_backend(At::IncidenceTranspose) = get_backend(At.parent)

# Both products take a vector or a batch, a matrix with one column per instance.
# TODO: a PDHG iteration calls these two products one after the other, each with its own
# pass over the arcs. A problem type that supplies the whole update could make one pass.
function LinearAlgebra.mul!(c, A::Incidence, x)
    # TODO: `NNlib.scatter` indexes the last dimension and a batch has its instances along
    # the second one, hence the permutations; an instance-first layout would need none
    xt = permutedims(reshape(x, length(A.tail), :))
    Axt = NNlib.scatter(+, xt, A.tail; dstsize = (size(xt, 1), length(A.scale)))
    NNlib.scatter!(-, Axt, xt, A.head)
    c .= A.scale .* reshape(permutedims(Axt), size(c))
    return c
end

function LinearAlgebra.mul!(c, At::IncidenceTranspose, y, α::Number, β::Number)
    (; tail, head, scale) = At.parent
    scaled_y = reshape(scale .* y, length(scale), :)
    Aty = scaled_y[tail, :] .- scaled_y[head, :]  # a `stablehlo.gather` under Reactant
    c .= α .* reshape(Aty, size(c)) .+ β .* c
    return c
end

# the batch solves the instance with its costs and with the costs in reverse order
@testset "Min-cost flow with gather/scatter operands, $name" for (name, costs) in (
        ("single", float(FLOW_COST)),
        ("batched", float(hcat(FLOW_COST, reverse(FLOW_COST)))),
    )
    nv, ne = length(FLOW_SUPPLY), length(FLOW_TAIL)
    batch = size(costs)[2:end]
    A = sparse(
        vcat(FLOW_TAIL, FLOW_HEAD), vcat(1:ne, 1:ne), vcat(ones(ne), -ones(ne)), nv, ne
    )
    # TODO: every row is an equality and every lower bound is zero, but the solver's
    # projections and KKT errors handle them as general two-sided bounds
    milp_init = MILP(;
        c = costs, lv = zeros(ne), uv = float(FLOW_CAPACITY),
        A, lc = float(FLOW_SUPPLY), uc = float(FLOW_SUPPLY),
    )
    # every variable has two finite bounds, so the dual residual of `kkt_errors!` is zero
    # whatever the dual iterate: only a tight tolerance brings the objective to the optimum
    algo = PDLP(
        Float64, Int, SparseMatrixCSC;
        backend = nothing, termination_reltol = 1.0e-8, record_error_history = false,
    )
    # TODO: preprocessing and initialization need the sparse matrix on the host, for the
    # scalings and for the operator norm behind the step size, although both are known in
    # closed form or computable from products for an incidence matrix
    milp, sol = preprocess(milp_init, PrimalDualSolution(milp_init), algo)
    state = initialize(milp, sol, algo; starting_time = time())
    state_r = to_rarray(state; track_numbers = true)

    # the preconditioner scales all columns of an incidence matrix without self loops alike,
    # so the column scaling goes into the row scaling and no array has one entry per arc
    (; c, c0, lv, uv, lc, uc, D1, D2, int_var) = milp
    @test allequal(D2.diag)
    op = Incidence(FLOW_TAIL, FLOW_HEAD, first(D2.diag) .* D1.diag)
    opt = IncidenceTranspose(op)
    rng = StableRNG(0)
    x, y = randn(rng, ne, batch...), randn(rng, nv, batch...)
    @test mul!(zeros(nv, batch...), op, x) ≈ milp.A * x
    @test mul!(zeros(ne, batch...), opt, y) ≈ milp.At * y
    # TODO: `MILP` only receives products through its fields `A` and `At`, and preprocessing
    # needs matrices there, hence this replacement after the fact
    milp_op = MILP(; c, c0, lv, uv, A = op, At = opt, lc, uc, D1, D2, int_var)

    solve!(state, milp, algo)
    milp_r = to_rarray(milp_op; track_numbers = true)
    algo_r = to_rarray(algo; track_numbers = true)
    compiled_solve! = @compile solve!(state_r, milp_r, algo_r)
    compiled_solve!(state_r, milp_r, algo_r)

    # the status covers all instances of a batch
    @test termination_status(state_r.stats) == MOI.OPTIMAL
    @test unwrap(state_r.stats.kkt_passes) == state.stats.kkt_passes
    # a scatter adds the arcs of a node in another order than a product by rows of the
    # sparse matrix, so the iterates agree to rounding and not bit for bit
    @test unwrap(state_r.sol.x) ≈ state.sol.x rtol = 1.0e-8
    @test unwrap(state_r.sol.y) ≈ state.sol.y rtol = 1.0e-8
    # the first instance of the batch has the costs of the optimal value
    flow = D2.diag .* unwrap(state_r.sol.x)
    @test first(objective_value(flow, milp_init)) ≈ FLOW_OPTIMUM rtol = 1.0e-6
end
