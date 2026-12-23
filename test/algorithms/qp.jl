using CoolPDLP
using CoolPDLP: GPUSparseMatrixCOO, GPUSparseMatrixCSR, GPUSparseMatrixELL, KKTErrors,
    Scratch, ZeroMatrix, isquadratic, kkt_errors!, preprocess, relative, termination_status
using HiGHS: HiGHS
using JLArrays: JLBackend
using JuMP: JuMP, MOI
using KernelAbstractions: CPU
using LinearAlgebra
using MathOptBenchmarkInstances
using Random
using SparseArrays
using StableRNGs
using Test

"""
    highs_solution(milp)

Solve the QP `milp` with HiGHS, returning the primal solution and the optimal value.
"""
function highs_solution(milp::MILP)
    model = JuMP.Model(HiGHS.Optimizer)
    JuMP.set_silent(model)
    n = nbvar(milp)
    JuMP.@variable(model, milp.lv[j] <= x[j = 1:n] <= milp.uv[j])
    JuMP.@constraint(model, milp.lc .<= milp.A * x .<= milp.uc)
    JuMP.@objective(model, Min, x' * milp.Q * x / 2 + milp.c' * x + milp.c0)
    JuMP.optimize!(model)
    @assert JuMP.termination_status(model) == MOI.OPTIMAL
    return JuMP.value.(x), JuMP.objective_value(model)
end

algname(algo::CoolPDLP.Algorithm{A}) where {A} = "$A"

qp_algorithms(; kwargs...) = (
    PDHG(; termination_reltol = 1.0e-6, max_kkt_passes = 10^6, kwargs...),
    PDLP(; termination_reltol = 1.0e-6, max_kkt_passes = 10^6, kwargs...),
    HPDLP(; termination_reltol = 1.0e-6, max_kkt_passes = 10^6, kwargs...),
    HPRQP(; termination_reltol = 1.0e-6, max_kkt_passes = 10^6, kwargs...),
)

@testset "Linear programs keep a ZeroMatrix" begin
    milp = CoolPDLP.random_milp_and_sol(StableRNG(0), 5, 4, 0.5)[1]
    @test milp.Q isa ZeroMatrix{Float64}
    @test !isquadratic(milp.Q)
    @test size(milp.Q) == (4, 4)
    @test iszero(Matrix(milp.Q))
    milp_p, _ = preprocess(milp, PrimalDualSolution(milp), PDLP(Float32, Int32, GPUSparseMatrixCSR))
    @test milp_p.Q isa ZeroMatrix{Float32}
end

@testset "Linear programs read from a file stay linear" begin
    qps, _ = read_instance(Netlib, "afiro")
    milp = MILP(qps)
    @testset "$M" for M in (Matrix, SparseMatrixCSC, GPUSparseMatrixCSR, GPUSparseMatrixELL)
        milp_p, _ = preprocess(milp, PrimalDualSolution(milp), PDLP(Float64, Int32, M))
        @test !isquadratic(milp_p.Q)
    end
    # a quadratic one keeps its products by `Q` with dense matrices
    qp = MILP(read_instance(MarosMeszaros, "HS21")[1])
    qp_p, _ = preprocess(qp, PrimalDualSolution(qp), PDLP(Float64, Int32, Matrix))
    @test isquadratic(qp_p.Q)
    @test Matrix(qp_p.Q) ≈ Matrix(preprocess(qp, PrimalDualSolution(qp), PDLP(Float64, Int32, SparseMatrixCSC))[1].Q)
end

@testset "Batch-scaled Q in Float32" begin
    # bound and objective rescaling gives every instance its own scale of `Q`, which must follow
    # the element type of the algorithm
    rng = StableRNG(1)
    Q = sparse([2.0 1.0; 1.0 2.0])
    qp = MILP(;
        c = randn(rng, 2, 3), Q, lv = zeros(2), uv = fill(10.0, 2),
        A = sparse([1.0 1.0]), lc = [-Inf], uc = [1.0],
    )
    algo = PDLP(Float32, Int32, GPUSparseMatrixCSR; bound_objective_rescaling = CoolPDLP.BoundObjectiveRescaling())
    milp_p, _ = preprocess(qp, PrimalDualSolution(qp), algo)
    @test milp_p.Q isa CoolPDLP.BatchScaledMatrix
    @test eltype(milp_p.Q.scale) == Float32
    @test eltype(CoolPDLP.set_eltype(Float32, CoolPDLP.BatchScaledMatrix(Q, [1.0, 2.0])).scale) == Float32
    # one instance of it, in a sparse format of this package
    Q1 = CoolPDLP.instance_quadratic(milp_p.Q, 2)
    @test Q1 isa GPUSparseMatrixCSR
    @test Matrix(Q1) ≈ milp_p.Q.scale[2] * Matrix(milp_p.Q.Q)
end

@testset "Hand-made QPs" begin
    # min ½(x₁² + x₂²) - x₁ - x₂  s.t.  x₁ + x₂ ≤ 1, x ≥ 0: x = (½, ½), y = -½
    simplex = MILP(;
        c = [-1.0, -1.0], Q = sparse(1.0I, 2, 2), lv = [0.0, 0.0], uv = [Inf, Inf],
        A = sparse([1.0 1.0]), lc = [-Inf], uc = [1.0],
    )
    # min x₁² + x₁x₂ + x₂² + x₃² - 3 x₃  s.t.  x₁ + x₂ = 2, 0 ≤ x₃ ≤ 1: x = (1, 1, 1), y = 3
    coupled = MILP(;
        c = [0.0, 0.0, -3.0], Q = sparse([2.0 1.0 0.0; 1.0 2.0 0.0; 0.0 0.0 2.0]),
        lv = [-Inf, -Inf, 0.0], uv = [Inf, Inf, 1.0],
        A = sparse([1.0 1.0 0.0]), lc = [2.0], uc = [2.0], c0 = 1.0,
    )
    # no constraints at all, only a box: x = (1, -2) clamped to [-1, 1]² is (1, -1)
    box = MILP(;
        c = [-2.0, 4.0], Q = sparse(2.0I, 2, 2), lv = [-1.0, -1.0], uv = [1.0, 1.0],
        A = spzeros(0, 2), lc = Float64[], uc = Float64[],
    )
    cases = [
        (simplex, [0.5, 0.5], [-0.5], -0.75),
        (coupled, [1.0, 1.0, 1.0], [3.0], 3.0 + 1.0 - 3.0 + 1.0),
        (box, [1.0, -1.0], Float64[], 1.0 - 2.0 + 1.0 - 4.0),
    ]
    @testset "$(algname(algo))" for algo in qp_algorithms()
        for (milp, x, y, obj) in cases
            sol, stats = solve(milp, algo)
            @test termination_status(stats) == MOI.OPTIMAL
            @test sol.x ≈ x atol = 1.0e-4
            @test sol.y ≈ y atol = 1.0e-4
            @test objective_value(sol.x, milp) ≈ obj atol = 1.0e-4
        end
    end
    @testset "KKT errors vanish at the optimum" begin
        for (milp, x, y, _) in cases
            sol = PrimalDualSolution(x, y)
            err = kkt_errors!(KKTErrors(sol), Scratch(sol), sol, milp, L2Norm())
            @test relative(err) < 1.0e-12
        end
    end
end

@testset "PDQP relative KKT error" begin
    milp = random_qp(StableRNG(7), 10, 15)
    sol = PrimalDualSolution(randn(StableRNG(8), 15), randn(StableRNG(9), 10))
    err = kkt_errors!(KKTErrors(sol), Scratch(sol), sol, milp, L2Norm())
    err_pdqp = kkt_errors!(KKTErrors(sol), Scratch(sol), sol, milp, Val(:pdqp), LInfNorm())
    (; x, y) = sol
    (; c, Q, A, lv, uv, lc, uc) = milp
    Ax = A * x
    b = CoolPDLP.combine.(lc, uc)
    r = c + Q * x - A' * y
    z = CoolPDLP.proj_multiplier.(r, lv, uv)
    @test err_pdqp.primal ≈ norm(Ax - clamp.(Ax, lc, uc), Inf)
    @test err_pdqp.primal_scale ≈ 1 + max(norm(b, Inf), norm(Ax, Inf))
    @test err_pdqp.dual ≈ norm(r - z, Inf)
    @test err_pdqp.dual_scale ≈ 1 + max(norm(c, Inf), norm(Q * x, Inf), norm(A' * y, Inf))
    @test err_pdqp.gap ≈ err.gap
    @test err_pdqp.gap_scale <= err.gap_scale
    sol_opt, stats = solve(milp, PDLP(; relative_kkt = Val(:pdqp), termination_reltol = 1.0e-6))
    @test termination_status(stats) == MOI.OPTIMAL
end

@testset "Random convex QPs against HiGHS" begin
    rng = StableRNG(42)
    instances = [
        random_qp(rng, 10, 15),
        random_qp(rng, 20, 30; density = 0.2),
        random_qp(rng, 15, 25; rank = 5),
    ]
    @testset "instance $k" for (k, milp) in enumerate(instances)
        x_ref, obj_ref = highs_solution(milp)
        @testset "$(algname(algo))" for algo in qp_algorithms()
            sol, stats = solve(milp, algo)
            @test termination_status(stats) == MOI.OPTIMAL
            @test is_feasible(sol.x, milp; cons_tol = 1.0e-4, verbose = false)
            @test objective_value(sol.x, milp) ≈ obj_ref rtol = 1.0e-4
        end
    end
end

@testset "Matrix formats and Float32" begin
    milp = random_qp(StableRNG(1), 10, 15)
    _, obj_ref = highs_solution(milp)
    configs = [
        (Float64, SparseMatrixCSC, CPU()),
        (Float32, SparseMatrixCSC, CPU()),
        (Float64, GPUSparseMatrixCSR, JLBackend()),
        (Float64, GPUSparseMatrixCOO, JLBackend()),
        (Float32, GPUSparseMatrixELL, JLBackend()),
    ]
    @testset "$T, $M" for (T, M, backend) in configs
        tol = T == Float32 ? 1.0e-3 : 1.0e-6
        for algo in (
                PDLP(T, Int, M; backend, termination_reltol = tol),
                HPDLP(T, Int, M; backend, termination_reltol = tol),
                HPRQP(T, Int, M; backend, termination_reltol = tol),
            )
            sol, stats = solve(milp, algo)
            @test termination_status(stats) == MOI.OPTIMAL
            @test eltype(sol.x) == T
            @test objective_value(Array{Float64}(Array(sol.x)), milp) ≈ obj_ref rtol = 10tol
        end
    end
end

@testset "HPRQP handles a diagonal Q exactly on every format" begin
    milp = random_qp(StableRNG(5), 10, 15)
    diag_qp = MILP(; milp.c, Q = sparse(Diagonal(diag(milp.Q))), milp.lv, milp.uv, milp.A, milp.lc, milp.uc)
    x = zeros(15)
    λ = 7.0
    @test CoolPDLP.proximal_diagonal(diag_qp.Q, λ, x) == diag(milp.Q)
    @test CoolPDLP.proximal_diagonal(milp.Q, λ, x) == fill(λ, 15)
    for M in (GPUSparseMatrixCSR, GPUSparseMatrixCOO, GPUSparseMatrixELL)
        Q_M = M(diag_qp.Q)
        @test Array(CoolPDLP.proximal_diagonal(Q_M, λ, x)) == diag(milp.Q)
        @test Array(CoolPDLP.proximal_diagonal(M(milp.Q), λ, x)) == fill(λ, 15)
    end
    # the same iterates as with `SparseMatrixCSC`, hence the same number of passes
    _, stats_csc = solve(diag_qp, HPRQP(; termination_reltol = 1.0e-6))
    _, stats_csr = solve(diag_qp, HPRQP(Float64, Int, GPUSparseMatrixCSR; backend = JLBackend(), termination_reltol = 1.0e-6))
    @test termination_status(stats_csc) == termination_status(stats_csr) == MOI.OPTIMAL
    @test stats_csc.kkt_passes == stats_csr.kkt_passes
end

@testset "Batched QPs" begin
    rng = StableRNG(3)
    milp = random_qp(rng, 10, 15)
    nbatch = 3
    cs = [milp.c .+ 0.3 .* randn(rng, length(milp.c)) for _ in 1:nbatch]
    singles = [MILP(; c, milp.c0, milp.Q, milp.lv, milp.uv, milp.A, milp.lc, milp.uc) for c in cs]
    batch = MILP(; c = stack(cs), milp.c0, milp.Q, milp.lv, milp.uv, milp.A, milp.lc, milp.uc)
    @test isbatched(batch)
    @testset "$(algname(algo))" for algo in qp_algorithms()
        sol, stats = solve(batch, algo)
        @test termination_status(stats) == MOI.OPTIMAL
        objs = objective_value(sol.x, batch)
        # an instance of the state steps like the batch
        milp_p, sol_p = preprocess(batch, PrimalDualSolution(batch), algo)
        state = CoolPDLP.initialize(milp_p, sol_p, algo; starting_time = 0.0)
        single = instance(state, 2)
        @test single.sol.x == state.sol.x[:, 2]
        for i in 1:nbatch
            _, obj_ref = highs_solution(singles[i])
            @test objs[i] ≈ obj_ref rtol = 1.0e-4
        end
    end
end

@testset "Batched QPs with per-instance bound and objective rescaling" begin
    rng = StableRNG(4)
    milp = random_qp(rng, 10, 15)
    # objectives of very different sizes, so that each instance needs its own ratio γ / β
    cs = [f .* milp.c for f in (1.0, 30.0, 0.05)]
    singles = [MILP(; c, milp.c0, milp.Q, milp.lv, milp.uv, milp.A, milp.lc, milp.uc) for c in cs]
    batch = MILP(; c = stack(cs), milp.c0, milp.Q, milp.lv, milp.uv, milp.A, milp.lc, milp.uc)
    milp_scaled, _ = preprocess(batch, PrimalDualSolution(batch), PDLP(; bound_objective_rescaling = CoolPDLP.BoundObjectiveRescaling()))
    S = milp_scaled.Q
    @test S isa CoolPDLP.BatchScaledMatrix
    @test !allequal(S.scale)
    # the products by `S` are those by each instance's own matrix
    X = randn(rng, nbvar(batch), 3)
    QX = CoolPDLP.quadratic_mul!(similar(X), S, X)
    for i in 1:3
        @test QX[:, i] ≈ (S.scale[i] * S.Q) * X[:, i]
        @test instance(milp_scaled, i).Q ≈ S.scale[i] * S.Q
    end
    G = randn(rng, nbvar(batch), 3)
    @test CoolPDLP.subtract_quadratic_gradient!(copy(G), S, X) ≈ G - QX
    configs = ((SparseMatrixCSC, CPU()), (GPUSparseMatrixCSR, JLBackend()))
    @testset "$(algname(algo)) on $M" for (M, backend) in configs, algo in (
                PDLP(Float64, Int, M; backend, termination_reltol = 1.0e-6, max_kkt_passes = 10^6, bound_objective_rescaling = CoolPDLP.BoundObjectiveRescaling()),
                HPDLP(Float64, Int, M; backend, termination_reltol = 1.0e-6, max_kkt_passes = 10^6, bound_objective_rescaling = CoolPDLP.BoundObjectiveRescaling()),
                HPRQP(Float64, Int, M; backend, termination_reltol = 1.0e-6, max_kkt_passes = 10^6, bound_objective_rescaling = CoolPDLP.BoundObjectiveRescaling()),
            )
        sol, stats = solve(batch, algo)
        @test termination_status(stats) == MOI.OPTIMAL
        x = Array(sol.x)
        for i in 1:3
            _, obj_ref = highs_solution(singles[i])
            @test objective_value(x[:, i], singles[i]) ≈ obj_ref rtol = 1.0e-4
            # every instance has its own `‖Q‖`, hence the step sizes and the passes of a separate solve
            _, stats_i = solve(singles[i], algo)
            @test Array(stats.instance_kkt_passes)[i] == stats_i.kkt_passes
        end
    end
end

@testset "Maros-Mészáros" begin
    # small instances which every algorithm solves within the budget below
    names = ["HS21", "HS35", "HS118", "QAFIRO", "GENHS28"]
    known = Dict(
        "HS21" => -9.99599999e+1, "HS35" => 1.11111111e-1, "HS118" => 6.64820452e+2,
        "QAFIRO" => -1.59078179e+0, "GENHS28" => 9.27173692e-1,
    )
    @testset "$name" for name in names
        qps, path = read_instance(MarosMeszaros, name)
        @test_throws ArgumentError MILP(qps, Val(false))
        milp = MILP(qps; dataset = MarosMeszaros, path)
        @test isquadratic(milp.Q)
        @testset "$(algname(algo))" for algo in qp_algorithms(; termination_reltol = 1.0e-6, time_limit = 60.0)
            sol, stats = solve(milp, algo)
            @test termination_status(stats) == MOI.OPTIMAL
            @test objective_value(sol.x, milp) ≈ known[name] rtol = 1.0e-4
        end
    end
end


abstract type NoQuadratic <: CoolPDLP.AbstractAlgorithmKind end

@testset "Algorithms without quadratic support" begin
    @test all(CoolPDLP.supports_quadratic, (PDHG(), PDLP(), HPDLP()))
    # any algorithm that does not declare the support refuses a quadratic program up front
    algo = CoolPDLP.Algorithm{NoQuadratic}(Float64, Int, SparseMatrixCSC)
    @test !CoolPDLP.supports_quadratic(algo)
    qp = MILP(; c = [1.0], Q = sparse([1.0;;]), lv = [0.0], uv = [1.0], A = sparse([1.0;;]), lc = [0.0], uc = [1.0])
    @test_throws ArgumentError solve(qp, algo)
end

@testset "HPRQP parameters" begin
    @test HPRQP().specific.reflection_coefficient == 1.0
    @test HPRQP().restart.artificial_decay == 0.5
    @test_throws MethodError HPRQP(; pid_kp = 0.5)
    # the options change the iterates, and the method still converges without reflection
    milp = random_qp(StableRNG(3), 60, 40)
    xs = map(((;), (; reflection_coefficient = 0.0), (; artificial_decay = 0.05, late_artificial_decay = 0.05))) do options
        sol, stats = solve(milp, HPRQP(; termination_reltol = 1.0e-6, options...))
        @test termination_status(stats) == MOI.OPTIMAL
        sol.x
    end
    @test allunique(xs)
end

@testset "HPRQP follows HPR-QP on DUAL2" begin
    # without HPR-QP's symmetric Gauss-Seidel correction of the dual step, the iteration
    # oscillated on DUAL2 instead of converging in about 600 steps like HPR-QP.jl does
    milp = MILP(read_instance(MarosMeszaros, "DUAL2")[1])
    algo = HPRQP(; termination_reltol = 1.0e-6, max_kkt_passes = 2000)
    sol, stats = solve(milp, algo)
    @test termination_status(stats) == MOI.OPTIMAL
    @test stats.kkt_passes <= 1000
    @test objective_value(sol.x, milp) ≈ 3.37336761e-2 rtol = 1.0e-5
end

@testset "HPRQP σ model against a brute-force minimum" begin
    grid = exp.(range(log(1.0e-6), log(1.0e6), length = 400_001))
    rng = StableRNG(0)
    general = random_qp(rng, 6, 8)
    diagonal = MILP(; general.c, Q = sparse(Diagonal(diag(general.Q))), general.lv, general.uv, general.A, general.lc, general.uc)
    algo = HPRQP()
    @testset "$name" for (name, milp) in (("general", general), ("diagonal", diagonal))
        milp_p, sol = preprocess(milp, PrimalDualSolution(milp), algo)
        state = CoolPDLP.initialize(milp_p, sol, algo; starting_time = 0.0)
        # the diagonal is handled exactly, and only then
        @test allequal(state.λ_Qv) == (name == "general")
        state.t1, state.t2 = 3.0, 0.5
        state.buf3 .= abs.(randn(rng, 8))
        σ = CoolPDLP.optimal_sigma!!(0.0, state)
        f(s) = 3.0 * s + 0.5 / s + s^2 * sum(state.buf3 ./ (1 .+ s .* state.λ_Qv))
        @test σ ≈ grid[argmin(f.(grid))] rtol = 1.0e-3
    end
end

@testset "HPRQP with a small ‖Q‖" begin
    # an estimate of `‖Q‖` with an absolute tolerance ends far below it here, and the iterates diverge
    @testset "Q × $q, seed $seed" for q in (0.1, 0.01), seed in 1:5
        milp = random_qp(StableRNG(seed), 20, 40)
        milp = MILP(; milp.c, Q = q * milp.Q, milp.lv, milp.uv, milp.A, milp.lc, milp.uc)
        algo = HPRQP(; termination_reltol = 1.0e-6)
        milp_p, sol_p = preprocess(milp, PrimalDualSolution(milp), algo)
        state = CoolPDLP.initialize(milp_p, sol_p, algo; starting_time = 0.0)
        @test maximum(state.λ_Qv) >= opnorm(Matrix(milp_p.Q))
        sol, stats = solve(milp, algo)
        @test termination_status(stats) == MOI.OPTIMAL
        @test objective_value(sol.x, milp) ≈ highs_solution(milp)[2] rtol = 1.0e-4
    end
end

@testset "HPRQP with bounds on every variable" begin
    # the part of the reduced cost which points into a finite bound makes the dual residual zero
    # everywhere: the correction of σ would then shrink it until the iterates stop moving
    @testset "seed $seed" for seed in 1:3
        milp = random_qp(StableRNG(seed), 20, 40)
        lv, uv = max.(milp.lv, -10.0), min.(milp.uv, 10.0)
        milp = MILP(; milp.c, milp.Q, lv, uv, milp.A, milp.lc, milp.uc)
        sol, stats = solve(milp, HPRQP(; termination_reltol = 1.0e-10))
        @test termination_status(stats) == MOI.OPTIMAL
        @test objective_value(sol.x, milp) ≈ highs_solution(milp)[2] rtol = 1.0e-6
    end
end

@testset "HPRQP counts its products" begin
    milp = random_qp(StableRNG(3), 10, 15)
    @testset "$relative_kkt" for relative_kkt in (Val(:pdlp), Val(:pdqp))
        _, stats = solve(milp, HPRQP(; relative_kkt, infeasibility_tol = nothing))
        checks = stats.kkt_passes ÷ 100
        @test CoolPDLP.matrix_products(stats) == 2 * stats.kkt_passes + 2 * checks + 3
    end
end

@testset "Quadratic helpers" begin
    lp = MILP(read_instance(Netlib, "afiro")[1], Val(false))
    @test lp.Q isa ZeroMatrix{Float64}
    qp = MILP(read_instance(MarosMeszaros, "HS21")[1])
    @test occursin("quadratic objective nonzeros", sprint(show, qp))
    Q = sparse([2.0 0; 0 4])
    # a second rescaling of a batch-scaled matrix multiplies the ratios
    S = CoolPDLP.rescale_quadratic(Q, [1.0, 2.0], [2.0, 2.0])
    @test S isa CoolPDLP.BatchScaledMatrix
    S2 = CoolPDLP.rescale_quadratic(S, [1.0, 2.0], [2.0, 2.0])
    @test S2.Q === Q
    @test S2.scale ≈ [4.0, 1.0]
end

@testset "Objective matrix in a file: $section" for (section, entries) in (
        "QUADOBJ" => ["x x 2.0", "x y 1.0", "y y 2.0"],
        "QMATRIX" => ["x x 2.0", "x y 1.0", "y x 1.0", "y y 2.0"],
    )
    path = joinpath(mktempdir(), "qp.mps")
    text(entries) = """
    NAME qp
    ROWS
     N obj
     E c1
    COLUMNS
     x obj 1.0 c1 1.0
     y obj 1.0 c1 1.0
    RHS
     rhs c1 1.0
    $section
     $(join(entries, "\n "))
    ENDATA
    """
    write(path, text(entries))
    @test CoolPDLP.mps_to_milp(path).Q == [2.0 1.0; 1.0 2.0]
    write(path, text(["x x 2.0", "x y 1.0", "y x 0.5", "y y 2.0"]))
    @test_throws ArgumentError CoolPDLP.mps_to_milp(path)
end

@testset "Convexity and symmetry checks" begin
    (; check_convex, check_convex_cholesky, check_symmetric) = CoolPDLP
    # every 2×2 principal minor is positive, but not the determinant
    indefinite = sparse([1.0 -0.9 -0.9; -0.9 1.0 -0.9; -0.9 -0.9 1.0])
    @test isnothing(check_convex(indefinite))
    @test_throws ArgumentError check_convex_cholesky(indefinite)
    # a rank-one matrix whose entries were rounded, and a variable without curvature
    v = [1 / 3, 1.0, 2 / 3, 0.0]
    rounded = sparse(round.(v * v'; digits = 6))
    @test isnothing(check_convex_cholesky(rounded))
    @test_throws ArgumentError check_convex(sparse([1.0 1.001; 1.001 1.0]))
    @test_throws ArgumentError check_convex(sparse([0.0 1.0; 1.0 0.0]))
    B = sprandn(StableRNG(0), 20, 30, 0.5)
    @test isnothing(check_symmetric(B' * B))
    milp = random_qp(StableRNG(5), 3, 4)
    triangle = MILP(; milp.c, Q = sparse(UpperTriangular(milp.Q + 1.0I - Diagonal(milp.Q) .+ 0.1)), milp.lv, milp.uv, milp.A, milp.lc, milp.uc)
    @test_throws ArgumentError solve(triangle, PDLP())
end

@testset "Types of the objective matrix" begin
    milp = random_qp(StableRNG(5), 5, 8)
    with_Q(Q) = MILP(; milp.c, milp.c0, Q, milp.lv, milp.uv, milp.A, milp.lc, milp.uc)
    sol, _ = solve(milp, PDLP())
    dense = Matrix(milp.Q)
    @testset "$(nameof(typeof(Q)))" for Q in (dense, Symmetric(dense), Symmetric(milp.Q), Hermitian(dense))
        @test with_Q(Q).Q isa SparseMatrixCSC
        @test solve(with_Q(Q), PDLP())[1].x ≈ sol.x
    end
    @test with_Q(Diagonal(ones(8))).Q == sparse(1.0I, 8, 8)
end

@testset "Large quadratic objective" begin
    # the primal weights of a linear program are orders of magnitude too small there
    milp = random_qp(StableRNG(1), 10, 15)
    @testset "Q × $q, bounds × $b, $(algname(algo))" for (q, b) in ((1.0e4, 1.0e4), (1.0e6, 1.0)), algo in (PDLP(), HPDLP(), HPRQP())
        scaled = MILP(; milp.c, Q = q * milp.Q, lv = b * milp.lv, uv = b * milp.uv, milp.A, lc = b * milp.lc, uc = b * milp.uc)
        sol, stats = solve(scaled, algo)
        @test termination_status(stats) == MOI.OPTIMAL
        @test stats.kkt_passes <= 10_000
    end
end
