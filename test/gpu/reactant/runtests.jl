using CUDA  # Reactant compiles KernelAbstractions kernels through CUDA.jl, on any backend
using CoolPDLP
using CoolPDLP: GPUSparseMatrixCOO, GPUSparseMatrixCSR, GPUSparseMatrixELL,
    KKTErrors, termination_status
import MathOptInterface as MOI
using KernelAbstractions: KernelAbstractions, CPU
using LinearAlgebra
using MathOptBenchmarkInstances
using Reactant
using Reactant: to_rarray
using SparseArrays
using StableRNGs
using Test

# The same test suite runs on CPU and on GPU; the Buildkite `cuda` queue sets this to "gpu".
const REACTANT_BACKEND = get(ENV, "COOLPDLP_REACTANT_BACKEND", "cpu")
Reactant.set_default_backend(REACTANT_BACKEND)
const REACTANT_PLATFORM = Reactant.XLA.platform_name(Reactant.XLA.default_backend())
@info "Running Reactant tests" REACTANT_BACKEND REACTANT_PLATFORM Reactant.devices()

@testset "Requested backend is in use" begin
    # Reactant falls back to the CPU client when no accelerator is available, which would
    # let the GPU job pass green without ever touching the device
    if REACTANT_BACKEND == "cpu"
        @test lowercase(REACTANT_PLATFORM) == "cpu"
    else
        @test lowercase(REACTANT_PLATFORM) != "cpu"
    end
end

dataset = Netlib
list = list_instances(dataset);
name = list[1]
qps, path = read_instance(dataset, name);

milp0 = MILP(qps; dataset, name, path)
sol0 = PrimalDualSolution(milp0);

"""
    unwrap(x)

Bring a scalar or array back to plain Julia, whether or not it comes from a Reactant state.

Reactant numbers are widened to `Float64` so that a compiled `Float32` result can be
compared with its plain counterpart without going through `Reactant` conversions.
"""
unwrap(x::Number) = Float64(x)
unwrap(x::AbstractArray) = Array(x)

# only reads the fields, so it needs no kernel and no CUDA.jl
trace_fields(A) = sum(A.nzval) + sum(A.colval)

@testset "Custom sparse wrappers can be traced" begin
    A_cpu = convert(SparseMatrixCSC{Float64, Int32}, sprand(StableRNG(0), 12, 8, 0.4))
    @testset "$M" for M in (GPUSparseMatrixCSR, GPUSparseMatrixELL, GPUSparseMatrixCOO)
        A = M(A_cpu)
        A_r = to_rarray(A; track_numbers = true)
        expected = sum(A.nzval) + sum(A.colval)
        compiled = @compile trace_fields(A_r)
        @test unwrap(compiled(A_r)) ≈ expected
    end
end

const TRACED_ARGTYPES = Ref{Any}()

function mul5!(c, A, b, α, β)
    TRACED_ARGTYPES[] = (typeof(c), typeof(A), typeof(b))
    return mul!(c, A, b, α, β)
end
mul3!(c, A, b) = mul!(c, A, b)

"""
    overlay_method(argtypes...)

Return the `mul!` method that Reactant selects, through its overlay table, for `argtypes`.
"""
function overlay_method(argtypes...)
    CC = isdefined(Base, :Compiler) ? Base.Compiler : Core.Compiler
    table = CC.OverlayMethodTable(Base.get_world_counter(), Reactant.REACTANT_METHOD_TABLE)
    return Base._which(Tuple{typeof(mul!), argtypes...}; method_table = table).method
end

# the kernels of the sparse formats are compiled through CUDA.jl, even on the CPU backend
@testset verbose = true "Compiled sparse products" begin
    α, β = 0.7, 0.3
    # from 1024 rows on, a batched product used to be wrong in all but its first column when
    # CUDA.jl is not functional
    @testset "$M with $m rows" for M in (GPUSparseMatrixCSR, GPUSparseMatrixELL, GPUSparseMatrixCOO),
            (m, n, p) in ((24, 16, 0.3), (1100, 40, 0.05))

        A_cpu = sprandn(StableRNG(0), m, n, p)
        A_r = to_rarray(M(A_cpu); track_numbers = true)
        @testset "$(ndims(b)) dimensions" for b in (randn(n), randn(n, 3))
            c0 = randn(m, size(b)[2:end]...)
            b_r, c_r = to_rarray(b), to_rarray(copy(c0))
            compiled = @compile mul5!(c_r, A_r, b_r, α, β)
            compiled(c_r, A_r, b_r, α, β)
            @test Array(c_r) ≈ α * (A_cpu * b) + β * c0
            compiled = @compile mul3!(c_r, A_r, b_r)
            compiled(c_r, A_r, b_r)
            @test Array(c_r) ≈ A_cpu * b
            # the extension's overlay must be the one selected: with an ambiguity, Reactant
            # falls back to the format's own `mul!` without any error
            argtypes = TRACED_ARGTYPES[]
            ext = Base.get_extension(CoolPDLP, :CoolPDLPReactantExt)
            @test parentmodule(overlay_method(argtypes..., Float64, Float64)) === ext
            @test parentmodule(overlay_method(argtypes...)) === ext
        end
    end
end

"""
    solve_plain_and_compiled(algo, milp_init=milp0, sol_init=sol0)

Solve the same problem twice with `algo`, from the same starting point: once with the plain
Julia loop, once with a Reactant-compiled one.

Return the two final states, whose contents should agree up to numerical precision.
"""
function solve_plain_and_compiled(
        algo::CoolPDLP.Algorithm, milp_init::MILP = milp0, sol_init = sol0
    )
    milp, sol = preprocess(milp_init, sol_init, algo)
    state = initialize(milp, sol, algo; starting_time = time())
    solve!(state, milp, algo)

    # `solve!` mutates both the state and the scratch space it shares with the problem, so
    # the compiled run starts from its own copy of everything
    milp_copy, sol_copy = preprocess(milp_init, sol_init, algo)
    state_copy = initialize(milp_copy, sol_copy, algo; starting_time = time())
    milp_r = to_rarray(milp_copy; track_numbers = true)
    state_r = to_rarray(state_copy; track_numbers = true)
    algo_r = to_rarray(algo; track_numbers = true)
    # `PrecisionConfig.HIGHEST` stops XLA from lowering the matrix products to TF32 tensor
    # cores on an NVIDIA GPU. That default costs about three digits, which a `Float32` batch
    # feeds back into its own trajectory until it no longer resembles the plain run at all --
    # a difference in how a product is evaluated, not in what the compiled loop does.
    compiled_solve! = Reactant.with_config(;
        dot_general_precision = Reactant.PrecisionConfig.HIGHEST
    ) do
        @compile solve!(state_r, milp_r, algo_r)
    end
    compiled_solve!(state_r, milp_r, algo_r)

    return state, state_r
end

"""
    test_agreement(state, state_r; rtol)

Check that a compiled solve ended up where the plain one did.
"""
function test_agreement(state, state_r; rtol)
    @testset "Finite iterates" begin
        @test all(isfinite, unwrap(state_r.sol.x))
        @test all(isfinite, unwrap(state_r.sol.y))
    end

    @testset "Same number of KKT passes" begin
        # both loops must stop at the same point for the iterates to be comparable at all
        @test unwrap(state_r.stats.kkt_passes) == unwrap(state.stats.kkt_passes)
    end

    @testset "Same solution" begin
        @test isapprox(unwrap(state_r.sol.x), unwrap(state.sol.x); rtol)
        @test isapprox(unwrap(state_r.sol.y), unwrap(state.sol.y); rtol)
    end

    @testset "Same KKT errors" begin
        @testset "$field" for field in fieldnames(KKTErrors)
            err = unwrap(getfield(state.stats.err, field))
            err_r = unwrap(getfield(state_r.stats.err, field))
            @test isapprox(err_r, err; rtol)
        end
    end

    @testset "Same termination status" begin
        # the status is stored as a traced integer code, so the compiled run reports the
        # criterion it actually stopped on instead of the trace-time `OPTIMIZE_NOT_CALLED`
        @test termination_status(state_r.stats) != MOI.OPTIMIZE_NOT_CALLED
        @test termination_status(state_r.stats) == termination_status(state.stats)
    end
    return nothing
end

# `time_limit` is deliberately infinite. A finite one makes the compiled loop read the clock at
# each check, so a binding time limit would stop the two runs after different numbers of
# iterations and make them incomparable. The KKT pass budget bounds the runtime instead.
configs = [
    (PDHG, Float32, 1.0f-2, 1000, 1.0e-3),
    (PDLP, Float32, 1.0f-2, 1000, 1.0e-3),
    (PDHG, Float64, 1.0e-4, 2000, 1.0e-8),
    (PDLP, Float64, 1.0e-4, 2000, 1.0e-8),
]

@testset verbose = true "$A in $T" for (A, T, termination_reltol, max_kkt_passes, rtol) in configs
    algo = CoolPDLP.Algorithm{A}(
        T,
        Int32,
        Matrix;
        backend = nothing,
        termination_reltol,
        max_kkt_passes,
        time_limit = Inf,
        check_every = 50,
        record_error_history = false,
        show_progress = false,
    )
    state, state_r = solve_plain_and_compiled(algo)
    test_agreement(state, state_r; rtol)
end

# The batch rescales the objective of the same Netlib instance, one factor per column. That
# keeps every instance as well-conditioned as the one solved above, which is what makes the
# plain and compiled runs comparable at all: XLA reassociates floating-point arithmetic, so a
# batch of badly scaled random problems would drift apart between the two loops.
# A nonzero objective constant checks that the compiled run traces it into the gap scale.
const BATCH_SCALES = [1.0, 1.01, 0.99]
const NBATCH = length(BATCH_SCALES)
batch_column(v) = repeat(v, 1, NBATCH)
milp_batch = MILP(;
    c = stack(scale * milp0.c for scale in BATCH_SCALES),
    c0 = 10.0,
    lv = batch_column(milp0.lv),
    uv = batch_column(milp0.uv),
    milp0.A,
    lc = batch_column(milp0.lc),
    uc = batch_column(milp0.uc),
    milp0.int_var,
)
sol_batch = PrimalDualSolution(milp_batch)

@testset verbose = true "Batched $A in $T" for (A, T, termination_reltol, max_kkt_passes, rtol) in configs
    algo = CoolPDLP.Algorithm{A}(
        T,
        Int32,
        Matrix;
        backend = nothing,
        termination_reltol,
        max_kkt_passes,
        time_limit = Inf,
        check_every = 50,
        record_error_history = false,
        show_progress = false,
    )
    state, state_r = solve_plain_and_compiled(algo, milp_batch, sol_batch)

    @testset "One column per instance" begin
        @test size(unwrap(state_r.sol.x)) == (nbvar(milp_batch), NBATCH)
        @test size(unwrap(state_r.sol.y)) == (nbcons(milp_batch), NBATCH)
        # guard against a vacuous comparison: the instances must not all be the same problem
        @test allunique(unwrap(state_r.stats.err.primal))
    end

    test_agreement(state, state_r; rtol)
end

# the custom sparse formats go through the extension's `mul!` overlay rather than a dense product
@testset verbose = true "$A with $M" for A in (PDHG, PDLP),
        M in (GPUSparseMatrixCSR, GPUSparseMatrixELL, GPUSparseMatrixCOO)

    algo = CoolPDLP.Algorithm{A}(
        Float64,
        Int32,
        M;
        backend = nothing,
        termination_reltol = 1.0e-4,
        max_kkt_passes = 2000,
        time_limit = Inf,
        check_every = 50,
        record_error_history = false,
        show_progress = false,
    )
    @testset "$name" for (name, milp_init, sol_init) in (
            ("single", milp0, sol0), ("batched", milp_batch, sol_batch),
        )
        state, state_r = solve_plain_and_compiled(algo, milp_init, sol_init)
        test_agreement(state, state_r; rtol = 1.0e-8)
    end
end

"""
    OpaqueOperator

Linear operator wrapping a matrix without being an `AbstractMatrix`, like the sparse types that
Reactant may trace a matrix into (e.g. `Reactant.CSRMatrix` from
https://github.com/EnzymeAD/Reactant.jl/pull/3201).
"""
struct OpaqueOperator{M}
    A::M
end
Base.size(op::OpaqueOperator, d...) = size(op.A, d...)
Base.eltype(op::OpaqueOperator) = eltype(op.A)
KernelAbstractions.get_backend(op::OpaqueOperator) = KernelAbstractions.get_backend(op.A)
LinearAlgebra.mul!(c, op::OpaqueOperator, b, α::Number, β::Number) = mul!(c, op.A, b, α, β)
LinearAlgebra.mul!(c, op::OpaqueOperator, b) = mul!(c, op.A, b)

@testset "Constraint matrix that is not an AbstractMatrix" begin
    algo = PDLP(
        Float64,
        Int32,
        GPUSparseMatrixCSR;
        backend = nothing,
        termination_reltol = 1.0e-4,
        max_kkt_passes = 2000,
        time_limit = Inf,
        check_every = 50,
        record_error_history = false,
        show_progress = false,
    )
    milp, sol = preprocess(milp0, sol0, algo)
    state = initialize(milp, sol, algo; starting_time = time())
    solve!(state, milp, algo)

    # preprocessing and initialization need actual matrices, but the solve itself does not
    milp_copy, sol_copy = preprocess(milp0, sol0, algo)
    state_copy = initialize(milp_copy, sol_copy, algo; starting_time = time())
    (; c, c0, lv, uv, A, At, lc, uc, D1, D2, int_var) = milp_copy
    milp_opaque = MILP(;
        c, c0, lv, uv, A = OpaqueOperator(A), At = OpaqueOperator(At), lc, uc, D1, D2, int_var
    )
    milp_r = to_rarray(milp_opaque; track_numbers = true)
    state_r = to_rarray(state_copy; track_numbers = true)
    algo_r = to_rarray(algo; track_numbers = true)
    @test milp_r.A isa OpaqueOperator
    @test milp_r.At isa OpaqueOperator
    compiled_solve! = @compile solve!(state_r, milp_r, algo_r)
    compiled_solve!(state_r, milp_r, algo_r)
    test_agreement(state, state_r; rtol = 1.0e-8)
end

# an explicit backend used to break `to_rarray(algo; track_numbers = true)`, which tried to
# track the `Bool` fields of the backend (here `CPU(; static)`) as numbers
@testset "Explicit backend" begin
    algo = PDLP(
        Float64,
        Int32,
        GPUSparseMatrixCSR;
        backend = CPU(),
        termination_reltol = 1.0e-4,
        max_kkt_passes = 2000,
        time_limit = Inf,
        check_every = 50,
        record_error_history = false,
        show_progress = false,
    )
    algo_r = to_rarray(algo; track_numbers = true)
    @test algo_r.conversion === algo.conversion
    state, state_r = solve_plain_and_compiled(algo)
    test_agreement(state, state_r; rtol = 1.0e-8)
end

# Reading the host clock inside a compiled program needs a Reactant callback, which not every
# backend can service; the extension falls back to the frozen trace-time clock when it cannot.
const REACTANT_EXT = Base.get_extension(CoolPDLP, :CoolPDLPReactantExt)

@testset "Static inner loop" begin
    algo = PDLP(;
        backend = nothing, check_every = 7, termination_reltol = 1.0e-5, max_kkt_passes = 300
    )
    algo_r = to_rarray(algo; track_numbers = true)
    # a constant bound gives the inner loop a static trip count, so XLA does not read its
    # condition back to the host after every KKT pass; changing it means recompiling
    @test algo_r.generic.check_every === 7
    @test algo_r.generic.record_error_history === algo.generic.record_error_history
    # the other parameters stay traced, so they can change without recompiling
    @test !(algo_r.termination.termination_reltol isa Float64)
    @test unwrap(algo_r.termination.termination_reltol) == 1.0e-5
    # so does the iteration budget, and the iteration counts of the state
    @test !(algo_r.termination.max_kkt_passes isa Int)
    @test unwrap(algo_r.termination.max_kkt_passes) == 300
    # the time limit is structure too, since its finiteness decides whether the clock is read
    @test algo_r.generic.time_limit === Inf
    # and so is the termination norm, which selects the reduction of the KKT errors
    @test algo_r.generic.termination_norm === L2Norm()
    milp, sol = preprocess(milp0, sol0, algo)
    state_r = to_rarray(initialize(milp, sol, algo; starting_time = time()); track_numbers = true)
    @test !(state_r.stats.kkt_passes isa Int)
    @test !(state_r.iteration.inner isa Int)
    @test !(state_r.iteration.total isa Int)
end

@testset verbose = true "Termination norm" begin
    # the norm is a type parameter, so a loop compiled for one norm refuses another
    algo2, algoinf = (
        PDLP(
            Float64, Int64, Matrix;
            backend = nothing, termination_norm, max_kkt_passes = 100, check_every = 50,
            record_error_history = false,
        ) for termination_norm in (L2Norm(), LInfNorm())
    )
    milp, sol = preprocess(milp0, sol0, algo2)
    state_r = to_rarray(initialize(milp, sol, algo2; starting_time = time()); track_numbers = true)
    milp_r = to_rarray(milp; track_numbers = true)
    solve_r! = @compile CoolPDLP.solve!(state_r, milp_r, to_rarray(algo2; track_numbers = true))
    @test_throws Reactant.Compiler.MisMatchedThunkTypeError solve_r!(
        state_r, milp_r, to_rarray(algoinf; track_numbers = true)
    )
    @testset "Compiled L∞ solve agrees with the plain one" begin
        algo = PDLP(
            Float64, Int64, Matrix;
            backend = nothing, termination_norm = LInfNorm(), termination_reltol = 1.0e-4,
            max_kkt_passes = 2000,
        )
        state, state_r = solve_plain_and_compiled(algo)
        test_agreement(state, state_r; rtol = 1.0e-8)
    end
end

@testset "Backend support for host callbacks" begin
    @test REACTANT_EXT.host_callbacks_supported() isa Bool
    # the fallback keeps a compiled solve working on backends that cannot run a callback, and
    # says that the time limit is off
    @test_logs (:warn,) match_mode = :any REACTANT_EXT.warn_no_time_limit()
end

@testset "Host callback only with a finite time limit" begin
    function compiled_hlo(time_limit)
        algo = PDLP(
            Float64, Int64, Matrix;
            backend = nothing, time_limit, max_kkt_passes = 100, check_every = 50,
            record_error_history = false,
        )
        milp, sol = preprocess(milp0, sol0, algo)
        state = initialize(milp, sol, algo; starting_time = time())
        milp_r = to_rarray(milp; track_numbers = true)
        state_r = to_rarray(state; track_numbers = true)
        algo_r = to_rarray(algo; track_numbers = true)
        return repr(@code_hlo CoolPDLP.solve!(state_r, milp_r, algo_r))
    end
    @test !occursin("reactant_julia_callback", compiled_hlo(Inf))
    if REACTANT_EXT.host_callbacks_supported()
        @test occursin("reactant_julia_callback", compiled_hlo(1.0))
    end
end

if !REACTANT_EXT.host_callbacks_supported()
    @info "Skipping the time limit tests: this backend cannot run a host callback" REACTANT_PLATFORM
else
    @testset verbose = true "Time limit" begin
        # `termination_reltol` is unreachable and the KKT budget is far away, so the time limit is
        # the only thing that can stop this solve. The budget is still finite, to bound the damage
        # if the limit stops working.
        time_limit = 0.5
        max_kkt_passes = 20_000
        algo = PDLP(
            Float64,
            Int64,
            Matrix;
            backend = nothing,
            termination_reltol = 1.0e-12,
            time_limit,
            max_kkt_passes,
            check_every = 50,
            record_error_history = false,
            show_progress = false,
        )
        milp, sol = preprocess(milp0, sol0, algo)
        state = initialize(milp, sol, algo; starting_time = time())

        milp_r = to_rarray(milp; track_numbers = true)
        state_r = to_rarray(state; track_numbers = true)
        algo_r = to_rarray(algo; track_numbers = true)

        compiled_solve! = @compile CoolPDLP.solve!(state_r, milp_r, algo_r)
        # compilation happens after `initialize`, and counts against the time limit like any other
        # elapsed time, so restart the clock now that it is over
        state_r.stats.starting_time = time()
        compiled_solve!(state_r, milp_r, algo_r)

        elapsed = state_r.stats.time_elapsed
        passes = unwrap(state_r.stats.kkt_passes)

        @testset "The clock advances inside the compiled loop" begin
            # without the host callback, `time()` is folded to its trace-time value and the elapsed
            # time is a constant fixed before the run, here a negative one
            @test elapsed > 0
        end

        @testset "The solve stops on the time limit" begin
            @test elapsed >= time_limit
            @test passes < max_kkt_passes
            @test termination_status(state_r.stats) == MOI.TIME_LIMIT
        end

        @testset "A solve compiled on one state reads the clock of the state it runs on" begin
            # the starting time is not captured while tracing: the callback gets it as an argument
            milp_b, sol_b = preprocess(milp0, sol0, algo)
            state_b = to_rarray(initialize(milp_b, sol_b, algo; starting_time = time()); track_numbers = true)
            elapsed_a = state_r.stats.time_elapsed
            state_b.stats.starting_time = time()
            compiled_solve!(state_b, milp_r, algo_r)
            passes_b = unwrap(state_b.stats.kkt_passes)
            @test state_b.stats.time_elapsed >= time_limit
            @test passes_b < max_kkt_passes
            @test termination_status(state_b.stats) == MOI.TIME_LIMIT
            # and the clock of the state used for compilation is left alone
            @test state_r.stats.time_elapsed == elapsed_a
        end
    end
end

# `solve!` on arrays that already live on a Reactant device, without `@compile`, launches compiled
# chunks of checks and enforces the time limit on the host, so it needs no host callback
@testset verbose = true "Host-driven solve" begin
    @testset "$A agrees with the plain loop" for A in (PDHG, PDLP)
        algo = CoolPDLP.Algorithm{A}(
            Float64,
            Int64,
            Matrix;
            backend = nothing,
            termination_reltol = 1.0e-4,
            max_kkt_passes = 3000,
            time_limit = Inf,
            check_every = 50,
            record_error_history = false,
            show_progress = false,
        )
        milp, sol = preprocess(milp0, sol0, algo)
        state = initialize(milp, sol, algo; starting_time = time())
        solve!(state, milp, algo)
        milp_c, sol_c = preprocess(milp0, sol0, algo)
        state_c = initialize(milp_c, sol_c, algo; starting_time = time())
        state_r = to_rarray(state_c; track_numbers = true)
        solve!(state_r, to_rarray(milp_c; track_numbers = true), to_rarray(algo; track_numbers = true))
        @test unwrap(state_r.stats.kkt_passes) == state.stats.kkt_passes
        @test termination_status(state_r.stats) == termination_status(state.stats)
        @test unwrap(state_r.sol.x) ≈ state.sol.x rtol = 1.0e-6
        @test state_r.stats.time_elapsed > 0
    end

    @testset "The time limit is enforced on every backend" begin
        time_limit = 0.5
        max_kkt_passes = 10^8
        algo = PDLP(
            Float64,
            Int64,
            Matrix;
            backend = nothing,
            termination_reltol = 1.0e-12,
            time_limit,
            max_kkt_passes,
            check_every = 50,
            record_error_history = false,
            show_progress = false,
        )
        args() = begin
            milp, sol = preprocess(milp0, sol0, algo)
            state = initialize(milp, sol, algo; starting_time = time())
            to_rarray(state; track_numbers = true), to_rarray(milp; track_numbers = true),
                to_rarray(algo; track_numbers = true)
        end
        solve!(args()...)  # compiles the launches, whose time counts against the limit
        state_r, milp_r, algo_r = args()
        solve!(state_r, milp_r, algo_r)
        @test state_r.stats.time_elapsed >= time_limit
        @test unwrap(state_r.stats.kkt_passes) < max_kkt_passes
        @test termination_status(state_r.stats) == MOI.TIME_LIMIT
    end
end

# Some accelerators (Metal, TPU) cannot hold a `Float64`: a `Float32` solve without a time limit
# must not put any on the device, neither in a host-driven launch nor in a whole compiled solve
@testset "No Float64 on the device in a Float32 solve" begin
    algo = PDLP(
        Float32,
        Int32,
        Matrix;
        backend = nothing,
        time_limit = Inf,
        check_every = 50,
        record_error_history = false,
        show_progress = false,
    )
    milp, sol = preprocess(milp0, sol0, algo)
    state_r = to_rarray(initialize(milp, sol, algo; starting_time = time()); track_numbers = true)
    milp_r = to_rarray(milp; track_numbers = true)
    algo_r = to_rarray(algo; track_numbers = true)
    launch_algo = REACTANT_EXT.launch_parameters(algo_r)
    max_passes = Reactant.ConcreteRNumber(Int32(5))
    hlo_launch = string(@code_hlo CoolPDLP.run_checks!(state_r, milp_r, launch_algo, max_passes))
    hlo_solve = string(@code_hlo solve!(state_r, milp_r, algo_r))
    @test !occursin("f64", hlo_launch)
    @test !occursin("f64", hlo_solve)
    # nor a host callback, which an infinite time limit does not need
    @test !occursin("custom_call", hlo_launch)
    @test !occursin("custom_call", hlo_solve)
end

@testset "Adaptive number of checks per launch" begin
    next = REACTANT_EXT.next_checks_per_launch
    target = REACTANT_EXT.TARGET_LAUNCH_SECONDS[]
    # grows at most twofold per launch, towards launches of the target length
    @test next(1, target / 100, Inf) == 2
    @test next(64, target / 1000, Inf) == 128
    @test next(10, target, Inf) == 10
    # shrinks right away when launches are too long, down to one check
    @test next(100, 10target, Inf) == 10
    @test next(5, 100target, Inf) == 1
    # launches no longer than half of the time left
    @test next(100, 100 * 1.0e-4, 0.002) == 10
    @test next(1, 1.0e-9, Inf) == 2
    @test next(REACTANT_EXT.MAX_CHECKS_PER_LAUNCH, 0.0, Inf) == REACTANT_EXT.MAX_CHECKS_PER_LAUNCH
end

@testset "Host-driven solves of problems with the same types but other sizes" begin
    # array sizes are not part of the types, but each compiled launch is specific to them
    algo = PDLP(
        Float64,
        Int32,
        Matrix;
        backend = nothing,
        max_kkt_passes = 500,
        time_limit = Inf,
        check_every = 50,
        record_error_history = false,
        show_progress = false,
    )
    for milp_init in (milp0, CoolPDLP.random_milp_and_sol(StableRNG(1), 7, 9, 0.5)[1])
        milp, sol = preprocess(milp_init, PrimalDualSolution(milp_init), algo)
        state_c = initialize(milp, sol, algo; starting_time = time())
        state_r = to_rarray(state_c; track_numbers = true)
        solve!(state_r, to_rarray(milp; track_numbers = true), to_rarray(algo; track_numbers = true))
        @test length(unwrap(state_r.sol.x)) == size(milp.A, 2)
        @test termination_status(state_r.stats) != MOI.OPTIMIZE_NOT_CALLED
    end
end

@testset "The launch cache is bounded" begin
    old = REACTANT_EXT.LAUNCH_CACHE_LIMIT[]
    saved = copy(REACTANT_EXT.LAUNCH_CACHE), copy(REACTANT_EXT.LAUNCH_CACHE_ORDER)
    try
        REACTANT_EXT.LAUNCH_CACHE_LIMIT[] = 2
        compiled = Int[]
        get(k) = REACTANT_EXT.cached_launch!(() -> (push!(compiled, k); 10k), (:test, k))
        @test get(1) == 10
        @test get(2) == 20
        @test get(1) == 10  # hit, now most recent
        @test get(3) == 30  # evicts 2
        @test compiled == [1, 2, 3]
        @test haskey(REACTANT_EXT.LAUNCH_CACHE, (:test, 1)) && !haskey(REACTANT_EXT.LAUNCH_CACHE, (:test, 2))
        @test length(REACTANT_EXT.LAUNCH_CACHE) <= 2
    finally
        REACTANT_EXT.LAUNCH_CACHE_LIMIT[] = old
        merge!(empty!(REACTANT_EXT.LAUNCH_CACHE), saved[1])
        append!(empty!(REACTANT_EXT.LAUNCH_CACHE_ORDER), saved[2])
    end
end

"State, problem and algorithm of a small solve, converted for Reactant."
function reactant_arguments(algo; algo_r = to_rarray(algo; track_numbers = true))
    milp, sol = preprocess(milp0, sol0, algo)
    state = initialize(milp, sol, algo; starting_time = time())
    return to_rarray(state; track_numbers = true), to_rarray(milp; track_numbers = true), algo_r
end

small_algo(; kwargs...) = PDLP(
    Float64, Int64, Matrix;
    backend = nothing, max_kkt_passes = 3000, check_every = 50, kwargs...
)

@testset "Launch cache key" begin
    key = REACTANT_EXT.launch_key
    x, y = to_rarray(ones(3)), to_rarray(zeros(3))
    dev = Reactant.XLA.device(x)
    @test REACTANT_EXT.placement(x) in ((dev,), dev)
    # the same shapes on the same device give the same key, so the cache is hit
    @test isequal(key(((; x, y),)), key(((; x = y, y = x),)))
    @test !isequal(key(((; x, y),)), key(((; x = to_rarray(ones(4)), y),)))
    # an array used twice is traced once
    @test !isequal(key(((; x, y),)), key(((; x, y = x),)))
    # so are plain numbers baked in, unlike traced ones
    @test !isequal(key((small_algo(),)), key((small_algo(; termination_reltol = 1.0e-8),)))
    traced(; kwargs...) = to_rarray(small_algo(; kwargs...); track_numbers = true)
    @test isequal(key((traced(),)), key((traced(; termination_reltol = 1.0e-8),)))
    # the error history is traced entry by entry
    @test !isequal(key(([(x, 1)],)), key(([(x, 1), (y, 1)],)))
    # and the configuration of the compiler changes the program
    key_high = Reactant.with_config(; dot_general_precision = Reactant.PrecisionConfig.HIGHEST) do
        key((x,))
    end
    @test !isequal(key((x,)), key_high)
end

@testset "Host-driven solves with different plain tolerances" begin
    # an algorithm that was not converted has its parameters baked into the compiled launch
    passes = map((1.0e-1, 1.0e-4)) do termination_reltol
        algo = small_algo(; termination_reltol)
        milp, sol = preprocess(milp0, sol0, algo)
        state = initialize(milp, sol, algo; starting_time = time())
        solve!(state, milp, algo)
        state_r, milp_r, _ = reactant_arguments(algo)
        solve!(state_r, milp_r, algo)
        @test unwrap(state_r.stats.kkt_passes) == state.stats.kkt_passes
        @test termination_status(state_r.stats) == termination_status(state.stats)
        state.stats.kkt_passes
    end
    @test passes[1] < passes[2]
end

@testset "Every converted state has its own clock" begin
    algo = small_algo(; max_kkt_passes = 100)
    milp, sol = preprocess(milp0, sol0, algo)
    state = initialize(milp, sol, algo; starting_time = 100.0)
    @test state.stats.starting_time == 100.0
    a, b = to_rarray(state; track_numbers = true), to_rarray(state; track_numbers = true)
    a.stats.starting_time = 5.0
    a.stats.time_elapsed = 2.5
    @test a.stats.starting_time == 5.0
    @test a.stats.time_elapsed == 2.5
    @test b.stats.starting_time == state.stats.starting_time == 100.0
    @test b.stats.time_elapsed == state.stats.time_elapsed == 0.0
    c = deepcopy(a)
    c.stats.starting_time = 6.0
    @test a.stats.starting_time == 5.0
end

@testset "The state returned by a compiled solve has the times of the solve" begin
    algo = small_algo(; max_kkt_passes = 100)
    state_r, milp_r, algo_r = reactant_arguments(algo)
    compiled_solve! = @compile solve!(state_r, milp_r, algo_r)
    state_r.stats.starting_time = 222.0
    state_r.stats.time_elapsed = 7.0
    out = compiled_solve!(state_r, milp_r, algo_r)
    @test unwrap(out.stats.kkt_passes) == 100
    @test out.stats.starting_time == 222.0
    # an infinite time limit does not read the clock
    @test out.stats.time_elapsed == 7.0
end

# the callback itself, which only runs inside a compiled solve on some platforms
@testset "The time limit callback writes the elapsed time" begin
    out = zeros(Int64, 1)
    start = CoolPDLP.to_nanoseconds(time() - 10)
    for input in (start, fill(start))
        REACTANT_EXT.write_time_elapsed!(out, input)
        @test 10 <= CoolPDLP.to_seconds(only(out)) < 20
    end
end

if REACTANT_BACKEND != "cpu"
    @testset verbose = true "GPU" begin
        include("gpu.jl")
    end
end
