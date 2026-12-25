module CoolPDLPReactantExt

using CoolPDLP: CoolPDLP
using LinearAlgebra: LinearAlgebra
using Reactant: Reactant, @reactant_overlay

# A sparse matrix's shape and pattern are structure, and so are the generic parameters: with a
# traced `check_every`, the inner loop of `solve!` has a dynamic trip count, and XLA reads its
# condition back to the host after every KKT pass; whether `time_limit` is finite decides
# whether the compiled program reads the clock at all, through a host callback (see
# `CoolPDLP.check_time_limit!`). So is the backend in the conversion parameters, whose `Bool`
# fields (e.g. in `CUDABackend` or `CPU`) cannot hold traced numbers. Trace them without number
# tracking: their values are baked into the compiled program.
const Structural = Union{
    CoolPDLP.GPUSparseMatrix, CoolPDLP.GenericParameters, CoolPDLP.ConversionParameters,
}

function Reactant.traced_type_inner(
        @nospecialize(T::Type{<:Structural}),
        seen,
        mode::Reactant.TraceMode,
        @nospecialize(track_numbers::Type),
        @nospecialize(ndevices),
        @nospecialize(runtime),
    )
    return @invoke Reactant.traced_type_inner(
        T::Type, seen::Any, mode::Reactant.TraceMode, Union{}::Type, ndevices::Any, runtime::Any
    )
end

function Reactant.make_tracer(
        seen,
        @nospecialize(prev::Structural),
        @nospecialize(path),
        mode;
        @nospecialize(track_numbers::Type = Union{}),
        kwargs...,
    )
    return Reactant.make_tracer_unknown(
        seen, prev, path, mode; track_numbers = Union{}, kwargs...
    )
end

"""
    write_time_elapsed!(out, starting_time_ns)

Host callback behind the overlay of [`CoolPDLP.check_time_limit!`](@ref): writes the time elapsed
since `starting_time_ns` into `out`, in nanoseconds.

`Reactant.Ops.julia_callback` hands the callback its output buffers first and its inputs
afterwards. A `()`-shaped output arrives dereferenced, with nothing to write into, hence the
`(1,)` shape of `out`, while the scalar input arrives as a value. Uses `fill!` because CUDA.jl
refuses `out[1] = ...` on a device buffer.
"""
function write_time_elapsed!(out::AbstractVector{Int64}, starting_time_ns)
    now = CoolPDLP.to_nanoseconds(CoolPDLP.current_time())
    fill!(out, now - host_integer(starting_time_ns))
    return nothing
end

host_integer(x::Integer) = Int64(x)
host_integer(x::AbstractArray{<:Integer}) = Int64(only(Array(x)))

"""
    closure_cfunctions_supported()

Whether this Julia can build the closure `@cfunction` that `Reactant.Ops.julia_callback` uses.

Mirrors the check in Julia's codegen (`src/codegen.cpp`, unchanged from 1.10 to 1.13): closure
cfunctions need LLVM trampolines, and are refused on AArch64, 32-bit ARM and PPC64 targets,
where tracing a callback fails with "cfunction: closures are not supported on this platform".
"""
closure_cfunctions_supported() =
    !(Sys.ARCH === :aarch64 || Sys.ARCH === :powerpc64le || startswith(String(Sys.ARCH), "arm"))

"""
    host_callbacks_supported()

Whether `Reactant.Ops.julia_callback` can be serviced on the backend currently in use.

`Reactant.Ops._wrap_buffers` hands the callback its buffers directly on the host, goes through
`CUDA.jl` on the CUDA backend, and raises on every other one. A callback that raises is caught
inside Reactant's trampoline, which logs it and reports failure *on every call* rather than
stopping the run, so an unusable callback surfaces as a hang rather than as an error. Better
not to emit one at all.
"""
function host_callbacks_supported()
    closure_cfunctions_supported() || return false
    platform = lowercase(Reactant.XLA.platform_name(Reactant.XLA.default_backend()))
    platform == "cpu" && return true
    platform == "cuda" && return Reactant.is_extension_loaded(Val(:CUDA))
    return false
end

function warn_no_time_limit()
    @warn """
    This platform or Reactant backend cannot run a host callback, so a solve compiled with \
    `@compile` cannot read the clock: `time_limit` will not be enforced and `time_elapsed` \
    stays at its initial value. Call `solve!` without `@compile` for a host-driven solve, which \
    enforces it on every backend.""" maxlog = 1
    return nothing
end

"""
    traced_time_limit_check(stats, time_limit)

Body of the overlay of [`CoolPDLP.check_time_limit!`](@ref).
"""
function traced_time_limit_check(stats::CoolPDLP.ConvergenceStats, time_limit::Number)
    # both branches return a traced `Bool`, so that `termination_check!` stays type-stable.
    # `time_limit` is a host value here (the generic parameters are structure), so an infinite
    # one needs no clock at all: that is how the host-driven `solve!` below compiles its
    # launches, enforcing the limit itself
    isinf(time_limit) && return Reactant.Ops.constant(false)::Reactant.TracedRNumber{Bool}
    host_callbacks_supported() ||
        return (warn_no_time_limit(); Reactant.Ops.constant(false)::Reactant.TracedRNumber{Bool})
    out = Reactant.Ops.julia_callback(
        write_time_elapsed!, ((Int64, (1,)),), stats.starting_time_ns; has_side_effect = true,
    )
    # a reduction, since a traced array cannot be indexed
    stats.time_elapsed_ns = sum(out)
    limit = CoolPDLP.to_nanoseconds(time_limit)
    return (stats.time_elapsed_ns >= limit)::Reactant.TracedRNumber{Bool}
end

"""
    ConcreteRVecOrMat{T}

Vectors and matrices that hold device data outside of a compilation, as opposed to traced arrays.
"""
const ConcreteRVecOrMat{T} = Union{
    Reactant.ConcretePJRTArray{T, 1}, Reactant.ConcretePJRTArray{T, 2},
    Reactant.ConcreteIFRTArray{T, 1}, Reactant.ConcreteIFRTArray{T, 2},
}

const ConcreteNumber = Union{Reactant.ConcretePJRTNumber, Reactant.ConcreteIFRTNumber}
const ConcreteArray = Union{Reactant.ConcretePJRTArray, Reactant.ConcreteIFRTArray}

"""
    device_number(old, x)

Copy the plain number `x` to wherever the device number `old` lives.
"""
device_number(old::Reactant.ConcretePJRTNumber, x::T) where {T <: Number} = Reactant.ConcretePJRTNumber{T}(
    x; client = Reactant.XLA.client(old), device = Reactant.XLA.device(old), old.sharding
)
device_number(old::Reactant.ConcreteIFRTNumber, x::T) where {T <: Number} = Reactant.ConcreteIFRTNumber{T}(
    x; client = Reactant.XLA.client(old), device = Reactant.XLA.device(old), old.sharding
)
device_number(::Number, x::Number) = Reactant.ConcreteRNumber(x)

CoolPDLP.number_like(old::Reactant.ConcretePJRTNumber{T}, x::Number) where {T} = device_number(old, convert(T, x))
CoolPDLP.number_like(old::Reactant.ConcreteIFRTNumber{T}, x::Number) where {T} = device_number(old, convert(T, x))

"""
    CHECKS_PER_LAUNCH

Number of termination checks per launch of a host-driven solve, or `0` (the default) to
choose it adaptively with [`next_checks_per_launch`](@ref).

The chunk size is a runtime argument of the compiled launch, so changing it does not
recompile.
"""
const CHECKS_PER_LAUNCH = Ref(0)

"""
    TARGET_LAUNCH_SECONDS

Wall time that an adaptive launch aims for. Launch overhead is amortized over that long, and
the time limit is overshot by about that much, or by one check if a single one takes longer.
The first launch runs one check of unknown length.
"""
const TARGET_LAUNCH_SECONDS = Ref(0.02)

"Upper bound on the adaptive number of checks per launch."
const MAX_CHECKS_PER_LAUNCH = 1000

"""
    next_checks_per_launch(checks, launch_seconds, remaining_seconds)

Choose the number of checks of the next launch, from the last one, which ran `checks` checks
in `launch_seconds`.

Aims for launches of [`TARGET_LAUNCH_SECONDS`](@ref), and of at most half the time left before
the time limit, so that the limit is overshot by little. At most doubles from one launch to the
next, since the first launches are the noisiest.
"""
function next_checks_per_launch(checks::Int, launch_seconds::Float64, remaining_seconds::Float64)
    fixed = CHECKS_PER_LAUNCH[]
    fixed > 0 && return fixed
    per_check = max(launch_seconds / checks, 1.0e-9)
    target = min(TARGET_LAUNCH_SECONDS[], remaining_seconds / 2)
    wanted = floor(Int, min(target / per_check, Float64(MAX_CHECKS_PER_LAUNCH)))
    return clamp(wanted, 1, min(2checks, MAX_CHECKS_PER_LAUNCH))
end

"""
    LAUNCH_CACHE

Compiled launches of host-driven solves, by the [`launch_key`](@ref) of the arguments they were
compiled for.

It keeps at most `LAUNCH_CACHE_LIMIT[]` executables, evicting the least recently used one,
so that a long session solving many shapes does not keep every compiled program alive.
"""
const LAUNCH_CACHE = Dict{Any, Any}()
"Keys of [`LAUNCH_CACHE`](@ref), least recently used first."
const LAUNCH_CACHE_ORDER = Any[]
"Largest number of compiled launches kept in [`LAUNCH_CACHE`](@ref)."
const LAUNCH_CACHE_LIMIT = Ref(32)
const LAUNCH_CACHE_LOCK = ReentrantLock()

"""
    cached_launch!(compile, key)

Return the compiled launch of `key`, compiling it with `compile()` on a miss (see
[`LAUNCH_CACHE`](@ref)).
"""
function cached_launch!(compile, key)
    return @lock LAUNCH_CACHE_LOCK begin
        i = findfirst(isequal(key), LAUNCH_CACHE_ORDER)
        if i === nothing
            launch = compile()
            while length(LAUNCH_CACHE_ORDER) >= max(LAUNCH_CACHE_LIMIT[], 1)
                delete!(LAUNCH_CACHE, popfirst!(LAUNCH_CACHE_ORDER))
            end
            LAUNCH_CACHE[key] = launch
        else
            deleteat!(LAUNCH_CACHE_ORDER, i)
        end
        push!(LAUNCH_CACHE_ORDER, key)
        LAUNCH_CACHE[key]
    end
end

"""
    launch_parameters(algo)

Copy of `algo` for the compiled launches: without a time limit, which the host enforces itself, and
without the progress bar and the error history, which a compiled program cannot update.
"""
function launch_parameters(algo::CoolPDLP.Algorithm{A}) where {A}
    return CoolPDLP.Algorithm{A}(
        algo.conversion, algo.preconditioning, algo.step_size, algo.restart,
        CoolPDLP.GenericParameters(;
            show_progress = false, algo.generic.check_every,
            record_error_history = false, time_limit = Inf, algo.generic.termination_norm,
        ),
        algo.termination, algo.specific,
    )
end

"""
    placement(x)

Return the devices holding the buffers of the device array or number `x`, which a compiled
program is bound to: two arrays of the same shape on different devices (or sharded differently)
need different executables.
"""
placement(x::Union{Reactant.ConcretePJRTArray, Reactant.ConcretePJRTNumber}) = map(Reactant.XLA.device, x.data)
placement(x::Union{Reactant.ConcreteIFRTArray, Reactant.ConcreteIFRTNumber}) = Reactant.XLA.device(x)

"""
    collect_baked!(acc, seen, x)

Push onto `acc` everything besides types that tracing `x` bakes into a compiled program:

- the size and the [`placement`](@ref) of every device array, and the placement of every device number;
- which of them are the same object (`seen` numbers them), since Reactant traces such an array
  only once: a program compiled for `lc === uc` treats every constraint as an equality;
- the value of every plain number, whether it sits in a structure traced without number tracking
  or was never converted with `Reactant.to_rarray`;
- the length and the contents of host arrays, such as the error history.
"""
function collect_baked!(acc::Vector{Any}, seen::IdDict{Any, Int}, x)
    if x isa Union{ConcreteArray, ConcreteNumber}
        push!(acc, (size(x), placement(x), get!(seen, x, length(seen) + 1)))
    elseif x isa Array{<:Number} && isbitstype(eltype(x))
        push!(acc, copy(x))
    elseif x isa Array
        push!(acc, size(x))
        for y in x
            collect_baked!(acc, seen, y)
        end
    elseif x isa Number
        push!(acc, x)
    elseif x isa AbstractString || x isa Symbol || x isa Type
        # labels, which no computation reads
    elseif isstructtype(typeof(x))
        for i in 1:nfields(x)
            isdefined(x, i) && collect_baked!(acc, seen, getfield(x, i))
        end
    end
    return acc
end

"""
    compiler_configuration()

Current values of the settings of `Reactant.with_config`, which a compiled program depends on.
"""
function compiler_configuration()
    names = (
        :DOT_GENERAL_ALGORITHM, :DOT_GENERAL_PRECISION, :CONVOLUTION_PRECISION,
        :LOWER_PARTIALSORT_TO_APPROX_TOP_K, :FALLBACK_APPROX_TOP_K_LOWERING, :OVERLAY_ZYGOTE_CALLS,
    )
    # they are internal to Reactant, so one may be missing from a given version
    return Any[name => getfield(Reactant, name)[] for name in names if isdefined(Reactant, name)]
end

"""
    launch_key(args)

Key in [`LAUNCH_CACHE`](@ref) of a program compiled for `args`: their types, whatever else tracing
them bakes in (see [`collect_baked!`](@ref)) and the [`compiler_configuration`](@ref).
"""
launch_key(args::Tuple) = (typeof(args), collect_baked!(Any[], IdDict{Any, Int}(), args), compiler_configuration())

"""
    host_driven_solve!(state, milp, algo)

Solve with arrays that already live on a Reactant device, enforcing the time limit on the host.

Each launch runs a number of termination checks on the device (see
[`next_checks_per_launch`](@ref)), with no time limit. The host reads from the termination
status whether they decided to stop, which waits for the launch to finish, checks the clock, and
either launches again or stops with `MOI.TIME_LIMIT`. No host callback is needed, so this works
on every Reactant backend, including those where `@compile solve!` cannot read the clock (AArch64,
Metal).

The program is compiled on first use (see [`LAUNCH_CACHE`](@ref)), and that time counts towards the
time limit: a first solve whose limit is shorter than the compilation stops after one check.
The options `show_progress` and `record_error_history` are ignored.
"""
function host_driven_solve!(state, milp, algo)
    launch_algo = launch_parameters(algo)
    stats = state.stats
    checks = CHECKS_PER_LAUNCH[] > 0 ? CHECKS_PER_LAUNCH[] : 1
    max_passes = device_number(stats.kkt_passes, Int32(checks))
    launch = cached_launch!(launch_key((state, milp, launch_algo, max_passes))) do
        Reactant.@compile CoolPDLP.run_checks!(state, milp, launch_algo, max_passes)
    end
    run_launches!(launch, state, milp, launch_algo, checks, Float64(algo.generic.time_limit))
    return state
end

# a function barrier, since the cache holds programs of many types
function run_launches!(launch, state, milp, launch_algo, checks::Int, time_limit::Float64)
    stats = state.stats
    starting_time = stats.starting_time
    while true
        launch_start = CoolPDLP.current_time()
        launch(state, milp, launch_algo, device_number(stats.kkt_passes, Int32(checks)))
        must_terminate = CoolPDLP.termination_status(stats) != CoolPDLP.MOI.OPTIMIZE_NOT_CALLED
        now = CoolPDLP.current_time()
        time_elapsed = now - starting_time
        if must_terminate || time_elapsed >= time_limit
            stats.time_elapsed = time_elapsed
            if !must_terminate
                code = CoolPDLP.status_code(CoolPDLP.MOI.TIME_LIMIT)
                stats.termination_status_code = CoolPDLP.number_like(stats.termination_status_code, code)
            end
            return nothing
        end
        checks = next_checks_per_launch(checks, now - launch_start, time_limit - time_elapsed)
    end
    return nothing
end

# Strictly more specific than the solvers' own `solve!`, and only for arrays outside of a
# compilation: under `@compile`, the arrays are traced and the ordinary loop is traced instead.
function CoolPDLP.solve!(
        state::CoolPDLP.PDHGState{T, V}, milp::CoolPDLP.MILP, algo::CoolPDLP.Algorithm{CoolPDLP.PDHG}
    ) where {T <: Number, V <: ConcreteRVecOrMat{T}}
    return host_driven_solve!(state, milp, algo)
end
function CoolPDLP.solve!(
        state::CoolPDLP.PDLPState{T, V}, milp::CoolPDLP.MILP, algo::CoolPDLP.Algorithm{CoolPDLP.PDLP}
    ) where {T <: Number, V <: ConcreteRVecOrMat{T}}
    return host_driven_solve!(state, milp, algo)
end

# Reactant's generic `mul!` overlays cannot serve a sparse format: they recurse until the stack
# overflows. These are strictly more specific than each of them (same bounds on `c` and `b`, a
# narrower `A`), so they are the ones selected. They call `sparse_mul!` rather than `mul!`, so
# the format's KernelAbstractions kernels are still launched under Reactant, through its
# `ReactantBackend`, instead of natively (which would nest a `Reactant.@jit` on traced
# arguments). This path needs CUDA.jl loaded, on every backend, because Reactant defines
# `ka_with_reactant` in its CUDA extension.
#
# A batched product launches a kernel over a 2D range, and gets an explicit workgroup size:
# without one, `ka_with_reactant` skips its launch configuration when CUDA.jl is not functional
# (e.g. on a machine without a GPU) and launches a single workgroup over the whole range, which
# leaves every column but the first one wrong from 1024 rows on
# (https://github.com/EnzymeAD/Reactant.jl/issues/3815).
const BATCH_WORKGROUPSIZE = (256, 1)

for (cT, bT, kw) in (
        (:AbstractVector, :AbstractVector, :(())),
        (:AbstractMatrix, :AbstractVecOrMat, :((; workgroupsize = BATCH_WORKGROUPSIZE))),
    )
    @eval begin
        @reactant_overlay function LinearAlgebra.mul!(
                c::$cT, A::CoolPDLP.GPUSparseMatrix, b::$bT, α::Number, β::Number
            )
            return CoolPDLP.sparse_mul!(c, A, b, α, β; $kw...)
        end
        @reactant_overlay function LinearAlgebra.mul!(c::$cT, A::CoolPDLP.GPUSparseMatrix, b::$bT)
            return CoolPDLP.sparse_mul!(c, A, b, true, false; $kw...)
        end
    end
end

"""
    CoolPDLP.check_time_limit!(stats, time_limit)

Decide on the host whether a compiled solve has reached its time limit.

Inside the compiled program, times are integers, in nanoseconds, since some accelerators (Metal,
TPU) cannot hold a `Float64`: a `Reactant.Ops.julia_callback` takes the starting time and returns
the elapsed time at each termination check. With an infinite limit, no callback is emitted at all,
and the elapsed time is not updated.

`has_side_effect = true` marks that call impure, so the compiler may not hoist it out of the
loop, share it across iterations or drop it, each of which would freeze the clock.

Where a host callback cannot run, the limit is reported as never reached, with a warning.
"""
@reactant_overlay function CoolPDLP.check_time_limit!(
        stats::CoolPDLP.ConvergenceStats, time_limit::Number
    )
    return traced_time_limit_check(stats, time_limit)
end

end
