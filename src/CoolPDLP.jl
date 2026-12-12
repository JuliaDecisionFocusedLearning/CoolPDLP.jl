module CoolPDLP

# external dependencies
using Adapt: Adapt, adapt
using Atomix: Atomix
using BangBang: add!!, broadcast!!
using DispatchDoctor: @stable
using DocStringExtensions: TYPEDFIELDS
using IterativeSolvers: powm!
using KernelAbstractions: KernelAbstractions, Backend, CPU, @kernel, @index, allocate, get_backend
import MathOptInterface as MOI
using ProgressMeter: ProgressUnknown, finish!, next!
using ReactantCore: @trace, within_compile
using QPSReader: QPSData, VTYPE_Binary, VTYPE_Integer, readqps
using StableRNGs: StableRNG

# standard libraries
using LinearAlgebra: LinearAlgebra, ColumnNorm, Diagonal, axpby!, axpy!, diag, dot, lu, mul!, norm, qr, rank
using Logging: NullLogger, with_logger
using Printf: @sprintf
using Random: Random, randn!
using SparseArrays: SparseArrays, SparseMatrixCSC, AbstractSparseMatrix, findnz, nnz, nonzeros, nzrange, rowvals, sparse, spdiagm, sprandn

include("public.jl")

# DispatchDoctor's checks are off unless the `dispatch_doctor_mode` preference turns them on
# (the test suite sets it to "error"): left on, their wrappers can stop hot-path broadcasts
# from inlining and make them allocate, so users get the plain code
@stable default_mode = "disable" begin
    include("utils/device.jl")
    include("utils/mat_coo.jl")
    include("utils/mat_csr.jl")
    include("utils/mat_ell.jl")
    include("utils/linalg.jl")
    include("utils/ols.jl")
    include("utils/test.jl")
    include("utils/batching.jl")

    include("problems/milp.jl")
    include("problems/solution.jl")
    include("problems/modify.jl")
    include("problems/mps.jl")

    include("components/scratch.jl")
    include("components/conversion.jl")
    include("components/preconditioning.jl")
    include("components/permutation.jl")
    include("components/step_size.jl")
    include("components/errors.jl")
    include("components/iteration.jl")
    include("components/restart.jl")
    include("components/generic.jl")
    include("components/termination.jl")

    include("algorithms/common.jl")
    include("algorithms/pdhg.jl")
    include("algorithms/pdlp.jl")
    include("algorithms/crossover.jl")
    # the spiral crossover components need `SpiralCrossover` from `algorithms/crossover.jl`
    include("components/crossover/spiral_state.jl")
    include("components/crossover/spiral_push.jl")
    include("components/crossover/spiral_basis.jl")
end

include("MOI_wrapper.jl")

@public sametype_transpose

export GPUSparseMatrixCOO, GPUSparseMatrixCSR, GPUSparseMatrixELL

export MILP, nbvar, nbvar_int, nbvar_cont, nbcons, nbcons_eq, nbcons_ineq
export instance, nbinstances, isbatched
export PrimalDualSolution

export preprocess, initialize, solve, solve!
export PDHG, PDLP
export NoCrossover, SpiralCrossover, crossover!
export TerminationNorm, L2Norm, LInfNorm
@public AbstractCrossover
@public Algorithm, AbstractAlgorithmKind, specific_parameters, NoParameters
@public KKTErrors, relative
@public termination_status
export is_feasible, objective_value

@public Optimizer

end # module CoolPDLP
