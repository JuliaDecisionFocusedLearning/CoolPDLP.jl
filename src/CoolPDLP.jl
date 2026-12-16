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
using LinearAlgebra: LinearAlgebra, Diagonal, axpby!, diag, dot, mul!, norm
using Logging: NullLogger, with_logger
using Printf: @sprintf
using Random: Random, randn!
using SparseArrays: SparseArrays, SparseMatrixCSC, AbstractSparseMatrix, findnz, nnz, nonzeros, nzrange, rowvals, sparse, sprandn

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
    include("utils/test.jl")
    include("utils/batching.jl")

    include("problems/abstract.jl")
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
    include("components/infeasibility.jl")

    include("algorithms/common.jl")
    include("algorithms/pdhg.jl")
    include("algorithms/pdlp.jl")
    include("algorithms/hpdlp.jl")
end

include("MOI_wrapper.jl")
# returns a report built from whatever the methods of a problem type return
include("problems/check.jl")

@public sametype_transpose

export GPUSparseMatrixCOO, GPUSparseMatrixCSR, GPUSparseMatrixELL

export AbstractMILP, MILP, nbvar, nbvar_int, nbvar_cont, nbcons, nbcons_eq, nbcons_ineq
export instance, nbinstances, isbatched
@public objective_vector, objective_constant, variable_lower, variable_upper
@public constraint_lower, constraint_upper
@public row_scaling, column_scaling, bound_scaling, objective_scaling
@public mul_A!, mul_At!
@public pdhg_update!, primal_update!, dual_update!, kkt_errors!
@public primal_residual!, dual_residual!, constraint_bound_norm!!, objective_norm!!
@public primal_objective!!, dual_objective!!
@public averaged_pdhg_update!, halpern_pdhg_update!
@public Scratch, StepSizes, StepSizeParameters, BatchedNumber
@public dual_update, reduced_cost_rule, proj_multiplier, proj_multiplier_active
@public safeprod_left, positive_part, negative_part, combine
@public colnorm!!, colsum!!, masked_broadcast!, masked_copyto!, power_method_norm!
@public operator_norm, primal_weight_init, primal_step_norm!!, dual_step_norm!!
@public original_solution, perform_conversion, require_default_preprocessing
@public check_problem_interface, InterfaceReport, InterfaceCheck, passed
export PrimalDualSolution

export preprocess, initialize, solve, solve!
export PDHG, PDLP, HPDLP
export TerminationNorm, L2Norm, LInfNorm
export BoundMultiplier, FiniteBounds, ActiveBounds
@public Algorithm, AbstractAlgorithmKind, specific_parameters, NoParameters
@public NoRescaling, BoundObjectiveRescaling
@public KKTErrors, relative, matrix_products
@public termination_status
export is_feasible, objective_value

@public Optimizer

end # module CoolPDLP
