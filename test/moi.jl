using Test
import MathOptInterface as MOI
import CoolPDLP
import JuMP
using JLArrays: JLBackend
using Random: Xoshiro

# PkgEval kills runs that exceed its time limit, and compiling the full MOI test suite
# takes most of that budget (see issue #176): only run the linear tests there
PKGEVAL = get(ENV, "PKGEVAL", "false") == "true"

MULTIPLIER_ALGORITHMS = (CoolPDLP.PDHG, CoolPDLP.PDLP, CoolPDLP.HPDLP, CoolPDLP.HPRLP, CoolPDLP.HPRQP)

@testset "MOI Test Suite" begin
    model = MOI.Bridges.full_bridge_optimizer(
        MOI.Utilities.CachingOptimizer(
            MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}()),
            CoolPDLP.Optimizer(),
        ),
        Float64,
    )
    MOI.set(model, MOI.Silent(), true)
    MOI.Test.runtests(
        model,
        MOI.Test.Config(;
            atol = 1.0e-3,
            rtol = 1.0e-3,
            optimal_status = MOI.OPTIMAL,
            exclude = Any[
                MOI.ObjectiveBound,
                MOI.VariableBasisStatus,
                MOI.ConstraintBasisStatus,
            ],
        );
        # an empty `include` runs every test
        include = PKGEVAL ? Any[r"test_linear"] : Any[],
        exclude = [
            r"test_linear_add_constraints",  # for `y`, we get 36.434290756682884 but answer is 36.36363636363637
        ],
    )
end

@testset "JLBackend" begin
    model = JuMP.Model(CoolPDLP.Optimizer)
    JuMP.set_silent(model)
    JuMP.set_attribute(model, "matrix_type", CoolPDLP.GPUSparseMatrixCSR)
    JuMP.set_attribute(model, "backend", JLBackend())

    JuMP.@variable(model, x >= 0)
    JuMP.@variable(model, 0 <= y <= 3)
    JuMP.@objective(model, Min, 12x + 20y)
    JuMP.@constraint(model, c1, 6x + 8y >= 100)
    JuMP.@constraint(model, c2, 7x + 12y >= 120)
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == MOI.OPTIMAL
    @test JuMP.primal_status(model) == MOI.FEASIBLE_POINT
    @test JuMP.objective_value(model) ≈ 205.0 atol = 1.0e-2
end

@testset "Options survive repeated optimize!" begin
    model = JuMP.Model(CoolPDLP.Optimizer)
    JuMP.set_silent(model)
    JuMP.set_attribute(model, "matrix_type", CoolPDLP.GPUSparseMatrixCSR)
    JuMP.set_attribute(model, "backend", JLBackend())
    JuMP.set_attribute(model, "float_type", Float32)
    JuMP.set_attribute(model, "algorithm", CoolPDLP.PDLP)

    JuMP.@variable(model, x >= 0)
    JuMP.@variable(model, 0 <= y <= 3)
    JuMP.@objective(model, Min, 12x + 20y)
    JuMP.@constraint(model, c1, 6x + 8y >= 100)
    JuMP.@constraint(model, c2, 7x + 12y >= 120)

    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == MOI.OPTIMAL
    obj1 = JuMP.objective_value(model)

    # a second solve must reuse the same options instead of silently reverting to the defaults
    # popped out by the first call (see issue #106)
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == MOI.OPTIMAL
    @test JuMP.objective_value(model) ≈ obj1 atol = 1.0e-2

    @test JuMP.get_attribute(model, "matrix_type") == CoolPDLP.GPUSparseMatrixCSR
    @test JuMP.get_attribute(model, "float_type") == Float32
    @test JuMP.get_attribute(model, "algorithm") == CoolPDLP.PDLP
end

@testset "Time limit attribute" begin
    model = CoolPDLP.Optimizer()
    @test MOI.get(model, MOI.TimeLimitSec()) === nothing
    MOI.set(model, MOI.TimeLimitSec(), 3)
    @test MOI.get(model, MOI.TimeLimitSec()) === 3.0
    # the raw attribute stores the value as given, and `TimeLimitSec` still reads it back
    MOI.set(model, MOI.RawOptimizerAttribute("time_limit"), 5)
    @test MOI.get(model, MOI.RawOptimizerAttribute("time_limit")) === 5
    @test MOI.get(model, MOI.TimeLimitSec()) === 5.0
    MOI.set(model, MOI.TimeLimitSec(), nothing)
    @test MOI.get(model, MOI.TimeLimitSec()) === nothing
end

@testset "Limit statuses" begin
    function limited_model(attributes...)
        model = JuMP.Model(CoolPDLP.Optimizer)
        JuMP.set_silent(model)
        JuMP.set_attribute(model, "termination_reltol", 0.0)
        for (name, value) in attributes
            JuMP.set_attribute(model, name, value)
        end
        JuMP.@variable(model, x >= 0)
        JuMP.@variable(model, 0 <= y <= 3)
        JuMP.@objective(model, Min, 12x + 20y)
        JuMP.@constraint(model, 6x + 8y >= 100)
        JuMP.optimize!(model)
        return model
    end

    model = limited_model("max_kkt_passes" => 100)
    @test JuMP.termination_status(model) == MOI.ITERATION_LIMIT
    @test JuMP.primal_status(model) == MOI.UNKNOWN_RESULT_STATUS
    @test JuMP.dual_status(model) == MOI.UNKNOWN_RESULT_STATUS
    @test JuMP.raw_status(model) == "ITERATION_LIMIT"

    model = limited_model("time_limit" => 0.0)
    @test JuMP.termination_status(model) == MOI.TIME_LIMIT
    @test JuMP.primal_status(model) == MOI.UNKNOWN_RESULT_STATUS
    @test JuMP.dual_status(model) == MOI.UNKNOWN_RESULT_STATUS
    @test JuMP.solve_time(model) >= 0
end

@testset "Termination attributes" begin
    model = JuMP.Model(CoolPDLP.Optimizer)
    JuMP.set_silent(model)
    JuMP.set_attribute(model, "termination_reltol", 1.0e-3)
    JuMP.set_attribute(model, "termination_abstol", 1.0e-6)
    JuMP.set_attribute(model, "termination_norm", "Linf")
    JuMP.@variable(model, x >= 0)
    JuMP.@variable(model, 0 <= y <= 3)
    JuMP.@objective(model, Min, 12x + 20y)
    JuMP.@constraint(model, 6x + 8y >= 100)
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == MOI.OPTIMAL
    @test JuMP.get_attribute(model, "termination_norm") == "Linf"
    @test 6 * JuMP.value(x) + 8 * JuMP.value(y) >= 100 - 1.0e-4

    JuMP.set_attribute(model, "termination_norm", L2Norm())
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == MOI.OPTIMAL
    JuMP.set_attribute(model, "termination_norm", "L1")
    @test_throws ArgumentError JuMP.optimize!(model)
end

@testset "Maximization" begin
    model = JuMP.Model(CoolPDLP.Optimizer)
    JuMP.set_silent(model)
    JuMP.@variable(model, 0 <= x <= 4)
    JuMP.@variable(model, 0 <= y <= 3)
    JuMP.@objective(model, Max, 12x + 20y)
    JuMP.@constraint(model, 6x + 8y <= 48)
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == MOI.OPTIMAL
    @test JuMP.objective_value(model) ≈ 12 * 4 + 20 * 3 atol = 1.0e-2
    @test JuMP.value(x) ≈ 4 atol = 1.0e-2
    @test JuMP.value(y) ≈ 3 atol = 1.0e-2
end

@testset "Objective constant" begin
    @testset "$sense" for sense in (MOI.MIN_SENSE, MOI.MAX_SENSE)
        model = JuMP.Model(CoolPDLP.Optimizer)
        JuMP.set_silent(model)
        JuMP.@variable(model, 0 <= x <= 4)
        JuMP.@variable(model, 0 <= y <= 3)
        JuMP.@constraint(model, 6x + 8y <= 48)
        coeff = sense == MOI.MAX_SENSE ? 1 : -1
        JuMP.@objective(model, sense, coeff * (12x + 20y) + 1000)
        JuMP.optimize!(model)
        @test JuMP.termination_status(model) == MOI.OPTIMAL
        @test JuMP.objective_value(model) ≈ coeff * 108 + 1000 atol = 1.0e-1
        @test JuMP.dual_objective_value(model) ≈ coeff * 108 + 1000 atol = 1.0e-1
        @test JuMP.value(x) ≈ 4 atol = 1.0e-2
        @test JuMP.value(y) ≈ 3 atol = 1.0e-2
    end
end

@testset "Float32" begin
    # model/return in Float64, solve in Float32
    model = JuMP.Model(CoolPDLP.Optimizer)
    JuMP.set_silent(model)
    JuMP.set_attribute(model, "float_type", Float32)
    JuMP.@variable(model, x >= 0)
    JuMP.@variable(model, 0 <= y <= 3)
    JuMP.@objective(model, Min, 12x + 20y)
    JuMP.@constraint(model, c1, 6x + 8y >= 100)
    JuMP.@constraint(model, c2, 7x + 12y >= 120)
    @test_warn "Got mismatched float type" JuMP.optimize!(model)
    @test JuMP.termination_status(model) == MOI.OPTIMAL
    @test JuMP.primal_status(model) == MOI.FEASIBLE_POINT
    @test JuMP.objective_value(model) ≈ 205.0 atol = 1.0e-2
    @test JuMP.value(x) isa Float64

    # model/return in Float32, solve in Float32
    model = JuMP.GenericModel{Float32}(CoolPDLP.Optimizer{Float32})
    JuMP.set_silent(model)
    JuMP.@variable(model, x >= 0.0f0)
    JuMP.@variable(model, 0.0f0 <= y <= 3.0f0)
    JuMP.@objective(model, Min, 12.0f0x + 20.0f0y)
    JuMP.@constraint(model, c1, 6.0f0x + 8.0f0y >= 100.0f0)
    JuMP.@constraint(model, c2, 7.0f0x + 12.0f0y >= 120.0f0)
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == MOI.OPTIMAL
    @test JuMP.primal_status(model) == MOI.FEASIBLE_POINT
    @test JuMP.objective_value(model) ≈ 205.0f0 atol = 1.0e-2
    @test JuMP.value(x) isa Float32
end

@testset "Quadratic objective" begin
    @testset "$sense" for sense in (MOI.MIN_SENSE, MOI.MAX_SENSE)
        model = JuMP.Model(CoolPDLP.Optimizer)
        JuMP.set_silent(model)
        JuMP.set_attribute(model, "termination_reltol", 1.0e-6)
        JuMP.@variable(model, x[1:2] >= 0)
        JuMP.@constraint(model, c, x[1] + x[2] == 1)
        # min x₁² + x₁x₂ + x₂² + 3, or the max of its opposite: x = (½, ½), gradient (3/2, 3/2)
        f = x[1]^2 + x[1] * x[2] + x[2]^2 + 3
        JuMP.@objective(model, sense, sense == MOI.MIN_SENSE ? f : -f)
        JuMP.optimize!(model)
        coeff = sense == MOI.MIN_SENSE ? 1 : -1
        @test JuMP.termination_status(model) == MOI.OPTIMAL
        @test JuMP.value.(x) ≈ [0.5, 0.5] atol = 1.0e-4
        @test JuMP.objective_value(model) ≈ coeff * 3.75 atol = 1.0e-4
        @test JuMP.dual_objective_value(model) ≈ coeff * 3.75 atol = 1.0e-4
        # the dual of a constraint does not depend on the objective sense in MOI
        sense == MOI.MIN_SENSE && @test JuMP.dual(c) ≈ 1.5 atol = 1.0e-4
    end

    @testset "Nonconvex objective" begin
        model = JuMP.Model(CoolPDLP.Optimizer)
        JuMP.set_silent(model)
        JuMP.@variable(model, 0 <= x[1:2] <= 1)
        JuMP.@objective(model, Min, x[1] * x[2])
        @test_throws ArgumentError JuMP.optimize!(model)
        JuMP.@objective(model, Max, x[1]^2)
        @test_throws ArgumentError JuMP.optimize!(model)
    end
end

@testset "Dual objective with large variable bounds: $algorithm" for algorithm in MULTIPLIER_ALGORITHMS
    # the reduced cost of a variable away from its bound of 1e6 is only zero up to the tolerance,
    # so it must not enter the dual objective of an algorithm that counts it as dual residual
    rng = Xoshiro(1)
    m, n = 10, 20
    A, x0, c = randn(rng, m, n), rand(rng, n), rand(rng, n)
    model = JuMP.Model(CoolPDLP.Optimizer)
    JuMP.set_silent(model)
    JuMP.set_attribute(model, "algorithm", algorithm)
    JuMP.@variable(model, 0 <= x[1:n] <= 1.0e6)
    JuMP.@constraint(model, A * x .== A * x0)
    JuMP.@objective(model, Min, c' * x)
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == MOI.OPTIMAL
    @test JuMP.dual_objective_value(model) ≈ JuMP.objective_value(model) rtol = 1.0e-3
end

@testset "Bound multiplier option" begin
    model = JuMP.Model(CoolPDLP.Optimizer)
    JuMP.set_silent(model)
    JuMP.@variable(model, 0 <= x <= 1)
    JuMP.@constraint(model, x >= 0.5)
    JuMP.@objective(model, Min, x)
    for option in ("finite", "active", CoolPDLP.ActiveBounds())
        JuMP.set_attribute(model, "bound_multiplier", option)
        JuMP.optimize!(model)
        @test JuMP.termination_status(model) == MOI.OPTIMAL
    end
    JuMP.set_attribute(model, "bound_multiplier", "none")
    @test_throws ArgumentError JuMP.optimize!(model)
end
