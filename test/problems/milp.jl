using CoolPDLP
using CoolPDLP: instance, isbatched
using JLArrays
using JuMP: JuMP, MOI
using MathOptBenchmarkInstances
using Random
using SparseArrays
using Test

@testset "Checks" begin
    milp, _ = CoolPDLP.random_milp_and_sol(100, 200, 0.4)
    (; c, lv, uv, A, At, lc, uc, D1, D2, int_var) = milp

    @test_nowarn MILP(;
        c, lv, uv, A, At, lc, uc, D1, D2,
    )
    # Type issues
    @test_throws ArgumentError MILP(;
        c = Vector{Any}(c), lv, uv, A, At, lc, uc,
    )
    @test_throws ArgumentError MILP(;
        c = jl(c), lv, uv, A, At, lc, uc,
    )
    @test_throws ArgumentError MILP(;
        c = Float32.(c), lv, uv, A, At, lc, uc,
    )
    # the matrices may have another element type, as long as it promotes to the vectors' one
    @test MILP(; c, lv, uv, A = round.(Int, A), lc, uc) isa MILP{Float64}
    @test MILP(; c, lv, uv, A = Float32.(A), lc, uc).At isa SparseMatrixCSC{Float32}
    @test_throws ArgumentError MILP(; c, lv, uv, A = Float32.(A), At, lc, uc)
    # but not a wider one, whose products the vectors could not hold
    @test_throws ArgumentError MILP(; c = Float32.(c), lv = Float32.(lv), uv = Float32.(uv), A, lc = Float32.(lc), uc = Float32.(uc))
    # any number type shared by the vectors and the matrices is accepted
    r = MILP(;
        c = [1 // 1, 2 // 1], lv = [0 // 1, 0 // 1], uv = [1 // 1, 1 // 1],
        A = sparse([1 // 1 1 // 1]), lc = [0 // 1], uc = [1 // 1],
    )
    @test r isa MILP{Rational{Int}}
    # a batched field must live on the same backend as the rest
    @test_throws ArgumentError MILP(;
        c = jl(repeat(c, 1, 3)), lv, uv, A, At, lc, uc,
    )
    # Dimension issues
    @test_throws DimensionMismatch MILP(;
        c = lc, lv, uv, A, At, lc, uc,
    )
    @test_throws DimensionMismatch MILP(;
        c, lv = lc, uv, A, At, lc, uc,
    )
    @test_throws DimensionMismatch MILP(;
        c, lv, uv, A = At, At, lc, uc,
    )
    @test_throws DimensionMismatch MILP(;
        c, lv, uv, A, At, lc = lv, uc,
    )
    @test_throws DimensionMismatch MILP(;
        c, lv, uv, A, At, lc, uc, D1 = D2, D2,
    )
    @test_throws DimensionMismatch MILP(;
        c, lv, uv, A, At, lc, uc, int_var = vcat(int_var, false)
    )
    @test_throws DimensionMismatch MILP(;
        c, lv, uv, A, At, lc, uc, con_names = ["a single name"]
    )
    # Batch size issues
    @test_nowarn MILP(;
        c = repeat(c, 1, 3), lv, uv, A, At, lc = repeat(lc, 1, 3), uc = repeat(uc, 1, 3),
    )
    @test_throws DimensionMismatch MILP(;
        c = repeat(c, 1, 3), lv, uv, A, At, lc = repeat(lc, 1, 2), uc = repeat(uc, 1, 2),
    )
    @test_throws DimensionMismatch MILP(;
        c, lv = repeat(lv, 1, 3), uv = repeat(uv, 1, 2), A, At, lc, uc,
    )
    @test_throws DimensionMismatch MILP(;
        c, lv, uv, A, At, lc = repeat(lc, 1, 3), uc = repeat(uc, 1, 2),
    )
    # each bound may be batched on its own, as long as the widths agree
    @test_nowarn MILP(;
        c, lv = repeat(lv, 1, 3), uv, A, At, lc, uc = repeat(uc, 1, 3),
    )
end

@testset "Objective constant" begin
    milp, _ = CoolPDLP.random_milp_and_sol(3, 5, 0.5)
    (; c, lv, uv, A, lc, uc) = milp
    @test MILP(; c, lv, uv, A, lc, uc).c0 === 0.0
    @test MILP(; c, c0 = 2, lv, uv, A, lc, uc).c0 === 2.0  # converted to the element type
    @test !isapprox(MILP(; c, c0 = 2, lv, uv, A, lc, uc), MILP(; c, c0 = 3, lv, uv, A, lc, uc))
end

@testset "Names" begin
    milp, _ = CoolPDLP.random_milp_and_sol(3, 5, 0.5)
    # by default, variables and constraints are named after their index
    @test milp.var_names == string.(1:nbvar(milp))
    @test milp.con_names == string.(1:nbcons(milp))

    qps, _ = read_instance(Netlib, "afiro")
    milp_qps = MILP(qps)
    @test milp_qps.var_names == qps.varnames
    @test milp_qps.con_names == qps.connames
end

@testset "Batched objective value" begin
    nbatch = 3
    milp, _ = CoolPDLP.random_milp_and_sol(10, 20, 0.4)
    milp_batch = MILP(;
        c = stack(k -> k .* milp.c, 1:nbatch),
        milp.lv, milp.uv, milp.A, milp.lc, milp.uc, milp.int_var,
    )
    x = randn(nbvar(milp), nbatch)

    @test instance(milp_batch, 2).c0 == milp_batch.c0 == 0
    obj = objective_value(x, milp_batch)
    @test obj isa Vector{Float64}
    @test length(obj) == nbatch
    for i in 1:nbatch
        @test obj[i] ≈ objective_value(x[:, i], instance(milp_batch, i))
    end
end

@testset "Batched constraint counts" begin
    nbatch = 3
    A = sparse([1.0 0.0; 0.0 1.0; 1.0 1.0; 1.0 -1.0])
    lc, uc = [1.0, 2.0, -Inf, 0.0], [1.0, 2.0, 5.0, 3.0]
    c, lv, uv = [1.0, 1.0], zeros(2), fill(10.0, 2)
    milp = MILP(; c, lv, uv, A, lc, uc)
    milp_obj = MILP(; c = repeat(c, 1, nbatch), lv, uv, A, lc, uc)
    milp_cons = MILP(;
        c, lv, uv, A, lc = repeat(lc, 1, nbatch), uc = repeat(uc, 1, nbatch),
    )

    @test nbcons(milp) == nbcons(milp_obj) == nbcons(milp_cons) == 4
    @test nbcons_eq(milp) == nbcons_eq(milp_obj) == 2
    @test nbcons_ineq(milp) == nbcons_ineq(milp_obj) == 2
    # the split between equalities and inequalities may vary across a batch
    @test_throws ArgumentError nbcons_eq(milp_cons)
    @test_throws ArgumentError nbcons_ineq(milp_cons)
    @test !occursin("equalities", string(milp_cons))
    @test occursin("2 equalities", string(milp_obj))
end

@testset "isbatched is inferred as a constant" begin
    milp, _ = CoolPDLP.random_milp_and_sol(4, 6, 0.5)
    milp_batch = MILP(;
        c = repeat(milp.c, 1, 3), milp.lv, milp.uv, milp.A, milp.lc, milp.uc, milp.int_var,
    )
    # `Val` makes `@inferred` fail unless the answer folds to a constant during inference
    val_isbatched(m) = Val(isbatched(m))
    @test @inferred(val_isbatched(milp)) === Val(false)
    @test @inferred(val_isbatched(milp_batch)) === Val(true)
end

@testset "Compare against JuMP" begin
    function jump_nbcons(model)
        eq, ineq = 0, 0
        for (F, S) in JuMP.list_of_constraint_types(model)
            F <: JuMP.AffExpr || continue
            if S <: MOI.EqualTo
                eq += JuMP.num_constraints(model, F, S)
            elseif S <: MOI.GreaterThan || S <: MOI.LessThan || S <: MOI.Interval
                ineq += JuMP.num_constraints(model, F, S)
            else
                error("constraint type not handled")
            end
        end
        return (; eq, ineq)
    end

    netlib = list_instances(Netlib)
    @testset for name in netlib[randperm(length(netlib))[1:20]]
        qps, path = read_instance(Netlib, name)
        milp = MILP(qps; path, name, dataset = "Netlib")
        if name in ["agg", "blend", "dfl001", "forplan", "gfrd-pnc", "sierra"]
            @test_skip JuMP.read_from_file(path; format = MOI.FileFormats.FORMAT_MPS)
        else
            jump_model = JuMP.read_from_file(path; format = MOI.FileFormats.FORMAT_MPS)
            @test nbvar(milp) == JuMP.num_variables(jump_model)
            @test nbcons_eq(milp) == jump_nbcons(jump_model).eq
            @test nbcons_ineq(milp) == jump_nbcons(jump_model).ineq
        end
    end
end;

@testset "Show" begin
    qps, path = read_instance(Netlib, "seba")
    milp = MILP(qps; path, name = "seba")
    @test startswith(string(milp), "MILP instance seba")
end

@testset "Approx" begin
    netlib = list_instances(Netlib)
    qps, path = read_instance(Netlib, netlib[1])
    milp = MILP(qps; path, dataset = "Netlib")
    @test milp ≈ milp
end

@testset "Objsense" begin
    netlib = list_instances(Netlib)
    qps, path = read_instance(Netlib, netlib[1])
    qps.c0 = 3.0
    qps.objsense = :min
    milp_min = MILP(qps)
    @test milp_min.c == +qps.c
    @test milp_min.c0 == +qps.c0
    qps.objsense = :max
    milp_max = MILP(qps)
    @test milp_max.c == -qps.c
    @test milp_max.c0 == -qps.c0
    qps.objsense = :notset
    milp_notset = MILP(qps)
    @test milp_notset.c == +qps.c  # arbitrary
    @test milp_notset.c0 == +qps.c0
end
