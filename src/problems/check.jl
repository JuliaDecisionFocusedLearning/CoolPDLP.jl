"""
    InterfaceCheck

One property verified by [`check_problem_interface`](@ref).

# Fields

$(TYPEDFIELDS)
"""
struct InterfaceCheck
    "what was verified"
    name::String
    "whether the property holds"
    passed::Bool
    "what was compared, or the error that was thrown"
    detail::String
end

"""
    InterfaceReport

Result of [`check_problem_interface`](@ref): the list `checks` of [`InterfaceCheck`](@ref)s.
[`passed`](@ref) tells whether all of them hold, and showing the report lists them.

# Fields

$(TYPEDFIELDS)
"""
struct InterfaceReport
    "name of the problem type"
    problem::String
    "the properties that were verified"
    checks::Vector{InterfaceCheck}
end

"""
    passed(report::InterfaceReport)

Return whether every check of `report` passed.
"""
passed(report::InterfaceReport) = all(check -> check.passed, report.checks)

function Base.show(io::IO, report::InterfaceReport)
    n = count(check -> check.passed, report.checks)
    print(io, "Interface of `$(report.problem)`: $n of $(length(report.checks)) checks passed")
    for check in report.checks
        print(io, "\n  ", check.passed ? "pass" : "FAIL", "  ", check.name)
        isempty(check.detail) || print(io, " (", check.detail, ")")
    end
    return nothing
end

"""
    GenericView(milp)

`milp` seen through its data accessors and its two products only, so that every other function
of the problem is the method for any [`AbstractMILP`](@ref).
"""
struct GenericView{T, P <: AbstractMILP{T}} <: AbstractMILP{T}
    milp::P
end

nbvar(view::GenericView) = nbvar(view.milp)
nbcons(view::GenericView) = nbcons(view.milp)
objective_vector(view::GenericView) = objective_vector(view.milp)
objective_constant(view::GenericView) = objective_constant(view.milp)
variable_lower(view::GenericView) = variable_lower(view.milp)
variable_upper(view::GenericView) = variable_upper(view.milp)
constraint_lower(view::GenericView) = constraint_lower(view.milp)
constraint_upper(view::GenericView) = constraint_upper(view.milp)
row_scaling(view::GenericView) = row_scaling(view.milp)
column_scaling(view::GenericView) = column_scaling(view.milp)
bound_scaling(view::GenericView) = bound_scaling(view.milp)
objective_scaling(view::GenericView) = objective_scaling(view.milp)
mul_A!(out, view::GenericView, x) = mul_A!(out, view.milp, x)
mul_At!(out, view::GenericView, y) = mul_At!(out, view.milp, y)

"""
    ScaledGram

The operator `D₂ Aᵀ D₁² A D₂` of a problem, for diagonals `d1` and `d2` given as vectors.
"""
struct ScaledGram{T, P <: AbstractMILP{T}, V <: AbstractVector{T}}
    milp::P
    d1::V
    d2::V
    x::V
    y::V
end

Base.eltype(::ScaledGram{T}) where {T} = T
Base.size(gram::ScaledGram) = (length(gram.d2), length(gram.d2))
Base.size(gram::ScaledGram, d::Int) = d in (1, 2) ? length(gram.d2) : 1

function LinearAlgebra.mul!(out, gram::ScaledGram, v)
    (; milp, d1, d2, x, y) = gram
    @. x = d2 * v
    mul_A!(y, milp, x)
    @. y = d1^2 * y
    mul_At!(out, milp, y)
    @. out = d2 * out
    return out
end

"""
    check_problem_interface(milp; rng, reference, same_steps, kkt_type, rtol, norm_rtol)

Verify, on random points, the properties that the algorithms assume of the methods of the type
of `milp`, and return an [`InterfaceReport`](@ref). Nothing is thrown when a property fails or
a method errors: the report records it. In a test suite:

    report = CoolPDLP.check_problem_interface(p; rng)
    @test CoolPDLP.passed(report)   # `show(report)` lists the checks

The checks compare each specialized method with what the methods for any
[`AbstractMILP`](@ref) compute from the data accessors and the two products of `milp`:

- [`mul_A!`](@ref) and [`mul_At!`](@ref) are adjoint;
- [`pdhg_update!`](@ref) gives the iterates of `mul_At!`, [`primal_update!`](@ref), `mul_A!`
  and [`dual_update!`](@ref) applied in turn;
- [`averaged_pdhg_update!`](@ref) and [`halpern_pdhg_update!`](@ref) give those of
  `pdhg_update!` followed by the average and by the Halpern combination;
- for a batch, these three functions leave the inactive instances unchanged;
- [`kkt_errors!`](@ref) gives the errors computed from the accessors and the products, in both
  norms and with both bound multiplier rules, in the type `kkt_type`;
- [`original_solution`](@ref) undoes the scalings that the accessors report;
- [`operator_norm`](@ref) is not below the norm of `D₁ A D₂` found by the power method, where
  the diagonals `D₁` and `D₂` are read off [`dual_step_norm!!`](@ref) and
  [`primal_step_norm!!`](@ref) (single problems on the CPU only: the norms of the unit vectors
  are taken one by one).

With a `reference`, another [`AbstractMILP`](@ref) stating the same problem in the same
variables (a [`MILP`](@ref) with the explicit matrix, say), the products and the KKT errors are also
compared with those of the reference, and so is one PDHG update when `same_steps = true`. Leave `same_steps = false` when the two iterate with different step
sizes, as a type with diagonal steps and its unscaled matrix form do.

# Keyword arguments

- `rng = Random.default_rng()`: source of the random points
- `reference = nothing`, `same_steps = false`: see above
- `kkt_type = eltype(milp)`: float type of the KKT errors
- `rtol`: relative tolerance of the comparisons, `sqrt(eps)` of the float type by default
- `norm_rtol = 1e-3`: relative slack allowed to `operator_norm` below the power-method estimate
"""
function check_problem_interface(
        milp::AbstractMILP{T};
        rng::Random.AbstractRNG = Random.default_rng(),
        reference::Union{Nothing, AbstractMILP} = nothing,
        same_steps::Bool = false,
        kkt_type::Type{K} = T,
        rtol::Real = sqrt(eps(T)),
        norm_rtol::Real = 1.0e-3,
    ) where {T, K}
    checks = InterfaceCheck[]
    record!(name, ok::Bool, detail = "") = push!(checks, InterfaceCheck(name, ok, detail))
    function attempt!(f, name)
        try
            ok, detail = f()
            record!(name, ok, detail)
        catch exception
            record!(name, false, sprint(showerror, exception))
        end
        return nothing
    end
    close(a, b) = isapprox(a, b; rtol)
    same_point(s1, s2) = close(s1.x, s2.x) && close(s1.y, s2.y)

    generic = GenericView(milp)
    params = PDLP(T).step_size
    problem = string(nameof(typeof(milp)))
    # every check starts from the zero iterates of the problem
    zero_sol = try
        PrimalDualSolution(milp)
    catch exception
        record!("PrimalDualSolution(milp) builds the zero iterates", false, sprint(showerror, exception))
        return InterfaceReport(problem, checks)
    end
    record!("PrimalDualSolution(milp) builds the zero iterates", true)
    batched = isbatched(milp)
    all_active = batched ? fill(true, nbinstances(milp)) : true

    randomize!(a) = copyto!(a, randn(rng, T, size(a)))
    function random_point()
        sol = copy(zero_sol)
        randomize!(sol.x)
        randomize!(sol.y)
        # about half of the variables at zero, then within the bounds, so that some are on them
        mask = similar(sol.x)
        copyto!(mask, T.(rand(rng, size(mask)...) .< 0.5))
        lv, uv = variable_lower(milp), variable_upper(milp)
        @. sol.x = clamp(sol.x * mask, lv, uv)
        return sol
    end
    scratch_for(sol) = Scratch(K, sol, milp)
    function step_sizes_for(sol)
        η = batched_expand(sol.x, params.invnorm_scaling / operator_norm(milp, params))
        ω = batched_expand(sol.x, one(T))
        return StepSizes(; η, η_sum = 2 * η, ω)
    end

    attempt!("mul_A! and mul_At! are adjoint") do
        sol = random_point()
        Ax = mul_A!(similar(sol.y), milp, sol.x)
        Aty = mul_At!(similar(sol.x), milp, sol.y)
        lhs, rhs = dot(Ax, sol.y), dot(sol.x, Aty)
        close(lhs, rhs) || isapprox(lhs, rhs; atol = rtol * norm(Ax) * norm(sol.y)),
            "⟨A x, y⟩ = $lhs, ⟨x, Aᵀ y⟩ = $rhs"
    end

    update_types = Tuple{PrimalDualSolution, Scratch, StepSizes, AbstractMILP, Any}
    attempt!("pdhg_update! equals its four steps") do
        sol = random_point()
        step_sizes = step_sizes_for(sol)
        sol_ref = copy(sol)
        pdhg_update!(sol, scratch_for(sol), step_sizes, milp, all_active)
        invoke(pdhg_update!, update_types, sol_ref, scratch_for(sol), step_sizes, milp, all_active)
        same_point(sol, sol_ref), ""
    end

    attempt!("averaged_pdhg_update! equals pdhg_update! then the average") do
        sol, sol_avg = random_point(), random_point()
        step_sizes = step_sizes_for(sol)
        sol_ref, sol_avg_ref = copy(sol), copy(sol_avg)
        averaged_pdhg_update!(sol, sol_avg, scratch_for(sol), step_sizes, milp, all_active)
        invoke(
            averaged_pdhg_update!,
            Tuple{PrimalDualSolution, PrimalDualSolution, Scratch, StepSizes, AbstractMILP, Any},
            sol_ref, sol_avg_ref, scratch_for(sol), step_sizes, milp, all_active,
        )
        same_point(sol, sol_ref) && same_point(sol_avg, sol_avg_ref), ""
    end

    γ = one(T)
    halpern_types = Tuple{
        PrimalDualSolution, PrimalDualSolution, PrimalDualSolution, Scratch, StepSizes,
        BatchedNumber, Number, AbstractMILP, Any,
    }
    attempt!("halpern_pdhg_update! equals pdhg_update! then the combination") do
        z, z_anchor = random_point(), random_point()
        step_sizes = step_sizes_for(z)
        inner = batched_expand(z.x, T(3))
        z_ref = copy(z)
        halpern_pdhg_update!(
            z, copy(zero_sol), z_anchor, scratch_for(z), step_sizes, inner, γ, milp, all_active,
        )
        invoke(
            halpern_pdhg_update!, halpern_types,
            z_ref, copy(zero_sol), z_anchor, scratch_for(z), step_sizes, inner, γ, milp, all_active,
        )
        same_point(z, z_ref), ""
    end

    if batched
        attempt!("the updates leave inactive instances unchanged") do
            active = [isodd(i) for i in 1:nbinstances(milp)]
            frozen = findall(!, active)
            untouched(s1, s2) =
                Array(s1.x)[:, frozen] == Array(s2.x)[:, frozen] &&
                Array(s1.y)[:, frozen] == Array(s2.y)[:, frozen]
            sol, sol_avg, z, z_anchor = random_point(), random_point(), random_point(), random_point()
            step_sizes = step_sizes_for(sol)
            inner = batched_expand(z.x, T(3))
            work = random_point()
            before = map(copy, (sol, sol_avg, z, work))
            pdhg_update!(sol, scratch_for(sol), step_sizes, milp, active)
            ok_update = untouched(sol, before[1])
            averaged_pdhg_update!(sol, sol_avg, scratch_for(sol), step_sizes, milp, active)
            ok_average = untouched(sol, before[1]) && untouched(sol_avg, before[2])
            halpern_pdhg_update!(
                z, work, z_anchor, scratch_for(z), step_sizes, inner, γ, milp, active,
            )
            ok_halpern = untouched(z, before[3]) && untouched(work, before[4])
            ok_update && ok_average && ok_halpern,
                "pdhg_update!: $ok_update, averaged_pdhg_update!: $ok_average, halpern_pdhg_update!: $ok_halpern"
        end
    end

    rules = ((L2Norm(), FiniteBounds()), (L2Norm(), ActiveBounds()), (LInfNorm(), FiniteBounds()), (LInfNorm(), ActiveBounds()))
    errors(problem, sol, norm, rule) =
        kkt_errors!(KKTErrors(K, sol), Scratch(K, sol, problem), sol, problem, norm, rule)
    for (norm, rule) in rules
        attempt!("kkt_errors! equals the generic evaluation, $norm, $rule") do
            sol = random_point()
            err = errors(milp, sol, norm, rule)
            err_ref = errors(generic, sol, norm, rule)
            isapprox(err, err_ref; rtol) && eltype(err.gap) === K,
                "$(err.primal), $(err.dual), $(err.gap) against $(err_ref.primal), $(err_ref.dual), $(err_ref.gap)"
        end
    end

    attempt!("original_solution undoes the reported scalings") do
        sol = random_point()
        same_point(original_solution(sol, milp), original_solution(sol, generic)), ""
    end

    if batched || !(zero_sol.x isa Array && zero_sol.y isa Array)
        record!(
            "operator_norm bounds the norm of the scaled operator", true,
            "skipped: only for a single problem with iterates of type `Array`",
        )
    else
        attempt!("operator_norm bounds the norm of the scaled operator") do
            # the step norms are `‖D₂⁻¹ Δx‖` and `‖D₁⁻¹ Δy‖`: read the diagonals off unit vectors
            function inverse_diagonal(step_norm!!, like)
                unit = fill!(similar(like), zero(T))
                weights = similar(like)
                for i in eachindex(unit)
                    unit[i] = one(T)
                    weights[i] = step_norm!!(zero(T), unit, milp)
                    unit[i] = zero(T)
                end
                probe = randomize!(similar(like))
                diagonal = close(step_norm!!(zero(T), probe, milp), norm(weights .* probe))
                return inv.(weights), diagonal
            end
            d2, diagonal_x = inverse_diagonal(primal_step_norm!!, zero_sol.x)
            d1, diagonal_y = inverse_diagonal(dual_step_norm!!, zero_sol.y)
            if !(diagonal_x && diagonal_y)
                return false, "primal_step_norm!! or dual_step_norm!! is not a diagonal norm"
            end
            gram = ScaledGram(milp, d1, d2, similar(zero_sol.x), similar(zero_sol.y))
            estimate = power_method_norm!(
                similar(zero_sol.x), gram;
                tol = params.spectral_norm_tol, maxiter = params.spectral_norm_maxiter,
            )
            bound = operator_norm(milp, params)
            bound >= (1 - norm_rtol) * estimate, "operator_norm = $bound, power method: $estimate"
        end
    end

    if !isnothing(reference)
        attempt!("products equal those of the reference") do
            sol = random_point()
            close(mul_A!(similar(sol.y), milp, sol.x), mul_A!(similar(sol.y), reference, sol.x)) &&
                close(mul_At!(similar(sol.x), milp, sol.y), mul_At!(similar(sol.x), reference, sol.y)),
                ""
        end
        for (norm, rule) in rules
            attempt!("kkt_errors! equals that of the reference, $norm, $rule") do
                sol = random_point()
                isapprox(errors(milp, sol, norm, rule), errors(reference, sol, norm, rule); rtol), ""
            end
        end
        if same_steps
            attempt!("pdhg_update! equals that of the reference") do
                sol = random_point()
                step_sizes = step_sizes_for(sol)
                sol_ref = copy(sol)
                pdhg_update!(sol, scratch_for(sol), step_sizes, milp, all_active)
                pdhg_update!(
                    sol_ref, Scratch(K, sol_ref, reference), step_sizes, reference, all_active,
                )
                same_point(sol, sol_ref), ""
            end
        end
    end

    return InterfaceReport(problem, checks)
end
