"""
    ConversionParameters{T,Ti,M}

# Type parameters

- `T`: floating point type to convert values to
- `Ti`: integer type to convert indices to
- `M`: matrix constructor to use on the constraints

# Fields

$(TYPEDFIELDS)
"""
struct ConversionParameters{
        T <: Union{Number, Nothing},
        Ti <: Union{Integer, Nothing},
        M <: Union{AbstractMatrix, Nothing},
        B <: Union{Backend, Nothing},
    }
    "CPU or GPU backend used for computations, or `nothing` to avoid any backend conversion"
    backend::B

    function ConversionParameters(
            ::Type{T},
            ::Type{Ti},
            ::Type{M};
            backend::B
        ) where {T, Ti, M, B}
        return new{T, Ti, M, B}(
            backend,
        )
    end
end

ConversionParameters() = ConversionParameters(Nothing, Nothing, Nothing; backend = nothing)

function Base.show(io::IO, params::ConversionParameters{T, Ti, M}) where {T, Ti, M}
    (; backend) = params
    return print(io, "ConversionParameters: types=($T, $Ti, $M), backend=$backend")
end

"""
    perform_conversion(milp, params)
    perform_conversion(sol, params)

Convert a problem or a solution to the float type and the backend of `params`.

For a [`MILP`](@ref), the index type and the matrix type of `params` are applied as well. For
any other [`AbstractMILP`](@ref) they describe a stored matrix and are ignored, the float type
must already be that of `milp`, and the arrays are moved to the backend with `Adapt.adapt`,
which the type supports by defining `Adapt.adapt_structure`.
"""
function perform_conversion(
        milp::AbstractMILP,
        params::ConversionParameters{T, Ti, M},
    ) where {T, Ti, M}
    (; backend) = params
    T0 = eltype(milp)
    if !(T == Nothing || T == T0)
        throw(
            ArgumentError(
                "the algorithm asks for values of type $T but `$(nameof(typeof(milp)))` holds $T0: build the problem with $T, or define `perform_conversion` for it"
            )
        )
    end
    return isnothing(backend) ? milp : adapt(backend, milp)
end

function perform_conversion(
        milp::MILP,
        params::ConversionParameters{T, Ti, M},
    ) where {T, Ti, M}
    (; backend) = params
    if !(T == Nothing)
        milp = set_eltype(T, milp)
    end
    if !(Ti == Nothing)
        milp = set_indtype(Ti, milp)
    end
    if !(M == Nothing)
        milp = set_matrix_type(M, milp)
    end
    if isnothing(backend)
        return milp
    else
        return adapt(backend, milp)
    end
end

function perform_conversion(
        sol::PrimalDualSolution,
        params::ConversionParameters{T},
    ) where {T}
    (; backend) = params
    if !(T == Nothing)
        sol = set_eltype(T, sol)
    end
    if isnothing(backend)
        return sol
    else
        return adapt(backend, sol)
    end
end
