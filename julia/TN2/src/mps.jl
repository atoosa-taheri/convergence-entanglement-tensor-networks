
# Validate the structure of an MPS.
function _validate_mps_tensors(tensors)

    isempty(tensors) &&
        throw(ArgumentError("MPS cannot be empty"))

    for (i, A) in enumerate(tensors)

        all(x -> x > 0, size(A)) ||
            throw(ArgumentError("Tensor dimensions must be positive"))

        if i > 1

            size(tensors[i-1], 3) == size(A, 1) ||
                throw(ArgumentError("Incompatible neighboring bond dimensions"))

            size(A, 2) == size(tensors[1], 2) ||
                throw(ArgumentError("Physical dimensions must be consistent"))

        end
    end

    size(tensors[1], 1) == 1 ||
        throw(ArgumentError("Left boundary dimension must be 1"))

    size(tensors[end], 3) == 1 ||
        throw(ArgumentError("Right boundary dimension must be 1"))

    return nothing
end


# Matrix Product State data structure.
struct MPS{T<:Number}

    tensors::Vector{Array{T,3}}

    function MPS{T}(tensors::Vector{Array{T,3}}) where {T<:Number}
        _validate_mps_tensors(tensors)
        return new{T}(tensors)
    end

end

MPS(tensors::Vector{Array{T,3}}) where {T<:Number} =
    MPS{T}(tensors)


"""
    bond_dims(ψ::MPS)

Return all bond dimensions, including the left and right
boundary dimensions. The returned vector has length L + 1.
"""
function bond_dims(ψ::MPS)

    _validate_mps_tensors(ψ.tensors)

    χ = Int[size(ψ.tensors[1], 1)]

    for A in ψ.tensors
        push!(χ, size(A, 3))
    end

    return χ
end


# Generate a random MPS with valid bond dimensions.
function random_mps(
    L::Integer,
    d::Integer,
    D::Integer;
    T::Type{<:Number}=Float64
)

    L >= 1 || throw(ArgumentError("L must be positive"))
    d >= 1 || throw(ArgumentError("d must be positive"))
    D >= 1 || throw(ArgumentError("D must be positive"))

(T <: AbstractFloat || T <: Complex{<:AbstractFloat}) ||
    throw(ArgumentError("T must be a real or complex floating-point type"))
    χ = [min(D, d^i, d^(L-i)) for i in 0:L]

    tensors = Vector{Array{T,3}}(undef, L)

    for i in 1:L
        tensors[i] = randn(T, χ[i], d, χ[i+1])
    end

    return MPS(tensors)
end


# Convert an MPS into its full state vector.
function to_state(ψ::MPS)

    tensors = ψ.tensors
    _validate_mps_tensors(tensors)

    L = length(tensors)

    A1 = tensors[1]
    d = size(A1, 2)

    state = reshape(A1, d, size(A1, 3))

    for i in 2:L

        A = tensors[i]

        χ = size(A, 1)
        χr = size(A, 3)
        n = size(state, 1)

        tmp = state * reshape(A, χ, d * χr)

        tmp = reshape(tmp, n, d, χr)

        state = reshape(
            permutedims(tmp, (2, 1, 3)),
            n*d,
            χr
        )

    end

    return vec(state[:, 1])
end


# Dense-state norm: intended for small-system validation.
function LinearAlgebra.norm(ψ::MPS)
    return LinearAlgebra.norm(to_state(ψ))
end
