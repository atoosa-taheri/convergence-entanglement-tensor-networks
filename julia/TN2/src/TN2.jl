
module TN2

using LinearAlgebra

# Previous functions
export normalize_state, prob

# State and tensor functions
export kron_state, coeff_matrix, is_product
export state_to_tensor, tensor_to_state

# Operator functions
export X, Y, Z, Id2
export expect, kron_op

# Exact Diagonalization functions
export heisenberg_dense, ed_ground

# MPS functions
export MPS, bond_dims, random_mps, to_state

# Include source files
include("states.jl")
include("operators.jl")
include("mps.jl")
include("ed_dense.jl")

function normalize_state(α, β)
    state_norm = sqrt(abs2(α) + abs2(β))

    if isapprox(state_norm, 0.0)
        error("Cannot normalize a zero state")
    end

    return ComplexF64[α / state_norm, β / state_norm]
end

function prob(state, basis)
    if basis == 0
        return abs2(state[1])
    elseif basis == 1
        return abs2(state[2])
    else
        error("Basis must be 0 or 1")
    end
end

end
