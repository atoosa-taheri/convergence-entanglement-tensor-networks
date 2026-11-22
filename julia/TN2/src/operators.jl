
const X = ComplexF64[
    0 1
    1 0
]

const Y = ComplexF64[
    0 -im
    im 0
]

const Z = ComplexF64[
    1 0
    0 -1
]

const Id2 = Matrix{ComplexF64}(I, 2, 2)


function expect(ψ::AbstractVector, O::AbstractMatrix)
    size(O, 1) == size(O, 2) ||
        throw(DimensionMismatch("O must be square"))

    length(ψ) == size(O, 1) ||
        throw(DimensionMismatch("Dimension mismatch"))

    return ψ' * O * ψ
end


function expect(ρ::AbstractMatrix, O::AbstractMatrix)
    size(ρ, 1) == size(ρ, 2) ||
        throw(DimensionMismatch("Density matrix must be square"))

    size(O, 1) == size(O, 2) ||
        throw(DimensionMismatch("Operator must be square"))

    size(ρ) == size(O) ||
        throw(DimensionMismatch("Dimension mismatch"))

    return tr(ρ * O)
end


function kron_op(A::AbstractMatrix, Bs::AbstractMatrix...)
    return foldl(kron, Bs; init=A)
end
