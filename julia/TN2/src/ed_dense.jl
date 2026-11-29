
# Dense Exact Diagonalization of the spin-1/2 Heisenberg chain

const _TN2_ED_ID2 = Matrix{ComplexF64}(I, 2, 2)

const _TN2_ED_SX = ComplexF64[
    0 1
    1 0
] / 2

const _TN2_ED_SY = ComplexF64[
    0 -im
    im 0
] / 2

const _TN2_ED_SZ = ComplexF64[
    1 0
    0 -1
] / 2


function _tn2_ed_kron_all(factors)

    result = factors[1]

    for factor in factors[2:end]
        result = kron(result, factor)
    end

    return result
end


function heisenberg_dense(L::Integer; J::Real=1.0)

    if L < 2
        throw(ArgumentError("L must be at least 2"))
    end

    if !isfinite(J)
        throw(ArgumentError("J must be finite"))
    end

    N = 2^L

    H = zeros(ComplexF64, N, N)

    operators = (
        _TN2_ED_SX,
        _TN2_ED_SY,
        _TN2_ED_SZ
    )

    for i in 1:(L - 1)

        for op in operators

            factors = [
                site == i || site == i + 1 ? op : _TN2_ED_ID2
                for site in 1:L
            ]

            H .+= J .* _tn2_ed_kron_all(factors)

        end

    end

    return H
end


function ed_ground(L::Integer; J::Real=1.0)

    H = heisenberg_dense(L; J=J)

    if !isapprox(H, adjoint(H); atol=1e-12, rtol=1e-12)
        error("Hamiltonian is not Hermitian")
    end

    return eigmin(Hermitian(H))
end
