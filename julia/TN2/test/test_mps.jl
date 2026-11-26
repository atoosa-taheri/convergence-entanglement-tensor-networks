
using Test
using LinearAlgebra
using Random
using .TN2

@testset "MPS Tests" begin

    @testset "MPS construction and bond dimensions" begin
        ψ = random_mps(5, 2, 3)

        @test length(ψ.tensors) == 5
        @test bond_dims(ψ) == [1, 2, 3, 3, 2, 1]
        @test size(ψ.tensors[1]) == (1, 2, 2)
        @test size(ψ.tensors[end]) == (2, 2, 1)
    end

    @testset "Constructor validation" begin
        @test_throws ArgumentError MPS(Array{Float64,3}[])

        bad_left = [ones(2, 2, 1)]
        @test_throws ArgumentError MPS(bad_left)

        bad_right = [ones(1, 2, 2)]
        @test_throws ArgumentError MPS(bad_right)

        bad_bond = [
            ones(1, 2, 2),
            ones(3, 2, 1)
        ]
        @test_throws ArgumentError MPS(bad_bond)

        bad_physical = [
            ones(1, 2, 1),
            ones(1, 3, 1)
        ]
        @test_throws ArgumentError MPS(bad_physical)
    end

    @testset "Random MPS types and dimensions" begin
        ψ = random_mps(4, 2, 4; T=ComplexF64)

        @test eltype(ψ.tensors[1]) == ComplexF64
        @test bond_dims(ψ) == [1, 2, 4, 2, 1]
    @test_throws ArgumentError random_mps(3, 2, 2; T=Int)

        for (L, d, D) in [
            (2, 2, 2),
            (3, 2, 4),
            (4, 2, 3),
            (3, 3, 4)
        ]
            state = to_state(random_mps(L, d, D))
            @test length(state) == d^L
        end
    end

    @testset "Basis ordering: |001>" begin
        ket0 = ComplexF64[1, 0]
        ket1 = ComplexF64[0, 1]

        A1 = reshape(ket0, 1, 2, 1)
        A2 = reshape(ket0, 1, 2, 1)
        A3 = reshape(ket1, 1, 2, 1)

        ψ = MPS([A1, A2, A3])

        state = to_state(ψ)
        expected = kron_state([ket0, ket0, ket1])

        @test isapprox(state, expected)
        @test findfirst(x -> abs(x) > 0.5, state) == 2
    end

    @testset "Independent contraction reference" begin
        Random.seed!(1234)

        ψ = random_mps(3, 2, 3; T=ComplexF64)

        A1, A2, A3 = ψ.tensors
        d = 2

        reference = zeros(ComplexF64, d^3)

        for s1 in 1:d, s2 in 1:d, s3 in 1:d
            value = zero(ComplexF64)

            for a in 1:size(A1, 3)
                for b in 1:size(A2, 3)
                    value += (
                        A1[1, s1, a] *
                        A2[a, s2, b] *
                        A3[b, s3, 1]
                    )
                end
            end

            index = (s1 - 1)*d^2 + (s2 - 1)*d + s3
            reference[index] = value
        end

        state = to_state(ψ)

        @test isapprox(state, reference; atol=1e-12)
    end

    @testset "MPS norm" begin
        ket0 = [1.0, 0.0]
        ket1 = [0.0, 1.0]

        A1 = reshape(ket0, 1, 2, 1)
        A2 = reshape(ket1, 1, 2, 1)
        A3 = reshape(ket0, 1, 2, 1)

        ψ = MPS([A1, A2, A3])

        @test isapprox(norm(ψ), 1.0; atol=1e-12)
    end

end
