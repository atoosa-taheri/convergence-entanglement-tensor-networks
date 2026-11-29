
using Test
using LinearAlgebra
using TN2

@testset "Dense Exact Diagonalization Tests" begin

    @testset "Hamiltonian dimensions and Hermiticity" begin
        for L in (2, 3, 4, 6, 10)            
            H = heisenberg_dense(L)

            @test size(H) == (2^L, 2^L)
            @test ishermitian(H)
        end
    end

    @testset "Two-spin exact spectrum" begin
        H = heisenberg_dense(2)
        energies = eigvals(Hermitian(H))

        expected = [-0.75, 0.25, 0.25, 0.25]

        @test all(isapprox.(energies, expected; atol=1e-12))
        @test isapprox(ed_ground(2), -0.75; atol=1e-12)
    end

    @testset "Reference ground-state energies" begin
        reference = Dict(
            2 => -0.75,
            3 => -1.0,
            4 => -1.6160254037844386,
            6 => -2.4935771338879222,
            10 => -4.258035207282881
        )

        for (L, expected) in reference
            @test isapprox(
                ed_ground(L),
                expected;
                atol=1e-9,
                rtol=1e-12
            )
        end
    end

    @testset "Coupling constant" begin
        E1 = ed_ground(4; J=1.0)
        E2 = ed_ground(4; J=2.0)
        Ehalf = ed_ground(4; J=0.5)
        Ezero = ed_ground(4; J=0.0)
        Eferro = ed_ground(4; J=-1.0)
        @test isapprox(Eferro, -0.75; atol=1e-12)
        @test isapprox(E2, 2 * E1; atol=1e-12)
        @test isapprox(Ehalf, 0.5 * E1; atol=1e-12)
        @test isapprox(Ezero, 0.0; atol=1e-12)
    end

    @testset "Invalid inputs" begin
        @test_throws ArgumentError heisenberg_dense(1)
        @test_throws ArgumentError heisenberg_dense(0)
        @test_throws ArgumentError heisenberg_dense(4; J=Inf)
        @test_throws ArgumentError heisenberg_dense(4; J=NaN)
    end

end
