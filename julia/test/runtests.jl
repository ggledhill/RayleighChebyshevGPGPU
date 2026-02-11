using Test
using LinearAlgebra
using Random

# Include the module
include(joinpath(@__DIR__, "..", "src", "RayleighChebyshev.jl"))
using .RayleighChebyshevModule

@testset "RayleighChebyshev.jl" begin

    @testset "LanczosCpoly" begin
        # Test basic polynomial evaluation
        cp = RayleighChebyshevModule.LanczosCpoly()
        @test RayleighChebyshevModule.evaluate_pm(cp, 0.0) == 1.0

        # Degree 0 polynomial
        cp.polyDegree = 0
        @test RayleighChebyshevModule.evaluate_pm(cp, 0.5) == 1.0

        # Degree 1 polynomial: P1(x) = 1 - 2x
        cp.polyDegree = 1
        @test RayleighChebyshevModule.evaluate_pm(cp, 0.0) ≈ 1.0
        @test RayleighChebyshevModule.evaluate_pm(cp, 0.5) ≈ 0.0
        @test RayleighChebyshevModule.evaluate_pm(cp, 1.0) ≈ -1.0

        # Test XStar computation
        cp2 = RayleighChebyshevModule.LanczosCpoly(5, 1, 10.0, 0.0)
        xstar = cp2.XStar
        @test 0.0 < xstar < 0.5
        @test cp2.UpperXStar > xstar

        # Test star degree computation
        cp3 = RayleighChebyshevModule.LanczosCpoly()
        deg, bnd = RayleighChebyshevModule.get_star_degree_and_spectral_radius!(
            cp3, 0.0, 100.0, 50.0, 200)
        @test deg >= 1
        @test bnd >= 100.0
    end

    @testset "JacobiDiagonalizer" begin
        # Test with a known symmetric matrix
        A = [4.0 1.0 0.0;
             1.0 3.0 1.0;
             0.0 1.0 2.0]

        eigvals_j, eigvecs_j = RayleighChebyshevModule.jacobi_eigen!(copy(A), sort_increasing=true)

        # Compare with Julia's built-in eigensolver
        eigvals_ref = eigvals(Symmetric(A))
        sort!(eigvals_ref)

        @test length(eigvals_j) == 3
        for i in 1:3
            @test eigvals_j[i] ≈ eigvals_ref[i] atol=1e-10
        end

        # Verify eigenvectors are orthonormal
        @test eigvecs_j' * eigvecs_j ≈ I atol=1e-10

        # Verify A * v ≈ lambda * v
        for i in 1:3
            @test A * eigvecs_j[:, i] ≈ eigvals_j[i] * eigvecs_j[:, i] atol=1e-10
        end
    end

    @testset "LanczosMaxMinFinder" begin
        # Test with a diagonal matrix (trivial case)
        n = 50
        diag_vals = collect(1.0:n)
        function apply_diag!(v)
            for i in 1:length(v)
                v[i] *= diag_vals[i]
            end
        end

        finder = RayleighChebyshevModule.LanczosMaxMinFinder()
        randomize! = v -> (randn!(Random.MersenneTwister(42), v); nothing)

        minEig, maxEig = RayleighChebyshevModule.get_min_max_eigenvalues!(
            finder, n, apply_diag!, randomize!)

        @test minEig ≈ 1.0 atol=0.1
        @test maxEig ≈ 50.0 atol=0.5
    end

    @testset "LanczosCpolyOperator" begin
        # Test that the polynomial operator works correctly
        n = 10
        # Simple diagonal operator with eigenvalues 1..10
        diag_vals = collect(1.0:n)
        function apply_diag2!(v)
            for i in 1:length(v)
                v[i] *= diag_vals[i]
            end
        end

        op = RayleighChebyshevModule.FunctionOperator(apply_diag2!)
        cop = RayleighChebyshevModule.LanczosCpolyOperator(op)
        RayleighChebyshevModule.set_lanczos_cpoly_parameters!(cop, 3, 1, 10.0, -1.0)

        # Apply to a standard basis vector
        v = zeros(n)
        v[1] = 1.0  # eigenvector for eigenvalue 1.0

        RayleighChebyshevModule.apply!(cop, v)

        # The result should be the polynomial applied to the eigenvalue
        cp = RayleighChebyshevModule.LanczosCpoly(3, 1, 10.0, -1.0)
        expected_val = RayleighChebyshevModule.apply(cp, 1.0)

        # v should still point in the same direction (eigenvector of the operator)
        @test abs(v[1]) > 0
        @test v[1] ≈ expected_val atol=1e-10
    end

    @testset "Full RayleighChebyshev Eigensolver" begin
        # Test with a known sparse symmetric matrix
        n = 100

        # Create a tridiagonal matrix: 2 on diagonal, -1 on off-diagonals
        # Eigenvalues: 2 - 2*cos(k*pi/(n+1)) for k=1,...,n
        function apply_tridiag!(v)
            n_loc = length(v)
            v_old = copy(v)
            v[1] = 2.0 * v_old[1] - v_old[2]
            for i in 2:(n_loc-1)
                v[i] = -v_old[i-1] + 2.0 * v_old[i] - v_old[i+1]
            end
            v[n_loc] = -v_old[n_loc-1] + 2.0 * v_old[n_loc]
        end

        solver = RayleighChebyshevModule.RayleighChebyshevSolver(verbose=false)

        eigCount = 5
        subspaceTol = 1.0e-08
        subspaceIncrementSize = eigCount
        bufferSize = 3

        eigValues, eigVectors = RayleighChebyshevModule.get_min_eigensystem(
            eigCount, subspaceTol, subspaceIncrementSize, bufferSize,
            n, apply_tridiag!;
            solver=solver,
            rng=Random.MersenneTwister(3141592))

        # Exact eigenvalues of the tridiagonal matrix
        exact_eigs = [2.0 - 2.0 * cos(k * pi / (n + 1)) for k in 1:n]
        sort!(exact_eigs)

        @test length(eigValues) >= eigCount
        for k in 1:eigCount
            @test eigValues[k] ≈ exact_eigs[k] atol=1e-06
        end

        # Verify eigenvectors: A*v ≈ lambda*v
        for k in 1:eigCount
            v = copy(eigVectors[:, k])
            Av = copy(v)
            apply_tridiag!(Av)
            residual = norm(Av - eigValues[k] * v)
            @test residual < 1e-06
        end

        # Verify orthonormality
        for i in 1:eigCount
            for j in 1:eigCount
                val = dot(eigVectors[:, i], eigVectors[:, j])
                if i == j
                    @test val ≈ 1.0 atol=1e-10
                else
                    @test abs(val) < 1e-10
                end
            end
        end
    end

    @testset "Larger sparse matrix" begin
        # Test with a larger system
        n = 500

        function apply_laplacian!(v)
            n_loc = length(v)
            v_old = copy(v)
            v[1] = 2.0 * v_old[1] - v_old[2]
            for i in 2:(n_loc-1)
                v[i] = -v_old[i-1] + 2.0 * v_old[i] - v_old[i+1]
            end
            v[n_loc] = -v_old[n_loc-1] + 2.0 * v_old[n_loc]
        end

        solver = RayleighChebyshevModule.RayleighChebyshevSolver(verbose=false)

        eigCount = 3
        eigValues, eigVectors = RayleighChebyshevModule.get_min_eigensystem(
            eigCount, 1.0e-08, eigCount, 2, n, apply_laplacian!;
            solver=solver,
            rng=Random.MersenneTwister(3141592))

        exact_eigs = [2.0 - 2.0 * cos(k * pi / (n + 1)) for k in 1:3]

        for k in 1:eigCount
            @test eigValues[k] ≈ exact_eigs[k] atol=1e-06
        end
    end

end

println("\nAll tests passed!")
