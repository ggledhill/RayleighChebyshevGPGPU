#
# example_tridiagonal.jl
#
# Example demonstrating the RayleighChebyshev eigensolver on a
# tridiagonal matrix (1D discrete Laplacian).
#
# The matrix is:
#   A = tridiag(-1, 2, -1) of size n x n
#
# Exact eigenvalues: lambda_k = 2 - 2*cos(k*pi/(n+1)), k = 1,...,n
#

using Printf
using LinearAlgebra
using Random

include(joinpath(@__DIR__, "..", "src", "RayleighChebyshev.jl"))
using .RayleighChebyshevModule

function main()
    n = 1000  # Matrix dimension

    # Define the operator: applies the tridiagonal matrix to a vector in-place
    function apply_tridiag!(v)
        n_loc = length(v)
        v_old = copy(v)
        v[1] = 2.0 * v_old[1] - v_old[2]
        for i in 2:(n_loc-1)
            v[i] = -v_old[i-1] + 2.0 * v_old[i] - v_old[i+1]
        end
        v[n_loc] = -v_old[n_loc-1] + 2.0 * v_old[n_loc]
    end

    # Solver configuration
    solver = RayleighChebyshevModule.RayleighChebyshevSolver(
        verbose = true,
        stopCondition = RayleighChebyshevModule.COMBINATION
    )

    # Parameters
    eigCount = 10                # Number of eigenvalues to compute
    subspaceTol = 1.0e-10        # Convergence tolerance
    subspaceIncrementSize = eigCount
    bufferSize = 5               # Buffer vectors for improved convergence

    println("="^70)
    println("RayleighChebyshev Eigensolver - Julia Implementation")
    println("="^70)
    @printf("Matrix dimension : %d\n", n)
    @printf("Eigenvalues sought : %d\n", eigCount)
    @printf("Convergence tolerance : %10.2e\n", subspaceTol)
    @printf("Subspace increment : %d\n", subspaceIncrementSize)
    @printf("Buffer size : %d\n", bufferSize)
    println("="^70)

    # Run the solver
    rng = Random.MersenneTwister(3141592)

    t_start = time()
    eigValues, eigVectors = RayleighChebyshevModule.get_min_eigensystem(
        eigCount, subspaceTol, subspaceIncrementSize, bufferSize,
        n, apply_tridiag!;
        solver = solver,
        rng = rng
    )
    t_elapsed = time() - t_start

    # Exact eigenvalues for comparison
    exact_eigs = [2.0 - 2.0 * cos(k * pi / (n + 1)) for k in 1:eigCount]

    # Print results
    println("\n", "="^70)
    println("Results")
    println("="^70)
    @printf("Time elapsed : %.4f seconds\n\n", t_elapsed)

    println("  Index    Computed Eigenvalue       Exact Eigenvalue         Error")
    println("  -----    -------------------       ----------------         -----")
    for k in 1:min(length(eigValues), eigCount)
        err = abs(eigValues[k] - exact_eigs[k])
        @printf("  %3d    %20.14f    %20.14f    %10.4e\n",
            k, eigValues[k], exact_eigs[k], err)
    end

    # Verify eigenvector residuals
    println("\n  Eigenvector residuals ||Av - lambda*v||:")
    println("  ----------------------------------------")
    for k in 1:min(length(eigValues), eigCount)
        v = copy(eigVectors[:, k])
        Av = copy(v)
        apply_tridiag!(Av)
        residual = norm(Av - eigValues[k] * v)
        @printf("  %3d    %10.4e\n", k, residual)
    end

    # Verify orthonormality
    maxOrthoError = 0.0
    nfound = min(size(eigVectors, 2), eigCount)
    for i in 1:nfound
        for j in 1:nfound
            val = dot(eigVectors[:, i], eigVectors[:, j])
            expected = (i == j) ? 1.0 : 0.0
            maxOrthoError = max(maxOrthoError, abs(val - expected))
        end
    end
    @printf("\nMax orthogonality error: %10.4e\n", maxOrthoError)

    println("\n", "="^70)
end

main()
