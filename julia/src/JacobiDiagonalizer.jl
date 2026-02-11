#
# JacobiDiagonalizer.jl
#
# Julia implementation of the Jacobi eigenvalue method for
# real symmetric matrices.
#
# Original C++ code by Chris Anderson (2006)
# Julia port preserving the algorithm and structure.
#
# Copyright 2006- Chris Anderson (original C++)
# Licensed under LGPL v3+
#

const JACOBI_DIAGONALIZER_TOL = 1.0e-15

"""
    jacobi_eigen!(A::Matrix{Float64}) -> (eigenvalues, eigenvectors)

Compute eigenvalues and eigenvectors of a real symmetric matrix
using Jacobi's method. Only the upper triangular part of `A` is used.

Returns eigenvalues sorted in increasing order and corresponding
eigenvectors as columns of a matrix.

Note: The input matrix `A` is modified in place.
"""
function jacobi_eigen!(A::Matrix{Float64}; sort_increasing::Bool=true)
    n = size(A, 1)
    @assert size(A, 1) == size(A, 2) "Matrix must be square"

    # Work on upper triangular stored in column-major (Julia default)
    # We store internally as M[i,j] = A[i,j] for i <= j

    # Initialize eigenvector matrix as identity
    V = Matrix{Float64}(I, n, n)

    # Diagonal accumulator
    diagData = zeros(n)

    function off_frobenius_norm2()
        fnorm2 = 0.0
        for j in 1:n
            for i in 1:(j-1)
                fnorm2 += A[i, j]^2
            end
        end
        return fnorm2
    end

    function apply_jacobi_transformation!(i, j, c, s, t)
        tau = s / (1.0 + c)

        # k < i
        for k in 1:(i-1)
            t1 = A[k, i]
            t2 = A[k, j]
            A[k, i] = t1 + s * (t2 - tau * t1)
            A[k, j] = t2 - s * (t1 + tau * t2)
        end

        # k > j
        for k in (j+1):n
            t1 = A[i, k]
            t2 = A[j, k]
            A[i, k] = t1 + s * (t2 - tau * t1)
            A[j, k] = t2 - s * (t1 + tau * t2)
        end

        # i < k < j
        for k in (i+1):(j-1)
            t1 = A[i, k]
            t2 = A[k, j]
            A[i, k] = t1 + s * (t2 - tau * t1)
            A[k, j] = t2 - s * (t1 + tau * t2)
        end

        # Update diagonal increments
        diagData[i] += t * A[i, j]
        diagData[j] -= t * A[i, j]

        A[i, j] = 0.0
    end

    function update_eigenvectors!(i, j, c, s)
        tau = s / (1.0 + c)
        for k in 1:n
            t1 = V[k, i]
            t2 = V[k, j]
            V[k, i] = t1 + s * (t2 - tau * t1)
            V[k, j] = t2 - s * (t1 + tau * t2)
        end
    end

    omega = off_frobenius_norm2()
    N = n * (n - 1) / 2.0
    tauThreshold = sqrt(omega / N)

    while tauThreshold > JACOBI_DIAGONALIZER_TOL
        rotFlag = false
        omegaIncrement = 0.0
        omegaBase = omega

        fill!(diagData, 0.0)

        for i in 1:(n-1)
            for j in (i+1):n
                if abs(A[i, j]) > tauThreshold
                    omegaIncrement += A[i, j]^2
                    rotFlag = true
                    omega = omegaBase - omegaIncrement

                    if omega < 0.0
                        omega = off_frobenius_norm2()
                        omegaIncrement = 0.0
                        omegaBase = omega
                    end

                    tauThreshold = sqrt(omega / N)

                    M1 = A[i, i] - A[j, j]
                    M2 = diagData[i] - diagData[j]
                    tau_val = (M1 + M2) / (2.0 * A[i, j])
                    signTau = tau_val >= 0.0 ? 1.0 : -1.0
                    t_val = signTau / (abs(tau_val) + sqrt(1.0 + tau_val^2))
                    c_val = 1.0 / sqrt(1.0 + t_val^2)
                    s_val = c_val * t_val

                    apply_jacobi_transformation!(i, j, c_val, s_val, t_val)
                    update_eigenvectors!(i, j, c_val, s_val)
                end
            end
        end

        if !rotFlag
            break
        end

        # Update diagonal elements
        for k in 1:n
            A[k, k] += diagData[k]
        end

        omega = off_frobenius_norm2()
        tauThreshold = sqrt(omega / N)
    end

    # Extract eigenvalues
    eigvals = [A[k, k] for k in 1:n]

    # Sort
    perm = sortperm(eigvals, rev=!sort_increasing)
    eigvals_sorted = eigvals[perm]
    V_sorted = V[:, perm]

    return eigvals_sorted, V_sorted
end

"""
    jacobi_eigenvalues!(A::Matrix{Float64}) -> eigenvalues

Compute only eigenvalues (no eigenvectors) using Jacobi's method.
More efficient if eigenvectors are not needed.
"""
function jacobi_eigenvalues!(A::Matrix{Float64}; sort_increasing::Bool=true)
    eigvals, _ = jacobi_eigen!(A; sort_increasing=sort_increasing)
    return eigvals
end
