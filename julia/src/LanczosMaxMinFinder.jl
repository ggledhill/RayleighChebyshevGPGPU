#
# LanczosMaxMinFinder.jl
#
# Julia implementation of the Lanczos procedure for estimating
# the algebraically largest and smallest eigenvalues of a
# symmetric/Hermitian linear operator.
#
# Original C++ code by Chris Anderson (2006)
# Julia port preserving the algorithm and structure.
#
# Copyright 2006-2023 Chris Anderson (original C++)
# Licensed under LGPL v3+
#

using LinearAlgebra
using Printf

const LANCZOS_SMALL_TOL = 1.0e-10
const LANCZOS_MAX_MIN_FINDER_ITERATION_MAX = 10000

"""
    LanczosMaxMinFinder

Configuration for estimating spectral bounds using the standard
Lanczos procedure. Applies Lanczos iteration to build a tridiagonal
system and extracts its extremal eigenvalues.
"""
mutable struct LanczosMaxMinFinder
    iterationMaximumCount::Int
    verboseFlag::Bool
    maxEigFlag::Bool
    minEigFlag::Bool
    iterCount::Int
end

function LanczosMaxMinFinder(; maxIter::Int=LANCZOS_MAX_MIN_FINDER_ITERATION_MAX)
    LanczosMaxMinFinder(maxIter, false, true, true, 0)
end

function set_iteration_max!(finder::LanczosMaxMinFinder, iterMax::Int)
    finder.iterationMaximumCount = iterMax
end

function set_verbose!(finder::LanczosMaxMinFinder, val::Bool=true)
    finder.verboseFlag = val
end

function set_max_eig_stop_condition!(finder::LanczosMaxMinFinder)
    finder.maxEigFlag = true
    finder.minEigFlag = false
end

function set_min_eig_stop_condition!(finder::LanczosMaxMinFinder)
    finder.minEigFlag = true
    finder.maxEigFlag = false
end

function set_min_max_eig_stop_condition!(finder::LanczosMaxMinFinder)
    finder.minEigFlag = true
    finder.maxEigFlag = true
end

function lanczos_get_rel_error_factor(val::Float64, tol::Float64)
    if abs(val) * tol > LANCZOS_SMALL_TOL
        return abs(val)
    else
        return LANCZOS_SMALL_TOL / tol
    end
end

"""
    get_sym_tridiag_extremal_eigenvalues(D, E)

Compute the smallest and largest eigenvalues of a symmetric
tridiagonal matrix with diagonal `D` and off-diagonal `E`,
using Julia's built-in SymTridiagonal eigensolver (LAPACK).
"""
function get_sym_tridiag_extremal_eigenvalues(D::Vector{Float64}, E::Vector{Float64})
    T = SymTridiagonal(D, E)
    n = length(D)

    # Get smallest eigenvalue (index 1)
    eig_min = eigvals(T, 1:1)[1]
    # Get largest eigenvalue (index n)
    eig_max = eigvals(T, n:n)[1]

    return eig_min, eig_max
end

"""
    get_min_max_eigenvalues!(finder, n, apply_op!, randomize!)

Estimate the smallest and largest eigenvalues of a linear operator
using the Lanczos procedure.

Arguments:
- `finder`: LanczosMaxMinFinder configuration
- `n`: dimension of the vector space
- `apply_op!`: function `apply_op!(v)` that applies the operator in-place
- `randomize!`: function `randomize!(v)` that fills `v` with random values

Returns `(minEigValue, maxEigValue)`.
"""
function get_min_max_eigenvalues!(finder::LanczosMaxMinFinder,
        n::Int, apply_op!, randomize!)

    tol_input = 0.01  # minimum accuracy
    tol = max(tol_input, LANCZOS_SMALL_TOL)

    alpha = zeros(finder.iterationMaximumCount)
    beta = zeros(finder.iterationMaximumCount)

    # Initialize vectors
    w = zeros(n)
    v = zeros(n)
    wTmp = zeros(n)

    randomize!(w)
    wNorm = sqrt(dot(w, w))
    w ./= wNorm
    fill!(v, 0.0)
    fill!(wTmp, 0.0)

    lanczosMin = 0.0
    lanczosMax = 0.0

    minDiffError = 1.0e10
    maxDiffError = 1.0e10
    rateFactorMax = 9.0
    rateFactorMin = 9.0
    rateEigMax = 1.0
    rateEigMin = 1.0

    eigMaxOld = 0.0
    eigMinOld = 0.0
    diffMaxA = 0.0
    diffMinA = 0.0
    diffMaxB = 0.0
    diffMinB = 0.0

    diffCompareFlag = false
    rateCompareFlag = false
    exitFlag = false

    k = 0

    if finder.verboseFlag
        println("RayleighChebyshev spectral bounds estimation using standard Lanczos")
        println("      Max_Evalue   Est. Error     Rate        Min_Evalue   Est. Error       Rate")
    end

    while k < finder.iterationMaximumCount && !exitFlag
        # Standard Lanczos procedure
        if k != 0
            if abs(beta[k]) > 1.0e-14
                copyto!(wTmp, w)
                @. w = v / beta[k]
                @. v = -beta[k] * wTmp
            end
        end

        copyto!(wTmp, w)
        apply_op!(wTmp)
        @. v += wTmp

        alphaK = dot(w, v)
        alpha[k+1] = real(alphaK)

        @. v += -alpha[k+1] * w

        beta[k+1] = sqrt(abs(dot(v, v)))
        k += 1

        # Every 5 steps, compute extremal eigenvalues and check convergence
        if k % 5 == 0
            D = alpha[1:k]
            E = beta[1:k-1]

            lanczosMin, lanczosMax = get_sym_tridiag_extremal_eigenvalues(D, E)

            if !diffCompareFlag
                eigMaxOld = lanczosMax
                eigMinOld = lanczosMin
                diffCompareFlag = true
            else
                relErrFactor = lanczos_get_rel_error_factor(lanczosMax, tol)
                maxDiffError = abs(lanczosMax - eigMaxOld) / relErrFactor

                relErrFactor = lanczos_get_rel_error_factor(lanczosMin, tol)
                minDiffError = abs(lanczosMin - eigMinOld) / relErrFactor

                if !rateCompareFlag
                    diffMaxA = abs(lanczosMax - eigMaxOld)
                    diffMinA = abs(lanczosMin - eigMinOld)
                    rateCompareFlag = true
                else
                    if maxDiffError > 1.0e-09
                        diffMaxB = abs(lanczosMax - eigMaxOld)
                        rateEigMax = diffMaxB / diffMaxA
                    else
                        rateEigMax = 0.95
                    end

                    if minDiffError > 1.0e-09
                        diffMinB = abs(lanczosMin - eigMinOld)
                        rateEigMin = diffMinB / diffMinA
                    else
                        rateEigMin = 0.95
                    end

                    rateFactorMax = 9.0
                    rateFactorMin = 9.0
                    if rateEigMax < 0.90
                        rateFactorMax = rateEigMax / (1.0 - rateEigMax)
                    end
                    if rateEigMin < 0.90
                        rateFactorMin = rateEigMin / (1.0 - rateEigMin)
                    end

                    diffMaxA = diffMaxB
                    diffMinA = diffMinB
                end

                eigMaxOld = lanczosMax
                eigMinOld = lanczosMin

                minDiffError *= rateFactorMin
                maxDiffError *= rateFactorMax
            end

            if finder.verboseFlag
                @printf("%4d %10.6e %10.6e %10.6e %10.6e %10.6e %10.6e\n",
                    k, lanczosMax, maxDiffError, rateEigMax,
                    lanczosMin, minDiffError, rateEigMin)
            end

            # Check exit conditions
            if finder.maxEigFlag && finder.minEigFlag
                if minDiffError < tol && maxDiffError < tol
                    exitFlag = true
                end
            elseif finder.maxEigFlag
                if maxDiffError < tol
                    exitFlag = true
                end
            elseif finder.minEigFlag
                if minDiffError < tol
                    exitFlag = true
                end
            end
        end
    end

    finder.iterCount = k

    # Ensure ordering
    if lanczosMin > lanczosMax
        lanczosMin, lanczosMax = lanczosMax, lanczosMin
    end

    return lanczosMin, lanczosMax
end
