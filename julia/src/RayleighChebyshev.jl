#
# RayleighChebyshev.jl
#
# Julia implementation of the Rayleigh-Chebyshev procedure for computing
# the lowest eigenvalues and eigenvectors of large sparse symmetric
# (or Hermitian) matrices.
#
# Reference:
#   Christopher R. Anderson, "A Rayleigh-Chebyshev procedure for finding
#   the smallest eigenvalues and associated eigenvectors of large sparse
#   Hermitian matrices" Journal of Computational Physics,
#   Volume 229 Issue 19, September, 2010.
#
# Original C++ code by Chris Anderson (2005-2023)
# Julia port preserving the algorithm and structure.
#
# Copyright 2005-2023 Chris Anderson (original C++)
# Licensed under LGPL v3+
#

"""
    RayleighChebyshevSolver

Main solver struct that holds configuration parameters for
the Rayleigh-Chebyshev eigenvalue procedure.

The operator is specified as a function `apply_op!(v)` that
applies the operator in-place to vector `v`.
"""
module RayleighChebyshevModule

using LinearAlgebra
using Printf
using Random

include("LanczosCpoly.jl")
include("LanczosCpolyOperator.jl")
include("JacobiDiagonalizer.jl")
include("LanczosMaxMinFinder.jl")

export RayleighChebyshevSolver, get_min_eigensystem, get_min_eigensystem!

# Default constants
const RC_DEFAULT_MAX_MIN_TOL = 1.0e-06
const RC_JACOBI_TOL = 1.0e-12
const RC_DEFAULT_MAX_INNER_LOOP_COUNT = 10000
const RC_DEFAULT_POLY_DEGREE_MAX = 200
const RC_DEFAULT_FILTER_REPETITION_COUNT = 1
const RC_SMALL_TOL = 1.0e-11

@enum StopCondition begin
    COMBINATION
    EIGENVALUE_ONLY
    RESIDUAL_ONLY
end

"""
    RayleighChebyshevSolver

Configurable solver for computing the smallest eigenvalues
and associated eigenvectors of a symmetric linear operator.

# Fields
- `verbose`: print convergence information
- `eigDiagnostics`: print diagnostic information
- `stopCondition`: convergence criterion type
- `maxInnerLoopCount`: maximum iterations per subspace
- `maxMinTol`: tolerance for spectral bounds estimation
- `minIntervalPolyDegreeMax`: maximum polynomial filter degree
- `filterRepetitionCount`: times to apply the filter polynomial
"""
mutable struct RayleighChebyshevSolver
    verbose::Bool
    verboseSubspace::Bool
    eigDiagnostics::Bool
    stopCondition::StopCondition
    maxInnerLoopCount::Int
    maxMinTol::Float64
    minIntervalPolyDegreeMax::Int
    filterRepetitionCount::Int
    nonRandomStart::Bool
    fixedIterationCount::Int
    minEigValueEst::Float64
    maxEigValueEst::Float64
    guardValue::Float64
end

function RayleighChebyshevSolver(;
        verbose::Bool=false,
        verboseSubspace::Bool=false,
        eigDiagnostics::Bool=false,
        stopCondition::StopCondition=COMBINATION,
        maxInnerLoopCount::Int=RC_DEFAULT_MAX_INNER_LOOP_COUNT,
        maxMinTol::Float64=RC_DEFAULT_MAX_MIN_TOL,
        minIntervalPolyDegreeMax::Int=RC_DEFAULT_POLY_DEGREE_MAX,
        filterRepetitionCount::Int=RC_DEFAULT_FILTER_REPETITION_COUNT)
    RayleighChebyshevSolver(
        verbose, verboseSubspace, eigDiagnostics, stopCondition,
        maxInnerLoopCount, maxMinTol, minIntervalPolyDegreeMax,
        filterRepetitionCount, false, 0, 0.0, 0.0, 0.0)
end

function get_rel_error_factor(val::Float64, tol::Float64)
    if abs(val) * tol > RC_SMALL_TOL
        return abs(val)
    else
        return RC_SMALL_TOL / tol
    end
end

"""
    orthogonalize!(V)

Orthonormalize the columns of matrix `V` using Modified Gram-Schmidt.
"""
function orthogonalize!(V::Matrix{Float64})
    n, m = size(V)
    for k in 1:m
        rkk = sqrt(abs(dot(V[:, k], V[:, k])))
        V[:, k] ./= rkk
        for j in (k+1):m
            rkj = dot(V[:, j], V[:, k])
            V[:, j] .-= rkj .* V[:, k]
        end
    end
end

"""
    orthogonalize_a_to_b!(A, B)

Project columns of `A` to be orthogonal to columns of `B`,
then normalize the columns of `A`.
"""
function orthogonalize_a_to_b!(A::Matrix{Float64}, B::Matrix{Float64})
    if size(B, 2) == 0
        return
    end
    nA = size(A, 2)
    nB = size(B, 2)
    for j in 1:nB
        for k in 1:nA
            rkj = dot(A[:, k], B[:, j])
            A[:, k] .-= rkj .* B[:, j]
        end
    end
    for k in 1:nA
        rkk = sqrt(abs(dot(A[:, k], A[:, k])))
        A[:, k] ./= rkk
    end
end

"""
    orthogonality_check(V) -> Float64

Return the maximum orthogonality error in the columns of V.
"""
function orthogonality_check(V::Matrix{Float64})
    m = size(V, 2)
    orthoErrorMax = 0.0
    for i in 1:m
        for j in 1:m
            val = abs(dot(V[:, i], V[:, j]))
            if i != j
                orthoErrorMax = max(orthoErrorMax, val)
            else
                orthoErrorMax = max(orthoErrorMax, abs(val - 1.0))
            end
        end
    end
    return orthoErrorMax
end

"""
    form_vtav!(V, apply_op!, VtAV)

Form the projection VtAV = V' * A * V where A is applied via `apply_op!`.
Only the upper triangle is formed; the lower is obtained by symmetry.
"""
function form_vtav!(V::Matrix{Float64}, apply_op!, VtAV::Matrix{Float64})
    m = size(V, 2)
    temp = similar(V[:, 1])
    for i in 1:m
        copyto!(temp, V[:, i])
        apply_op!(temp)
        for j in i:m
            VtAV[j, i] = dot(V[:, j], temp)
            VtAV[i, j] = VtAV[j, i]
        end
    end
end

"""
    create_eigenvectors_and_residuals!(VtAVeigVector, V, VtAVeigValue,
        residualCheckCount, apply_op!)

Transform subspace vectors V using the eigenvectors of the projected
system, and compute residuals for the first `residualCheckCount` vectors.

Returns the residuals vector.
"""
function create_eigenvectors_and_residuals!(VtAVeigVector::Matrix{Float64},
        V::Matrix{Float64}, VtAVeigValue::Vector{Float64},
        residualCheckCount::Int, apply_op!)

    n, subspaceSize = size(V)
    Vtmp = zeros(n, subspaceSize)

    # Form new eigenvector approximations
    for k in 1:subspaceSize
        Vtmp[:, k] .= VtAVeigVector[1, k] .* V[:, 1]
        for i in 2:subspaceSize
            Vtmp[:, k] .+= VtAVeigVector[i, k] .* V[:, i]
        end
        rkk = sqrt(abs(dot(Vtmp[:, k], Vtmp[:, k])))
        Vtmp[:, k] ./= rkk
    end

    # Copy back
    copyto!(V, Vtmp)

    # Compute residuals: ||A*v_k - lambda_k * v_k||
    residuals = zeros(residualCheckCount)
    for k in 1:residualCheckCount
        temp = copy(V[:, k])
        apply_op!(temp)
        temp .-= VtAVeigValue[k] .* V[:, k]
        residuals[k] = sqrt(dot(temp, temp))
    end

    return residuals
end

"""
    get_min_eigensystem(eigCount, subspaceTol, subspaceIncrementSize, bufferSize,
        vectorDimension, apply_op!, rng) -> (eigValues, eigVectors)

Compute the `eigCount` smallest eigenvalues and corresponding eigenvectors
of a symmetric linear operator.

# Arguments
- `eigCount`: number of desired eigenvalues
- `subspaceTol`: convergence tolerance
- `subspaceIncrementSize`: number of eigenvalues evaluated per subspace
- `bufferSize`: extra buffer vectors for improved performance
- `vectorDimension`: dimension of the vector space
- `apply_op!`: function that applies the operator in-place to a vector
- `rng`: random number generator (default: `Random.default_rng()`)

# Keyword Arguments
- `solver`: `RayleighChebyshevSolver` configuration
- `startVectors`: optional matrix of starting vectors

# Returns
- `(eigValues::Vector{Float64}, eigVectors::Matrix{Float64})` where
  eigVectors has eigenvectors as columns.
"""
function get_min_eigensystem(eigCount::Int, subspaceTol::Float64,
        subspaceIncrementSize::Int, bufferSize::Int,
        vectorDimension::Int, apply_op!;
        solver::RayleighChebyshevSolver=RayleighChebyshevSolver(),
        rng::AbstractRNG=Random.default_rng(),
        startVectors::Union{Nothing, Matrix{Float64}}=nothing)

    # Estimate spectral bounds
    lanczos = LanczosMaxMinFinder(maxIter=solver.maxInnerLoopCount)
    if solver.verbose
        set_verbose!(lanczos)
    end
    set_max_eig_stop_condition!(lanczos)

    randomize! = v -> (randn!(rng, v); nothing)

    minEigValue, maxEigValue = get_min_max_eigenvalues!(
        lanczos, vectorDimension, apply_op!, randomize!)

    if solver.verbose
        @printf("\nEstMinimum_Eigenvalue : %15.10g\nEstMaximum_Eigenvalue : %15.10g\n\n",
            minEigValue, maxEigValue)
    end

    solver.minEigValueEst = minEigValue
    solver.maxEigValueEst = maxEigValue

    # Increase maxEigValue slightly for safety
    if abs(maxEigValue - minEigValue) > 1.0e-12
        maxEigValue += 0.001 * abs(maxEigValue - minEigValue)
    end

    return get_min_eigensystem_base(eigCount, minEigValue, maxEigValue,
        subspaceTol, subspaceIncrementSize, bufferSize, eigCount,
        vectorDimension, apply_op!, randomize!;
        solver=solver, startVectors=startVectors)
end

"""
    get_min_eigensystem_base(...)

Core Rayleigh-Chebyshev iteration. Internal function.
"""
function get_min_eigensystem_base(eigCount::Int,
        minEigValue::Float64, maxEigValue::Float64,
        subspaceTol::Float64, subspaceIncrementSize::Int, bufferSize::Int,
        maxEigensystemDim::Int, vectorDimension::Int,
        apply_op!, randomize!;
        solver::RayleighChebyshevSolver=RayleighChebyshevSolver(),
        startVectors::Union{Nothing, Matrix{Float64}}=nothing)

    # Ensure tolerance is not too small
    if subspaceTol < RC_SMALL_TOL
        subspaceTol = RC_SMALL_TOL
    end

    subspaceSize = subspaceIncrementSize + bufferSize

    # Adjust sizes if subspaceSize > vectorDimension
    if subspaceSize > vectorDimension
        if subspaceIncrementSize < vectorDimension
            bufferSize = vectorDimension - subspaceIncrementSize
            subspaceSize = vectorDimension
        else
            subspaceSize = vectorDimension
            subspaceIncrementSize = vectorDimension
            bufferSize = 0
        end
        maxEigensystemDim = vectorDimension
    end

    # Initialize working subspace
    n = vectorDimension
    vArray = zeros(n, subspaceSize)

    if startVectors !== nothing && solver.nonRandomStart
        nStart = min(size(startVectors, 2), subspaceSize)
        vArray[:, 1:nStart] .= startVectors[:, 1:nStart]
        for k in (nStart+1):subspaceSize
            randomize!(view(vArray, :, k))
        end
    else
        for k in 1:subspaceSize
            randomize!(view(vArray, :, k))
        end
    end

    # Eigenvectors found so far
    eigVectors = zeros(n, 0)
    eigValues = Float64[]
    eigVecResiduals = Float64[]

    oldEigs = zeros(subspaceSize)
    eigDiffs = ones(subspaceSize)
    oldEigDiffs = ones(subspaceSize)

    lambdaStar = maxEigValue
    foundSize = 0

    completedBasisFlag = false

    # Initialize filter polynomial
    cPoly = LanczosCpoly()

    # Quick return if subspaceSize >= vectorDimension
    if vectorDimension == subspaceSize
        maxOrthoCheck = 10
        orthoCheckCount = 1
        orthogonalize!(vArray)
        while orthogonality_check(vArray) > 1.0e-12 && orthoCheckCount <= maxOrthoCheck
            orthoCheckCount += 1
            orthogonalize!(vArray)
        end
        if orthoCheckCount > maxOrthoCheck
            error("Unable to create basis for complete vector space.")
        end

        VtAV = zeros(subspaceSize, subspaceSize)
        form_vtav!(vArray, apply_op!, VtAV)
        VtAVeigValue, VtAVeigVector = jacobi_eigen!(copy(VtAV), sort_increasing=true)
        residuals = create_eigenvectors_and_residuals!(
            VtAVeigVector, vArray, VtAVeigValue, subspaceSize, apply_op!)
        return VtAVeigValue, vArray
    end

    # Create CpolyOperator wrapping a simple function-based operator
    funcOp = FunctionOperator(apply_op!)
    cOp = LanczosCpolyOperator(funcOp)

    # Main loop
    maxInnerLoopCount = solver.maxInnerLoopCount
    if solver.fixedIterationCount > 0
        maxInnerLoopCount = solver.fixedIterationCount
    end

    exitFlag = false
    applyCountCumulative = 0

    if solver.verbose
        println("\nRayleighChebyshev eigensystem computation\n")
    end

    starDegree = 0
    starDegreeSave = 0
    starBoundSave = 0.0
    starBound = 0.0

    while !exitFlag
        # Initialize old eigenvalue array using buffer values
        for k in (bufferSize+1):subspaceSize
            oldEigs[k] = oldEigs[max(1, bufferSize)]
        end

        # Randomize buffer vectors after first increment
        if applyCountCumulative > 0
            for k in (bufferSize+1):subspaceSize
                randomize!(view(vArray, :, k))
            end
        end

        # Orthogonalize twice initially
        orthogonalize!(vArray)
        orthogonalize!(vArray)

        lambdaStar = maxEigValue
        eigDiffRatio = 1.0
        innerLoopCount = 0
        starDegreeSave = 0
        starBoundSave = 0.0

        stopCheckValue = subspaceTol + 1.0e10

        applyCount = 0
        residualHistory = Float64[]

        maxGap = 0.0
        maxResidual = 0.0
        maxEigDiff = 0.0

        oscillationCount = 0

        # These variables need to be accessible after the inner loop
        VtAVeigValue = Float64[]
        subspaceResiduals = Float64[]
        currentSubspaceSize = size(vArray, 2)

        while stopCheckValue > subspaceTol && innerLoopCount < maxInnerLoopCount

            # Compute filter polynomial parameters
            shift = -minEigValue
            starDegreeSave_local = starDegree
            starBoundSave_local = starBound
            starDegree = 0

            # Check for identity or multiplicity
            relErrFactor = get_rel_error_factor(minEigValue, subspaceTol)
            eigDiff = abs(minEigValue - lambdaStar) / relErrFactor
            eMin = eigDiff

            relErrFactor = get_rel_error_factor(maxEigValue, subspaceTol)
            eMax = abs(maxEigValue - lambdaStar) / relErrFactor

            if eMin < subspaceTol && eMax < subspaceTol
                # Identity matrix
                starDegree = 1
                starBound = maxEigValue
            elseif !(maxEigDiff > subspaceTol) && innerLoopCount > 3 && eigDiffRatio < 0.2
                # Multiplicity > subspace dimension
                starDegree = starDegreeSave_local
                starBound = starBoundSave_local
            end

            if starDegree == 0
                starDegree, starBound = get_star_degree_and_spectral_radius!(
                    cPoly, shift, maxEigValue, lambdaStar,
                    solver.minIntervalPolyDegreeMax)
            end

            # Only allow increasing degrees
            if starDegree < starDegreeSave_local
                starDegree = starDegreeSave_local
                starBound = starBoundSave_local
            end

            starDegreeSave = starDegree
            starBoundSave = starBound

            # Apply filter polynomial to working subspace
            set_lanczos_cpoly_parameters!(cOp, starDegree,
                solver.filterRepetitionCount, starBound, shift)

            if !completedBasisFlag
                for k in 1:size(vArray, 2)
                    v = view(vArray, :, k)
                    apply!(cOp, v)
                end
            end

            applyCount += 1

            # Orthogonalize to found eigenvectors then among themselves
            if foundSize > 0
                orthogonalize_a_to_b!(vArray, eigVectors)
            end
            orthogonalize!(vArray)

            # Form projection of operator onto working subspace
            currentSubspaceSize = size(vArray, 2)
            VtAV = zeros(currentSubspaceSize, currentSubspaceSize)
            form_vtav!(vArray, apply_op!, VtAV)

            # Compute eigenvalues of VtAV
            VtAVeigValue, VtAVeigVector = jacobi_eigen!(copy(VtAV), sort_increasing=true)

            # Compute eigenvectors and residuals
            residualCheckCount = if foundSize + currentSubspaceSize < vectorDimension
                min(subspaceIncrementSize, currentSubspaceSize)
            else
                currentSubspaceSize
            end

            subspaceResiduals = create_eigenvectors_and_residuals!(
                VtAVeigVector, vArray, VtAVeigValue,
                residualCheckCount, apply_op!)

            maxResidual = 0.0
            for k in 1:length(subspaceResiduals)
                relErrFactor = get_rel_error_factor(VtAVeigValue[k], subspaceTol)
                maxResidual = max(maxResidual, subspaceResiduals[k] / relErrFactor)
            end

            push!(residualHistory, maxResidual)

            # Verbose subspace output
            if solver.verboseSubspace
                println("XXXX Subspace Eigs XXXX")
                for i in 1:currentSubspaceSize
                    @printf("%3d : %+10.5e\n", i, VtAVeigValue[i])
                end
                @printf("Shift      : %10.5e MaxEigValue : %10.5e\n", shift, maxEigValue)
                @printf("LambdaStar : %10.5e StarBound   : %10.5e StarDegree : %3d\n",
                    lambdaStar, starBound, starDegree)
                println("XXXXXXXXXXXXXXXXXXXXXXX")
            end

            # Determine eigenvalue convergence
            eigSubspaceCheckSize = subspaceIncrementSize

            for i in 1:min(eigSubspaceCheckSize, currentSubspaceSize)
                oldEigDiffs[i] = eigDiffs[i]
            end

            maxEigDiff = 0.0
            for i in 1:min(eigSubspaceCheckSize, currentSubspaceSize)
                ed = abs(VtAVeigValue[i] - oldEigs[i])
                relErrFactor = get_rel_error_factor(oldEigs[i], subspaceTol)
                ed = ed / relErrFactor
                eigDiffs[i] = ed
                maxEigDiff = max(maxEigDiff, ed)
            end

            for i in 1:min(currentSubspaceSize, length(oldEigs))
                oldEigs[i] = VtAVeigValue[i]
            end

            # Compute convergence rate estimate
            diffCount = 0
            eigDiffRatio = 0.0
            if maxEigDiff > subspaceTol
                for i in 1:min(eigSubspaceCheckSize, currentSubspaceSize)
                    if abs(oldEigDiffs[i]) > subspaceTol / 10.0
                        eigDiffRatio += abs(eigDiffs[i] / oldEigDiffs[i])
                        diffCount += 1
                    end
                end
                if diffCount > 0
                    eigDiffRatio /= diffCount
                else
                    eigDiffRatio = 1.0
                end
            end

            spectralRange = abs(maxEigValue - minEigValue)
            maxGap = 0.0
            for i in 2:min(eigSubspaceCheckSize, currentSubspaceSize)
                maxGap = max(maxGap, abs(VtAVeigValue[i] - VtAVeigValue[i-1]) / spectralRange)
            end

            if solver.verbose
                @printf("%-5d : Degree %-3d  Residual Max: %-10.5g  Eig Diff Max: %-10.5g  Eig Conv Factor: %-10.5g Max Gap %-10.5g\n",
                    innerLoopCount, starDegree, maxResidual, maxEigDiff, eigDiffRatio, maxGap)
            end

            # Determine stop check value
            if solver.stopCondition == RESIDUAL_ONLY
                stopCheckValue = maxResidual
            elseif solver.stopCondition == EIGENVALUE_ONLY
                stopCheckValue = maxEigDiff
            else  # COMBINATION
                stopCheckValue = maxEigDiff
                if maxResidual > sqrt(subspaceTol)
                    stopCheckValue = maxResidual
                end
            end

            if subspaceIncrementSize == 0
                stopCheckValue = 0.0
            end

            # Check for oscillatory residuals
            if solver.stopCondition == RESIDUAL_ONLY && maxResidual < sqrt(subspaceTol)
                rIndex = length(residualHistory)
                if rIndex > 3
                    r2dA = (residualHistory[rIndex-3] - 2.0 * residualHistory[rIndex-2] +
                            residualHistory[rIndex-1]) / abs(maxResidual)
                    r2dB = (residualHistory[rIndex-2] - 2.0 * residualHistory[rIndex-1] +
                            residualHistory[rIndex]) / abs(maxResidual)
                    if r2dA * r2dB < 0.0
                        oscillationCount += 1
                        if oscillationCount > 5
                            stopCheckValue = 0.0
                            if solver.verbose
                                println("Warning: Oscillatory residuals observed.")
                            end
                        end
                    end
                end
            end

            # Update polynomial parameters
            lambdaStar = VtAVeigValue[currentSubspaceSize]
            minEigValue = min(minEigValue, VtAVeigValue[1])

            innerLoopCount += 1
        end

        applyCountCumulative += applyCount

        if solver.verbose && innerLoopCount >= maxInnerLoopCount
            @printf("Warning: Maximal number of iterations taken before tolerance reached\n")
            @printf("Iterations taken    : %d\n", innerLoopCount)
            @printf("Eig Diff Max        : %-10.5g\n", maxEigDiff)
            @printf("Residual Max        : %-10.5g\n", maxResidual)
            @printf("Requested Tolerance : %-10.5g\n", subspaceTol)
        end

        # Capture found eigenpairs
        currentSubspaceSize = size(vArray, 2)
        checkIndexCount = if foundSize + currentSubspaceSize < vectorDimension
            min(subspaceIncrementSize, currentSubspaceSize)
        else
            currentSubspaceSize
        end

        foundCount = 0
        for i in 1:checkIndexCount
            vtvEig = VtAVeigValue[i]
            relErrFactor = get_rel_error_factor(maxEigValue, subspaceTol)
            vtvEigCheck = (vtvEig - maxEigValue) / relErrFactor
            if vtvEigCheck < subspaceTol
                foundCount += 1
            end
        end

        if foundCount + foundSize >= maxEigensystemDim
            foundCount = maxEigensystemDim - foundSize
            exitFlag = true
        end

        if foundCount + foundSize >= vectorDimension
            foundCount = vectorDimension - foundSize
            exitFlag = true
        end

        if foundCount > 0
            newEigVectors = vArray[:, 1:foundCount]
            newEigValues = VtAVeigValue[1:foundCount]

            eigVectors = hcat(eigVectors, newEigVectors)
            append!(eigValues, newEigValues)
            append!(eigVecResiduals, subspaceResiduals[1:foundCount])

            foundSize += foundCount

            if solver.verbose
                @printf("\nFound Count: %3d Largest Eig Found: %-20.15g Lambda Bound: %-20.15g\n",
                    foundSize, eigValues[end], maxEigValue)
            end
        end

        # Shuffle remaining vectors to head of vArray
        if !exitFlag
            if foundCount < currentSubspaceSize
                remaining = currentSubspaceSize - foundCount
                vArray[:, 1:remaining] .= vArray[:, (foundCount+1):currentSubspaceSize]
            end
        end

        # Check guard eigenvalue
        vtvEig = if bufferSize > 0 && (currentSubspaceSize - bufferSize) >= 1
            VtAVeigValue[currentSubspaceSize - bufferSize + 1]
        else
            maxEigValue
        end

        solver.guardValue = vtvEig
        if vtvEig > maxEigValue
            exitFlag = true
        end

        # Update minEigValue to largest found eigenvalue
        if foundSize > 0
            minEigValue = eigValues[foundSize]
        end

        # Reset polynomial degree
        starDegree = 1
        starBound = maxEigValue

        # Check for exceeding vector dimension
        if !exitFlag && (foundSize + subspaceSize) >= vectorDimension
            if foundSize + subspaceIncrementSize >= vectorDimension
                bufferSize = 0
                subspaceIncrementSize = vectorDimension - foundSize
                subspaceSize = subspaceIncrementSize
                completedBasisFlag = true
                vArray = zeros(n, subspaceSize)
                for k in 1:subspaceSize
                    randomize!(view(vArray, :, k))
                end
            else
                bufferSize = vectorDimension - (foundSize + subspaceIncrementSize)
                subspaceSize = subspaceIncrementSize + bufferSize
                vArray = vArray[:, 1:subspaceSize]
            end

            oldEigs = zeros(subspaceSize)
            eigDiffs = ones(subspaceSize)
            oldEigDiffs = ones(subspaceSize)
        end
    end

    # Validate monotonically increasing eigenvalues
    nonMonotone = false
    for i in 1:(foundSize-1)
        if eigValues[i] > eigValues[i+1]
            nonMonotone = true
            break
        end
    end

    if nonMonotone
        VtAV = zeros(foundSize, foundSize)
        form_vtav!(eigVectors, apply_op!, VtAV)
        VtAVeigValue, VtAVeigVector = jacobi_eigen!(copy(VtAV), sort_increasing=true)
        eigVecResiduals = create_eigenvectors_and_residuals!(
            VtAVeigVector, eigVectors, VtAVeigValue, foundSize, apply_op!)
        eigValues = VtAVeigValue
    end

    if solver.verbose
        @printf("\nTotal Found Count: %3d Largest Eig Found: %-20.15g Lambda Bound: %-20.15g\n",
            foundSize, eigValues[foundSize], maxEigValue)
    end

    if solver.eigDiagnostics
        @printf("\nXXXX RayleighChebyshev Diagnostics XXXXX\n")
        @printf("Total_Iterations : %d\n", applyCountCumulative)
    end

    return eigValues, eigVectors
end

"""
    FunctionOperator

Simple wrapper that turns a function `f!(v)` into an operator
with an `apply!` method.
"""
struct FunctionOperator{F}
    f::F
end

function apply!(op::FunctionOperator, v)
    op.f(v)
    return v
end

end # module
