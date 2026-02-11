#
# LanczosCpolyOperator.jl
#
# Julia implementation of the Lanczos C polynomial operator.
# The apply! function applies the Lanczos C polynomial of a
# linear operator to a vector.
#
# Original C++ code by Chris Anderson (2005)
# Julia port preserving the algorithm and structure.
#
# Copyright 2009-2023 Chris Anderson (original C++)
# Licensed under LGPL v3+
#

"""
    LanczosCpolyOperator{OpType}

Wraps a linear operator and applies the Lanczos C polynomial
filter to vectors. The polynomial parameters are set via
`set_lanczos_cpoly_parameters!`.

`OpType` must support `apply!(op, v)` which applies the operator
in-place to vector `v`.
"""
mutable struct LanczosCpolyOperator{OpType}
    lanczosCpoly::LanczosCpoly
    op::Union{OpType, Nothing}
end

function LanczosCpolyOperator{OpType}() where OpType
    LanczosCpolyOperator{OpType}(LanczosCpoly(), nothing)
end

function LanczosCpolyOperator(op::OpType) where OpType
    LanczosCpolyOperator{OpType}(LanczosCpoly(), op)
end

function initialize!(cop::LanczosCpolyOperator, op)
    initialize!(cop.lanczosCpoly)
    cop.op = op
    return cop
end

function set_lanczos_cpoly_parameters!(cop::LanczosCpolyOperator,
        polyDegree::Int, repetitionFactor::Int,
        lambdaMax::Float64, shift::Float64)
    if cop.op === nothing
        error("LanczosCpolyOperator: setting parameters before associating an operator")
    end
    initialize!(cop.lanczosCpoly, polyDegree, repetitionFactor, lambdaMax, shift)
end

"""
    apply!(cop::LanczosCpolyOperator, v::AbstractVector)

Apply the Lanczos C polynomial of the operator to vector `v` in-place.

If A is the operator, this computes v <- Pm(A')^r * v where
A' = (A + sigma*I) / rhoB is the scaled/shifted operator,
m is the polynomial degree, and r is the repetition factor.
"""
function apply!(cop::LanczosCpolyOperator, v::AbstractVector{T}) where T
    cp = cop.lanczosCpoly
    UpperXStar = cp.UpperXStar
    shift = cp.shift
    lambdaMax = cp.lambdaMax
    polyDegree = cp.polyDegree
    repetitionFactor = cp.repetitionFactor

    starFactor = UpperXStar
    rhoB = lambdaMax / starFactor + shift / starFactor
    gamma1 = -2.0 / (rhoB - 2.0 * shift)
    gamma2 = 2.0 - (4.0 * shift) / rhoB

    n = length(v)
    vnm1 = similar(v)
    vnm2 = similar(v)
    vn = similar(v)

    for rep in 1:repetitionFactor
        # Initialization of recurrence
        # vnm2 = v
        copyto!(vnm2, v)

        # vnm1 = v; Op.apply(vnm1); vnm1 = gamma2*(gamma1*vnm1 + vnm2)
        copyto!(vnm1, v)
        apply!(cop.op, vnm1)
        @. vnm1 = gamma2 * (gamma1 * vnm1 + vnm2)

        # General recurrence
        for k in 2:polyDegree
            # vn = vnm1; Op.apply(vn); vn = gamma2*(gamma1*vn + vnm1) - vnm2
            copyto!(vn, vnm1)
            apply!(cop.op, vn)
            @. vn = gamma2 * (gamma1 * vn + vnm1) - vnm2

            # Swap: vnm2 <- vnm1, vnm1 <- vn
            vnm2, vnm1, vn = vnm1, vn, vnm2
        end

        # vnm1 *= 1/(polyDegree+1); v = vnm1
        scale = 1.0 / (polyDegree + 1)
        @. v = scale * vnm1
    end

    return v
end
