#
# LanczosCpoly.jl
#
# Julia implementation of scaled Lanczos "C" polynomials
# (Chebyshev polynomials of the second kind).
#
# Ref: "Applied Analysis" by C. Lanczos
# Discussion starting Chap. III, Sect. 7.
#
# Original C++ code by Chris Anderson (2005)
# Julia port preserving the algorithm and structure.
#
# Copyright 2005-2015 Chris Anderson (original C++)
# Licensed under LGPL v3+
#

"""
    LanczosCpoly

Stores parameters for scaled Lanczos C polynomials used as filter
polynomials in the Rayleigh-Chebyshev eigenvalue procedure.

The polynomial Pm(x) is the Chebyshev polynomial of the second kind
of degree m, evaluated with a transformation that maps eigenvalues
so that the smallest eigenvalues are amplified while the largest
are suppressed.
"""
mutable struct LanczosCpoly
    polyDegree::Int
    repetitionFactor::Int
    lambdaMax::Float64
    shift::Float64
    XStar::Float64
    UpperXStar::Float64
end

function LanczosCpoly()
    LanczosCpoly(0, 0, 0.0, 0.0, 0.0, 1.0)
end

function LanczosCpoly(polyDegree::Int, repetitionFactor::Int,
                      lambdaMax::Float64, shift::Float64)
    cp = LanczosCpoly(polyDegree, repetitionFactor, lambdaMax, shift, 0.0, 1.0)
    cp.XStar = get_xstar(cp)
    cp.UpperXStar = get_upper_xstar(cp)
    return cp
end

function initialize!(cp::LanczosCpoly)
    cp.polyDegree = 0
    cp.repetitionFactor = 0
    cp.lambdaMax = 0.0
    cp.shift = 0.0
    cp.XStar = 0.0
    cp.UpperXStar = 1.0
    return cp
end

function initialize!(cp::LanczosCpoly, polyDegree::Int, repetitionFactor::Int,
                     lambdaMax::Float64, shift::Float64)
    cp.polyDegree = polyDegree
    cp.repetitionFactor = repetitionFactor
    cp.lambdaMax = lambdaMax
    cp.shift = shift
    cp.XStar = get_xstar(cp)
    cp.UpperXStar = get_upper_xstar(cp)
    return cp
end

function set_shift!(cp::LanczosCpoly, shift::Float64)
    cp.shift = shift
end

function set_poly_degree!(cp::LanczosCpoly, polyDegree::Int)
    cp.polyDegree = polyDegree
    cp.XStar = get_xstar(cp)
    cp.UpperXStar = get_upper_xstar(cp)
end

function set_repetition_factor!(cp::LanczosCpoly, repetitionFactor::Int)
    cp.repetitionFactor = repetitionFactor
end

"""
    apply(cp::LanczosCpoly, lambda) -> Float64

Evaluate the filter polynomial at `lambda`. Returns Pm(lambda')^repetitionFactor
where lambda' = (lambda + shift) / rhoB.
"""
function apply(cp::LanczosCpoly, lambda::Float64)
    starFactor = cp.UpperXStar
    rhoB = cp.lambdaMax / starFactor + cp.shift / starFactor
    return evaluate_pm(cp, (lambda + cp.shift) / rhoB) ^ cp.repetitionFactor
end

"""
    evaluate_pm(cp::LanczosCpoly, x) -> Float64

Evaluate the Lanczos C polynomial Pm(x) using the three-term recurrence:
  C = 2 - 4x
  b_0 = 1
  b_1 = C * b_0
  b_k = C * b_{k-1} - b_{k-2}  for k >= 2
  Pm(x) = b_m / (m+1)
"""
function evaluate_pm(cp::LanczosCpoly, x::Float64)
    m = cp.polyDegree
    if m == 0
        return 1.0
    end
    if m == 1
        return 1.0 - 2.0 * x
    end

    # Initialization of recurrence
    xnm2 = 1.0
    xtmp = xnm2
    xtmp *= x
    xtmp *= -2.0
    xtmp += xnm2
    xtmp *= 2.0
    xnm1 = xtmp

    # General recurrence
    for k in 2:m
        xtmp = xnm1
        xtmp *= x
        xtmp *= -2.0
        xtmp += xnm1
        xtmp *= 2.0

        xnm2 *= -1.0
        xtmp += xnm2

        xnm2 = xnm1
        xnm1 = xtmp
    end

    xnm1 *= (1.0 / (m + 1))
    return xnm1
end

"""
    get_xstar(cp::LanczosCpoly) -> Float64

Compute X*, the critical point of Pm below which Pm is strictly
monotone decreasing.
"""
function get_xstar(cp::LanczosCpoly)
    if cp.polyDegree == 0
        return 1.0
    end
    if cp.polyDegree == 1
        return 0.3
    end

    xp = get_pm_prime_first_root(cp)
    yp = evaluate_pm(cp, xp)
    return evaluate_inverse_pm(cp, -yp)
end

"""
    get_upper_xstar(cp::LanczosCpoly) -> Float64

Compute UpperX*, the second-largest root of Pm(x), used as the upper
boundary for the transformation.
"""
function get_upper_xstar(cp::LanczosCpoly)
    if cp.polyDegree == 0
        return 1.0
    end
    if cp.polyDegree == 1
        return 0.6
    end
    if cp.polyDegree == 2
        return (1.0 - get_xstar(cp) + 0.6) / 2.0
    end
    return get_pm_next_to_last_root(cp)
end

"""
    get_lambda_star(cp::LanczosCpoly) -> Float64

Compute lambda*, the eigenvalue dividing line: eigenvalues below lambda*
are amplified by the filter polynomial; those above are suppressed.
"""
function get_lambda_star(cp::LanczosCpoly)
    starFactor = cp.UpperXStar
    rhoB = cp.lambdaMax / starFactor + cp.shift / starFactor
    return rhoB * cp.XStar - cp.shift
end

function get_cpoly_inverse_range_lower_bound(cp::LanczosCpoly)
    return evaluate_pm(cp, cp.XStar) ^ cp.repetitionFactor
end

function get_cpoly_inverse_eigenvalue(cp::LanczosCpoly, eta::Float64)
    eta_local = eta ^ (1.0 / cp.repetitionFactor)
    eta_local = evaluate_inverse_pm(cp, eta_local)
    starFactor = cp.UpperXStar
    rhoB = cp.lambdaMax / starFactor + cp.shift / starFactor
    return rhoB * eta_local - cp.shift
end

function evaluate_polynomial(cp::LanczosCpoly, lambda::Float64)
    starFactor = cp.UpperXStar
    rhoB = cp.lambdaMax / starFactor + cp.shift / starFactor
    return evaluate_pm(cp, (lambda + cp.shift) / rhoB) ^ cp.repetitionFactor
end

function get_pm_next_to_last_root(cp::LanczosCpoly)
    m = Float64(cp.polyDegree)
    return (cos((2.0 / (m + 1.0)) * pi) + 1.0) * 0.5
end

function get_pm_prime_first_root(cp::LanczosCpoly)
    tol = 1.0e-12
    m = Float64(cp.polyDegree)

    xa = (4.49^2) / (4.0 * (m + 1)^2)
    fa = evaluate_pm_prime(cp, xa)
    xb = (4.49^2) / (4.0 * m * (m + 1))
    fb = evaluate_pm_prime(cp, xb)

    while abs(xa - xb) > tol
        diff = (fb - fa) / (xb - xa)
        xc = xb - evaluate_pm_prime(cp, xb) / diff
        xa = xb
        fa = fb
        xb = xc
        fb = evaluate_pm_prime(cp, xb)
    end
    return xb
end

function evaluate_pm_prime(cp::LanczosCpoly, x::Float64)
    m = Float64(cp.polyDegree)
    t1 = m + 1.0
    t2 = sqrt(x)
    t3 = asin(t2)
    t4 = t1 * t3
    t6 = 1.0 / t2
    t9 = sqrt(1.0 - x)
    t10 = 1.0 / t9
    t11 = sin(2.0 * t3)
    t18 = t11^2
    t25 = cos(2.0 * t4) * t6 * t10 / t11 -
          sin(2.0 * t4) / t1 / t18 * cos(2.0 * t3) * t6 * t10
    return t25
end

function evaluate_inverse_pm(cp::LanczosCpoly, y::Float64)
    tol = 1.0e-12
    m = Float64(cp.polyDegree)

    xa = 0.0; fa = 0.0
    xb = 0.0; fb = 0.0
    xc = 0.0

    if y < 0.0
        val = sin(0.5 * (pi / (m + 1)))
        return val * val
    end

    if y <= 5.0
        xa = 0.0
        fa = 1.0
        xb = sin(0.5 * (pi / (m + 1)))
        xb = xb^2
        fb = 0.0

        while abs(xa - xb) > tol
            diff = (fb - fa) / (xb - xa)
            xc = xb - (evaluate_pm(cp, xb) - y) / diff
            xa = xb
            fa = fb
            xb = xc
            fb = evaluate_pm(cp, xb)
        end
    end

    if y > 5.0
        xa = 0.0
        fa = 0.0
        xb = -4.0 / ((m + 1.0)^2)
        fb = log(evaluate_pm(cp, xb))
        while abs(xa - xb) > tol
            diff = (fb - fa) / (xb - xa)
            xc = xb - (log(evaluate_pm(cp, xb)) - log(y)) / diff
            xa = xb
            fa = fb
            xb = xc
            fb = log(evaluate_pm(cp, xb))
        end
    end

    return xb
end

"""
    get_star_degree_and_spectral_radius!(cp, shift, lambdaBound, lambdaStar, polyDegreeMax)

Compute the polynomial degree (starDegree) and extended spectral bound (starBound)
so that the Lanczos C polynomial is monotone decreasing for all eigenvalues in
[-shift, lambdaStar].

Returns `(starDegree, starBound)`.
"""
function get_star_degree_and_spectral_radius!(cp::LanczosCpoly, shift::Float64,
        lambdaBound::Float64, lambdaStar::Float64, polyDegreeMax::Int)

    lambdaStarShift = lambdaStar + shift

    # Check for degree 1
    cp.polyDegree = 1
    ratio = get_xstar(cp) / get_upper_xstar(cp)
    if ratio * (lambdaBound + shift) < lambdaStarShift
        starDegree = 1
        starBound = (lambdaStarShift / ratio) - shift
        return (starDegree, starBound)
    end

    # Find values of polyDegree that bracket the solution
    MB = 2
    exitFlag = false

    while !exitFlag && MB < polyDegreeMax
        cp.polyDegree = MB
        ratio = get_xstar(cp) / get_upper_xstar(cp)
        if ratio * (lambdaBound + shift) < lambdaStarShift
            exitFlag = true
        else
            MB += 1
        end
    end

    if MB >= polyDegreeMax
        starDegree = polyDegreeMax
        cp.polyDegree = starDegree
        starBound = lambdaBound
        return (starDegree, starBound)
    end

    # Reset bound so get coincidence
    starDegree = MB
    cp.polyDegree = starDegree
    ratio = get_xstar(cp) / get_upper_xstar(cp)
    starBound = (lambdaStarShift / ratio) - shift
    return (starDegree, starBound)
end

function get_star_bound(cp::LanczosCpoly, lambdaStar::Float64,
                        shift::Float64, starDegree::Int)
    lambdaStarShift = lambdaStar + shift
    cp.polyDegree = starDegree
    ratio = get_xstar(cp) / get_upper_xstar(cp)
    return (lambdaStarShift / ratio) - shift
end
