"""Shared functions for the equation S(x) = sum_{n>=1} x^(x-n) = a.

For x > 1 the series is geometric and S(x) = x^x / (x - 1), so S(x) = a is the
equation x^x = a (x - 1). Taking logarithms gives F(x) = ln a with
F(x) = x ln x - ln(x - 1). In the coordinate s = ln(x - 1) the same function is
H(s) = (1 + e^s) ln(1 + e^s) - s, which is convex on the whole real line.

Everything here uses mpmath, so the printed numbers do not depend on the platform.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from fractions import Fraction

from mpmath import diff, exp, expm1, findroot, inf, iv, lambertw, log, mp, mpc, mpf, nsum, pi, quad, sqrt

mp.dps = 40


def tol() -> mpf:
    return mpf(10) ** (-(mp.dps - 8))


# ---------------------------------------------------------------- the function


def S(x):
    """Closed form of the series for x > 1."""
    return x**x / (x - 1)


def S_series(x):
    """The series itself, summed term by term."""
    return nsum(lambda n: x ** (x - n), [1, inf])


def F(x):
    return x * log(x) - log(x - 1)


def dF(x):
    return log(x) + 1 - 1 / (x - 1)


def d2F(x):
    return 1 / x + 1 / (x - 1) ** 2


def h(x):
    """F'(x) = 0 exactly when h(x) = (x - 1)(1 + ln x) = 1."""
    return (x - 1) * (1 + log(x))


def H(s):
    t = exp(s)
    return (1 + t) * log(1 + t) - s


def dH(s):
    t = exp(s)
    return t * (log(1 + t) + 1) - 1


def d2H(s):
    t = exp(s)
    return t * (log(1 + t) + 1) + t * t / (1 + t)


# ---------------------------------------------------------------- Newton's method


def newton(f, df, x, maxit=400, inside=lambda x: True):
    """Newton iterates from x. Returns (iterates, converged, left_domain)."""
    xs = [x]
    for _ in range(maxit):
        x = x - f(x) / df(x)
        xs.append(x)
        if not inside(x):
            return xs, False, True
        if abs(xs[-1] - xs[-2]) <= tol() * max(1, abs(x)):
            return xs, True, False
    return xs, False, False


def fold():
    """The fold: x0 with h(x0) = 1 and the threshold a* = S(x0)."""
    xs, ok, _ = newton(lambda x: h(x) - 1, lambda x: 2 + log(x) - 1 / x, mpf(2))
    assert ok
    x0 = xs[-1]
    return x0, S(x0)


def fold_shift_double(a: float, x0, astar, terms: int = 8, large: bool = True) -> float:
    """A root of F(x) = ln a near the fold, computed in double precision from a formulation that keeps its digits.

    Direct evaluation of F(x) - ln a near the fold subtracts two numbers close to ln a0, so its rounding error,
    of order 1e-16, is magnified by the flat function. Here x = x0 + t, and the equation is rewritten as
    sum_{k>=2} c_k t^k = ln(a/a0), with c_k = F^(k)(x0)/k! (F'(x0) = 0 at the fold). The constants x0 and a0
    are stored as two doubles each (high and low parts), a - a0 is formed exactly (Sterbenz) before the low part
    is subtracted, and ln(a/a0) comes from log1p. Every term is then computed with a small relative error, and
    Newton's method in t, in double precision, returns the root of the given double a to about full precision.
    """
    x0_hi = float(x0)
    x0_lo = float(x0 - mpf(x0_hi))
    a0_hi = float(astar)
    a0_lo = float(astar - mpf(a0_hi))
    c = [float(v) for v in mp.taylor(F, x0, terms)]  # c[k] = F^(k)(x0)/k!
    rhs = math.log1p(((a - a0_hi) - a0_lo) / a0_hi)
    t = math.sqrt(rhs / c[2]) * (1.0 if large else -1.0)
    for _ in range(30):
        g = sum(c[k] * t**k for k in range(2, terms + 1)) - rhs
        dg = sum(k * c[k] * t ** (k - 1) for k in range(2, terms + 1))
        step = g / dg
        t -= step
        if abs(step) <= 1e-17 * abs(t):
            break
    return x0_hi + (x0_lo + t)


def roots(a):
    """Both roots for a > a*: the small one by Newton in s, the large one by Newton in x."""
    a = mpf(a)
    L = log(a)
    s_it, ok1, _ = newton(lambda s: H(s) - L, dH, -L)  # start s = ln(1/a), i.e. x = 1 + 1/a
    x_it, ok2, _ = newton(lambda x: F(x) - L, dF, 1 + L)  # start x = 1 + ln a
    assert ok1 and ok2
    return 1 + exp(s_it[-1]), x_it[-1], len(s_it) - 1, len(x_it) - 1


def bound_constants(a):
    """M1 (small root, coordinate s) and M2 (large root, coordinate x) of the convergence theorem."""
    x1, x2, _, _ = roots(a)
    s1 = log(x1 - 1)
    return d2H(s1) / (2 * abs(dH(s1))), d2F(x2) / (2 * dF(x2))


def newton_x(a, x, maxit=400):
    L = log(mpf(a))
    return newton(lambda t: F(t) - L, dF, mpf(x), maxit, inside=lambda t: t > 1)


def newton_s(a, s, maxit=400):
    L = log(mpf(a))
    return newton(lambda t: H(t) - L, dH, mpf(s), maxit)


def newton_raw(a, x, maxit=4000):
    a = mpf(a)
    return newton(lambda t: S(t) - a, lambda t: S(t) * dF(t), mpf(x), maxit, inside=lambda t: t > 1)


# ---------------------------------------------------------------- rearrangements x = phi(x)


def g(x, a):
    """Solves x - 1 = x^x / a for x: attracts the small root."""
    return 1 + x**x / a


def G(x, a, m=0):
    """Inverse of g: x = exp(W(ln a + ln(x - 1) + 2 pi i m)). Attracts the large root (m = 0).

    For real x > 1 with m = 0 and a real argument above -1/e the value is real; otherwise it is complex.
    """
    arg = log(a) + log(x - 1)
    if m:
        arg += 2j * pi * m
    return exp(lambertw(arg))


def psi(x, a):
    """x = (a (x - 1))^(1/x), the analogue of x <- 49^(1/x)."""
    return exp((log(a) + log(x - 1)) / x)


def psi2(x, a):
    """x = (ln a + ln(x - 1)) / ln x, the analogue of x <- ln 49 / ln x."""
    return (log(a) + log(x - 1)) / log(x)


def multipliers(x):
    """phi'(r) = 1 - q(r) F'(r) for the four rearrangements, at a root r = x."""
    return {
        "g": h(x),
        "G": 1 / h(x),
        "psi": 1 / (x - 1) - log(x),
        "psi2": (2 - x) / ((x - 1) * log(x)),
        "newton": mpf(0),
    }


def period_doubling():
    """x* with F'(x*) = 2, where psi's multiplier is -1, and a_PD = S(x*)."""
    xs, ok, _ = newton(lambda x: log(x) - 1 / (x - 1) - 1, lambda x: 1 / x + 1 / (x - 1) ** 2, mpf(4))
    assert ok
    return xs[-1], S(xs[-1])


# ---------------------------------------------------------------- the boundary case: multiplier exactly -1


def flip_coefficients(f, r):
    """Expansion f(r + d) = r + f'(r) d + beta d^2 + gamma d^3 + ... at a fixed point r.

    When f'(r) = -1 the linear term only flips the sign of the error, and two steps give
    f(f(r + d)) = r + d - 2 kappa d^3 + O(d^4) with kappa = beta^2 + gamma. The fixed point is then
    weakly attracting if kappa > 0, with |x_n - r| ~ 1/sqrt(2 kappa n), and weakly repelling if
    kappa < 0. At such a point the Schwarzian derivative of f is -6 kappa.
    Returns (f'(r), beta, gamma, kappa, Schwarzian derivative at r).
    """
    d1, d2, d3 = (diff(f, r, n) for n in (1, 2, 3))
    beta, gamma = d2 / 2, d3 / 6
    kappa = beta**2 + gamma
    schwarzian = d3 / d1 - mpf(3) / 2 * (d2 / d1) ** 2
    return d1, beta, gamma, kappa, schwarzian


def period_doubling_transversality(xs, ap):
    """Speed of the multiplier of psi through -1 along the large root: d mu / d a at a_PD.

    mu(a) = 1 - F'(x2(a)) and F(x2(a)) = ln a give d mu/d a = -F''(x2) / (a F'(x2)). At a_PD, where
    F'(x*) = 2, this is -F''(x*) / (2 a_PD), nonzero because F is strictly convex.
    """
    return -d2F(xs) / (2 * ap)


def errors_along_orbit(f, r, x, checkpoints):
    """Iterate f from x and return {n: |x_n - r|} at the step counts in checkpoints."""
    out = {}
    for n in range(1, max(checkpoints) + 1):
        x = f(x)
        if n in checkpoints:
            out[n] = abs(x - r)
    return out


def tower_map(x, k):
    """x <- k^(1/x), iteration B of the first article: the power tower with base 1/k in the variable 1/x."""
    return exp(log(k) / x)


def tower_inverse(x, k):
    """x <- ln k / ln x, iteration A of the first article, the inverse of tower_map."""
    return log(k) / log(x)


def cycle_family_lnlnk(u):
    """ln ln k along the two-cycles a < b, a^b = b^a = k, of x <- k^(1/x).

    Every such pair is a = (1 + 1/s)^s, b = (1 + 1/s)^(s + 1) for one s > 0. With u = ln(1 + 1/s),
    ln k = b ln a gives ln ln k = u e^u / (e^u - 1) + ln u - ln(e^u - 1), which tends to 1 (k -> e^e)
    as u -> 0, that is as a and b close in on e.
    """
    return u * exp(u) / expm1(u) + log(u) - log(expm1(u))


def cycle_family_slope(u):
    """Derivative of cycle_family_lnlnk: 1/u - u e^(-u) / (1 - e^(-u))^2, positive because 2 sinh(u/2) > u."""
    q = -expm1(-u)
    return 1 / u - u * exp(-u) / q**2


def two_cycle(a):
    """The two-cycle p < q of psi for a > a_PD (u < v in the article), and its multiplier."""
    out_dps = mp.dps
    with mp.workdps(max(out_dps, 40) + 20):
        a = mpf(a)
        L = log(a)

        def eqs(u, v):  # p = 1 + e^u, q = e^v; q^p = a (p - 1) and p^q = a (q - 1)
            p, q = 1 + exp(u), exp(v)
            return [p * v - L - u, q * log(p) - L - log(q - 1)]

        if a < mpf(10) ** 9:
            y = mpf(3)
            for _ in range(4000):
                y = psi(y, a)
            y2 = psi(y, a)
            p0, q0 = min(y, y2), max(y, y2)
            guess = (log(p0 - 1), log(q0))
        else:
            lq = L / 2
            for _ in range(60):
                lq = (L + log(L + lq)) / 2
            guess = (lq - L, lq)
        u, v = findroot(eqs, guess, tol=mpf(10) ** (-(out_dps + 5)))
        p, q = 1 + exp(u), exp(v)
        m = (1 / (p - 1) - log(q)) * (1 / (q - 1) - log(p))
    return +p, +q, +m


def cycle_multiplier_asymptote(a):
    """Leading terms of 1 + m for large a: 1 / (1.5 ln a + 0.5 ln(1.5 ln a))."""
    L = log(mpf(a))
    return 1 / (mpf(3) / 2 * L + log(mpf(3) / 2 * L) / 2)


# ---------------------------------------------------------------- the series of the small root


def lagrange_phi(z):
    """Phi(z) = (1 + z)^(1 + z), the function in eps = w Phi(eps) with eps = x1 - 1 and w = 1/a."""
    return exp((1 + z) * log(1 + z))


def phi_circle_ratios(tau, n: int):
    """|Phi(tau e^(i theta))| / Phi(tau) at n equally spaced angles, starting at theta = 0."""
    top = lagrange_phi(tau)
    return [abs(lagrange_phi(tau * exp(2j * pi * k / n))) / top for k in range(n)]


def rouche_zero_count(w, tau, n: int = 4000):
    """Number of zeros of z - w Phi(z) in |z| < tau by the argument principle (trapezoidal rule on the circle).

    The integrand (1 - w Phi'(z)) / (z - w Phi(z)) is analytic and periodic in the angle, so the trapezoidal
    rule converges geometrically. Phi'(z) = Phi(z) (1 + log(1 + z)).
    """
    total = mpc(0)
    for k in range(n):
        z = tau * exp(2j * pi * k / n)
        ph = lagrange_phi(z)
        total += (1 - w * ph * (1 + log(1 + z))) / (z - w * ph) * z
    return (total / n).real


def lagrange_coefficients(n_max, exact=False):
    """x1 = 1 + sum c_n a^(-n), with c_n = (1/n) [e^(n-1)] (1 + e)^(n(1 + e)) (Lagrange inversion)."""
    one = Fraction(1) if exact else mpf(1)
    # P(e) = (1 + e) ln(1 + e) = e + sum_{k>=2} (-1)^k e^k / (k (k - 1))
    P = [0 * one, one] + [one * (-1) ** k / (k * (k - 1)) for k in range(2, n_max + 1)]
    c = []
    for n in range(1, n_max + 1):
        A = [n * p for p in P[:n]]
        B = [0 * one] * n
        B[0] = one
        for j in range(1, n):  # B = exp(A) through B' = A' B
            B[j] = sum(k * A[k] * B[j - k] for k in range(1, j + 1)) / j
        c.append(B[n - 1] / n)
    return c


def series_x1(a, c):
    w = 1 / mpf(a)
    return 1 + sum(cn * w ** (n + 1) for n, cn in enumerate(c))


def coefficient_constant():
    """C in c_n ~ C n^(-3/2) a*^n: sqrt(phi(tau) / (2 pi phi''(tau))), tau = x0 - 1."""
    x0, _ = fold()
    phi = x0**x0
    phi2 = phi * ((log(x0) + 1) ** 2 + 1 / x0)
    return sqrt(phi / (2 * pi * phi2))


# ---------------------------------------------------------------- bounds for the large root


def r_bound(a):
    """Lower bound for x2 when a > 4: the root of y^y = a, exp(W(ln a))."""
    return exp(lambertw(log(mpf(a))).real)


def s_bound(a):
    """Upper bound for x2 when a > 4: the root of y^(y - 1) = a."""
    L = log(mpf(a))
    xs, ok, _ = newton(lambda y: (y - 1) * log(y) - L, lambda y: log(y) + (y - 1) / y, 2 + L)
    assert ok
    return xs[-1]


# ---------------------------------------------------------------- certified enclosures


def interval_newton(f, df, lo, hi, steps=8):
    """Interval Newton N(X) = m - f(m)/f'(X).

    The first step must satisfy N(X) inside X: by the interval Newton theorem X then holds
    exactly one root (f' has no zero on X). Later steps intersect with X and stop once the
    width reaches the working precision.
    """
    X = iv.mpf([lo, hi])
    m = iv.mpf(X.mid)
    N = m - f(m) / df(X)
    assert N in X, "containment failed on the first step"
    X = N
    widths = [to_mpf(X.delta.b)]
    floor = mpf(10) ** (-(iv.dps - 6))
    for _ in range(steps - 1):
        if X.delta < floor:
            break
        m = iv.mpf(X.mid)
        N = m - f(m) / df(X)
        lo_, hi_ = max(N.a, X.a), min(N.b, X.b)
        assert lo_ <= hi_, "enclosure lost the root"
        X = iv.mpf([lo_, hi_])
        widths.append(to_mpf(X.delta.b))
    return X, widths


@contextmanager
def interval_dps(dps):
    """Set mpmath's interval precision for a block and restore the caller's afterwards."""
    old = iv.dps
    iv.dps = dps
    try:
        yield
    finally:
        iv.dps = old


def certified_constants():
    with interval_dps(60):
        return _certified_constants()


def _certified_constants():
    one = iv.mpf(1)
    X0, w0 = interval_newton(lambda x: (x - 1) * (1 + iv.log(x)) - 1, lambda x: 2 + iv.log(x) - one / x, mpf("1.5"), mpf(2))
    Xs, ws = interval_newton(lambda x: iv.log(x) - one / (x - 1) - 1, lambda x: one / x + one / (x - 1) ** 2, mpf("3.5"), mpf("4.5"))
    A0 = X0**X0 / (X0 - 1)
    Apd = Xs**Xs / (Xs - 1)
    c49 = iv.log(iv.mpf(49))
    X2, w2 = interval_newton(lambda x: x * iv.log(x) - iv.log(x - 1) - c49, lambda x: iv.log(x) + 1 - one / (x - 1), mpf("3.5"), mpf(4))
    X1, w1 = interval_newton(
        lambda x: x * iv.log(x) - iv.log(x - 1) - c49,
        lambda x: iv.log(x) + 1 - one / (x - 1),
        mpf("1.0205"),
        mpf("1.0212"),
    )
    return {"x0": X0, "a*": A0, "x*": Xs, "a_PD": Apd, "x2(49)": X2, "x1(49)": X1}, {
        "x0": w0,
        "x*": ws,
        "x2(49)": w2,
        "x1(49)": w1,
    }


def flip_coefficient_enclosure():
    """Interval enclosures, at 60 digits, of psi', psi'', psi''', the flip coefficient and d mu/d a at (x*, a_PD).

    psi(x) = exp(h(x)) with h = L/x and L = ln a + ln(x - 1), so psi' = e^h h', psi'' = e^h (h'' + h'^2) and
    psi''' = e^h (h''' + 3 h' h'' + h'^3). Everything is evaluated over the certified boxes for x* and a_PD from
    interval Newton; the true point lies in the box, so each enclosure contains the true value.
    """
    with interval_dps(60):
        encl, _ = _certified_constants()
        x, a = encl["x*"], encl["a_PD"]
        one = iv.mpf(1)
        L = iv.log(a) + iv.log(x - 1)
        L1, L2, L3 = one / (x - 1), -one / (x - 1) ** 2, 2 * one / (x - 1) ** 3
        h = L / x
        h1 = L1 / x - L / x**2
        h2 = L2 / x - 2 * L1 / x**2 + 2 * L / x**3
        h3 = L3 / x - 3 * L2 / x**2 + 6 * L1 / x**3 - 6 * L / x**4
        e = iv.exp(h)
        p1, p2, p3 = e * h1, e * (h2 + h1**2), e * (h3 + 3 * h1 * h2 + h1**3)
        c = p2**2 / 4 + p3 / 6
        dmu = -(one / x + one / (x - 1) ** 2) / (2 * a)
        return {"psi'": p1, "psi''": p2, "psi'''": p3, "flip": c, "dmu/da": dmu}


def to_mpf(t):
    """mpmath interval endpoints are point intervals; unwrap one to an mpf without rounding."""
    if hasattr(t, "_mpi_"):
        return mp.make_mpf(t._mpi_[0])
    return t


def common_digits(X, dps=60):
    """Decimal digits shared by both ends of an interval, compared at dps digits."""
    with mp.workdps(dps + 10):
        lo = mp.nstr(to_mpf(X.a), dps, strip_zeros=False)
        hi = mp.nstr(to_mpf(X.b), dps, strip_zeros=False)
    k = 0
    while k < min(len(lo), len(hi)) and lo[k] == hi[k]:
        k += 1
    return lo[:k]


# ---------------------------------------------------------------- complex solutions


def f_complex(z, a):
    return exp(z * log(z)) - a * (z - 1)


def solve_m(a, m, maxit=300):
    """Fixed point of z <- exp(W0(ln a + Log(z - 1) + 2 pi i m)), started at the solution of z^z = a."""
    a = mpf(a)
    z = exp(lambertw(log(a) + 2j * pi * m))
    for _ in range(maxit):
        zn = exp(lambertw(log(a) + log(z - 1) + 2j * pi * m))
        if abs(zn - z) < mpf(10) ** (-(mp.dps - 5)):
            return zn
        z = zn
    raise RuntimeError("no convergence")


def zero_count(a, x0, x1, y0, y1, pieces=6, shift=True):
    """Argument principle on the rectangle [x0, x1] x [y0, y1] for z^z - a (z - 1).

    With shift=False it counts the zeros of z^z - a instead (the first article's equation).
    """
    a = mpf(a)

    def g_(z):
        e = exp(z * log(z))
        if shift:
            return (e * (log(z) + 1) - a) / (e - a * (z - 1))
        return e * (log(z) + 1) / (e - a)

    def pts(lo, hi):
        return [lo + (hi - lo) * mpf(k) / pieces for k in range(pieces + 1)]

    total = quad(lambda t: g_(mpc(t, y0)), pts(x0, x1))
    total += quad(lambda t: g_(mpc(x1, t)) * 1j, pts(y0, y1))
    total -= quad(lambda t: g_(mpc(t, y1)), pts(x0, x1))
    total -= quad(lambda t: g_(mpc(x0, t)) * 1j, pts(y0, y1))
    return (total / (2j * pi)).real
