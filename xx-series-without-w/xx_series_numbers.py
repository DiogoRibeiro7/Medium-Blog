"""Print every number quoted in the article, in the order of the article.

Usage: python xx_series_numbers.py > output.txt
"""

from __future__ import annotations

import math
import random

from mpmath import exp, findroot, lambertw, log, mp, mpf, pi, sqrt

import xx_series_core as core

mp.dps = 40


def s(x, d=10):
    return mp.nstr(x, d)


def section(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


# ------------------------------------------------------------------ 1. the series
section("1. The series and its closed form")
for x in (mpf("1.3"), mpf(2), mpf("3.7")):
    print(f"x = {s(x, 3)}: series {s(core.S_series(x), 15)}, closed form x^x/(x-1) {s(core.S(x), 15)}")
for m in (2, 3, 4):
    val = mpf(-1) ** (m + 1) / (mpf(m) ** m * (m + 1))
    direct = sum(mpf(-m) ** (-m - n) for n in range(1, 400))
    print(f"x = -{m}: S = (-1)^(m+1)/(m^m (m+1)) = {s(val, 8)}  (direct sum {s(direct, 8)})")

# ------------------------------------------------------------------ 2. the fold
section("2. Convexity, the fold and the number of solutions")
x0, astar = core.fold()
print(f"x0 = {s(x0, 30)}   (h(x0) - 1 = {s(core.h(x0) - 1, 2)}, F'(x0) = {s(core.dF(x0), 2)})")
print(f"a* = S(x0) = {s(astar, 30)}")
print(f"x0^x0 = {s(x0**x0, 12)}, F''(x0) = {s(core.d2F(x0), 12)}, 1/(x0-1) = {s(1 / (x0 - 1), 12)}")
print(f"S(2) = {s(core.S(mpf(2)), 5)} so a = 4 has the root x = 2 exactly")
for a in (mpf("3.6"), mpf(4), mpf(10), mpf(49), mpf(1000), mpf(10) ** 6):
    x1, x2, n1, n2 = core.roots(a)
    print(
        f"a = {s(a, 7):>9}: x1 = {s(x1, 16)} ({n1} Newton steps in s from x = 1 + 1/a),"
        f" x2 = {s(x2, 16)} ({n2} steps in x from x = 1 + ln a)"
    )

# ------------------------------------------------------------------ 3. Newton theorem
section("3. Newton's method: the theorem and its error bound")
for a in (mpf(4), mpf(49), mpf(1000)):
    M1, M2 = core.bound_constants(a)
    print(f"a = {s(a, 5):>6}: M1 (small root, coordinate s) = {s(M1, 6)}, M2 (large root, coordinate x) = {s(M2, 6)}")
with mp.workdps(420):
    a = mpf(49)
    L = log(a)
    x1, x2, _, _ = core.roots(a)
    s1 = log(x1 - 1)
    M1 = core.d2H(s1) / (2 * abs(core.dH(s1)))
    M2 = core.d2F(x2) / (2 * core.dF(x2))
    it_s, _, _ = core.newton(lambda t: core.H(t) - L, core.dH, -L, maxit=8)
    it_x, _, _ = core.newton(lambda t: core.F(t) - L, core.dF, 1 + L, maxit=8)
    e_s = [abs(t - s1) for t in it_s[:7]]
    e_x = [abs(t - x2) for t in it_x[:7]]
    print("a = 49, small root, Newton in s from s0 = -ln a (x = 1 + 1/a), 420-digit arithmetic:")
    print("  iterates increase:", all(it_s[k] < it_s[k + 1] for k in range(5)))
    print("  error    ", " ".join(mp.nstr(e, 2) for e in e_s))
    print("  bound    ", " ".join(mp.nstr((M1 * e_s[0]) ** (2**n) / M1, 2) for n in range(7)))
    print("a = 49, large root, Newton in x from x0 = 1 + ln a, 420-digit arithmetic:")
    print("  iterates decrease after the first:", all(it_x[k] > it_x[k + 1] for k in range(1, 6)))
    print("  error    ", " ".join(mp.nstr(e, 2) for e in e_x))
    print("  bound    ", " ".join(["-"] + [mp.nstr((M2 * e_x[1]) ** (2 ** (n - 1)) / M2, 2) for n in range(1, 7)]))
    for name, M, e in (("small", M1, e_s[0]), ("large", M2, e_x[1])):
        n = 0
        while (M * e) ** (2**n) / M > mpf(10) ** -16:
            n += 1
        print(f"  guaranteed iterations to an error below 1e-16, {name} root: {n + (0 if name == 'small' else 1)}")

# ------------------------------------------------------------------ 4. coordinates
section("4. Which coordinate: 399 starts between 1 and x0")
mp.dps = 30
for a in (mpf(4), mpf(49), mpf(1000)):
    x1, x2, _, _ = core.roots(a)
    starts = [1 + (x0 - 1) * mpf(k) / 400 for k in range(1, 400)]
    fx = [st for st in starts if core.newton_x(a, st)[2]]
    fr = [st for st in starts if core.newton_raw(a, st)[2]]
    res_s = [core.newton_s(a, log(st - 1)) for st in starts]
    bad_s = sum(1 for it, ok, _ in res_s if not ok or abs(1 + exp(it[-1]) - x1) > mpf(10) ** -20)
    print(
        f"a = {s(a, 5):>6}: x1 = {s(x1, 8)}; leave the domain in x (log form) {len(fx)}/399"
        f" (first at {s(fx[0], 6) if fx else '-'}), raw form {len(fr)}/399, coordinate s fails {bad_s}/399,"
        f" max steps in s {max(len(it) - 1 for it, _, _ in res_s)}"
    )
    far = [core.newton_s(a, mpf(-40) + k) for k in range(0, 40, 4)]
    print(
        f"   starts s = -40, -36, ..., -4: all reach x1: {all(abs(1 + exp(it[-1]) - x1) < mpf(10) ** -20 for it, _, _ in far)},"
        f" steps {[len(it) - 1 for it, _, _ in far]}"
    )
    L = log(a)
    print(
        f"   from x = 1 + ln a: log form {len(core.newton_x(a, 1 + L)[0]) - 1} steps, raw form"
        f" {len(core.newton_raw(a, 1 + L)[0]) - 1} steps"
    )
for a in (mpf(49),):
    print(
        "a = 49, raw form S(x) - a from far right: steps from x = 10, 20, 50:",
        [len(core.newton_raw(a, mpf(x))[0]) - 1 for x in (10, 20, 50)],
        " log form:",
        [len(core.newton_x(a, mpf(x))[0]) - 1 for x in (10, 20, 50)],
    )

# ------------------------------------------------------------------ 5. below the fold
section("5. Below the fold: a = 3")
a = mpf(3)
L = log(a)
x = mpf(3)
steps = 0
while x > 1 + 1 / a:
    x = core.psi(x, a)
    steps += 1
print(
    f"psi from x = 3 decreases and reaches x <= 1 + 1/a after {steps} steps (x = {s(x, 6)}); the next value is {s(core.psi(x, a), 6)} < 1"
)
x = mpf("1.5")
steps = 0
while x < 100:
    x = core.g(x, a)
    steps += 1
print(f"g from x = 1.5 increases past 100 after {steps} steps")
it, ok, _ = core.newton(lambda t: core.H(t) - L, core.dH, mpf(-1), maxit=2000)
vals = [1 + exp(t) for t in it if t < 30]
print(
    f"Newton in s for a = 3, 2000 steps from s = -1: converged {ok}; x visited from {s(min(vals), 4)} to"
    f" {s(max(vals), 4)}; share of steps left of x0 {s(mpf(sum(1 for v in vals if v < x0)) / len(vals), 3)}"
)
outside = sum(1 for k in range(1, 200) if core.newton_x(a, 1 + 3 * mpf(k) / 200, maxit=500)[2])
print(f"Newton in x for a = 3: {outside} of 199 starts in (1, 4) leave the domain")

# ------------------------------------------------------------------ 6. rearrangements
section("6. Rearrangements and their multipliers")
mp.dps = 40
with mp.workdps(60):
    L0 = log(astar)
    newton_map = lambda t: t - (core.F(t) - L0) / core.dF(t)  # noqa: E731
    ratios = [(newton_map(x0 + h) - x0) / h for h in (mpf(10) ** -6, mpf(10) ** -12)]
print(
    "Newton's method at the double root (a = a0): (N(x0 + h) - x0)/h for h = 1e-6, 1e-12:",
    ", ".join(s(r, 8) for r in ratios),
    "(multiplier 1/2, not 1)",
)
xs_, apd = core.period_doubling()
print(f"psi multiplier -1 at x* = {s(xs_, 25)}, a_PD = S(x*) = {s(apd, 25)}")
d1, beta, gamma, kappa, schw = core.flip_coefficients(lambda t: core.psi(t, apd), xs_)
print(
    f"at a = a_PD itself: psi'(x*) = {s(d1, 12)}, beta (second derivative / 2) = {s(beta, 6)},"
    f" gamma (third derivative / 6) = {s(gamma, 6)}, kappa = beta^2 + gamma = {s(kappa, 6)},"
    f" Schwarzian derivative of psi at x* = {s(schw, 6)} (= -6 kappa)"
)
print(f"  kappa > 0: x* still attracts, two steps give x* + d - 2 kappa d^3, error ~ {s(1 / sqrt(2 * kappa), 4)}/sqrt(n)")
with mp.workdps(20):
    errs = core.errors_along_orbit(lambda t: core.psi(t, apd), xs_, mpf(3), (1000, 10000, 100000))
for n, err in errs.items():
    print(
        f"  from x = 3, n = {n:>6}: |x_n - x*| = {s(err, 4)}, predicted 1/sqrt(2 kappa n) = {s(1 / sqrt(2 * kappa * n), 4)},"
        f" n |x_n - x*|^2 = {s(n * err**2, 5)} (limit 1/(2 kappa) = {s(1 / (2 * kappa), 5)})"
    )
random.seed(11)
apd_f, xs_f = float(apd), float(xs_)
errs_f = []
for _ in range(100):
    x = 1 + 1 / apd_f + random.random() * (30 - 1 / apd_f)
    for _ in range(10000):
        x = math.exp((math.log(apd_f) + math.log(x - 1)) / x)
    errs_f.append(abs(x - xs_f))
print(
    f"  100 random starts in (1 + 1/a, 31), after 10,000 steps: |x_n - x*| between {min(errs_f):.3f} and {max(errs_f):.3f}"
    f" (predicted {float(1 / sqrt(2 * kappa * 10000)):.3f})"
)
for a in (mpf(4), mpf(49), mpf(1000)):
    x1, x2, _, _ = core.roots(a)
    m1, m2 = core.multipliers(x1), core.multipliers(x2)
    print(f"a = {s(a, 5):>6}:")
    for k in ("g", "G", "psi", "psi2"):
        print(f"    {k:5s} at x1 {s(m1[k], 6):>12}   at x2 {s(m2[k], 6):>12}")
    print(f"    check g(G(x)) = x at x = 2.5: {s(core.g(core.G(mpf('2.5'), a), a), 12)}")
a = mpf(49)
x1, x2, _, _ = core.roots(a)
for name, phi, start, target in (
    ("psi", core.psi, x2 + mpf("0.1"), x2),
    ("psi2", core.psi2, x2 + mpf("0.1"), x2),
    ("G", core.G, x2 + mpf("0.1"), x2),
    ("g", core.g, x1 + mpf("0.001"), x1),
):
    x = start
    n = 0
    while abs(x - target) > mpf(10) ** -12 and n < 5000:
        x = phi(x, a)
        n += 1
    print(f"a = 49: {name} reaches 1e-12 of its root in {n} steps")

# ------------------------------------------------------------------ 7. the two-cycle
section("7. The two-cycle of psi")
for a in (
    mpf(65),
    mpf(70),
    mpf(100),
    mpf(1000),
    mpf(10) ** 5,
    mpf(10) ** 8,
    mpf(10) ** 12,
    mpf(10) ** 20,
    mpf(10) ** 30,
    mpf(10) ** 50,
):
    p, q, m = core.two_cycle(a)
    L = log(a)
    print(
        f"a = {s(a, 3):>7}: p - 1 = {s(p - 1, 6)}, q = {s(q, 8)}, multiplier {s(m, 8)}, (p-1)(q-1)/ln a = {s((p - 1) * (q - 1) / L, 5)},"
        f" 1/((p-1)(q-1)) = {s(1 / ((p - 1) * (q - 1)), 5)}, asymptote 1+m = {s(core.cycle_multiplier_asymptote(a), 5)}"
    )
a0 = findroot(lambda t: core.two_cycle(t)[2], mpf(300))
p0, q0, _ = core.two_cycle(a0)
crit = findroot(lambda x: x / (x - 1) - log(a0) - log(x - 1), mpf("1.3"))
print(f"multiplier 0 (superstable cycle) at a = {s(a0, 8)}: p = {s(p0, 8)}, critical point of psi {s(crit, 8)}")
# nondegeneracy of the period-doubling: flip coefficient and transversality, then the normal form's predictions
with mp.workdps(40):
    psi_ap = lambda t: core.psi(t, apd)  # noqa: E731
    c_flip = mp.diff(psi_ap, xs_, 2) ** 2 / 4 + mp.diff(psi_ap, xs_, 3) / 6
    dmu = core.period_doubling_transversality(xs_, apd)
    dmu_num = mp.diff(lambda t: core.multipliers(core.roots(t)[1])["psi"], apd)
print(f"flip coefficient psi''(x*)^2/4 + psi'''(x*)/6 = {s(c_flip, 9)} (nonzero and positive: supercritical)")
print(
    f"transversality: d mu/d a at a_PD = -F''(x*)/(2 a_PD) = {s(dmu, 9)}, numerical derivative {s(dmu_num, 9)},"
    f" F''(x*) = {s(core.d2F(xs_), 9)}"
)
for a in (mpf(64), mpf("64.5"), mpf(65)):
    p, q, m = core.two_cycle(a)
    lam = -dmu * (a - apd)
    print(
        f"a = {s(a, 4)}: lambda = |d mu/d a| (a - a_PD) = {s(lam, 5)}, cycle half-width (v - u)/2 = {s((q - p) / 2, 6)},"
        f" normal form sqrt(lambda/c) = {s(sqrt(lam / c_flip), 6)}, cycle multiplier {s(m, 7)},"
        f" normal form 1 - 4 lambda = {s(1 - 4 * lam, 7)}"
    )
lo_ = apd * exp(mpf("0.02"))
grid = [lo_ * (mpf(10) ** 15 / lo_) ** (mpf(k) / 119) for k in range(120)]
ms = [core.two_cycle(t)[2] for t in grid]
print(f"grid of 120 values of a from a_PD e^0.02 to 1e15: max |m| = {s(max(abs(m) for m in ms), 6)}, min m = {s(min(ms), 6)}")
random.seed(7)
for a in (70.0, 1000.0, 1e6):
    hits = {}
    for _ in range(500):
        x = 1 + 1 / a + random.random() * random.choice([0.5, 5, 50, 500])
        alive = True
        for _ in range(20000):
            x = math.exp((math.log(a) + math.log(x - 1)) / x)
            if x <= 1:
                alive = False
                break
        key = "escaped" if not alive else f"{min(x, math.exp((math.log(a) + math.log(x - 1)) / x)):.5f}"
        hits[key] = hits.get(key, 0) + 1
    print(f"a = {a:g}: 500 random starts end at {hits}")

# ------------------------------------------------------------------ 8. conditioning
section("8. Conditioning at the fold")
mp.dps = 40
for a in (mpf(49),):
    x1, x2, _, _ = core.roots(a)
    print(
        f"a = 49: relative condition numbers 1/(x|F'(x)|): small root {s(1 / (x1 * abs(core.dF(x1))), 5)},"
        f" large root {s(1 / (x2 * core.dF(x2)), 5)}"
    )
for eps in (mpf(10) ** -8, mpf(10) ** -12):
    a = astar * (1 + eps)
    L = log(a)
    r1 = 1 + exp(core.newton(lambda t, L=L: core.H(t) - L, core.dH, log(x0 - 1) - mpf("0.1"))[0][-1])
    r2 = core.newton(lambda t, L=L: core.F(t) - L, core.dF, x0 + mpf("0.1"))[0][-1]
    pred = 2 * sqrt(2 * log(1 + eps) / core.d2F(x0))
    kappa = 1 / (r2 * core.dF(r2))
    print(
        f"a = a*(1 + {s(eps, 1)}): roots {s(r1, 9)} and {s(r2, 9)}, gap {s(r2 - r1, 5)} (predicted {s(pred, 5)}),"
        f" condition number {s(kappa, 4)}"
    )
    af = float(a)
    Lf = math.log(af)
    xf = float(x0) + 0.1
    for _ in range(200):
        xf -= (xf * math.log(xf) - math.log(xf - 1) - Lf) / (math.log(xf) + 1 - 1 / (xf - 1))
    with mp.workdps(60):
        La = log(mpf(af))
        exact = core.newton(lambda t, La=La: core.F(t) - La, core.dF, x0 + mpf("0.1"))[0][-1]
        print(f"   large root in double precision for the double nearest to a: relative error {s(abs(mpf(xf) - exact) / exact, 2)}")
    # the same double a, with the equation rewritten around the fold: x = x0 + t, the residual as a Taylor sum
    # sum_k c_k t^k - ln(a/a0), constants x0, a0 stored as two doubles each, ln(a/a0) by log1p; all in double
    xs_fold = core.fold_shift_double(af, x0, astar)
    print(
        f"   same double a, equation rewritten around the fold, still in double precision: relative error"
        f" {s(abs(mpf(xs_fold) - exact) / exact, 2)}"
    )

# ------------------------------------------------------------------ 9. the series
section("9. A convergent series for the small root")
exact = core.lagrange_coefficients(12, exact=True)
print("c_1 ... c_12 =", ", ".join(str(c) for c in exact))
mp.dps = 40
# the radius by Rouche: on |z| = tau = x0 - 1 the modulus of Phi(z) = (1 + z)^(1 + z) is largest at z = tau only
with mp.workdps(40):
    tau = x0 - 1
    print(
        f"Rouche: tau = x0 - 1 = {s(tau, 12)}, tau/Phi(tau) - 1/a* = {s(tau / core.lagrange_phi(tau) - 1 / astar, 3)},"
        f" tau (1 + ln(1 + tau)) - 1 = {s(tau * (1 + log(1 + tau)) - 1, 3)}"
    )
    ratios = core.phi_circle_ratios(tau, 3600)
    print(
        f"  |Phi(z)|/Phi(tau) on |z| = tau at 3600 angles: 1 at angle 0 ({s(ratios[0], 12)}), at most {s(max(ratios[1:]), 12)}"
        f" elsewhere (next to angle 0), smallest {s(min(ratios), 6)}"
    )
    for r in (mpf("0.9"), mpf("0.99")):
        counts = [core.rouche_zero_count(r / astar * exp(1j * psi), tau) for psi in (0, pi / 2, pi, 3 * pi / 2)]
        print(
            f"  zeros of z - w Phi(z) in |z| < tau, trapezoidal estimate, |w| = {s(r, 2)}/a* at angles 0, pi/2, pi, 3pi/2:"
            f" {', '.join(s(n, 8) for n in counts)}"
        )
c = core.lagrange_coefficients(200)
print(f"all of c_1..c_200 positive: {all(t > 0 for t in c)}")
print(f"c_200/c_199 = {s(c[-1] / c[-2], 8)}, a*(1 - 3/(2*199)) = {s(astar * (1 - mpf(3) / 398), 8)}, a* = {s(astar, 8)}")
phi_c = [mpf(1)]
P_ = [mpf(0), mpf(1)] + [mpf(-1) ** k / (k * (k - 1)) for k in range(2, 201)]
for n in range(1, 201):
    phi_c.append(sum(k * P_[k] * phi_c[n - k] for k in range(1, n + 1)) / n)
neg = [k for k in range(201) if phi_c[k] < 0]
print(
    f"Taylor coefficients of (1+e)^(1+e) up to e^200: negative exactly at the odd powers from e^7:"
    f" {neg == list(range(7, 201, 2))}; coefficient of e^7 = {s(phi_c[7], 6)} (-1/120 = {s(mpf(-1) / 120, 6)})"
)
C = core.coefficient_constant()
print(
    f"C = sqrt(phi(tau)/(2 pi phi''(tau))) = {s(C, 8)}; c_n n^1.5 / a*^n at n = 50, 100, 200:"
    f" {', '.join(s(c[n - 1] * mpf(n) ** mpf(1.5) / astar**n, 7) for n in (50, 100, 200))}"
)
for a, N in ((mpf(49), 5), (mpf(49), 10), (mpf(4), 50), (mpf(4), 200), (astar, 200)):
    x1 = core.roots(a)[0] if a > astar else x0
    val = core.series_x1(a, c[:N])
    print(f"a = {s(a, 8)}: {N} terms give {s(val, 16)}, root {s(x1, 16)}, error {s(abs(val - x1), 3)}")
for a in (mpf(-10), mpf(-49)):
    xa = core.series_x1(a, c)
    print(
        f"a = {s(a, 3)} (|1/a| inside the radius): the series sums to x = {s(xa, 12)},"
        f" residual of x^x - a(x - 1) {s(abs(xa**xa - a * (xa - 1)), 2)}; x < 1, where the original sum diverges"
    )
print(f"predicted tail at a = a* after 200 terms, 2C/sqrt(200) = {s(2 * C / sqrt(200), 5)}")
eb = findroot(lambda e: e * (1 + log(1 + e)) - 1, mpf("-0.88"))
print(
    f"other real branch point of the inverse: eps = {s(eb, 8)}, w = eps/phi(eps) = {s(eb / exp((1 + eb) * log(1 + eb)), 6)};"
    f" singularity of phi at eps = -1 gives w = -1; radius 1/a* = {s(1 / astar, 8)}"
)
with mp.workdps(30):
    W03 = lambertw(mpf("0.3")).real

    def wser(n):
        return sum(mpf(-k) ** (k - 1) / mp.factorial(k) * mpf("0.3") ** k for k in range(1, n + 1))

    n8 = next(n for n in range(1, 300) if all(abs(wser(m) - W03) < mpf("0.5e-8") * W03 for m in (n, n + 1, n + 2)))
    print(
        f"first article: Taylor series of W at 0.3 needs {n8} terms for 8 digits; 160 terms give relative error"
        f" {s(abs(wser(160) - W03) / W03, 2)}"
    )

# ------------------------------------------------------------------ 10. bounds for the large root
section("10. The large root between two named roots")
for a in (mpf(10), mpf(49), mpf(1000), mpf(10) ** 6):
    x1, x2, _, _ = core.roots(a)
    print(
        f"a = {s(a, 5):>7}: r(a) = exp(W(ln a)) = {s(core.r_bound(a), 8)} < x2 = {s(x2, 8)} < s(a) = {s(core.s_bound(a), 8)}"
        f"   1/h(x2) = {s(1 / core.h(x2), 5)}"
    )

# ------------------------------------------------------------------ 11. certificates
section("11. Certified enclosures (interval Newton, 60 digits)")
encl, widths = core.certified_constants()
for k, X in encl.items():
    d = core.common_digits(X)
    print(f"{k:7s} {d[:52]}   ({len(d.replace('.', '')) - 1} digits shared by both ends)")
for k, w in widths.items():
    print(f"widths {k:7s}", ", ".join(mp.nstr(t, 2) for t in w))
flip = core.flip_coefficient_enclosure()
for k in ("psi'", "flip", "dmu/da"):
    X = flip[k]
    print(
        f"{k:7s} at (x*, a_PD): [{mp.nstr(core.to_mpf(X.a), 15)}, {mp.nstr(core.to_mpf(X.b), 15)}],"
        f" width {mp.nstr(core.to_mpf(X.delta.b), 2)}"
    )
p1, c_iv, dmu_iv = flip["psi'"], flip["flip"], flip["dmu/da"]
print(f"psi' encloses -1: {p1.a <= -1 <= p1.b}; flip coefficient positive: {c_iv.a > 0}; d mu/d a negative: {dmu_iv.b < 0}")

# ------------------------------------------------------------------ 12. complex solutions
section("12. Complex solutions of z^z = a(z - 1), a = 49")
mp.dps = 30
a = mpf(49)
for m in range(0, 5):
    z = core.solve_m(a, m)
    z_old = exp(lambertw(log(a) + 2j * pi * m))
    print(
        f"m = {m}: z = {mp.nstr(z.real, 11)} + {mp.nstr(z.imag, 11)} i, |f(z)| = {mp.nstr(abs(core.f_complex(z, a)), 2)},"
        f" |G'| = {mp.nstr(abs(1 / ((z - 1) * (1 + log(z)))), 4)}; solution of z^z = 49 for the same m:"
        f" {mp.nstr(z_old.real, 8)} + {mp.nstr(z_old.imag, 8)} i"
    )
sols = [core.solve_m(a, m) for m in range(-60, 61)]
x1 = core.roots(a)[0]
print(f"max |arg z_m| for |m| <= 60: {mp.nstr(max(abs(mp.arg(z)) for z in sols), 6)}")
for box in (
    (0.3, 12.3, -18.2, 18.2),
    (0.3, 30.3, -60.2, 60.2),
    (-30.3, -0.3, 0.3, 60.2),
    (-30.3, -0.3, -60.2, -0.3),
    (-0.3, 0.3, 0.3, 60.2),
):
    n = core.zero_count(a, *[mpf(t) for t in box])
    listed = sum(1 for z in sols + [x1] if box[0] < z.real < box[1] and box[2] < z.imag < box[3])
    print(f"rectangle [{box[0]}, {box[1]}] x [{box[2]}, {box[3]}]: quadrature estimate {abs(float(n)):.6f}, listed {listed}")

# ------------------------------------------------------------------ 13. corrections to the first article
section("13. Checks behind the corrections to the first article")
mp.dps = 25
for k in (mpf("1.2"), mpf("1.4")):
    c_ = log(k)
    zs = [exp(lambertw(c_ + 2j * pi * m)) for m in range(-60, 61)]
    for box in ((0.3, 12.3, -18.2, 18.2), (-12.3, -0.3, 0.3, 18.2), (-12.3, -0.3, -18.2, -0.3)):
        n = core.zero_count(k, *[mpf(t) for t in box], pieces=8, shift=False)
        listed = sum(1 for z in zs if box[0] < z.real < box[1] and box[2] < z.imag < box[3])
        print(f"z^z = {s(k, 3)} (between 1 and e^(1/e)), rectangle {box}: quadrature estimate {abs(float(n)):.3f}, W0 list {listed}")
x_small = exp(lambertw(log(mpf("0.8")), -1).real)
print(f"z^z = 0.8 has the second real root exp(W-1(ln 0.8)) = {s(x_small, 6)}, outside the W0 list")
with mp.workdps(30):
    e_ = mp.e
    kmin = exp(-1 / e_)
    lnk = log(kmin) + log(1 + mpf(10) ** -12)
    p_ = sqrt(2 * (1 + e_ * lnk))
    print(
        f"first article, k = k_min(1 + 1e-12): p = {s(p_, 5)}, factor for a relative error in ln k 1/p = {s(1 / p_, 3)}"
        f" (condition number in k: e/p = {s(e_ / p_, 3)})"
    )

# the boundary k = e^e of the first article's iterations B (x <- k^(1/x)) and A (x <- ln k / ln x)
with mp.workdps(40):
    e_ = mp.e
    k_ee = exp(e_)
    for name, f in (("B: x <- k^(1/x)    ", core.tower_map), ("A: x <- ln k / ln x", core.tower_inverse)):
        d1, beta, gamma, kappa, _ = core.flip_coefficients(lambda t, f=f: f(t, k_ee), e_)
        print(
            f"first article, k = e^e, {name}: multiplier {s(d1, 12)}, beta = {s(beta, 10)}, gamma = {s(gamma, 10)}, kappa = {s(kappa, 10)}"
        )
    print(
        f"  exact for B: beta = 3/(2e) = {s(3 / (2 * e_), 10)}, gamma = -13/(6e^2) = {s(-13 / (6 * e_**2), 10)},"
        f" kappa = 9/(4e^2) - 13/(6e^2) = 1/(12e^2) = {s(1 / (12 * e_**2), 10)}; A has kappa = -1/(12e^2)"
    )
with mp.workdps(20):
    errs = core.errors_along_orbit(lambda t: core.tower_map(t, k_ee), e_, mpf(3), (1000, 10000, 100000))
    for n, err in errs.items():
        print(
            f"  B from x = 3, n = {n:>6}: |x_n - e| = {s(err, 4)}, predicted e sqrt(6/n) = {s(e_ * sqrt(6 / mpf(n)), 4)},"
            f" n |x_n - e|^2 = {s(n * err**2, 5)} (limit 6e^2 = {s(6 * e_**2, 5)})"
        )
    errs = core.errors_along_orbit(lambda t: core.tower_inverse(t, k_ee), e_, e_ + mpf("0.01"), (10000, 100000))
    print("  A from x = e + 0.01: |x_n - e| = " + ", ".join(f"{s(err, 5)} after {n} steps" for n, err in errs.items()) + " (moving away)")
with mp.workdps(30):
    print("two-cycles a^b = b^a = k of x <- k^(1/x), a = (1 + 1/s)^s, b = (1 + 1/s)^(s + 1), u = ln(1 + 1/s):")
    for s_ in (mpf(1), mpf(10), mpf(100), mpf(1000)):
        u = log(1 + 1 / s_)
        a_, b_ = (1 + 1 / s_) ** s_, (1 + 1 / s_) ** (s_ + 1)
        lnk = b_ * log(a_)
        print(
            f"  s = {s(s_, 4):>5}: a = {s(a_, 8)}, b = {s(b_, 8)}, k = {s(exp(lnk), 10)},"
            f" ln ln k - 1 = {s(log(lnk) - 1, 5)}, formula {s(core.cycle_family_lnlnk(u) - 1, 5)}"
        )
    us = [mpf(10) ** (-6 + 8 * mpf(i) / 399) for i in range(400)]
    vals = [core.cycle_family_lnlnk(u) for u in us]
    slope_err = max(abs(core.cycle_family_slope(u) - mp.diff(core.cycle_family_lnlnk, u)) / core.cycle_family_slope(u) for u in us[::40])
    print(
        f"  on 400 values of u from 1e-6 to 100: ln ln k - 1 between {s(min(vals) - 1, 4)} and {s(max(vals) - 1, 4)},"
        f" strictly increasing: {all(y > x for x, y in zip(vals, vals[1:], strict=False))};"
        f" slope formula against numerical derivative, max relative difference {s(slope_err, 3)}"
    )
    print(f"  so k > e^e = {s(exp(mp.e), 12)} on every two-cycle: none at k = e^e, and exactly one for each k > e^e")
