"""Every number in the article, printed in the order the article uses them.

    python pca_numbers.py > output.txt

Section 1 is the two-variable illustration of what a principal component is. Section 2 is the
simulated pump fleet. Section 3 is the SKAB testbed (run fetch_data.py first). The arrays the
figures need are written to results/ (not committed).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import pca_core as P

warnings.filterwarnings("ignore", category=UserWarning)
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def header(title):
    print()
    print("=" * 96)
    print(title)
    print("=" * 96)


# ============================================================================================
# 1. What a principal component is: two variables
# ============================================================================================


def section_two_variables():
    header("1. Two variables: the first principal component maximises the projected variance")
    rng = np.random.default_rng(11)
    n = 200
    u, v = rng.normal(size=n) * 2.0, rng.normal(size=n) * 0.7
    a = np.pi / 6
    X = np.column_stack([u * np.cos(a) - v * np.sin(a), u * np.sin(a) + v * np.cos(a)])
    mean, lam, V = P.pca_eig(X)
    S = np.cov(X, rowvar=False)
    theta1 = np.degrees(P.first_axis_angle(S)) % 180
    grid = np.radians(np.arange(0, 180, 0.1))
    var = P.projected_variance(S, grid)
    print(f"n = {n}; sample covariance s11 = {S[0, 0]:.3f}, s12 = {S[0, 1]:.3f}, s22 = {S[1, 1]:.3f}")
    print(f"eigenvalues: lambda1 = {lam[0]:.3f}, lambda2 = {lam[1]:.3f}; trace = {lam.sum():.3f}")
    print(f"first axis at {theta1:.1f} degrees; PC1 keeps {pct(lam[0] / lam.sum())} of the total variance")
    print(f"loadings PC1 = ({V[0, 0]:.3f}, {V[1, 0]:.3f}); PC2 = ({V[0, 1]:.3f}, {V[1, 1]:.3f})")
    print(
        f"grid of angles: maximum projected variance {var.max():.3f} at {np.degrees(grid[var.argmax()]):.1f} deg, "
        f"minimum {var.min():.3f} at {np.degrees(grid[var.argmin()]):.1f} deg"
    )
    print(f"variance on the x axis (0 deg) {var[0]:.3f}; on the diagonal (45 deg) {var[450]:.3f}")
    lam_svd, V_svd = P.pca_svd(X)
    print(f"SVD check: largest |lambda_eig - lambda_svd| = {np.abs(lam - lam_svd).max():.1e}")
    print("two standardised variables with correlation rho: eigenvalues 1 + rho and 1 - rho")
    for rho in (0.3, 0.6, 0.9):
        R = np.array([[1, rho], [rho, 1]])
        w, _ = np.linalg.eigh(R)
        print(f"  rho = {rho}: eigenvalues {w[1]:.2f} and {w[0]:.2f}; PC1 keeps {pct((1 + rho) / 2, 0)}")
    np.savez(RESULTS / "two_variables.npz", X=X, lam=lam, V=V, mean=mean, grid=grid, var=var, theta1=theta1)


# ============================================================================================
# 2. The simulated pump fleet
# ============================================================================================


def section_pumps():
    header("2. A simulated pump fleet: healthy readings lie on a curved surface")
    rng = np.random.default_rng(7)
    Xtr, s_tr, ta_tr = P.simulate_pumps(rng, 20_000)
    Xcal, s_cal, ta_cal = P.simulate_pumps(rng, 10_000)
    Xok, s_ok, ta_ok = P.simulate_pumps(rng, 10_000)
    Xa, s_a, ta_a = P.simulate_pumps(rng, 5_000, "bearing")
    Xb, s_b, ta_b = P.simulate_pumps(rng, 5_000, "impeller")
    sc = StandardScaler().fit(Xtr)
    Ztr, Zcal, Zok, Za, Zb = (sc.transform(m) for m in (Xtr, Xcal, Xok, Xa, Xb))
    print("readings: 20,000 healthy for fitting, 10,000 healthy for calibration, 10,000 healthy for testing,")
    print("5,000 with bearing wear and 5,000 with impeller wear; speed uniform on [0.3, 1.0]")
    print(
        f"noise standard deviations: {', '.join(f'{n} {s}' for n, s in zip(P.PUMP_SENSORS, P.PUMP_NOISE, strict=True))}"
    )

    _, lam, V = P.pca_eig(Ztr)
    share = lam / lam.sum()
    print(f"eigenvalues of the correlation matrix: {', '.join(f'{x:.4f}' for x in lam)}")
    print(f"share of variance: {', '.join(pct(x, 2) for x in share)}")
    print(f"cumulative: {', '.join(pct(x, 2) for x in np.cumsum(share))}")
    for j in range(2):
        z = Ztr @ V[:, j]
        print(
            f"PC{j + 1} loadings: "
            + ", ".join(f"{n} {w:+.2f}" for n, w in zip(P.PUMP_SENSORS, V[:, j], strict=True))
            + f"; corr with speed {np.corrcoef(z, s_tr)[0, 1]:+.3f}, with ambient {np.corrcoef(z, ta_tr)[0, 1]:+.3f}"
        )
    k95 = int(np.searchsorted(np.cumsum(share), 0.95) + 1)
    print(f"the 95% rule keeps k = {k95}")

    header("2a. PCA monitoring at a 1% false-alarm rate, k = 1 to 7")
    rows = {}
    for k in range(1, 8):
        m = P.PCAMonitor(k).fit(Ztr).calibrate(Zcal)
        for stat in ("spe", "combined"):
            f = m.spe if stat == "spe" else m.combined
            thr = P.threshold(f(Zcal))
            fa, da, db = ((f(Z) > thr).mean() for Z in (Zok, Za, Zb))
            rows[(k, stat)] = (fa, da, db)
            name = "SPE alone" if stat == "spe" else "T2 + SPE"
            print(
                f"k = {k} ({pct(np.cumsum(share)[k - 1], 2)} of variance), {name:9s}: false alarms {pct(fa)}, "
                f"bearing {pct(da)}, impeller {pct(db)}"
            )
    best_a = max(range(1, 8), key=lambda k: rows[(k, "combined")][1])
    best_b = max(range(1, 8), key=lambda k: rows[(k, "combined")][2])
    print(
        f"T2 + SPE, best k for bearing wear: {best_a} ({pct(rows[(best_a, 'combined')][1])} bearing, "
        f"{pct(rows[(best_a, 'combined')][2])} impeller)"
    )
    print(
        f"T2 + SPE, best k for impeller wear: {best_b} ({pct(rows[(best_b, 'combined')][1])} bearing, "
        f"{pct(rows[(best_b, 'combined')][2])} impeller)"
    )

    header(f"2b. Where the false alarms of the 95% rule (k = {k95}, SPE) come from")
    m = P.PCAMonitor(k95).fit(Ztr).calibrate(Zcal)
    thr = P.threshold(m.spe(Zcal))
    alarm = m.spe(Zok) > thr
    edges = np.round(np.arange(0.3, 1.01, 0.05), 2)
    band = np.clip(np.searchsorted(edges, s_ok, side="right") - 1, 0, len(edges) - 2)
    for j in range(len(edges) - 1):
        mask = band == j
        print(
            f"speed {edges[j]:.2f}-{edges[j + 1]:.2f}: alarm rate {pct(alarm[mask].mean())}, "
            f"share of all alarms {pct(alarm[mask].sum() / alarm.sum())}"
        )
    in_res = (s_ok >= 0.70) & (s_ok < 0.80)
    print(
        f"speed 0.70-0.80 holds {pct(in_res.mean())} of readings and {pct(alarm[in_res].sum() / alarm.sum())} "
        f"of the alarms"
    )
    spe_cal = m.spe(Zcal)
    res_mask = (s_cal >= 0.72) & (s_cal < 0.78)
    print(
        f"median SPE of healthy readings: {np.median(spe_cal[~res_mask]):.3f} away from the resonance, "
        f"{np.median(spe_cal[res_mask]):.3f} at speed 0.72-0.78; threshold {thr:.3f}"
    )
    curve_spe = m.spe(sc.transform(P.pump_curves(s_cal, ta_cal)))
    print(
        f"SPE of the noise-free healthy curve itself: median {np.median(curve_spe):.3f}, "
        f"99th percentile {np.quantile(curve_spe, 0.99):.3f} (all of it is curvature, none is noise)"
    )
    m2 = P.PCAMonitor(2).fit(Ztr)
    grid_s = np.linspace(0.3, 1.0, 141)
    Zcurve = sc.transform(P.pump_curves(grid_s, np.zeros_like(grid_s)))
    np.savez(
        RESULTS / "pumps_curve.npz",
        Xtr=Xtr[:4000],
        s_tr=s_tr[:4000],
        grid_s=grid_s,
        recon=sc.inverse_transform(m2.pca.inverse_transform(m2.pca.transform(Zcurve))),
        curve=P.pump_curves(grid_s, np.zeros_like(grid_s)),
        s_cal=s_cal,
        spe_cal=spe_cal,
        thr=thr,
        k95=k95,
    )

    header("2c. Alternatives at the same 1% false-alarm rate")
    out = {}

    def report(name, f_cal, f_ok, f_a, f_b):
        thr = P.threshold(f_cal)
        fa, da, db = ((x > thr).mean() for x in (f_ok, f_a, f_b))
        out[name] = (fa, da, db)
        print(f"{name:48s} false alarms {pct(fa)}, bearing {pct(da)}, impeller {pct(db)}")

    for k in (k95, best_a):
        m = P.PCAMonitor(k).fit(Ztr).calibrate(Zcal)
        report(f"PCA T2 + SPE, k = {k}", *(m.combined(Z) for Z in (Zcal, Zok, Za, Zb)))

    C = lambda s, ta: np.column_stack([s, ta])  # noqa: E731
    cm = P.ConditionModel().fit(C(s_tr, ta_tr), Xtr)
    report(
        "Operating-condition model + Mahalanobis",
        cm.score(C(s_cal, ta_cal), Xcal),
        cm.score(C(s_ok, ta_ok), Xok),
        cm.score(C(s_a, ta_a), Xa),
        cm.score(C(s_b, ta_b), Xb),
    )
    edges10 = np.round(np.arange(0.3, 1.01, 0.1), 2)
    bp = P.BandedPCA(edges10, k=0.95).fit(s_tr, Ztr, s_cal, Zcal)
    report(
        "PCA per speed band of 0.1 (95% rule in each)",
        bp.score(s_cal, Zcal),
        bp.score(s_ok, Zok),
        bp.score(s_a, Za),
        bp.score(s_b, Zb),
    )
    print(f"  components kept per band: {', '.join(str(m.n_components) for m in bp.monitors.values())}")
    knn = P.KNNScore(10).fit(Ztr)
    report("10-nearest-neighbour distance", *(knn.score(Z) for Z in (Zcal, Zok, Za, Zb)))
    idx = np.random.default_rng(0).choice(len(Ztr), 3000, replace=False)
    kp_rows = []
    for gamma in (0.05, 0.2, 1.0):
        for nc in (5, 20):
            kp = P.KernelPCAScore(gamma, nc).fit(Ztr[idx])
            report(f"Kernel PCA, gamma {gamma}, {nc} components", *(kp.score(Z) for Z in (Zcal, Zok, Za, Zb)))
            kp_rows.append(out[f"Kernel PCA, gamma {gamma}, {nc} components"])
    kp_rows = np.array(kp_rows)
    print(
        f"  kernel PCA range over the six settings: bearing {pct(kp_rows[:, 1].min())} to "
        f"{pct(kp_rows[:, 1].max())}, impeller {pct(kp_rows[:, 2].min())} to {pct(kp_rows[:, 2].max())}"
    )
    iso = P.IForestScore().fit(Ztr)
    report("Isolation forest", *(iso.score(Z) for Z in (Zcal, Zok, Za, Zb)))

    cm_res = cm.residuals(C(s_a, ta_a), Xa)
    print(
        f"operating-condition model, bearing wear: mean residual vibration {cm_res[:, 4].mean():+.3f}, "
        f"bearing temperature {cm_res[:, 5].mean():+.3f}"
    )
    cm_res_b = cm.residuals(C(s_b, ta_b), Xb)
    print(
        f"operating-condition model, impeller wear: mean residual flow {cm_res_b[:, 0].mean():+.3f}, "
        f"discharge pressure {cm_res_b[:, 1].mean():+.3f}, power {cm_res_b[:, 2].mean():+.3f}"
    )
    np.savez(
        RESULTS / "pumps_results.npz",
        ks=np.arange(1, 8),
        spe=np.array([rows[(k, "spe")] for k in range(1, 8)]),
        combined=np.array([rows[(k, "combined")] for k in range(1, 8)]),
        cum=np.cumsum(share),
        k95=k95,
        alt_names=np.array(list(out.keys())),
        alt=np.array(list(out.values())),
    )


# ============================================================================================
# 3. SKAB
# ============================================================================================


def section_skab():
    runs = P.load_skab(HERE / "data" / "skab")
    S = P.SKAB_SENSORS
    names = [n for n in runs if n != "anomaly-free/anomaly-free"]
    header("3. SKAB: one testbed, three operating points")
    total = sum(len(df) for df in runs.values())
    anom = sum(int(df["anomaly"].sum()) for df in runs.values())
    print(f"runs: {len(runs)} ({len(names)} with one labelled anomaly each, 1 anomaly-free); {total:,} seconds")
    print(f"labelled anomalous seconds: {anom:,} ({pct(anom / total)})")
    steps = np.concatenate([np.diff(df.index.to_numpy()).astype("timedelta64[s]").astype(int) for df in runs.values()])
    print(
        f"timestamps: {(steps == 0).sum()} duplicates; {(steps > 1).sum():,} steps longer than one second "
        f"(longest {steps.max()} s); counts below are readings, nominally one per second"
    )
    print("anomaly families: " + ", ".join(f"{f} {sum(P.family(n) == f for n in names)}" for f in FAMILIES))
    healthy = {n: P.healthy_segment(df) for n, df in runs.items()}
    for point in ("high", "medium", "low"):
        rs = [n for n in runs if runs[n]["point"].iloc[0] == point]
        H = np.vstack([healthy[n][S].to_numpy() for n in rs])
        med = np.median(H, axis=0)
        print(
            f"{point:6s}: {len(rs):2d} runs, {len(H):,} healthy seconds; median flow {med[7]:.1f} L/min, "
            f"current {med[2]:.2f} A, vibration {med[0]:.3f} g, motor temperature "
            f"{np.quantile(H[:, 4], 0.05):.1f}-{np.quantile(H[:, 4], 0.95):.1f} C (5th-95th percentile)"
        )

    Hall = np.vstack([healthy[n][S].to_numpy() for n in runs])
    pts = np.concatenate([np.repeat(runs[n]["point"].iloc[0], len(healthy[n])) for n in runs])
    Z = StandardScaler().fit_transform(Hall)
    between = []
    for j in range(len(S)):
        grand = Z[:, j].mean()
        ss_b = sum(((Z[pts == p, j].mean() - grand) ** 2) * (pts == p).sum() for p in ("high", "medium", "low"))
        between.append(ss_b / ((Z[:, j] - grand) ** 2).sum())
    print(
        "share of each sensor's healthy variance that lies between the operating points: "
        + ", ".join(f"{s} {pct(b, 0)}" for s, b in zip(P.SKAB_SHORT, between, strict=True))
    )
    print(f"between-point share of the total standardised variance: {pct(np.mean(between))}")
    _, lam, V = P.pca_eig(Z)
    share = lam / lam.sum()
    print(f"global PCA of all healthy seconds: shares {', '.join(pct(x) for x in share)}")
    print(f"cumulative {', '.join(pct(x) for x in np.cumsum(share))}")
    print("PC1 loadings: " + ", ".join(f"{s} {w:+.2f}" for s, w in zip(P.SKAB_SHORT, V[:, 0], strict=True)))
    print("PC2 loadings: " + ", ".join(f"{s} {w:+.2f}" for s, w in zip(P.SKAB_SHORT, V[:, 1], strict=True)))
    z1 = Z @ V[:, 0]
    grand = z1.mean()
    r2 = (
        sum(((z1[pts == p].mean() - grand) ** 2) * (pts == p).sum() for p in ("high", "medium", "low"))
        / ((z1 - grand) ** 2).sum()
    )
    print(f"share of the PC1 score variance explained by the operating point: {pct(r2)}")
    for p in ("high", "medium", "low"):
        print(f"  PC1 score at the {p} point: median {np.median(z1[pts == p]):+.2f}")
    sd_pool = Hall[:, 7].std()
    sd_low = Hall[pts == "low", 7].std()
    print(
        f"flow: pooled standard deviation {sd_pool:.1f} L/min, within the low point {sd_low:.2f} L/min "
        f"(ratio {sd_pool / sd_low:.0f})"
    )
    gidx = np.random.default_rng(1).choice(len(Z), 6000, replace=False)
    np.savez(RESULTS / "skab_global_pca.npz", scores=Z[gidx] @ V[:, :2], pts=pts[gidx], share=share)

    header("3a. Leave one run out: fit on the healthy seconds of the other 34 runs, test on the held-out run")
    print("fit: first 60% of each other run's healthy segment; calibration: the last 40%;")
    print("test: the held-out run after its first 400 readings (SKAB's split); every score is a trailing")
    print("mean over 5 readings; every threshold is the 99th percentile of the calibration scores")
    methods = [
        "Global PCA, 85% rule",
        "Global PCA, 95% rule",
        "Global Mahalanobis (all 8 sensors)",
        "10-nearest-neighbour distance",
        "Isolation forest",
        "Operating point removed + Mahalanobis",
        "PCA per operating point, 85% rule",
        "PCA refitted on each run's first 400 s",
    ]
    rows = {m: [] for m in methods}
    ncomp = {m: [] for m in methods}
    example = {}
    for test in names:
        fit, cal, fpts, cpts = [], [], [], []
        for n, df in runs.items():
            if n == test:
                continue
            h = healthy[n]
            c = int(len(h) * 0.6)
            fit.append(h.iloc[:c][S].to_numpy())
            cal.append(h.iloc[c:][S].to_numpy())
            fpts += [df["point"].iloc[0]] * c
            cpts += [df["point"].iloc[0]] * (len(h) - c)
        Xf, Xc = np.vstack(fit), np.vstack(cal)
        fpts, cpts = np.array(fpts), np.array(cpts)
        df = runs[test]
        tpt = df["point"].iloc[0]
        Xt = df.iloc[400:][S].to_numpy()
        y = df.iloc[400:]["anomaly"].to_numpy().astype(bool)
        sc = StandardScaler().fit(Xf)
        Zf, Zc, Zt = sc.transform(Xf), sc.transform(Xc), sc.transform(Xt)
        scores = {}
        for evr, mname in ((0.85, methods[0]), (0.95, methods[1])):
            m = P.PCAMonitor(evr).fit(Zf).calibrate(Zc)
            scores[mname] = (m.combined(Zc), m.combined(Zt))
            ncomp[mname].append(m.n_components)
        icov = np.linalg.inv(np.cov(Zf, rowvar=False))

        def maha(A, icov=icov):
            return np.einsum("ij,jk,ik->i", A, icov, A)

        scores[methods[2]] = (maha(Zc), maha(Zt))
        knn = P.KNNScore(10).fit(Zf)
        scores[methods[3]] = (knn.score(Zc), knn.score(Zt))
        iso = P.IForestScore().fit(Zf)
        scores[methods[4]] = (iso.score(Zc), iso.score(Zt))
        mu = {p: Xf[fpts == p].mean(axis=0) for p in np.unique(fpts)}
        sd = {p: Xf[fpts == p].std(axis=0) for p in np.unique(fpts)}
        Rf = np.vstack([(Xf[fpts == p] - mu[p]) / sd[p] for p in np.unique(fpts)])
        Rc = np.vstack([(Xc[cpts == p] - mu[p]) / sd[p] for p in np.unique(cpts)])
        Rt = (Xt - mu[tpt]) / sd[tpt]
        icov_r = np.linalg.inv(np.cov(Rf, rowvar=False))
        scores[methods[5]] = (maha(Rc, icov_r), maha(Rt, icov_r))
        cal_local = []
        monitors = {}
        for p in np.unique(fpts):
            monitors[p] = P.PCAMonitor(0.85).fit((Xf[fpts == p] - mu[p]) / sd[p])
            monitors[p].calibrate((Xc[cpts == p] - mu[p]) / sd[p])
            cal_local.append(monitors[p].combined((Xc[cpts == p] - mu[p]) / sd[p]))
        scores[methods[6]] = (np.concatenate(cal_local), monitors[tpt].combined(Rt))
        ncomp[methods[6]].append(monitors[tpt].n_components)
        F = df.iloc[:400][S].to_numpy()
        sc4 = StandardScaler().fit(F[:240])
        m4 = P.PCAMonitor(0.85).fit(sc4.transform(F[:240])).calibrate(sc4.transform(F[240:]))
        scores[methods[7]] = (m4.combined(sc4.transform(F[240:])), m4.combined(sc4.transform(Xt)))
        ncomp[methods[7]].append(m4.n_components)
        for mname, (c, t) in scores.items():
            cs, ts = P.smooth(c), P.smooth(t)
            thr = P.threshold(cs)
            flag = ts > thr
            rows[mname].append(
                dict(
                    run=test,
                    point=tpt,
                    family=P.family(test),
                    n0=int((~y).sum()),
                    n1=int(y.sum()),
                    fa=int(flag[~y].sum()),
                    det=int(flag[y].sum()),
                    auc=roc_auc_score(y, ts),
                )
            )
            if test == EXAMPLE_RUN and mname in (methods[0], methods[5]):
                example[mname] = (ts, thr)
        if test == EXAMPLE_RUN:
            example["y"] = y

    def summary(rs):
        n0 = sum(r["n0"] for r in rs)
        n1 = sum(r["n1"] for r in rs)
        return sum(r["fa"] for r in rs) / n0, sum(r["det"] for r in rs) / n1, np.median([r["auc"] for r in rs])

    table = {}
    for mname in methods:
        fa, det, auc = summary(rows[mname])
        table[mname] = {"all": (fa, det, auc)}
        extra = f"; components kept: median {np.median(ncomp[mname]):.0f}" if ncomp[mname] else ""
        print(f"{mname:42s} false alarms {pct(fa)}, detected {pct(det)}, median AUC {auc:.3f}{extra}")
    header("3b. By operating point (false alarms / detected)")
    for mname in methods:
        parts = []
        for p in ("high", "medium", "low"):
            rs = [r for r in rows[mname] if r["point"] == p]
            fa, det, auc = summary(rs)
            table[mname][p] = (fa, det, auc)
            parts.append(f"{p} {pct(fa, 0)} / {pct(det, 0)} (AUC {auc:.2f})")
        print(f"{mname:42s} " + "; ".join(parts))
    for p in ("high", "medium", "low"):
        rs = [r for r in rows[methods[0]] if r["point"] == p]
        print(f"  {p}: {len(rs)} test runs, {sum(r['n1'] for r in rs):,} anomalous seconds")
    header("3c. By anomaly family (detected), global PCA 85% rule against the operating point removed")
    for f in FAMILIES:
        a = [r for r in rows[methods[0]] if r["family"] == f]
        b = [r for r in rows[methods[5]] if r["family"] == f]
        c = [r for r in rows[methods[6]] if r["family"] == f]
        print(
            f"{f:18s} ({len(a):2d} runs): global PCA {pct(summary(a)[1])}, operating point removed "
            f"{pct(summary(b)[1])}, PCA per point {pct(summary(c)[1])}"
        )
    low = [r for r in rows[methods[0]] if r["point"] == "low"]
    print(
        f"global PCA, low point: runs with any detected anomalous second {sum(r['det'] > 0 for r in low)} of {len(low)}"
    )

    header("3d. The SPE limit in SKAB's T2 + Q implementation against Jackson and Mudholkar's")
    ratios, ex_skab, ex_jm, n0s = [], [], [], []
    for test in names:
        df = runs[test]
        F = df.iloc[:400][S].to_numpy()
        sc5 = StandardScaler().fit(F)
        Zf5 = sc5.transform(F)
        m5 = P.PCAMonitor(0.85).fit(Zf5)
        k = m5.n_components
        w = np.sort(np.linalg.eigvalsh(np.cov(Zf5.T)))[::-1]
        jm = P.jackson_mudholkar_limit(w[k:], 0.001)
        sk = P.skab_implementation_limit(Zf5, k, 0.999)
        ratios.append(sk / jm)
        Zt5 = sc5.transform(df.iloc[400:][S].to_numpy())
        y = df.iloc[400:]["anomaly"].to_numpy().astype(bool)
        spe = m5.spe(Zt5)
        ex_skab.append((spe[~y] > sk).sum())
        ex_jm.append((spe[~y] > jm).sum())
        n0s.append((~y).sum())
    ratios = np.array(ratios)
    print(f"benchmark limit / Jackson-Mudholkar limit at 99.9%: median {np.median(ratios):.2f}, ")
    print(f"  range {ratios.min():.2f} to {ratios.max():.2f}; below 1 in {(ratios < 1).sum()} of {len(ratios)} runs")
    print(
        f"normal test seconds above the limit (SPE alone, fitted on the first 400 s): benchmark limit "
        f"{pct(sum(ex_skab) / sum(n0s))}, Jackson-Mudholkar {pct(sum(ex_jm) / sum(n0s))}"
    )
    print("SKAB's published leaderboard (README at b2c0d46, outlier detection): T-squared+Q (PCA-based)")
    print("F1 0.76, FAR 26.62%, MAR 24.92%; Isolation forest F1 0.29, FAR 2.56%, MAR 82.89%")

    np.savez(
        RESULTS / "skab_results.npz",
        methods=np.array(methods),
        table=np.array([[table[m][p] for p in ("all", "high", "medium", "low")] for m in methods]),
        ex_global=example[methods[0]][0],
        ex_global_thr=example[methods[0]][1],
        ex_point=example[methods[5]][0],
        ex_point_thr=example[methods[5]][1],
        ex_y=example["y"],
        ex_run=EXAMPLE_RUN,
    )


FAMILIES = [
    "inlet valve",
    "outlet valve",
    "leak or addition",
    "rotor imbalance",
    "water added",
    "cavitation",
    "warm water",
]
EXAMPLE_RUN = "valve1/3"


if __name__ == "__main__":
    print("Companion numbers for the article on principal components and PCA pump monitoring.")
    print("numpy, scikit-learn and pandas versions are pinned in requirements.txt.")
    section_two_variables()
    section_pumps()
    section_skab()
