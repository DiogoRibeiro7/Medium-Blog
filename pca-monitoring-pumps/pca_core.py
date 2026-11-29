"""Principal component analysis from the covariance matrix, PCA process monitoring, and the
alternatives compared in the article.

Everything the article computes goes through this module:

1. PCA by the eigendecomposition of the sample covariance matrix (and the SVD check).
2. The projected variance of a unit direction, w'Sw, as a function of its angle.
3. Monitoring statistics: Hotelling's T² on the retained scores and the squared prediction
   error (SPE, also called Q) on the residual; their combined index; empirical thresholds.
4. The Jackson-Mudholkar limit for SPE, and the limit as SKAB's own implementation computes it.
5. A simulated pump fleet that follows the affinity laws, with two injected faults.
6. The detectors: PCA (global and per speed band or operating point), an operating-condition
   residual model, k-nearest neighbours, kernel PCA and an isolation forest.
7. Loading SKAB and labelling its operating points.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA, KernelPCA
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.neighbors import NearestNeighbors

# --------------------------------------------------------------------------------------------
# 1. PCA from the covariance matrix
# --------------------------------------------------------------------------------------------


def pca_eig(X):
    """Centre X, form the sample covariance S = X'X/(n-1) and return (mean, eigenvalues,
    eigenvectors) sorted by decreasing eigenvalue. Eigenvector signs are fixed so that the
    largest absolute loading of each vector is positive."""
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)
    Xc = X - mean
    S = Xc.T @ Xc / (len(X) - 1)
    lam, V = np.linalg.eigh(S)
    order = np.argsort(lam)[::-1]
    lam, V = lam[order], V[:, order]
    signs = np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(V.shape[1])])
    return mean, lam, V * signs


def pca_svd(X):
    """The same decomposition from the SVD of the centred data: X = U Σ V', λ = σ²/(n-1)."""
    X = np.asarray(X, dtype=float)
    Xc = X - X.mean(axis=0)
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    V = Vt.T
    signs = np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(V.shape[1])])
    return s**2 / (len(X) - 1), V * signs


def projected_variance(S, theta):
    """Variance w'Sw of the scores on the unit vector w = (cos θ, sin θ), for a 2×2 S."""
    c, s = np.cos(theta), np.sin(theta)
    return S[0, 0] * c * c + 2 * S[0, 1] * c * s + S[1, 1] * s * s


def first_axis_angle(S):
    """Angle of the first principal axis of a 2×2 covariance: ½ atan2(2 s12, s11 − s22)."""
    return 0.5 * np.arctan2(2 * S[0, 1], S[0, 0] - S[1, 1])


# --------------------------------------------------------------------------------------------
# 2. Monitoring statistics
# --------------------------------------------------------------------------------------------


class PCAMonitor:
    """PCA monitor on standardised data: T² on the first k scores, SPE on the residual.

    k is either an integer or a share of variance (the smallest k whose cumulative share
    reaches it, as scikit-learn and SKAB's implementation choose it)."""

    def __init__(self, k):
        self.k = k

    def fit(self, Z):
        self.pca = PCA(n_components=self.k, svd_solver="full").fit(Z)
        self.lam = self.pca.explained_variance_
        self.n_components = self.pca.n_components_
        return self

    def statistics(self, Z):
        T = self.pca.transform(Z)
        R = Z - self.pca.inverse_transform(T)
        return (T**2 / self.lam).sum(axis=1), (R**2).sum(axis=1)

    def calibrate(self, Zcal, q=0.99):
        """Scale each statistic by its empirical q-quantile on healthy calibration data, so
        the combined index T²/t + SPE/s weighs the two equally (after Yue and Qin 2001)."""
        t2, spe = self.statistics(Zcal)
        self.t2_ref, self.spe_ref = np.quantile(t2, q), np.quantile(spe, q)
        return self

    def spe(self, Z):
        return self.statistics(Z)[1]

    def combined(self, Z):
        t2, spe = self.statistics(Z)
        return t2 / self.t2_ref + spe / self.spe_ref


def threshold(healthy_scores, q=0.99):
    """Alarm threshold: the q-quantile of the score on healthy calibration data."""
    return float(np.quantile(healthy_scores, q))


def jackson_mudholkar_limit(residual_eigenvalues, alpha):
    """Upper limit for SPE at false-alarm probability alpha (Jackson and Mudholkar 1979):
    θ_i = Σ λ_j^i over the discarded eigenvalues, h0 = 1 − 2θ1θ3/(3θ2²)."""
    lam = np.asarray(residual_eigenvalues, dtype=float)
    t1, t2, t3 = (np.sum(lam**i) for i in (1, 2, 3))
    h0 = 1 - 2 * t1 * t3 / (3 * t2**2)
    c = stats.norm.ppf(1 - alpha)
    return t1 * (c * np.sqrt(2 * t2 * h0**2) / t1 + 1 + t2 * h0 * (h0 - 1) / t1**2) ** (1 / h0)


def skab_implementation_limit(Z, n_components, p_value=0.999):
    """The SPE limit as computed by SKAB's T2 class (core/t2.py, _q_ucl, commit b2c0d46):
    eigenvalues from numpy.linalg.eig in the order it returns them, θ_i = (Σ_{j ≥ k} w_j)^i
    instead of Σ w_j^i, and the normal quantile found on a grid of 10,000 points in [0, 15]."""
    w, _ = np.linalg.eig(np.cov(Z.T))
    w = np.real(w)
    total = sum(w[i] for i in range(n_components, len(w)))
    t1, t2, t3 = total, total**2, total**3
    h0 = 1 - 2 * t1 * t3 / (3 * t2**2)
    grid = np.linspace(0, 15, 10000)
    c = grid[stats.norm.cdf(grid) < p_value][-1]
    return t1 * (1 + (c * h0 * np.sqrt(2 * t2) / t1) + t2 * h0 * (h0 - 1) / t1**2) ** (1 / h0)


# --------------------------------------------------------------------------------------------
# 3. A simulated pump fleet
# --------------------------------------------------------------------------------------------

PUMP_SENSORS = [
    "flow",
    "discharge_pressure",
    "power",
    "motor_current",
    "vibration",
    "bearing_temp",
    "motor_temp",
    "suction_pressure",
]
PUMP_NOISE = np.array([0.01, 0.01, 0.01, 0.015, 0.02, 0.015, 0.015, 0.01])


def pump_curves(s, ta):
    """Noise-free healthy sensor values at speed s (share of maximum) and ambient temperature
    ta (standardised). Flow ∝ s, head ∝ s², power ∝ s³ (the affinity laws); motor efficiency
    varies with speed; vibration has a structural resonance near 75% speed; bearing
    temperature saturates with speed; temperatures rise with ambient temperature."""
    eff = 0.55 + 0.4 * s - 0.25 * s**2
    return np.column_stack(
        [
            s,
            s**2,
            s**3,
            s**3 / eff,
            0.1 + 0.5 * s**2 + 0.3 * np.exp(-(((s - 0.75) / 0.05) ** 2)),
            0.5 * (1 - np.exp(-4 * s)) + 0.15 * ta,
            0.6 * s**3 + 0.15 * ta,
            1 - 0.3 * s**2,
        ]
    )


def simulate_pumps(rng, n, fault=None):
    """n hourly readings from healthy pumps, or from pumps with a fault:
    'bearing' adds 0.08 to vibration and 0.05 to bearing temperature;
    'impeller' multiplies flow by 0.96 and discharge pressure by 0.93 at unchanged power."""
    s = rng.uniform(0.3, 1.0, n)
    ta = rng.normal(size=n)
    X = pump_curves(s, ta) + rng.normal(size=(n, len(PUMP_SENSORS))) * PUMP_NOISE
    if fault == "bearing":
        X[:, 4] += 0.08
        X[:, 5] += 0.05
    elif fault == "impeller":
        X[:, 0] *= 0.96
        X[:, 1] *= 0.93
    elif fault is not None:
        raise ValueError(fault)
    return X, s, ta


# --------------------------------------------------------------------------------------------
# 4. Alternatives to a single PCA
# --------------------------------------------------------------------------------------------


class ConditionModel:
    """Predict every sensor from the operating conditions with a flexible regression fitted to
    healthy data, then score the Mahalanobis distance of the prediction errors."""

    def fit(self, C, X):
        self.models = [
            HistGradientBoostingRegressor(max_iter=300, early_stopping=False, random_state=0).fit(C, X[:, j])
            for j in range(X.shape[1])
        ]
        R = self.residuals(C, X)
        self.icov = np.linalg.inv(np.cov(R, rowvar=False))
        return self

    def residuals(self, C, X):
        return X - np.column_stack([m.predict(C) for m in self.models])

    def score(self, C, X):
        R = self.residuals(C, X)
        return np.einsum("ij,jk,ik->i", R, self.icov, R)


class BandedPCA:
    """One PCA monitor per band of a known operating variable (local linear PCA)."""

    def __init__(self, edges, k=0.95):
        self.edges = np.asarray(edges)
        self.k = k

    def band(self, u):
        return np.clip(np.searchsorted(self.edges, u, side="right") - 1, 0, len(self.edges) - 2)

    def fit(self, u, Z, ucal, Zcal):
        b, bc = self.band(u), self.band(ucal)
        self.monitors = {}
        for j in np.unique(b):
            self.monitors[j] = PCAMonitor(self.k).fit(Z[b == j]).calibrate(Zcal[bc == j])
        return self

    def score(self, u, Z):
        b = self.band(u)
        out = np.empty(len(Z))
        for j, m in self.monitors.items():
            mask = b == j
            if mask.any():
                out[mask] = m.combined(Z[mask])
        return out


class KNNScore:
    """Mean distance to the k nearest healthy training points."""

    def __init__(self, k=10):
        self.k = k

    def fit(self, Z):
        self.nn = NearestNeighbors(n_neighbors=self.k).fit(Z)
        return self

    def score(self, Z):
        return self.nn.kneighbors(Z)[0].mean(axis=1)


class KernelPCAScore:
    """Reconstruction error of RBF kernel PCA (pre-image by kernel ridge regression)."""

    def __init__(self, gamma, n_components):
        self.gamma, self.n_components = gamma, n_components

    def fit(self, Z):
        self.kp = KernelPCA(
            n_components=self.n_components,
            kernel="rbf",
            gamma=self.gamma,
            fit_inverse_transform=True,
            alpha=1e-3,
            eigen_solver="dense",
        ).fit(Z)
        return self

    def score(self, Z):
        return ((Z - self.kp.inverse_transform(self.kp.transform(Z))) ** 2).sum(axis=1)


class IForestScore:
    def fit(self, Z):
        self.f = IsolationForest(n_estimators=300, random_state=0).fit(Z)
        return self

    def score(self, Z):
        return -self.f.score_samples(Z)


# --------------------------------------------------------------------------------------------
# 5. SKAB
# --------------------------------------------------------------------------------------------

SKAB_SENSORS = [
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS",
]
SKAB_SHORT = ["vib1", "vib2", "current", "pressure", "motor_temp", "fluid_temp", "voltage", "flow"]
OPERATING_POINTS = {"2020-02-08": "high", "2020-03-01": "medium", "2020-03-09": "low"}


def load_skab(data_dir):
    """Return a dict run name -> DataFrame (sensors, anomaly label, operating point). The
    operating point is the day the run was recorded; the three days ran the loop at three
    clearly different flow levels."""
    data_dir = Path(data_dir)
    runs = {}
    for path in sorted(data_dir.rglob("*.csv")):
        df = pd.read_csv(path, sep=";", index_col="datetime", parse_dates=True)
        name = str(path.relative_to(data_dir))[:-4]
        if "anomaly" not in df:
            df["anomaly"] = 0.0
            df["changepoint"] = 0.0
        df["point"] = OPERATING_POINTS[df.index[0].strftime("%Y-%m-%d")]
        runs[name] = df
    return runs


def healthy_segment(df):
    """The readings before the first labelled anomaly (the whole run if there is none)."""
    a = df["anomaly"].to_numpy()
    end = int(np.argmax(a)) if a.any() else len(a)
    return df.iloc[:end]


def smooth(score, window=5):
    """Trailing mean over the last `window` readings (applied to every detector alike)."""
    return pd.Series(score).rolling(window, min_periods=1).mean().to_numpy()


def family(name):
    if name.startswith("valve1"):
        return "inlet valve"
    if name.startswith("valve2"):
        return "outlet valve"
    i = int(name.split("/")[1])
    if i <= 4:
        return "leak or addition"
    if i <= 9:
        return "rotor imbalance"
    if i <= 11:
        return "water added"
    if i <= 13:
        return "cavitation"
    return "warm water"
