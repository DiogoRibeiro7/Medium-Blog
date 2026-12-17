"""Real-data validation of Part 7 on two GLMM posteriors (cbpp and toenail), as frozen in REAL_DATA_DESIGN.md.

The posterior of (beta0, beta1, beta2, beta3, log sigma) is sampled by random-walk Metropolis with the random
effects integrated out by adaptive Gauss-Hermite quadrature. A long run gives the reference; short runs give
the 600 training draws. The flows are ``fit_flow`` and ``apply_flow`` of ``experiment.py``; the GMM and KDE
follow its rules in five dimensions. Run ``python real_data.py > real-output.txt``; it writes
``real-results.tsv``, ``real-diagnostics.tsv`` and the real-data figures, for Medium in ``figures/`` and for
print in ``figures/print/``.
"""
from __future__ import annotations

import os

# One numerical environment on every x86-64 machine with AVX2, so that the tables reproduce exactly on Intel and AMD
# runners alike: NumPy without its AVX-512 kernels, OpenBLAS on its Haswell kernels, PyTorch on AVX2, one thread.
# It must be set before NumPy is imported.
os.environ.update({'NPY_DISABLE_CPU_FEATURES': 'AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR',
                   'OPENBLAS_CORETYPE': 'Haswell', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                   'MKL_NUM_THREADS': '1', 'MKL_CBWR': 'AVX2', 'ATEN_CPU_CAPABILITY': 'avx2'})

import csv
import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from scipy.stats import binom
from sklearn.mixture import GaussianMixture

import experiment as ex

Array = ex.Array
HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parent/'data_sources'/'lme4-lgt-bayesian-posterior.json'
CACHE = HERE/'.cache'/'lme4'
CASES = ('cbpp', 'toenail')
NAMES = {'cbpp': ('intercept', 'period 2', 'period 3', 'period 4', 'log sigma'),
         'toenail': ('intercept', 'terbinafine', 'month', 'terbinafine x month', 'log sigma')}
P = 5
NODES, WEIGHTS = np.polynomial.hermite.hermgauss(25)
SEEDS = (11, 23, 37, 51, 79)
N, RELEASE, TEST, EVAL = 600, 2400, 8000, 600
REF_CHAINS, REF_BURN, REF_KEEP, REF_THIN = 8, 2000, 20000, 10
TRAIN_CHAINS, TRAIN_BURN, TRAIN_KEEP, TRAIN_THIN = 4, 500, 750, 5
MODELS = ('Gaussian', 'GMM', 'KDE', 'Mean-only', 'LGT', 'Resample', 'Reference')
METRICS = ('energy', 'mean_error', 'corr_error', 'interval_error', 'mass_error', 'predictive_energy', 'predictive_event_error', 'close')


def fetch() -> dict[str, Path]:
    """Download each pinned file once and check its size and SHA-256 on every run."""
    out = {}
    for spec in json.loads(CONTRACT.read_text(encoding='utf-8'))['files']:
        path = CACHE/spec['path']
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != spec['sha256']:
            CACHE.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(spec['url'], timeout=120) as response:
                path.write_bytes(response.read())
        body = path.read_bytes()
        if len(body) != spec['bytes'] or hashlib.sha256(body).hexdigest() != spec['sha256']:
            raise RuntimeError(f"{spec['url']}: size or SHA-256 differs from the contract")
        out[path.stem] = path
    return out


@dataclass(frozen=True)
class GLMM:
    """Binomial GLMM with one random intercept, as padded (cluster, row) arrays."""
    x: Array      # (G, R, 4) fixed-effect design
    y: Array      # (G, R) successes
    n: Array      # (G, R) trials; 0 marks padding

    @classmethod
    def build(cls, cluster: np.ndarray, x: Array, y: Array, n: Array) -> GLMM:
        groups = {c: np.flatnonzero(cluster == c) for c in dict.fromkeys(cluster)}
        r = max(len(v) for v in groups.values())
        xx, yy, nn = np.zeros((len(groups), r, x.shape[1])), np.zeros((len(groups), r)), np.zeros((len(groups), r))
        for g, ids in enumerate(groups.values()):
            xx[g, :len(ids)], yy[g, :len(ids)], nn[g, :len(ids)] = x[ids], y[ids], n[ids]
        return cls(xx, yy, nn)

    def modes(self, eta: Array, s2: Array) -> Array:
        """Conditional mode of each cluster's random effect by safeguarded Newton.

        g'(u) = sum(y - n p) - u/s2 decreases strictly, and its root lies in [s2 sum(y - n), s2 sum(y)].
        A Newton step that leaves the current bracket is replaced by bisection. (The design's eight plain
        Newton steps overshoot for toenail clusters when sigma is large; see README, deviations.)
        """
        lo, hi = s2*np.sum(self.y-self.n, axis=-1), s2*np.sum(self.y, axis=-1)
        u = np.clip(np.zeros_like(lo), lo, hi)
        dx_old = hi-lo
        for _ in range(200):
            p = expit(eta+u[..., None])
            grad = np.sum(self.y-self.n*p, axis=-1)-u/s2
            hess = -np.sum(self.n*p*(1-p), axis=-1)-1/s2
            done = np.abs(grad) < 1e-10
            if done.all():
                break
            lo, hi = np.where(grad > 0, u, lo), np.where(grad > 0, hi, u)
            step = u-grad/hess
            # rtsafe (Numerical Recipes): keep a Newton step only if it stays strictly inside the bracket and at
            # least halves the step before the last; otherwise bisect. Converged elements stay put.
            newton = (step > lo) & (step < hi) & (np.abs(2*grad) <= np.abs(dx_old*hess))
            new = np.where(newton, step, (lo+hi)/2)
            dx_old = np.where(done, dx_old, np.abs(new-u))
            u = np.where(done, u, new)
        else:
            raise FloatingPointError('Random-effect modes did not converge')
        for _ in range(2):  # polish to machine precision, so the result does not depend on when the loop stopped
            p = expit(eta+u[..., None])
            u = u-(np.sum(self.y-self.n*p, axis=-1)-u/s2)/(-np.sum(self.n*p*(1-p), axis=-1)-1/s2)
        return u

    def log_posterior(self, theta: Array) -> Array:
        """Batch (B, 5) -> (B,): AGHQ marginal likelihood (25 nodes, mode by eight Newton steps) plus priors."""
        theta = np.atleast_2d(theta)
        beta, sigma = theta[:, :4], np.exp(theta[:, 4])
        eta = np.einsum('grk,bk->bgr', self.x, beta)
        s2 = sigma[:, None]**2
        u = self.modes(eta, s2)
        p = expit(eta+u[..., None])
        scale = 1/np.sqrt(np.sum(self.n*p*(1-p), axis=-1)+1/s2)
        nodes = u[..., None]+np.sqrt(2)*scale[..., None]*NODES
        z = eta[..., None]+nodes[:, :, None, :]
        loglik = np.sum(self.y[..., None]*log_expit(z)+(self.n-self.y)[..., None]*log_expit(-z), axis=2)
        g = loglik-nodes**2/(2*s2[..., None])+NODES**2+np.log(WEIGHTS)
        top = g.max(axis=-1, keepdims=True)
        cluster = top[..., 0]+np.log(np.exp(g-top).sum(axis=-1))+np.log(np.sqrt(2)*scale)-.5*np.log(2*np.pi*s2)
        prior = -np.sum(beta**2, axis=1)/(2*25.)-sigma**2/(2*2.5**2)+theta[:, 4]
        return cluster.sum(axis=1)+prior


def load(paths: dict[str, Path], case: str) -> GLMM:
    with paths[case].open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if case == 'cbpp':
        period = np.array([int(r['period']) for r in rows])
        x = np.column_stack([np.ones(len(rows))]+[(period == k).astype(float) for k in (2, 3, 4)])
        return GLMM.build(np.array([int(r['herd']) for r in rows]), x, np.array([float(r['incidence']) for r in rows]),
                          np.array([float(r['size']) for r in rows]))
    trt = np.array([r['treatment'] == 'terbinafine' for r in rows], dtype=float)
    month = np.array([float(r['time']) for r in rows])
    x = np.column_stack((np.ones(len(rows)), trt, month, trt*month))
    y = np.array([r['outcome'] == 'moderate or severe' for r in rows], dtype=float)
    return GLMM.build(np.array([int(r['patientID']) for r in rows]), x, y, np.ones(len(rows)))


def mode_and_cov(model: GLMM) -> tuple[Array, Array]:
    """Posterior mode and the inverse negative Hessian there (central finite differences, step 1e-4)."""
    rate = float(model.y.sum()/model.n.sum())
    starts = (np.zeros(P), np.array([np.log(rate/(1-rate)), 0., 0., 0., 0.]))
    bounds = [(-20., 20.)]*4+[(-5., 3.)]
    fits = [minimize(lambda t: -float(model.log_posterior(t)[0]), s, method='L-BFGS-B', bounds=bounds,
                     options={'ftol': 1e-14, 'gtol': 1e-9, 'maxiter': 2000}) for s in starts]
    m, h = min(fits, key=lambda r: r.fun).x, 1e-4
    if np.any(np.isclose(m, [b[0] for b in bounds])) or np.any(np.isclose(m, [b[1] for b in bounds])):
        raise RuntimeError('Posterior mode on a search bound')
    e = np.eye(P)*h
    pts = np.array([m+a+b for a in e for b in e]+[m+a-b for a in e for b in e]+[m-a+b for a in e for b in e]+[m-a-b for a in e for b in e])
    f = model.log_posterior(pts).reshape(4, P, P)
    hess = (f[0]-f[1]-f[2]+f[3])/(4*h*h)
    cov = np.linalg.inv(-(hess+hess.T)/2)
    return m, (cov+cov.T)/2


def metropolis(model: GLMM, mode: Array, cov: Array, rng: np.random.Generator, chains: int, burn: int, keep: int, thin: int) -> tuple[Array, float]:
    """Random-walk Metropolis, all chains in one batch; starts at mode + 2 L z. Returns (chains, draws, 5) and acceptance."""
    chol = np.linalg.cholesky(cov)
    prop = np.linalg.cholesky(2.38**2/P*cov)
    x = mode+2*rng.normal(size=(chains, P))@chol.T
    lp = model.log_posterior(x)
    out, accepted = [], 0
    for it in range(burn+keep):
        y = x+rng.normal(size=(chains, P))@prop.T
        ly = model.log_posterior(y)
        ok = np.log(rng.random(chains)) < ly-lp
        x[ok], lp[ok] = y[ok], ly[ok]
        if it >= burn:
            accepted += int(ok.sum())
            if (it-burn+1) % thin == 0:
                out.append(x.copy())
    return np.stack(out, axis=1), accepted/(chains*keep)


def split_rhat(draws: Array) -> Array:
    """Classical split R-hat per parameter for (chains, draws, p)."""
    half = draws.shape[1]//2
    c = np.concatenate((draws[:, :half], draws[:, half:2*half]))
    n = c.shape[1]
    w = c.var(axis=1, ddof=1).mean(axis=0)
    b = n*c.mean(axis=1).var(axis=0, ddof=1)
    return np.sqrt(((n-1)/n*w+b/n)/w)


def batch_ess(draws: Array) -> Array:
    """Batch-means effective sample size per parameter, summed over chains."""
    total = np.zeros(draws.shape[2])
    for chain in draws:
        n = len(chain)
        b = int(np.sqrt(n))
        a = n//b
        means = chain[:a*b].reshape(a, b, -1).mean(axis=1)
        total += n*chain.var(axis=0, ddof=1)/(b*means.var(axis=0, ddof=1))
    return total


def evenly(x: Array, k: int) -> Array:
    return x[np.linspace(0, len(x)-1, k).round().astype(int)]


def predictive(case: str, theta: Array, z: Array, u: Array) -> Array:
    """Two predictive quantities with shared noise: z for the new cluster's effect, u for binomial draws."""
    beta, sigma = theta[:, :4], np.exp(theta[:, 4])
    effect = sigma*z
    if case == 'cbpp':
        p1, p4 = expit(beta[:, 0]+effect), expit(beta[:, 0]+beta[:, 3]+effect)
        return np.column_stack((binom.ppf(u[:, 0], 20, p1), binom.ppf(u[:, 1], 20, p4)))/20
    base = beta[:, 0]+beta[:, 1]+effect
    return np.column_stack((expit(base), expit(base+12*(beta[:, 2]+beta[:, 3]))))


def event(case: str, pred: Array) -> float:
    return float(np.mean(pred[:, 0] >= 3/20-1e-12)) if case == 'cbpp' else float(np.mean(pred[:, 1]))


def mixture_sample(model: GaussianMixture, rng: np.random.Generator, n: int) -> Array:
    ids = rng.choice(model.n_components, size=n, p=model.weights_)
    out = np.empty((n, P))
    for i, (mu, cov) in enumerate(zip(model.means_, model.covariances_)):
        mask = ids == i
        out[mask] = rng.multivariate_normal(mu, cov, int(mask.sum()))
    return out


def fit_gmm(train: Array, val: Array, seed: int) -> GaussianMixture:
    """ex.fit_gmm in five dimensions: 1, 2, 4 or 8 components by validation energy."""
    candidates = []
    for k in (1, 2, 4, 8):
        m = GaussianMixture(n_components=k, covariance_type='full', reg_covar=1e-5, n_init=3, max_iter=400, random_state=seed).fit(train)
        if not m.converged_:
            raise RuntimeError(f'GMM {k} failed to converge')
        candidates.append((ex.energy(mixture_sample(m, np.random.default_rng(seed+1), len(val)), val), k, m))
    return min(candidates, key=lambda v: v[:2])[2]


def kde_sample(train: Array, rng: np.random.Generator, n: int, h: float) -> Array:
    return train[rng.integers(len(train), size=n)]+h*rng.normal(size=(n, P))


def fit_kde(train: Array, val: Array, seed: int) -> float:
    return min((.05, .10, .20, .35, .55), key=lambda h: ex.energy(kde_sample(train, np.random.default_rng(seed), len(val), h), val))


def evaluate(case: str, x: Array, train: Array, val: Array, test: Array, test_raw: Array, mu: Array, sd: Array,
             noise: tuple[Array, Array], test_pred: Array, pred_sd: Array) -> dict[str, float]:
    raw = x*sd+mu
    interval = np.quantile(raw, [.05, .95], axis=0)
    ref_interval = np.quantile(test_raw, [.05, .95], axis=0)
    mass = np.array([np.mean((test_raw[:, j] >= interval[0, j]) & (test_raw[:, j] <= interval[1, j])) for j in range(P)])
    off = np.triu_indices(P, 1)
    pred = predictive(case, raw, *noise)
    nn = ex.cdist(x, train).min(axis=1)
    ref_nn = ex.cdist(val, train).min(axis=1)
    return dict(energy=ex.energy(x[:EVAL], test[:EVAL]),
                mean_error=float(np.linalg.norm(raw.mean(axis=0)-test_raw.mean(axis=0))),
                corr_error=float(np.mean(abs(np.corrcoef(raw, rowvar=False)[off]-np.corrcoef(test_raw, rowvar=False)[off]))),
                interval_error=float(np.mean(abs(interval-ref_interval))), mass_error=float(np.mean(abs(mass-.90))),
                predictive_energy=ex.energy(pred[:EVAL]/pred_sd, test_pred[:EVAL]/pred_sd),
                predictive_event_error=abs(event(case, pred)-event(case, test_pred)),
                close=float(np.mean(nn < np.quantile(ref_nn, .05))))


def run() -> tuple[list[dict[str, str | int | float]], list[dict[str, str | int | float]], dict[str, dict[str, Array]]]:
    paths = fetch()
    rows, diagnostics, examples = [], [], {}
    for c, case in enumerate(CASES):
        model = load(paths, case)
        mode, cov = mode_and_cov(model)
        ref, acc = metropolis(model, mode, cov, np.random.default_rng(np.random.SeedSequence([20261211, c])), REF_CHAINS, REF_BURN, REF_KEEP, REF_THIN)
        rhat, ess = split_rhat(ref), batch_ess(ref)
        diagnostics.append(dict(case=case, run='reference', seed=-1, acceptance=acc, max_rhat=float(rhat.max()), min_ess=float(ess.min()),
                                **{f'mode_{j}': float(v) for j, v in enumerate(mode)}))
        val_raw = np.concatenate([evenly(ref[i], N//2) for i in (0, 1)])
        test_raw = ref[2:6].reshape(-1, P)
        release_raw = np.concatenate([evenly(ref[i], RELEASE//2) for i in (6, 7)])
        prng = np.random.default_rng(np.random.SeedSequence([20261211, c, 999]))
        noise = (prng.normal(size=RELEASE), prng.random(size=(RELEASE, 2)))
        test_pred = predictive(case, test_raw, prng.normal(size=len(test_raw)), prng.random(size=(len(test_raw), 2)))
        print(f'{case}: mode {np.round(mode, 3).tolist()}; reference acceptance {acc:.3f}, max split R-hat {rhat.max():.4f}, '
              f'min batch-means ESS {ess.min():.0f} of {test_raw.shape[0]+2*REF_KEEP//REF_THIN*2}', flush=True)
        for seed in SEEDS:
            base = 100000*(c+1)+1000*seed
            draws, tacc = metropolis(model, mode, cov, np.random.default_rng(np.random.SeedSequence([20261211, c, seed])),
                                     TRAIN_CHAINS, TRAIN_BURN, TRAIN_KEEP, TRAIN_THIN)
            trhat = split_rhat(draws)
            diagnostics.append(dict(case=case, run='training', seed=seed, acceptance=tacc, max_rhat=float(trhat.max()),
                                    min_ess=float(batch_ess(draws).min()), **{f'mode_{j}': float('nan') for j in range(P)}))
            train_raw = draws.reshape(-1, P)
            mu, sd = train_raw.mean(axis=0), train_raw.std(axis=0)
            train, val, test, release = ((v-mu)/sd for v in (train_raw, val_raw, test_raw, release_raw))
            pred_sd = predictive(case, train_raw, np.random.default_rng(base+123).normal(size=N),
                                 np.random.default_rng(base+124).random(size=(N, 2))).std(axis=0)
            pred_sd = np.maximum(pred_sd, 1e-8)
            m, s = ex.moments(train, 1e-5)
            rng = np.random.default_rng(base)
            fitted, probe = (rng.multivariate_normal(m, s, N) for _ in range(2))
            gauss = np.random.default_rng(base+200).multivariate_normal(m, s, RELEASE)
            gmm = fit_gmm(train, val, base+300)
            h = fit_kde(train, val, base+400)
            samples = {'Gaussian': (gauss, 'fixed'), 'GMM': (mixture_sample(gmm, np.random.default_rng(base+301), RELEASE), str(gmm.n_components)),
                       'KDE': (kde_sample(train, np.random.default_rng(base+401), RELEASE, h), str(h)),
                       'Resample': (train[np.random.default_rng(base+600).integers(N, size=RELEASE)], 'fixed'),
                       'Reference': (release, 'reference chains 6-7')}
            for name, mean_only in (('Mean-only', True), ('LGT', False)):
                fields, k = ex.fit_flow(train, val, fitted, probe, base+500, mean_only)
                samples[name] = (ex.apply_flow(gauss, fields, k), str(k))
            for name in MODELS:
                sample, selected = samples[name]
                rows.append(dict(case=case, seed=seed, model=name, selected=selected,
                                 **evaluate(case, sample, train, val, test, test_raw, mu, sd, noise, test_pred, pred_sd)))
            if seed == SEEDS[0]:
                examples[case] = {'Test': test_raw, 'Training': train_raw, **{n: s*sd+mu for n, (s, _) in samples.items()}}
            print(f'  seed {seed}: training acceptance {tacc:.3f}, split R-hat {trhat.max():.3f}; GMM={gmm.n_components} KDE={h} '
                  f'mean/LGT={samples["Mean-only"][1]}/{samples["LGT"][1]}', flush=True)
    return rows, diagnostics, examples


INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
HIGHLIGHT = {'LGT': '#257de0', 'Mean-only': '#f47230'}
SHORT = {'Gaussian': 'Gauss', 'GMM': 'GMM', 'KDE': 'KDE', 'Mean-only': 'Mean-only', 'LGT': 'LGT', 'Resample': 'Resample', 'Reference': 'Held-out'}
CREDIT = ('Data: lme4 datasets cbpp (Lesnoff et al. 2004) and toenail (De Backer et al. 1998), Rdatasets copies. Reference: 8 long Metropolis chains.\n'
          'Code: Medium-Blog/lgt-bayesian-posterior/real_data.py. Figure: Diogo Ribeiro.')


def style(medium: bool) -> dict[str, object]:
    return {'font.family': 'DejaVu Sans', 'font.size': 9.5 if medium else 7, 'axes.edgecolor': '#b5b5b5',
            'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False,
            'axes.spines.right': False, 'axes.linewidth': .8 if medium else .6, 'legend.frameon': False}


def two_media(name: str, draw: Callable[[bool], plt.Figure], title: str, subtitle: str) -> None:
    """Medium PNG with title, subtitle and credit; print PDF, 4.6 inches wide, without them."""
    for medium in (True, False):
        with plt.rc_context(style(medium)):
            fig = draw(medium)
            if medium:
                h = fig.get_figheight()
                fig.text(.01, 1+.42/h, title, ha='left', va='bottom', fontsize=12, fontweight='bold', color=INK)
                fig.text(.01, 1+.12/h, subtitle, ha='left', va='bottom', fontsize=9, color=MUTED)
                fig.text(.01, -.08/h, CREDIT, ha='left', va='top', fontsize=7, color=MUTED)
                fig.savefig(HERE/'figures'/f'{name}.png', dpi=200, bbox_inches='tight')
            else:
                (HERE/'figures'/'print').mkdir(parents=True, exist_ok=True)
                fig.savefig(HERE/'figures'/'print'/f'{name}.pdf', bbox_inches='tight', metadata={'CreationDate': None})
            plt.close(fig)


PRINT_TITLES = {'energy': 'Energy distance', 'interval_error': '90% interval endpoints',
                'predictive_energy': 'Predictive energy'}


def figures(rows: list[dict[str, str | int | float]], examples: dict[str, dict[str, Array]]) -> None:
    def fidelity(medium: bool) -> plt.Figure:
        fig, axes = plt.subplots(2, 3, figsize=(11, 6.4) if medium else (4.6, 3.8), layout='constrained')
        for i, case in enumerate(CASES):
            for ax, (metric, label) in zip(axes[i], (('energy', 'Energy distance to reference'), ('interval_error', '90% interval endpoint error'),
                                                     ('predictive_energy', 'Predictive energy distance'))):
                for k, model in enumerate(MODELS):
                    a = np.array([float(r[metric]) for r in rows if r['case'] == case and r['model'] == model])
                    colour = HIGHLIGHT.get(model, MUTED)
                    ax.scatter(np.full(len(a), k), a, s=14 if medium else 6, color=colour, alpha=.75, linewidths=0)
                    ax.hlines(a.mean(), k-.28, k+.28, color=colour if model in HIGHLIGHT else INK, linewidth=2 if medium else 1.4)
                ax.set_xticks(range(len(MODELS)), [SHORT[m] for m in MODELS], rotation=40, ha='right')
                ax.grid(axis='y', color=GRID, linewidth=.6)
                if medium:
                    ax.set_title(f'{case}: {label}', loc='left', fontsize=9.5)
                else:
                    # Print: a short metric name over the top row, the dataset as the first column's y label
                    # and the generators under the bottom row only, so that no title runs into its neighbour
                    if i == 0:
                        ax.set_title(PRINT_TITLES[metric], loc='left', fontsize=6.5)
                        ax.tick_params(labelbottom=False)
                    if metric == 'energy':
                        ax.set_ylabel(case)
        return fig
    two_media('real-posterior-fidelity', fidelity, 'Two GLMM posteriors: generators trained on 600 short-run MCMC draws, lower is better',
              'Dots: five independent short runs. Bars: their mean. Blue: LGT; orange: its means-only ablation.')

    def geometry(medium: bool) -> plt.Figure:
        names = ('Test', 'Training', 'Gaussian', 'GMM', 'LGT')
        fig, axes = plt.subplots(2, 5, figsize=(12, 5) if medium else (4.6, 2.3), layout='constrained', sharex='row', sharey='row')
        for i, case in enumerate(CASES):
            for ax, name in zip(axes[i], names):
                a = examples[case][name][:1500]
                ax.scatter(a[:, 0], a[:, 4], s=3 if medium else 1, alpha=.35, linewidths=0, color=HIGHLIGHT.get(name, INK if name in ('Test', 'Training') else MUTED))
                ax.set_title(f'{case}: {"Reference" if name == "Test" else name}', loc='left', fontsize=9 if medium else 6)
                ax.grid(color=GRID, linewidth=.5)
                if i == 1:
                    ax.set_xlabel('Intercept')
            axes[i, 0].set_ylabel('log sigma')
        return fig
    two_media('real-posterior-geometry', geometry, 'Intercept against log sigma: reference, the 600 training draws and three generators',
              'First seed. The training draws come from four short Metropolis chains.')


def write(path: Path, rows: list[dict[str, str | int | float]]) -> None:
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        for r in rows:
            writer.writerow({k: f'{v:.8f}' if isinstance(v, float) else v for k, v in r.items()})


def main() -> None:
    rows, diagnostics, examples = run()
    write(HERE/'real-results.tsv', rows)
    write(HERE/'real-diagnostics.tsv', diagnostics)
    for case in CASES:
        print(f'\n{case}: parameters {", ".join(NAMES[case])}; mean over five training runs')
        print(f'{"model":10s} '+' '.join(f'{m[:12]:>12s}' for m in METRICS))
        for name in MODELS:
            a = [r for r in rows if r['case'] == case and r['model'] == name]
            print(f'{name:10s} '+' '.join(f'{np.mean([float(r[m]) for r in a]):12.4f}' for m in METRICS))
        for name in ('GMM', 'KDE', 'Mean-only', 'LGT'):
            print(f'  {name} selected: '+', '.join(str(r['selected']) for r in rows if r['case'] == case and r['model'] == name))
        lgt = {r['seed']: r for r in rows if r['case'] == case and r['model'] == 'LGT'}
        for other in ('Gaussian', 'Mean-only', 'GMM', 'KDE', 'Resample'):
            o = {r['seed']: r for r in rows if r['case'] == case and r['model'] == other}
            for metric in ('energy', 'interval_error', 'predictive_energy'):
                w = sum(float(lgt[s][metric]) < float(o[s][metric])-1e-12 for s in SEEDS)
                t = sum(abs(float(lgt[s][metric])-float(o[s][metric])) <= 1e-12 for s in SEEDS)
                print(f'  LGT vs {other}, {metric}: lower/tied/higher in {w}/{t}/{5-w-t} runs')
    figures(rows, examples)


if __name__ == '__main__':
    main()
