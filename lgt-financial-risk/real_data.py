"""Real-data validation of Part 6: a rolling one-month VaR/ES backtest on four equity markets.

Frozen in REAL_DATA_DESIGN.md. The scenario generators, flow fitting, copulas and scores are those
of ``experiment.py``; two volatility-filtered models are added. Run
``python real_data.py > real-output.txt``; it writes ``real-results.tsv`` (one row per model, level
and period), ``real-forecasts.tsv`` (every monthly VaR/ES forecast) and the real-data figures, for
Medium in ``figures/`` and for print in ``figures/print/``.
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
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

import experiment as ex

Array = ex.Array
HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parent/'data_sources'/'oecd-share-prices-lgt-financial-risk.json'
CACHE = HERE/'.cache'/'oecd'
MARKETS = ('USA', 'GBR', 'DEU', 'JPN')
FIRST_YEAR, LAST_YEAR, WINDOW, VALIDATION = 1980, 2025, 240, 60
LAMBDA = .94
MODELS = ('Gaussian', 'Historical', 'Gaussian copula', 'Student copula', 'Mean-only', 'LGT-energy', 'LGT-tail', 'FHS', 'LGT-filtered')
PERIODS = {'1980-2025': (1980, 2025), '1980-2002': (1980, 2002), '2003-2025': (2003, 2025)}


def fetch() -> Path:
    """Download the pinned file once and check its size and SHA-256 on every run."""
    spec = json.loads(CONTRACT.read_text(encoding='utf-8'))['files'][0]
    path = CACHE/Path(spec['path']).name
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != spec['sha256']:
        CACHE.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(spec['url'], timeout=180) as response:
            path.write_bytes(response.read())
    body = path.read_bytes()
    if len(body) != spec['bytes'] or hashlib.sha256(body).hexdigest() != spec['sha256']:
        raise RuntimeError(f"{spec['url']}: size or SHA-256 differs from the contract")
    return path


def losses() -> tuple[Array, list[str]]:
    """Monthly losses, -100 log(P_t/P_t-1), for the four markets, February 1960 to December 2025."""
    prices: dict[str, dict[str, float]] = {m: {} for m in MARKETS}
    with fetch().open(encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            if r['REF_AREA'] in prices and r['MEASURE'] == 'SHARE' and r['FREQ'] == 'M':
                prices[r['REF_AREA']][r['TIME_PERIOD']] = float(r['OBS_VALUE'])
    months = [f'{y}-{m:02d}' for y in range(1960, 2026) for m in range(1, 13)]
    p = np.array([[prices[k][t] for k in MARKETS] for t in months])
    return -100*np.diff(np.log(p), axis=0), months[1:]


def ewma(x: Array, extra: Array) -> tuple[Array, Array]:
    """RiskMetrics volatility per market on window-centred losses: in-window SDs and the forecasts for the next months.

    The variance starts at the SD of the first 12 months; sigma_t uses information up to t-1.
    """
    var = x[:12].var(axis=0)
    sig = np.empty_like(x)
    for i, v in enumerate(x):
        sig[i] = np.sqrt(var)
        var = LAMBDA*var+(1-LAMBDA)*v*v
    out = np.empty_like(extra)
    for i, v in enumerate(extra):
        out[i] = np.sqrt(var)
        var = LAMBDA*var+(1-LAMBDA)*v*v
    return sig, out


def risk(portfolio: Array) -> tuple[float, float, float, float]:
    q95, e95 = ex.empirical_risk(portfolio, .95)
    q99, e99 = ex.empirical_risk(portfolio, .99)
    return q95, e95, q99, e99


def flows(window: Array, rng: np.random.Generator, seed: int) -> tuple[dict[str, Array], dict[str, str]]:
    """Gaussian, Mean-only, LGT-energy and LGT-tail scenarios, in units standardised by the window moments.

    Checkpoints are selected on the 180/60 split, standardised by the 180 training months as in experiment.py;
    the flows are then refitted on the whole window and the selected prefixes applied to fresh draws.
    """
    raw_train, raw_val = window[:-VALIDATION], window[-VALIDATION:]
    tmu, tsd = raw_train.mean(axis=0), raw_train.std(axis=0)
    train, val = (raw_train-tmu)/tsd, (raw_val-tmu)/tsd
    m, s = ex.moments(train, 1e-5)
    fitted, probe = rng.multivariate_normal(m, s, ex.N_FIT), rng.multivariate_normal(m, s, ex.N_PROBE)
    _, km, _ = ex.fit_flow(train, val, fitted, probe, tmu, tsd, seed, True)
    _, ke, kt = ex.fit_flow(train, val, fitted, probe, tmu, tsd, seed, False)
    mu, sd = window.mean(axis=0), window.std(axis=0)
    z, zval = (window-mu)/sd, (raw_val-mu)/sd
    m, s = ex.moments(z, 1e-5)
    fitted, probe = rng.multivariate_normal(m, s, ex.N_FIT), rng.multivariate_normal(m, s, ex.N_PROBE)
    noise = rng.multivariate_normal(m, s, ex.N_RELEASE)
    steps_m, _, _ = ex.fit_flow(z, zval, fitted, probe, mu, sd, seed+1, True)
    steps_l, _, _ = ex.fit_flow(z, zval, fitted, probe, mu, sd, seed+1, False)
    out = {'Gaussian': noise,
           'Mean-only': ex.apply_flow(noise, steps_m, min(km, len(steps_m))),
           'LGT-energy': ex.apply_flow(noise, steps_l, min(ke, len(steps_l))),
           'LGT-tail': ex.apply_flow(noise, steps_l, min(kt, len(steps_l)))}
    return out, {'Mean-only': f'{km}/{len(steps_m)}', 'LGT-energy': f'{ke}/{len(steps_l)}', 'LGT-tail': f'{kt}/{len(steps_l)}'}


def forecast_year(x: Array, year_index: int, realised: Array, year: int) -> tuple[dict[str, Array], dict[str, str]]:
    """Twelve monthly (VaR95, ES95, VaR99, ES99) forecasts per model for one calendar year."""
    window = x[max(0, year_index-WINDOW):year_index]
    seed = 20261211+year
    rng = np.random.default_rng(seed)
    w = ex.WEIGHTS
    mu, sd = window.mean(axis=0), window.std(axis=0)
    z = (window-mu)/sd
    scen, chosen = flows(window, rng, seed)
    scen['Historical'] = z[rng.integers(len(z), size=ex.N_RELEASE)]
    raw_train, raw_val = window[:-VALIDATION], window[-VALIDATION:]
    tmu, tsd = raw_train.mean(axis=0), raw_train.std(axis=0)
    params_t = ex.fit_t_margins((raw_train-tmu)/tsd)
    corr_t = ex.rank_correlation((raw_train-tmu)/tsd)
    df = ex.select_copula_df((raw_val-tmu)/tsd, params_t, corr_t)
    params, corr = ex.fit_t_margins(z), ex.rank_correlation(z)
    scen['Gaussian copula'] = ex.copula_sample(params, corr, np.random.default_rng(seed+300), ex.N_RELEASE, None)
    scen['Student copula'] = ex.copula_sample(params, corr, np.random.default_rng(seed+300), ex.N_RELEASE, df)
    chosen['Student copula'] = f'df={df:g}'
    out: dict[str, Array] = {name: np.tile(risk((sample*sd+mu)@w), (12, 1)) for name, sample in scen.items()}
    # Filtered models: window-centred losses, EWMA volatility, residual model fixed within the year.
    sig, ahead = ewma(window-mu, realised-mu)
    resid = (window-mu)/sig
    rtrain, rval = resid[:-VALIDATION], resid[-VALIDATION:]
    one, zero = np.ones(ex.D), np.zeros(ex.D)
    tmu, tsd = rtrain.mean(axis=0), rtrain.std(axis=0)
    frng = np.random.default_rng(seed+500)
    m, s = ex.moments((rtrain-tmu)/tsd, 1e-5)
    fitted, probe = frng.multivariate_normal(m, s, ex.N_FIT), frng.multivariate_normal(m, s, ex.N_PROBE)
    _, kf, _ = ex.fit_flow((rtrain-tmu)/tsd, (rval-tmu)/tsd, fitted, probe, zero, one, seed+500, False)
    rmu, rsd = resid.mean(axis=0), resid.std(axis=0)
    r = (resid-rmu)/rsd
    m, s = ex.moments(r, 1e-5)
    fitted, probe = frng.multivariate_normal(m, s, ex.N_FIT), frng.multivariate_normal(m, s, ex.N_PROBE)
    noise = frng.multivariate_normal(m, s, ex.N_RELEASE)
    steps_f, _, _ = ex.fit_flow(r, (rval-rmu)/rsd, fitted, probe, zero, one, seed+501, False)
    lgt_resid = ex.apply_flow(noise, steps_f, min(kf, len(steps_f)))*rsd+rmu
    fhs_resid = resid[np.random.default_rng(seed+600).integers(len(resid), size=ex.N_RELEASE)]
    chosen['LGT-filtered'] = f'{kf}/{len(steps_f)}'
    for name, res in (('FHS', fhs_resid), ('LGT-filtered', lgt_resid)):
        out[name] = np.array([risk((mu+res*a)@w) for a in ahead])
    return out, chosen


def kupiec(hits: np.ndarray, p: float) -> float:
    """Unconditional-coverage likelihood-ratio p-value (Kupiec 1995)."""
    n, k = len(hits), int(hits.sum())
    phat = k/n
    l0 = (n-k)*np.log1p(-p)+k*np.log(p)
    l1 = ((n-k)*np.log1p(-phat) if k < n else 0.)+(k*np.log(phat) if k else 0.)
    return float(chi2.sf(-2*(l0-l1), 1))


def christoffersen(hits: np.ndarray) -> float:
    """Independence LR test of first-order Markov exceedances; NaN when it is undefined."""
    a, b = hits[:-1].astype(int), hits[1:].astype(int)
    n00, n01 = int(np.sum((a == 0) & (b == 0))), int(np.sum((a == 0) & (b == 1)))
    n10, n11 = int(np.sum((a == 1) & (b == 0))), int(np.sum((a == 1) & (b == 1)))
    if n01+n11 == 0 or n00+n10 == 0 or n00+n01 == 0 or n10+n11 == 0:
        return float('nan')
    def term(k: int, q: float) -> float:
        return k*np.log(q) if k else 0.
    p01, p11, p = n01/(n00+n01), n11/(n10+n11), (n01+n11)/(n00+n01+n10+n11)
    l0 = term(n00+n10, 1-p)+term(n01+n11, p)
    l1 = term(n00, 1-p01)+term(n01, p01)+term(n10, 1-p11)+term(n11, p11)
    return float(chi2.sf(-2*(l0-l1), 1))


def run() -> tuple[list[dict[str, str | int | float]], list[dict[str, str | int | float]], dict[str, object]]:
    x, months = losses()
    forecasts: list[dict[str, str | int | float]] = []
    choices: dict[int, dict[str, str]] = {}
    for year in range(FIRST_YEAR, LAST_YEAR+1):
        start = months.index(f'{year}-01')
        realised = x[start:start+12]
        out, chosen = forecast_year(x, start, realised, year)
        choices[year] = chosen
        port = realised@ex.WEIGHTS
        for i in range(12):
            for name in MODELS:
                q95, e95, q99, e99 = out[name][i]
                forecasts.append(dict(month=months[start+i], model=name, loss=float(port[i]), var95=float(q95), es95=float(e95),
                                      var99=float(q99), es99=float(e99)))
        print(f'{year}: window {min(start, WINDOW)} months; ' + '; '.join(f'{k} {v}' for k, v in chosen.items()), flush=True)
    rows: list[dict[str, str | int | float]] = []
    yearly = {}
    for f in forecasts:
        if f['model'] == 'Gaussian':
            yearly[int(str(f['month'])[:4])] = yearly.get(int(str(f['month'])[:4]), 0.)+float(f['loss'])
    stress = sorted(yearly, key=lambda y: -yearly[y])[:3]
    periods = {**PERIODS, 'stress years': None}
    for period, span in periods.items():
        for name in MODELS:
            f = [r for r in forecasts if r['model'] == name and (
                int(str(r['month'])[:4]) in stress if span is None else span[0] <= int(str(r['month'])[:4]) <= span[1])]
            loss = np.array([float(r['loss']) for r in f])
            for a in (.95, .99):
                label = str(int(a*100))
                q, e = np.array([float(r[f'var{label}']) for r in f]), np.array([float(r[f'es{label}']) for r in f])
                hits = loss > q
                rows.append(dict(period=period, model=name, level=a, months=len(f), exceedances=int(hits.sum()),
                                 rate=float(hits.mean()), kupiec_p=kupiec(hits, 1-a), christoffersen_p=christoffersen(hits),
                                 fz0=float(np.mean([ex.fz_score(np.array([l]), qq, ee, a) for l, qq, ee in zip(loss, q, e)])),
                                 es_ratio=float(np.mean(loss[hits]/e[hits])) if hits.any() else float('nan'),
                                 mean_var=float(q.mean()), mean_es=float(e.mean())))
    return rows, forecasts, dict(stress=stress, yearly=yearly, choices=choices, n=len(x))


INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
HIGHLIGHT = {'LGT-energy': '#257de0', 'LGT-filtered': '#257de0', 'Mean-only': '#f47230'}
SHORT = {'Gaussian': 'Gauss', 'Historical': 'Hist', 'Gaussian copula': 'G-cop', 'Student copula': 't-cop', 'Mean-only': 'Mean-only',
         'LGT-energy': 'LGT-E', 'LGT-tail': 'LGT-T', 'FHS': 'FHS', 'LGT-filtered': 'LGT-filt'}
CREDIT = ('Data: OECD monthly share price indices (monthly averages, no dividends), US, UK, Germany, Japan, 1960-2025.\n'
          'Portfolio weights .4/.3/.2/.1. Code: Medium-Blog/lgt-financial-risk/real_data.py. Figure: Diogo Ribeiro.')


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


def figures(rows: list[dict[str, str | int | float]], forecasts: list[dict[str, str | int | float]]) -> None:
    PRINT_TITLES = {'Exceedance rate, 95% VaR': '95% VaR exceedance rate', 'Exceedance rate, 99% VaR': '99% VaR exceedance rate',
                    'Mean FZ0 score at 99%, lower is better': 'Mean FZ0 score at 99%'}

    def backtest(medium: bool) -> plt.Figure:
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8) if medium else (4.6, 2.1), layout='constrained')
        for ax, (metric, level, label, ref) in zip(axes, (('rate', .95, 'Exceedance rate, 95% VaR', .05),
                                                          ('rate', .99, 'Exceedance rate, 99% VaR', .01),
                                                          ('fz0', .99, 'Mean FZ0 score at 99%, lower is better', None))):
            for k, name in enumerate(MODELS):
                for j, period in enumerate(('1980-2002', '2003-2025')):
                    r = next(v for v in rows if v['period'] == period and v['model'] == name and v['level'] == level)
                    ax.scatter(k+(j-.5)*.3, float(r[metric]), s=18 if medium else 7, marker='os'[j],
                               color=HIGHLIGHT.get(name, MUTED), linewidths=0)
                r = next(v for v in rows if v['period'] == '1980-2025' and v['model'] == name and v['level'] == level)
                ax.hlines(float(r[metric]), k-.3, k+.3, color=HIGHLIGHT.get(name, INK), linewidth=2 if medium else 1.4)
            if ref is not None:
                ax.axhline(ref, color=INK, linestyle='--', linewidth=.9)
            # Print: upright model names and short titles, so that neither the names nor the third title
            # run into their neighbours or past the 4.6-inch width
            ax.set_xticks(range(len(MODELS)), [SHORT[m] for m in MODELS], rotation=45 if medium else 90,
                          ha='right' if medium else 'center')
            ax.set_title(label if medium else PRINT_TITLES[label], loc='left', fontsize=9.5 if medium else 6.5)
            ax.grid(axis='y', color=GRID, linewidth=.6)
        return fig
    two_media('real-backtest', backtest, 'Rolling one-month portfolio VaR and ES, January 1980 to December 2025',
              'Bars: all 552 months. Circle: 1980-2002. Square: 2003-2025. Dashed: the nominal exceedance rate.')

    def path(medium: bool) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(11, 3.8) if medium else (4.6, 2.0), layout='constrained')
        f = [r for r in forecasts if r['model'] == 'Gaussian']
        t = np.arange(len(f))
        loss = np.array([float(r['loss']) for r in f])
        ax.plot(t, loss, color=MUTED, linewidth=.6 if medium else .35, label='Realised portfolio loss')
        for name, colour, style_ in (('Historical', INK, '-'), ('LGT-energy', '#257de0', '-'), ('FHS', '#f47230', '-')):
            q = np.array([float(r['var99']) for r in forecasts if r['model'] == name])
            ax.plot(t, q, color=colour, linewidth=1.1 if medium else .7, linestyle=style_, label=f'{name} 99% VaR')
        years = [i for i, r in enumerate(f) if str(r['month']).endswith('-01') and int(str(r['month'])[:4]) % 5 == 0]
        ax.set_xticks(years, [str(f[i]['month'])[:4] for i in years])
        ax.set_ylabel('Monthly loss (%)')
        ax.grid(axis='y', color=GRID, linewidth=.6)
        ax.legend(loc='upper left', ncol=4, fontsize=8 if medium else 5.5)
        return fig
    two_media('real-var-path', path, 'Monthly portfolio loss and three 99% VaR forecasts',
              'Unfiltered models keep one VaR for twelve months; filtered historical simulation updates it with volatility.')


def write(path: Path, rows: list[dict[str, str | int | float]]) -> None:
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        for r in rows:
            writer.writerow({k: f'{v:.8f}' if isinstance(v, float) else v for k, v in r.items()})


def main() -> None:
    rows, forecasts, info = run()
    write(HERE/'real-results.tsv', rows)
    write(HERE/'real-forecasts.tsv', forecasts)
    print(f'\n{info["n"]} monthly losses, 1960-02 to 2025-12; markets {", ".join(MARKETS)}; weights {ex.WEIGHTS.tolist()}')
    print(f'Stress years (largest total portfolio loss): {", ".join(map(str, info["stress"]))}')
    for period in (*PERIODS, 'stress years'):
        print(f'\n{period}: exceedances (rate), Kupiec p, Christoffersen p, mean FZ0, mean realised/ES on exceedances')
        for level in (.95, .99):
            for name in MODELS:
                r = next(v for v in rows if v['period'] == period and v['model'] == name and v['level'] == level)
                print(f'{level:.2f} {name:16s} {r["exceedances"]:3d}/{r["months"]:3d} ({r["rate"]:.4f})  Kupiec {r["kupiec_p"]:.3f}  '
                      f'Chris {r["christoffersen_p"]:.3f}  FZ0 {r["fz0"]:.4f}  ES ratio {r["es_ratio"]:.3f}')
    figures(rows, forecasts)


if __name__ == '__main__':
    main()
