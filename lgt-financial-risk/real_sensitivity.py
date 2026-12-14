"""Sensitivity of the Part 6 real-data backtest to the EWMA constant, as frozen in REAL_DATA_SENSITIVITY.md.

Reruns ``real_data.run`` with lambda = 0.97, the RiskMetrics value for monthly data, instead of 0.94.
Only FHS and LGT-filtered use the constant; the seven unfiltered models must reproduce
``real-results.tsv`` exactly. Run ``python real_sensitivity.py > real-sensitivity-output.txt``; it writes
``real-sensitivity.tsv`` with FHS and LGT-filtered at both constants.
"""
from __future__ import annotations

import real_data as rd  # fixes the numerical environment before NumPy loads

import csv
import math
from pathlib import Path

HERE = Path(__file__).parent
FILTERED = ('FHS', 'LGT-filtered')
FIELDS = ('months', 'exceedances', 'rate', 'kupiec_p', 'christoffersen_p', 'fz0', 'es_ratio', 'mean_var', 'mean_es')
MONTHLY = .97


def published() -> list[dict[str, str]]:
    with (HERE/'real-results.tsv').open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def same(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or abs(a-b) <= 5e-9


def main() -> None:
    base = published()
    key = lambda r: (str(r['period']), str(r['model']), round(float(r['level']), 2))
    old = {key(r): r for r in base}
    rd.LAMBDA = MONTHLY
    rows, _, _ = rd.run()
    for r in rows:
        if r['model'] in FILTERED:
            continue
        o = old[key(r)]
        bad = [k for k in FIELDS if not same(float(r[k]), float(o[k]))]
        if bad:
            raise AssertionError(f'{key(r)} changed with lambda: {bad}')
    print(f'\nUnfiltered models reproduce real-results.tsv exactly ({sum(r["model"] not in FILTERED for r in rows)} rows).')
    out = []
    for r in rows:
        if r['model'] not in FILTERED:
            continue
        o = old[key(r)]
        for lam, src in ((.94, o), (MONTHLY, r)):
            out.append(dict(ewma_lambda=f'{lam:.2f}', period=r['period'], model=r['model'], level=f'{float(r["level"]):.2f}',
                            **{k: (f'{float(src[k]):.8f}' if k not in ('months', 'exceedances') else str(int(float(src[k])))) for k in FIELDS}))
    with (HERE/'real-sensitivity.tsv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(out)
    print('\nFiltered models at lambda 0.94 (published) and 0.97: exceedances (rate), Kupiec p, Christoffersen p, FZ0, ES ratio')
    for period in (*rd.PERIODS, 'stress years'):
        print(f'\n{period}')
        for level in ('0.95', '0.99'):
            for name in FILTERED:
                for lam in ('0.94', f'{MONTHLY:.2f}'):
                    r = next(v for v in out if v['period'] == period and v['model'] == name and v['level'] == level and v['ewma_lambda'] == lam)
                    print(f'{level} {name:13s} lambda {lam}  {int(r["exceedances"]):3d}/{int(r["months"]):3d} ({float(r["rate"]):.4f})  '
                          f'Kupiec {float(r["kupiec_p"]):.3f}  Chris {float(r["christoffersen_p"]):.3f}  FZ0 {float(r["fz0"]):.4f}  '
                          f'ES ratio {float(r["es_ratio"]):.3f}')


if __name__ == '__main__':
    main()
