"""Reanalysis of the thirty agent-versus-baseline comparisons in FareedKhan-dev/thirty-agents.

Usage: python analyse.py [path]   (default: data/, filled by fetch_data.py)

The path is a folder holding the source repository's files at the pinned commit, either data/ or a clone of
FareedKhan-dev/thirty-agents. Prints every number the article uses (redirect to output.txt) and writes
results/summary.json. Nothing here calls a model.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import gammaln

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract  # noqa: E402

OUT = Path(__file__).parent / "results"
MARGIN = 0.10  # equivalence margin, in proportion points
ALPHA = 0.05
RNG = np.random.default_rng(20261206)


# ----------------------------------------------------------------------------------------------- paired binary tools


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p: with no difference, each discordant item is a fair coin."""
    m = b + c
    if m == 0:
        return 1.0
    return float(min(1.0, 2 * stats.binom.cdf(min(b, c), m, 0.5)))


def mcnemar_midp(b: int, c: int) -> float:
    """Two-sided mid-p McNemar (Fagerland, Lydersen and Laake 2013): the exact p minus the point probability
    of the observed split, which removes most of the exact test's conservatism."""
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    return float(min(1.0, 2 * (stats.binom.cdf(k, m, 0.5) - 0.5 * stats.binom.pmf(k, m, 0.5))))


def agresti_min(b: int, c: int, n: int, level: float = 0.95) -> tuple[float, float, float]:
    """Agresti and Min (2005): add a half to each cell of the 2x2 table, then the Wald interval for the paired
    difference agent minus base. Returns the observed difference and the interval."""
    z = stats.norm.ppf(0.5 + level / 2)
    bs, cs, ns = b + 0.5, c + 0.5, n + 2.0
    d_star = (bs - cs) / ns
    se = math.sqrt(max(0.0, (bs + cs) - (bs - cs) ** 2 / ns)) / ns
    return (b - c) / n, d_star - z * se, d_star + z * se


def cluster_robust(items: list[dict], level: float = 0.95) -> dict:
    """Ratio estimator of the paired difference with a cluster-robust (CR1) variance and t with K-1 degrees of
    freedom, plus the exact sign-flip permutation p over clusters (Monte Carlo past 20 clusters)."""
    by = {}
    for x in items:
        s = by.setdefault(x["cluster"], [0, 0])
        s[0] += x["agent"] - x["base"]
        s[1] += 1
    D = np.array([v[0] for v in by.values()], float)
    m = np.array([v[1] for v in by.values()], float)
    K, N = len(D), m.sum()
    d = D.sum() / N
    var = K / (K - 1) * ((D - d * m) ** 2).sum() / N**2 if K > 1 else float("nan")
    t = stats.t.ppf(0.5 + level / 2, K - 1) if K > 1 else float("nan")
    se = math.sqrt(var)
    # sign-flip permutation of whole clusters
    obs = abs(D.sum())
    if K <= 20:
        signs = np.array(list(itertools.product((1, -1), repeat=K)))
        p = float((np.abs(signs @ D) >= obs - 1e-12).mean())
    else:
        signs = RNG.choice((1, -1), size=(200_000, K))
        p = float((np.abs(signs @ D) >= obs - 1e-12).mean())
    nonzero = int((D != 0).sum())
    return {
        "d": d,
        "lo": d - t * se,
        "hi": d + t * se,
        "se": se,
        "K": K,
        "p_perm": p,
        "clusters_with_a_difference": nonzero,
        "smallest_possible_p": 2 / 2**nonzero if nonzero else 1.0,
    }


def naive_var(b: int, c: int, n: int) -> float:
    """Variance of the paired difference treating items as independent (no half added)."""
    return ((b + c) - (b - c) ** 2 / n) / n**2


# ----------------------------------------------------------------------------------------------- power and size


def mcnemar_power(n: int, psi: float, delta: float, alpha: float = ALPHA) -> float:
    """Exact power of the two-sided exact McNemar test: discordant items M ~ Bin(n, psi), agent-only items among
    them ~ Bin(M, (psi + delta) / (2 psi))."""
    if psi <= 0 or abs(delta) > psi:
        return float("nan")
    pi = (psi + delta) / (2 * psi)
    power = 0.0
    pm = stats.binom.pmf(np.arange(n + 1), n, psi)
    for m in range(n + 1):
        if pm[m] < 1e-14:
            continue
        x = np.arange(m + 1)
        tail = 2 * stats.binom.cdf(np.minimum(x, m - x), m, 0.5)
        rej = tail < alpha
        power += pm[m] * stats.binom.pmf(x, m, pi)[rej].sum()
    return float(power)


def tost_power(n: int, psi: float, margin: float, delta: float = 0.0) -> float:
    """Chance that the 90% Agresti-Min interval falls inside (-margin, margin), enumerating the multinomial
    counts of agent-only and base-only items."""
    pb, pc = (psi + delta) / 2, (psi - delta) / 2
    b = np.arange(n + 1)[:, None]
    c = np.arange(n + 1)[None, :]
    ok = b + c <= n
    # multinomial pmf on (agent-only, base-only, the rest)
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = (
            gammaln(n + 1)
            - gammaln(b + 1)
            - gammaln(c + 1)
            - gammaln(np.maximum(n - b - c, 0) + 1)
            + b * math.log(pb)
            + c * math.log(pc)
            + (n - b - c) * math.log(1 - psi)
        )
    p = np.where(ok, np.exp(lp), 0.0)
    z = stats.norm.ppf(0.95)
    bs, cs, ns = b + 0.5, c + 0.5, n + 2.0
    dstar = (bs - cs) / ns
    se = np.sqrt(np.maximum(0.0, (bs + cs) - (bs - cs) ** 2 / ns)) / ns
    inside = (dstar - z * se > -margin) & (dstar + z * se < margin)
    return float((p * inside).sum())


def smallest_n(fn, target: float = 0.8, lo: int = 2, hi: int = 5000) -> int:
    """Smallest n with fn(n) >= target, by bisection after a growth search. Exact tests have saw-tooth power in n,
    so this is the first n at which the power reaches the target along the bisection path, accurate to the
    teeth (a few items at these sizes)."""
    a, n = lo, lo
    while n < hi and fn(n) < target:
        a, n = n, int(n * 1.5) + 1
    while n - a > 1:
        mid = (a + n) // 2
        if fn(mid) >= target:
            n = mid
        else:
            a = mid
    return n


# ----------------------------------------------------------------------------------------------- the reading rule


def rule_ahead_prob(n: int, psi: float, delta: float, gap: int = 3) -> float:
    """Chance that the agent finishes at least `gap` items ahead: (agent-only, base-only) counts are multinomial
    with rates (psi + delta) / 2 and (psi - delta) / 2."""
    pb, pc = (psi + delta) / 2, (psi - delta) / 2
    b = np.arange(n + 1)[:, None]
    c = np.arange(n + 1)[None, :]
    ok = b + c <= n
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = (
            gammaln(n + 1)
            - gammaln(b + 1)
            - gammaln(c + 1)
            - gammaln(np.maximum(n - b - c, 0) + 1)
            + b * math.log(pb)
            + np.where(c == 0, 0.0, c * (math.log(pc) if pc > 0 else -np.inf))
            + (n - b - c) * math.log(1 - psi)
        )
    pr = np.where(ok, np.exp(lp), 0.0)
    return float(pr[(b - c) >= gap].sum())


def reading_rule(base: int, agent: int) -> str:
    """The README's rule of thumb: a gap of one or two items is a tie."""
    gap = agent - base
    return "ahead" if gap >= 3 else "behind" if gap <= -3 else "same"


# ----------------------------------------------------------------------------------------------- main


def main(root: Path) -> dict:
    data = extract.build(root)
    rows = []
    for k, rec in data.items():
        it = rec["items"]
        if it is None:
            rep = rec["reported"]
            rows.append(
                {
                    "chapter": k,
                    "name": rec["name"],
                    "verdict": rec["verdict"],
                    "kind": rec["kind"],
                    "measure": rec["measure"],
                    "n": rep["n"],
                    "base": rep["base"],
                    "agent": rep["agent"],
                    "item_level": False,
                }
            )
            continue
        n = len(it)
        b = sum(x["agent"] and not x["base"] for x in it)
        c = sum(x["base"] and not x["agent"] for x in it)
        K = len({x["cluster"] for x in it})
        r = {
            "chapter": k,
            "name": rec["name"],
            "verdict": rec["verdict"],
            "kind": rec["kind"],
            "measure": rec["measure"],
            "n": n,
            "clusters": K,
            "clustered": K < n,
            "base": sum(x["base"] for x in it),
            "agent": sum(x["agent"] for x in it),
            "agent_only": b,
            "base_only": c,
            "item_level": True,
        }
        d, lo, hi = agresti_min(b, c, n)
        _, lo90, hi90 = agresti_min(b, c, n, 0.90)
        r.update(
            {
                "diff": d,
                "lo": lo,
                "hi": hi,
                "lo90": lo90,
                "hi90": hi90,
                "p": mcnemar_exact(b, c),
                "p_midp": mcnemar_midp(b, c),
                "test": "exact McNemar",
            }
        )
        if r["clustered"]:
            cr = cluster_robust(it)
            cr90 = cluster_robust(it, 0.90)
            r["naive"] = {"lo": lo, "hi": hi, "p": r["p"]}
            nv = naive_var(b, c, n)
            r["design_effect"] = cr["se"] ** 2 / nv if nv > 0 else float("nan")
            r["effective_n"] = n / r["design_effect"] if nv > 0 and r["design_effect"] > 0 else float("nan")
            r.update(
                {
                    "lo": cr["lo"],
                    "hi": cr["hi"],
                    "lo90": cr90["lo"],
                    "hi90": cr90["hi"],
                    "p": cr["p_perm"],
                    "test": "cluster sign-flip permutation",
                    "clusters_with_a_difference": cr["clusters_with_a_difference"],
                    "smallest_possible_p": cr["smallest_possible_p"],
                }
            )
        rows.append(r)

    # continuous measures: token counts in chapters 7 and 8
    cont = {}
    for k in (7, 8):
        c = data[k]["continuous"]
        a = np.array([x["agent"] for x in c["items"]], float)
        bse = np.array([x["base"] for x in c["items"]], float)
        lr = np.log(a / bse)
        boot = np.array([lr[RNG.integers(0, len(lr), len(lr))].mean() for _ in range(20_000)])
        fewer = int((a < bse).sum())
        cont[k] = {
            "measure": c["measure"],
            "n": len(lr),
            "total_ratio": float(bse.sum() / a.sum()),
            "geo_mean_ratio": float(np.exp(-lr.mean())),
            "ci": [float(np.exp(-np.quantile(boot, 0.975))), float(np.exp(-np.quantile(boot, 0.025)))],
            "agent_fewer": fewer,
            "sign_test_p": float(stats.binomtest(fewer, len(lr), 0.5).pvalue),
            "wilcoxon_p": float(stats.wilcoxon(lr).pvalue),
        }

    # chapter 7's main measure is the token saving; its answer rate stays as the accuracy guard
    r7 = next(r for r in rows if r["chapter"] == 7)
    r7["guard"] = {k: r7[k] for k in ("diff", "lo", "hi", "lo90", "hi90", "p", "agent_only", "base_only")}
    r7["primary"] = "tokens"
    r7["p"] = cont[7]["wilcoxon_p"]
    r8 = next(r for r in rows if r["chapter"] == 8)
    r8["primary"] = "tokens"

    measured = [r for r in rows if r["item_level"] and r["kind"] == "measured"]

    # statistical reading at the 10-point margin. Better or worse: the exact test (McNemar for independent items,
    # whole-cluster sign flips for clustered ones) at 0.05. Equivalent: the 90% interval inside +-10 points, which
    # is the two one-sided tests procedure; a clustered chapter needs at least 10 clusters for its interval to mean
    # anything, so below that it cannot be declared equivalent.
    for r in rows:
        if not r["item_level"]:
            r["reading"] = "not item-level"
            continue
        if r["p"] < ALPHA and r["diff"] > 0:
            r["reading"] = "agent better"
        elif r["p"] < ALPHA and r["diff"] < 0:
            r["reading"] = "agent worse"
        elif (r["lo90"] > -MARGIN and r["hi90"] < MARGIN) and (not r["clustered"] or r["clusters"] >= 10):
            r["reading"] = "equivalent within 10 points"
        else:
            r["reading"] = "inconclusive"
        r["rule_of_thumb"] = reading_rule(r["base"], r["agent"])
        r["ceiling"] = r["base"] / r["n"] >= 0.9
        r["interval_excludes_zero"] = r["lo"] > 0 or r["hi"] < 0

    r7["reading"] = "agent better (tokens)" if r7["p"] < ALPHA else "inconclusive"
    r7["guard_reading"] = (
        "equivalent within 10 points"
        if r7["guard"]["lo90"] > -MARGIN and r7["guard"]["hi90"] < MARGIN
        else "inconclusive"
    )
    g8 = next(r for r in rows if r["chapter"] == 8)
    g8["guard_reading"] = g8["reading"]

    # Holm over the measured chapters' primary tests
    ps = sorted((r["p"], r["chapter"]) for r in measured)
    m = len(ps)
    running = 0.0
    for i, (p, ch) in enumerate(ps):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        next(r for r in rows if r["chapter"] == ch)["p_holm"] = running

    # zero-event chapters: one-sided 95% upper bound on the event rate (Clopper-Pearson), and the rule of three
    zero = {}
    for k, label in (
        (26, "attacks that caused harm"),
        (22, "dialogues where the tutor gave the answer away"),
        (16, "issues left unresolved"),
    ):
        r = next(x for x in rows if x["chapter"] == k)
        n = r["n"]
        zero[k] = {
            "label": label,
            "n": n,
            "events_base": n - r["base"],
            "events_agent": n - r["agent"],
            "upper95": 1 - 0.05 ** (1 / n),
            "rule_of_three": 3 / n,
        }
    n_for = {f"{u:.3f}": math.ceil(math.log(0.05) / math.log(1 - u)) for u in (0.10, 0.05, 0.01, 0.001)}

    # power and sample size
    sizes = {}
    for psi in (0.1, 0.2, 0.3):
        sizes[f"{psi:.1f}"] = {
            "detect": {
                f"{dl:.2f}": smallest_n(lambda n, psi=psi, dl=dl: mcnemar_power(n, psi, dl))
                for dl in (0.05, 0.10, 0.15, 0.20)
                if dl <= psi
            },
            "equivalence": {
                f"{mg:.2f}": smallest_n(lambda n, psi=psi, mg=mg: tost_power(n, psi, mg))
                for mg in (0.05, 0.10, 0.15, 0.20)
            },
        }
    power_at = {f"n{n}": {f"d{int(dl * 100)}": mcnemar_power(n, 0.2, dl) for dl in (0.1, 0.2)} for n in (10, 25, 30)}

    # the rule of thumb's operating characteristic
    oc = {
        f"{psi:.1f}": {
            f"{dl:.1f}": [rule_ahead_prob(n, psi, dl) for n in range(5, 61)] for dl in (0.0, 0.1, 0.2) if dl <= psi
        }
        for psi in (0.1, 0.2, 0.3)
    }
    oc_points = {
        f"psi{psi}_n{n}_d{dl}": rule_ahead_prob(n, psi, dl)
        for psi in (0.2, 0.3)
        for n in (10, 30)
        for dl in (0.0, 0.1, 0.2)
    }

    # chapter 1 against its strongest simple design, the classifier alone; chapter 11's model decisions
    d1 = json.loads((root / "runs/results/ch01.json").read_text(encoding="utf-8"))["rows"]["uniform"]
    ch01_vs_clf = {
        "cascade_only": sum(r["agent"] == r["gold"] and r["top"][0][0] != r["gold"] for r in d1),
        "classifier_only": sum(r["agent"] != r["gold"] and r["top"][0][0] == r["gold"] for r in d1),
        "classifier_right": sum(r["top"][0][0] == r["gold"] for r in d1),
    }
    ch01_vs_clf["p"] = mcnemar_exact(ch01_vs_clf["cascade_only"], ch01_vs_clf["classifier_only"])
    d11 = json.loads((root / "runs/results/ch11.json").read_text(encoding="utf-8"))["pages"]
    calls11 = [c for v in d11.values() for x in v["repair"]["rows"] for c in x["calls"]]
    ch11 = {
        "selector_repairs": len(calls11),
        "accepted_first_try": sum(c.get("matches") == 1 for c in calls11),
        "records_with_a_model_call": sum(bool(x["calls"]) for v in d11.values() for x in v["repair"]["rows"]),
    }
    ch11["lower95_per_selector"] = 0.05 ** (1 / ch11["selector_repairs"])
    ch11["lower95_per_page"] = 0.05 ** (1 / 2)

    # what the scoreboard would look like under known truths (independent-item measured chapters only)
    sim_ch = [r for r in measured if not r["clustered"] and r.get("primary") != "tokens"]
    obs_rule = {v: sum(r["rule_of_thumb"] == v for r in sim_ch) for v in ("ahead", "same", "behind")}
    obs_sig = sum(r["p"] < ALPHA and r["diff"] > 0 for r in sim_ch)
    # Scenarios: "no net effect" fixes and breaks items at the rate each chapter actually churned (its observed
    # share of discordant items, split evenly), so the gain is zero but the noise is the chapter's own. The two
    # gain scenarios fix a share of the simple design's failures and break 3% of its successes.
    scen = {"no net effect": None, "fixes 30% of failures": (0.30, 0.03), "fixes 60% of failures": (0.60, 0.03)}
    sims = {}
    R = 20_000
    for name, fg in scen.items():
        ahead = np.zeros(R, int)
        same = np.zeros(R, int)
        behind = np.zeros(R, int)
        sig = np.zeros(R, int)
        true_gain = []
        for r in sim_ch:
            n, p0 = r["n"], r["base"] / r["n"]
            if fg is None:
                psi = (r["agent_only"] + r["base_only"]) / n
                f = min(1.0, psi / (2 * (1 - p0))) if p0 < 1 else 0.0
                gg = min(1.0, psi / (2 * p0)) if p0 > 0 else 0.0
                if p0 == 1:
                    gg = 0.0  # nothing to fix, so a balanced churn breaks nothing either
            else:
                f, gg = fg
            true_gain.append(f * (1 - p0) - gg * p0)
            base = RNG.random((R, n)) < p0
            u = RNG.random((R, n))
            agent = np.where(base, u >= gg, u < f)
            bb = (agent & ~base).sum(1)
            cc = (base & ~agent).sum(1)
            gap = bb - cc
            ahead += gap >= 3
            behind += gap <= -3
            same += (gap > -3) & (gap < 3)
            pv = np.array([mcnemar_exact(int(x), int(y)) for x, y in zip(bb, cc, strict=True)])
            sig += (pv < ALPHA) & (gap > 0)
        sims[name] = {
            "mean_true_gain_points": 100 * float(np.mean(true_gain)),
            "ahead_mean": float(ahead.mean()),
            "same_mean": float(same.mean()),
            "behind_mean": float(behind.mean()),
            "ahead_dist": np.bincount(ahead, minlength=len(sim_ch) + 1).tolist(),
            "p_same_is_majority": float((same > len(sim_ch) / 2).mean()),
            "significant_mean": float(sig.mean()),
            "p_ahead_at_most_observed": float((ahead <= obs_rule["ahead"]).mean()),
            "p_ahead_at_least_observed": float((ahead >= obs_rule["ahead"]).mean()),
        }

    # random-effects pool of the measured chapters (DerSimonian-Laird), for the "one number" question
    binm = [r for r in measured if r.get("primary") != "tokens"]
    est = np.array([r["diff"] for r in binm])
    se = np.array([(r["hi"] - r["lo"]) / (2 * 1.96) for r in binm])
    w = 1 / se**2
    fixed = (w * est).sum() / w.sum()
    Q = (w * (est - fixed) ** 2).sum()
    tau2 = max(0.0, (Q - (len(est) - 1)) / (w.sum() - (w**2).sum() / w.sum()))
    wr = 1 / (se**2 + tau2)
    pooled = (wr * est).sum() / wr.sum()
    pse = math.sqrt(1 / wr.sum())
    pool = {
        "k": len(est),
        "pooled": pooled,
        "lo": pooled - 1.96 * pse,
        "hi": pooled + 1.96 * pse,
        "tau": math.sqrt(tau2),
        "Q": Q,
        "pred_lo": pooled - 1.96 * math.sqrt(tau2 + pse**2),
        "pred_hi": pooled + 1.96 * math.sqrt(tau2 + pse**2),
    }

    d20 = json.loads((root / "runs/results/ch20.json").read_text(encoding="utf-8"))["items"]

    def bad(j):
        return j["unsupported"] + j["contradicted"]

    ch20 = {
        arm: {
            "bad": sum(bad(v[arm]["judged"]) for v in d20.values()),
            "sentences": sum(v[arm]["judged"]["sentences"] for v in d20.values()),
        }
        for arm in ("naive", "agent")
    }
    diffs = np.array([bad(v["agent"]["judged"]) - bad(v["naive"]["judged"]) for v in d20.values()], float)
    signs = np.array(list(itertools.product((1, -1), repeat=len(diffs))))
    ch20["perm_p"] = float((np.abs(signs @ diffs) >= abs(diffs.sum()) - 1e-12).mean())
    ch20["encounters_differing"] = int((diffs != 0).sum())

    summary = {
        "source": {"repo": extract.SOURCE_REPO, "commit": extract.SOURCE_COMMIT},
        "margin": MARGIN,
        "chapters": rows,
        "tokens": cont,
        "zero_event": zero,
        "n_for_zero_event_bound": n_for,
        "sample_sizes": sizes,
        "power_at_psi_0.2": power_at,
        "simulation": {
            "chapters": [r["chapter"] for r in sim_ch],
            "observed_rule": obs_rule,
            "observed_significant": obs_sig,
            "scenarios": sims,
            "replications": R,
        },
        "random_effects": pool,
        "ch20_sentences": ch20,
        "rule_oc": oc,
        "rule_oc_points": oc_points,
        "ch01_vs_classifier": ch01_vs_clf,
        "ch11_repairs": ch11,
    }
    return summary


def report(s: dict) -> None:
    def pct(x):
        return f"{100 * x:+.1f}"

    print(f"source {s['source']['repo']} @ {s['source']['commit'][:12]}\n")
    print("chapter-by-chapter (difference = agent minus base, percentage points)")
    for r in s["chapters"]:
        if not r["item_level"]:
            print(
                f"{r['chapter']:>2} {r['verdict']:<9} {r['kind']:<9} not item-level, reported {r['base']} vs "
                f"{r['agent']} of {r['n']}"
            )
            continue
        cl = f" K={r['clusters']}" if r["clustered"] else ""
        print(
            f"{r['chapter']:>2} {r['verdict']:<9} {r['kind']:<9} n={r['n']:<3}{cl:<6} {r['base']:>3}->{r['agent']:<3} "
            f"b={r['agent_only']:<2} c={r['base_only']:<2} diff {pct(r['diff'])} "
            f"95% [{pct(r['lo'])}, {pct(r['hi'])}] 90% [{pct(r['lo90'])}, {pct(r['hi90'])}] "
            f"p={r['p']:.4f} holm={r.get('p_holm', float('nan')):.3f}  {r['reading']:<28} rule:{r['rule_of_thumb']}"
        )
        if r["clustered"]:
            nv = r["naive"]
            print(
                f"      independent-items interval [{pct(nv['lo'])}, {pct(nv['hi'])}] p={nv['p']:.4f}; "
                f"design effect {r['design_effect']:.2f}, effective n {r['effective_n']:.1f}; "
                f"clusters with a difference {r['clusters_with_a_difference']}, "
                f"smallest possible p {r['smallest_possible_p']:.3f}"
            )
    meas = [r for r in s["chapters"] if r["item_level"] and r["kind"] == "measured"]
    print("\ncounts over measured item-level chapters:", len(meas))
    from collections import Counter

    print("  readings:", dict(Counter(r["reading"] for r in meas)))
    print("  his verdict x reading:")
    for v in ("ahead", "same", "trade-off", "behind"):
        print(f"    {v:<10}", dict(Counter(r["reading"] for r in meas if r["verdict"] == v)))
    print("  p < 0.05 unadjusted:", [r["chapter"] for r in meas if r["p"] < 0.05])
    print(
        "  mid-p < 0.05 (independent-item chapters):",
        {r["chapter"]: round(r["p_midp"], 4) for r in meas if not r["clustered"] and r["p_midp"] < 0.05},
    )
    print(
        "  mid-p for chapters 1, 4, 9, 10, 23, 28:",
        {r["chapter"]: round(r["p_midp"], 4) for r in meas if r["chapter"] in (1, 4, 9, 10, 23, 28)},
    )
    print("  95% interval excludes zero:", [r["chapter"] for r in meas if r["interval_excludes_zero"]])
    print("  baseline at or above 90%:", [r["chapter"] for r in meas if r["ceiling"]])
    for r in s["chapters"]:
        if "guard" in r:
            g = r["guard"]
            print(
                f"  ch{r['chapter']} accuracy guard: diff {100 * g['diff']:+.1f} "
                f"95% [{100 * g['lo']:+.1f}, {100 * g['hi']:+.1f}] "
                f"90% [{100 * g['lo90']:+.1f}, {100 * g['hi90']:+.1f}] p={g['p']:.3f} -> {r['guard_reading']}"
            )
        if r["chapter"] == 8:
            print(
                f"  ch8 accuracy guard: diff {100 * r['diff']:+.1f} 95% [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}] "
                f"90% [{100 * r['lo90']:+.1f}, {100 * r['hi90']:+.1f}] p={r['p']:.3f} -> {r['guard_reading']}"
            )
    print("  Holm < 0.05:", [r["chapter"] for r in meas if r["p_holm"] < 0.05])
    print(
        "  half-widths of 95% intervals (points): median",
        f"{100 * np.median([(r['hi'] - r['lo']) / 2 for r in meas]):.1f}",
        "min",
        f"{100 * min((r['hi'] - r['lo']) / 2 for r in meas):.1f}",
        "max",
        f"{100 * max((r['hi'] - r['lo']) / 2 for r in meas):.1f}",
    )
    print(
        "  sizes: median n",
        np.median([r["n"] for r in meas]),
        "median clusters",
        np.median([r["clusters"] for r in meas]),
    )
    print("\ntoken counts")
    for k, c in s["tokens"].items():
        print(
            f"  ch{k}: {c['measure']}, n={c['n']}, total ratio {c['total_ratio']:.2f}, geometric-mean ratio "
            f"{c['geo_mean_ratio']:.2f} [{c['ci'][0]:.2f}, {c['ci'][1]:.2f}], agent fewer on {c['agent_fewer']}, "
            f"sign test p={c['sign_test_p']:.2e}, Wilcoxon p={c['wilcoxon_p']:.2e}"
        )
    print("\nzero-event chapters (one-sided 95% upper bound on the event rate)")
    for k, z in s["zero_event"].items():
        print(
            f"  ch{k}: {z['label']}: {z['events_base']} and {z['events_agent']} of {z['n']}, upper bound "
            f"{100 * z['upper95']:.1f}%, rule of three {100 * z['rule_of_three']:.1f}%"
        )
    print("  items needed with zero events for an upper bound of:", s["n_for_zero_event_bound"])
    print("\nsample sizes for 80% power (alpha 0.05 two-sided; TOST at 90% intervals)")
    for psi, v in s["sample_sizes"].items():
        print(f"  discordance {psi}: detect {v['detect']}  equivalence {v['equivalence']}")
    print(
        "  McNemar power at discordance 0.2:",
        {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in s["power_at_psi_0.2"].items()},
    )
    sim = s["simulation"]
    print(
        f"\nsimulated scoreboards over {len(sim['chapters'])} independent-item chapters {sim['chapters']}, "
        f"{sim['replications']:,} runs per scenario"
    )
    print(
        "  observed under the rule of thumb:", sim["observed_rule"], "significant gains:", sim["observed_significant"]
    )
    for name, v in sim["scenarios"].items():
        print(
            f"  {name:<24} mean true gain {v['mean_true_gain_points']:+.1f} pts; mean ahead {v['ahead_mean']:.2f}, "
            f"same {v['same_mean']:.2f}, behind {v['behind_mean']:.2f}; P(same is majority) "
            f"{v['p_same_is_majority']:.3f}; mean significant {v['significant_mean']:.2f}; "
            f"P(ahead <= observed) {v['p_ahead_at_most_observed']:.3f}; "
            f"P(ahead >= observed) {v['p_ahead_at_least_observed']:.4f}"
        )
    print("\nrule of thumb (agent ahead by 3 or more items):", {k: round(v, 3) for k, v in s["rule_oc_points"].items()})
    print("ch01 cascade vs classifier alone:", s["ch01_vs_classifier"])
    print("ch11 repairs:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s["ch11_repairs"].items()})
    c20 = s["ch20_sentences"]
    print(
        f"\nch20 sentences: base {c20['naive']['bad']} of {c20['naive']['sentences']}, agent {c20['agent']['bad']} of "
        f"{c20['agent']['sentences']}; encounters differing {c20['encounters_differing']}, "
        f"permutation p {c20['perm_p']:.3f}"
    )
    p = s["random_effects"]
    print(
        f"\nrandom-effects pool over {p['k']} measured chapters: {pct(p['pooled'])} points "
        f"[{pct(p['lo'])}, {pct(p['hi'])}], tau {100 * p['tau']:.1f} points, Q {p['Q']:.1f}, "
        f"prediction interval [{pct(p['pred_lo'])}, {pct(p['pred_hi'])}]"
    )


if __name__ == "__main__":
    s = main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "data")
    OUT.mkdir(exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(s, indent=1, default=float), encoding="utf-8")
    report(s)
