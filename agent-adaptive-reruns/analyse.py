"""Print every number of the article from the released tau-bench and tau2-bench runs. No model is called.

python analyse.py > output.txt      also writes results/summary.json, which figures.py reads
"""

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import betaln, gammaln

from common import (
    NAMES,
    draw_rates,
    drop_settled,
    estimate,
    even,
    expected_noise,
    label,
    load,
    moment,
    next_run_disagrees,
    obrien_fleming,
    pairs,
    proportional,
    screen_floor,
    settled_facts,
    spread,
    top_up,
)

DRAWS = 4000  # draws of the task pass rates
RACE_DRAWS = 12000  # more for the comparison of rules, whose differences are small
BUDGETS = (3, 4, 5, 6, 8, 10, 13)
PLAN = {"airline": 14, "retail": 8, "telecom": 8}  # most runs per task per model, in rounds of two
Y, COST = load()
PAIRS = pairs(Y)
TAU2 = [k for k in Y if k[0] == "tau2-bench"]
EIGHT = [k for k in Y if k[2] == "claude-3.5-sonnet"]
summary = {}


def section(title):
    print(f"\n== {title} ==")


def med(values, digits=2):
    values = np.asarray(values, dtype=float)
    return f"median {np.median(values):.{digits}f} (range {values.min():.{digits}f} to {values.max():.{digits}f})"


def noise_of(rates):
    """Sum over tasks of p(1 - p), one value per draw."""
    return (rates * (1 - rates)).sum(1)


# ---------------------------------------------------------------------------------------------------------------------
section("1. The data")
print(f"{sum(y.size for y in Y.values())} runs, {len(Y)} model-domain cells, {len(PAIRS)} comparisons")
print(f"tau2-bench: {sum(Y[k].size for k in TAU2)} runs, {sum(len(Y[k]) for k in TAU2)} task-model cells, 4 runs each")
print(f"eight-run cells (Sonnet 3.5 on tau-bench): {sum(len(Y[k]) for k in EIGHT)} tasks")
print(f"recorded cost of the tau2-bench runs: ${sum(np.nansum(COST[k]) for k in TAU2):.0f}")

# ---------------------------------------------------------------------------------------------------------------------
section("2. What a settled task is worth (no model, averaged over every choice of the screening runs)")
rng = np.random.default_rng(20261216)


def facts(keys, screen, reps=2000):
    per_cell = {k: settled_facts(Y[k], screen) for k in keys}
    sizes = {k[:2]: len(Y[k]) for k in keys}

    def ratios(index):
        t = sum(per_cell[k][:, index[k[:2]]].sum(1) for k in keys)
        n = sum(len(Y[k]) for k in keys)
        return t[0] / n, t[1] / t[0], t[2] / (t[2] + t[3]), t[2] / t[0], t[3] / (n - t[0])

    seen = ratios({d: np.arange(n) for d, n in sizes.items()})
    boot = [ratios({d: rng.integers(0, n, n) for d, n in sizes.items()}) for _ in range(reps)]
    return seen, np.percentile(boot, [2.5, 97.5], axis=0)


for name, keys, screens in (("tau2-bench", TAU2, (2,)), ("Sonnet 3.5, eight runs", EIGHT, (2, 3, 4, 5, 6))):
    for s in screens:
        (agree, broke, share, quiet, loud), ci = facts(keys, s)
        rest = Y[keys[0]].shape[1] - s
        best = agree * np.sqrt(quiet) + (1 - agree) * np.sqrt(loud)
        waste = 1 - best**2 / (agree * quiet + (1 - agree) * loud)
        print(f"{name}: after {s} runs, {agree:.3f} of tasks agree [{ci[0][0]:.3f}, {ci[1][0]:.3f}]")
        print(f"   of those, {broke:.3f} split within the other {rest} runs [{ci[0][1]:.3f}, {ci[1][1]:.3f}]")
        print(f"   share of the remaining noise in agreeing tasks {share:.3f} [{ci[0][2]:.3f}, {ci[1][2]:.3f}]")
        print(f"   noise per run: agreeing {quiet:.3f}, split {loud:.3f}, ratio {loud / quiet:.2f}", end="")
        print(f", best run ratio {np.sqrt(loud / quiet):.2f}, gain from it {waste:.3f}")

print("chance that the next run disagrees with s runs that agreed")
summary["next_run"] = {}
for name, keys, last in (("tau2-bench", TAU2, 3), ("Sonnet 3.5", EIGHT, 7)):
    curve = []
    for s in range(1, last + 1):
        b, a = np.sum([next_run_disagrees(Y[k], s) for k in keys], axis=0)
        fails = sum(moment(Y[k], s, 1).sum() for k in keys) / sum(moment(Y[k], s, 0).sum() for k in keys)
        fixes = sum(moment(Y[k], 1, s).sum() for k in keys) / sum(moment(Y[k], 0, s).sum() for k in keys)
        curve.append(b / a)
        print(f"   {name:<11} s={s}  {b / a:.3f}   1/(2(s+1)) = {0.5 / (s + 1):.3f}", end="")
        print(f"   after passes {fails:.3f}, after fails {fixes:.3f}")
    summary["next_run"][name] = curve

steady = sum(moment(Y[k], 4, 0).sum() for k in EIGHT)
broken = sum(moment(Y[k], 4, 1).sum() for k in EIGHT)
tasks = sum(len(Y[k]) for k in EIGHT)
print(f"Sonnet 3.5: of {tasks} tasks, {steady:.1f} pass four runs on average, and {broken:.1f} of those fail the fifth")

# ---------------------------------------------------------------------------------------------------------------------
section("3. The most that 'rerun only what split' can be worth, in even runs per task")
for name, keys, screens in (("tau2-bench", TAU2, (2, 3)), ("Sonnet 3.5", EIGHT, (2, 3, 4, 5, 6))):
    for s in screens:
        noise = sum(moment(Y[k], 1, 1).sum() for k in keys)
        if s == 3:  # p^3 q^2 + p^2 q^3 = p^2 q^2, which four runs identify
            stuck = sum(moment(Y[k], 2, 2).sum() for k in keys)
        else:
            stuck = sum((moment(Y[k], s, 2) + moment(Y[k], 2, s)).sum() for k in keys)
        print(f"   no model, {name:<11} screen of {s}: {noise / stuck:.2f}")
rng = np.random.default_rng(1)
RATES = {k: draw_rates(Y[k], DRAWS, rng) for k in Y}
summary["ceiling"] = {}
for s in (2, 3, 4, 5, 6):
    worth = []
    for a, b in PAIRS:
        (va, ba), (vb, bb) = screen_floor(RATES[a], s), screen_floor(RATES[b], s)
        worth.append((noise_of(RATES[a]) + noise_of(RATES[b])).mean() / (va + vb + (ba - bb) ** 2).mean())
    arcsine = (1 / 8) / (2 * np.exp(betaln(s + 0.5, 2.5)) / np.pi)
    print(f"   Beta rates, 20 comparisons, screen of {s}: {med(worth)}; arcsine rates exactly: {arcsine:.2f}")
    summary["ceiling"][s] = float(np.median(worth))

# ---------------------------------------------------------------------------------------------------------------------
section("4. The same budget spent by different rules (worth in even runs; coverage of a 95% interval)")
RULES = {
    "even": lambda p, b, g: even(p, b, g),
    "drop after 2": lambda p, b, g: drop_settled(p, b, g, 2),
    "drop after 3": lambda p, b, g: drop_settled(p, b, g, 3),
    "drop after 4": lambda p, b, g: drop_settled(p, b, g, 4),
    "proportional": lambda p, b, g: proportional(p, b, g),
    "ceiling": lambda p, b, g: proportional(p, b, g, truth=True),
}


def race(rates, budgets, rules, seed):
    """Error, usual variance and smoothed variance of each rule in each cell, then combined per comparison."""
    g, cells, table = np.random.default_rng(seed), {}, {}
    for k in rates:
        for name in rules:
            allowed = [b for b in budgets if not (name.startswith("drop") and b < int(name[-1]))]
            for b, (passes, runs) in zip(allowed, RULES[name](rates[k], allowed, g), strict=True):
                mean, usual, smooth = estimate(passes, runs)
                cells[k, name, b] = (mean - rates[k].mean(1), usual, smooth)
    for name, b in itertools.product(rules, budgets):
        if (PAIRS[0][0], name, b) not in cells:
            continue
        rows = []
        for x, y in PAIRS:
            one, two = cells[x, name, b], cells[y, name, b]
            error = one[0] - two[0]
            per_run = (noise_of(rates[x]) + noise_of(rates[y])).mean() / rates[x].shape[1] ** 2
            inside = [np.mean(np.abs(error) < 1.96 * np.sqrt(one[i] + two[i])) for i in (1, 2)]
            rows.append((per_run / np.mean(error**2), *inside, abs(error.mean())))
        table[name, b] = np.array(rows)
    return table


rng = np.random.default_rng(2)
main = race({k: draw_rates(Y[k], RACE_DRAWS, rng) for k in Y}, BUDGETS, RULES, 2)
summary["race"] = {name: {} for name in RULES}
for b in BUDGETS:
    print(f" average of {b} runs per task")
    for name in RULES:
        if (name, b) in main:
            r = main[name, b]
            print(f"   {name:<13} worth {med(r[:, 0])}  coverage: usual {np.median(r[:, 1]):.3f}", end="")
            print(f" (lowest {r[:, 1].min():.3f}), smoothed {np.median(r[:, 2]):.3f} (lowest {r[:, 2].min():.3f})", end="")
            print(f"  |bias| at most {r[:, 3].max():.4f}")
            summary["race"][name][b] = [float(np.median(r[:, i])) for i in range(3)]
for b in (4, 13):
    r = np.median(main["drop after 2", b][:, 0])
    print(f"error of 'drop after 2' against even runs at {b}: {np.sqrt(np.median(main['even', b][:, 0]) / r) - 1:+.3f}")

# ---------------------------------------------------------------------------------------------------------------------
section("5. Checks")
print("replay of the eight real runs per task of Sonnet 3.5, error measured against the eight-run pass rate")
g = np.random.default_rng(3)
for k in EIGHT:
    y, n = Y[k], len(Y[k])
    per_run = moment(y, 1, 1).mean() / n
    for s in (2, 3, 4):
        errors, used = [], []
        for _ in range(4000):
            seen = np.take_along_axis(y, g.permuted(np.tile(np.arange(8), (n, 1)), axis=1), 1).cumsum(1)
            c = seen[:, s - 1]
            runs = np.where((c > 0) & (c < s), 8, s)
            errors.append((seen[np.arange(n), runs - 1] / runs).mean() - y.mean())
            used.append(runs.mean())
        worth = 1 / (np.mean(np.square(errors)) / per_run + 1 / 8)  # even runs drawn from the same eight
        print(f"   {k[1]:<8} drop after {s}: used {np.mean(used):.2f} runs per task, worth {worth:.2f} even runs")


def fit_with_fixed(y):
    """Maximum likelihood for a share of tasks that always fail, a share that always pass, and Beta rates otherwise.

    A grid, not an optimiser: the likelihood is flat in places, and a grid gives the same answer on every machine.
    """
    runs = y.shape[1]
    counts, c = np.bincount(y.sum(1).astype(int), minlength=runs + 1), np.arange(runs + 1)
    choose = gammaln(runs + 1) - gammaln(c + 1) - gammaln(runs - c + 1)
    shape = np.round(np.geomspace(0.1, 50, 40), 3)
    a, b = (grid.ravel()[:, None] for grid in np.meshgrid(shape, shape, indexing="ij"))
    varied = np.exp(choose + betaln(c + a, runs - c + b) - betaln(a, b))
    best = None
    for low, high in itertools.product(np.arange(0, 0.71, 0.01).round(2), repeat=2):
        if low + high > 0.95:
            continue
        chance = (1 - low - high) * varied
        chance[:, 0] += low
        chance[:, -1] += high
        score = np.round((counts * np.log(chance)).sum(1), 6)
        at = int(np.argmax(score))
        if best is None:
            plain = score[at]
        if best is None or score[at] > best[0]:
            best = (score[at], low, high, float(a[at, 0]), float(b[at, 0]))
    return np.array([best[1], best[2], 1 - best[1] - best[2]]), best[3:], 2 * (best[0] - plain)


def draw_with_fixed(y, size, g):
    w, (a, b), gain = fit_with_fixed(y)
    runs, c = y.shape[1], y.sum(1)
    other = w[2] * np.exp(betaln(a + c, b + runs - c) - betaln(a, b))
    fixed = np.where(c == 0, w[0], np.where(c == runs, w[1], 0.0))
    p = g.beta(a + c, b + runs - c, size=(size, len(y)))
    return np.where(g.random(p.shape) < fixed / (fixed + other), (c == runs) * 1.0, p), w, gain


print("a second model, in which some tasks never vary: shares that always fail and always pass, likelihood ratio")
g, FIXED = np.random.default_rng(4), {}
for k in Y:
    FIXED[k], w, gain = draw_with_fixed(Y[k], 2000, g)
    print(f"   {k[0]:<10} {k[1]:<8} {NAMES[k[2]]:<13} {w[0]:.2f} {w[1]:.2f}  {gain:.2f}")
second = race(FIXED, (4, 8, 13), ("drop after 2", "drop after 4", "proportional", "ceiling"), 5)
for (name, b), r in sorted(second.items(), key=lambda item: item[0][1]):
    print(f"   {b:>2} runs, {name:<13} worth {med(r[:, 0])}  smoothed coverage {np.median(r[:, 2]):.3f}", end="")
    print(f" (lowest {r[:, 2].min():.3f})")

print("a published two-stage rule (pilot, then fresh runs by posterior noise, fixed weights): variance against even runs")


def two_stage(p, budget, pilot, weight, g):
    c, n = g.binomial(pilot, p), p.shape[1]
    rate = c / pilot
    within = (rate * (1 - rate)).mean(1) * pilot / (pilot - 1)
    between = np.maximum(rate.var(1, ddof=1) - within / pilot, 1e-3)
    mean = rate.mean(1)
    size = np.maximum(mean * (1 - mean) / between - 1, 0.05)
    prior = ((mean * size)[:, None], ((1 - mean) * size)[:, None])
    runs = np.ones(p.shape, dtype=int)
    runs = runs + spread(top_up(runs, np.sqrt(expected_noise(c, pilot, prior)), (budget - pilot) * n), g)
    return weight * mean + (1 - weight) * (g.binomial(runs, p) / runs).mean(1)


g = np.random.default_rng(6)
for budget, pilot, weight in ((8, 4, 0.48), (16, 6, 0.35), (32, 10, 0.29)):
    error = {k: two_stage(RATES[k], budget, pilot, weight, g) - RATES[k].mean(1) for k in Y}
    ratio = []
    for a, b in PAIRS:
        per_run = (noise_of(RATES[a]) + noise_of(RATES[b])).mean() / RATES[a].shape[1] ** 2
        ratio.append(np.mean((error[a] - error[b]) ** 2) / (per_run / budget))
    print(f"   {budget} runs per task: {med(ratio, 3)}")
best = []
for a, b in PAIRS:
    roots = [np.sqrt(RATES[k] * (1 - RATES[k])).mean(1) ** 2 for k in (a, b)]
    best.append((roots[0] + roots[1]).mean() / (noise_of(RATES[a]) + noise_of(RATES[b])).mean() * RATES[a].shape[1])
print(f"   knowing every pass rate, any budget: {med(best, 3)}")

# ---------------------------------------------------------------------------------------------------------------------
section("6. Splitting the money by price")
summary["price"] = {}
for a, b in PAIRS:
    if a[0] != "tau2-bench":
        continue
    ca, cb = COST[a].mean(), COST[b].mean()
    wa, wb = moment(Y[a], 1, 1).mean(), moment(Y[b], 1, 1).mean()
    ra, rb = 1 / np.sqrt(ca), 1 / np.sqrt(cb)
    saved = 1 - (wa / ra + wb / rb) * (ca * ra + cb * rb) / ((wa + wb) * (ca + cb))
    summary["price"][label(a, b)] = saved
    print(f"   {label(a, b):<36} ${ca:.3f} and ${cb:.3f} per run, ratio {max(ca / cb, cb / ca):4.1f}, saves {saved:.3f}")
saved = np.array(list(summary["price"].values()))
print(f"   {med(saved, 3)}; above 10%: {(saved > 0.1).sum()} of {len(saved)}")
print("splitting runs between tasks by cost and noise, set on two runs and scored on the other two")
gains = {"cost": [], "noise": [], "both": []}
for k in TAU2:
    y, c, total = Y[k], COST[k], {m: np.zeros(2) for m in gains}
    noise = dollars = 0.0
    for pick in itertools.combinations(range(4), 2):
        rest, pick = [j for j in range(4) if j not in pick], list(pick)
        v, price = (y[:, rest[0]] != y[:, rest[1]]) / 2, c[:, rest].mean(1)
        guess, quiet = c[:, pick].mean(1), expected_noise(y[:, pick].sum(1), 2)
        noise, dollars = noise + v.sum(), dollars + price.sum()
        for m, r in (("cost", 1 / guess), ("noise", quiet), ("both", quiet / guess)):
            r = np.sqrt(r) / np.sqrt(r).mean()
            total[m] += [(v / r).sum(), (price * r).sum()]
    for m in gains:
        gains[m].append(1 - total[m][0] * total[m][1] / (noise * dollars))
for m, values in gains.items():
    print(f"   by {m:<5} {med(values, 3)}")

# ---------------------------------------------------------------------------------------------------------------------
section("7. Stopping the comparison early (O'Brien-Fleming boundaries, rounds of two runs per task per model)")


def schedule(most, looks, weights):
    """Cumulative runs per task of each model at each look; weights move runs to the cheaper model."""
    steps = np.arange(1, looks + 1) / looks
    return [np.maximum(np.rint(most * w * steps).astype(int), 2) for w in weights]


def stop_early(pa, pb, plan, boundary, g):
    size = len(pa)
    passes = [np.zeros(pa.shape, dtype=int), np.zeros(pa.shape, dtype=int)]
    stopped, verdict, shown = np.full(size, len(boundary) - 1), np.zeros(size), np.zeros(size)
    running = np.ones(size, dtype=bool)
    for i, critical in enumerate(boundary):
        stats = []
        for j, p in enumerate((pa, pb)):
            passes[j] = passes[j] + g.binomial(plan[j][i] - (plan[j][i - 1] if i else 0), p)
            stats.append(estimate(passes[j], np.full(p.shape, plan[j][i])))
        gap = stats[0][0] - stats[1][0]
        hit = running & (np.abs(gap) >= critical * np.sqrt(stats[0][1] + stats[1][1]))
        end = hit | (running & (i == len(boundary) - 1))
        stopped[end], shown[end], verdict[hit] = i, gap[end], np.sign(gap[hit])
        running &= ~hit
    return stopped, verdict, shown


for domain, most in PLAN.items():
    tasks = len(Y["tau2-bench", domain, "gpt-4.1"])
    both = [sum(moment(Y[k], 1, 1).mean() for k in p) for p in PAIRS if p[0][0] == "tau2-bench" and p[0][1] == domain]
    smallest = 2.80 * np.sqrt(np.median(both) / (tasks * most))
    print(f"   {domain}: {most} runs per task, detects {smallest:.3f} on these tasks with 80% power")
for looks in (4, 7):
    print(f"   critical z with {looks} looks: {' '.join(f'{z:.2f}' for z in obrien_fleming(looks))}")
g = np.random.default_rng(7)
summary["stop"], rows = {}, []
for a, b in PAIRS:
    most = PLAN[a[1]]
    looks = most // 2
    boundary, plan = obrien_fleming(looks), schedule(most, looks, (1, 1))
    when, verdict, shown = stop_early(RATES[a], RATES[b], plan, boundary, g)
    used = plan[0][when]
    true_gap = RATES[a].mean(1) - RATES[b].mean(1)
    fixed = [estimate(g.binomial(most, RATES[k]), np.full(RATES[k].shape, most)) for k in (a, b)]
    decided = np.abs(fixed[0][0] - fixed[1][0]) > 1.96 * np.sqrt(fixed[0][1] + fixed[1][1])
    wrong = np.mean((verdict != 0) & (verdict != np.sign(true_gap)))
    gap = Y[a].mean() - Y[b].mean()
    early = when < looks - 1
    over = ((shown - true_gap) * np.sign(gap))[early].mean()
    rows.append((1 - used.mean() / most, (verdict != 0).mean(), decided.mean(), wrong, abs(gap), over))
    print(f"   {label(a, b):<36} gap {gap:+.3f}  {used.mean():4.1f} of {most} runs, saves {rows[-1][0]:.2f}", end="")
    print(f"  decided {rows[-1][1]:.2f} (fixed plan {rows[-1][2]:.2f})  wrong sign {wrong:.4f}  overshoot {over:+.3f}")
    summary["stop"][f"{a[0]} {label(a, b)}"] = [rows[-1][0], abs(gap)]
rows = np.array(rows)
print(f"   saved: {med(rows[:, 0])}, mean {rows[:, 0].mean():.2f}")
for low, high in ((0, 0.04), (0.04, 0.07), (0.07, 1)):
    part = rows[(rows[:, 4] >= low) & (rows[:, 4] < high)]
    print(f"   gaps from {low:.2f} to {high:.2f}: {len(part)} comparisons, saved {med(part[:, 0])}")
print(f"   decided: early stopping {rows[:, 1].mean():.3f}, fixed plan {rows[:, 2].mean():.3f}; overshoot {med(rows[:, 5], 3)}")
false = []
for k in TAU2:
    looks = PLAN[k[1]] // 2
    plan = schedule(PLAN[k[1]], looks, (1, 1))
    when, verdict, _ = stop_early(RATES[k], RATES[k], plan, obrien_fleming(looks), g)
    naive = stop_early(RATES[k], RATES[k], plan, np.full(looks, 1.96), g)[1]
    false.append(((verdict != 0).mean(), (naive != 0).mean(), 1 - plan[0][when].mean() / PLAN[k[1]]))
false = np.array(false)
print(
    f"   no real gap: false verdicts {med(false[:, 0], 3)}; looking at z = 1.96 each round {med(false[:, 1], 3)}",
    end="",
)
print(f"; runs saved {med(false[:, 2], 3)}")
again, errors = [], []
for a, b in PAIRS:
    looks = PLAN[a[1]] // 2
    plan = schedule(PLAN[a[1]], looks, (1, 1))
    again.append(1 - plan[0][stop_early(FIXED[a], FIXED[b], plan, obrien_fleming(looks), g)[0]].mean() / PLAN[a[1]])
for k in TAU2:
    looks = PLAN[k[1]] // 2
    plan = schedule(PLAN[k[1]], looks, (1, 1))
    errors.append((stop_early(FIXED[k], FIXED[k], plan, obrien_fleming(looks), g)[1] != 0).mean())
print(f"   if some tasks never vary (section 5): saved {med(again)}, false verdicts {med(errors, 3)}")

print("   on the released runs themselves (no simulation), tau2-bench retail and telecom under the eight-run plan:")
bars, first, second = obrien_fleming(4), [], []
for a, b in PAIRS:
    if a[0] != "tau2-bench" or a[1] == "airline":
        continue

    def ratio(pick_a, pick_b, a=a, b=b):
        ends = [estimate(Y[k][:, p].sum(1)[None, :], np.full((1, len(Y[k])), len(p))) for k, p in ((a, pick_a), (b, pick_b))]
        return float((ends[0][0] - ends[1][0])[0] / np.sqrt(ends[0][1] + ends[1][1])[0])

    twos = [list(p) for p in itertools.combinations(range(4), 2)]
    early = np.array([ratio(p, q) for p in twos for q in twos])
    late = ratio(list(range(4)), list(range(4)))
    first.append(np.mean(np.abs(early) >= bars[0]))
    second.append(abs(late) >= bars[1])
    print(f"      {label(a, b):<36} after 2 runs |z| {np.abs(early).mean():.2f}, stops in {first[-1]:.2f} of choices", end="")
    print(f"; after 4 runs |z| {abs(late):.2f}, {'over' if second[-1] else 'under'} {bars[1]:.2f}")
print(f"   over the second bar by four runs: {sum(second)} of {len(second)}")

# ---------------------------------------------------------------------------------------------------------------------
section("8. Dollars, for the 18 tau2-bench comparisons")
g, rows = np.random.default_rng(8), []
for a, b in PAIRS:
    if a[0] != "tau2-bench":
        continue
    n, most, ca, cb = len(Y[a]), PLAN[a[1]], COST[a].mean(), COST[b].mean()
    looks = most // 2
    boundary = obrien_fleming(looks)
    fixed = n * most * (ca + cb)
    split = [(np.sqrt(ca) + np.sqrt(cb)) / (2 * np.sqrt(c)) for c in (ca, cb)]  # same precision at the last look
    bill = [fixed]
    for weights in ((1, 1), split):
        plan = schedule(most, looks, weights)
        when, verdict, _ = stop_early(RATES[a], RATES[b], plan, boundary, g)
        bill.append(n * (ca * plan[0][when] + cb * plan[1][when]).mean())
        bill.append((verdict != 0).mean())
    rows.append((*bill, n * (ca * plan[0][-1] + cb * plan[1][-1])))
    print(f"   {label(a, b):<36} fixed ${fixed:6.0f}  price split ${rows[-1][5]:6.0f}  early stop ${bill[1]:6.0f}", end="")
    print(f"  both ${bill[3]:6.0f}  decided {bill[2]:.2f} and {bill[4]:.2f}  runs per task at most {plan[0][-1]} and {plan[1][-1]}")
rows = np.array(rows)
total = rows[:, 0].sum()
print(f"   all 18: fixed ${total:.0f}", end="")
for name, column in (("price split", 5), ("early stop", 1), ("both", 3)):
    print(f"; {name} ${rows[:, column].sum():.0f} ({1 - rows[:, column].sum() / total:.2f} saved)", end="")
print()
noise_rule = 1 - 13 / np.median(main["proportional", 13][:, 0])
print(f"   for scale, the proportional rule at 13 runs per task saves {noise_rule:.3f} of the runs")
for name, column in (("price split", 5), ("early stop", 1), ("both", 3)):
    print(f"   {name}: saved {med(1 - rows[:, column] / rows[:, 0])}")
summary["dollars"] = {"fixed": rows[:, 0].tolist(), "price": rows[:, 5].tolist(), "stop": rows[:, 1].tolist()}
summary["dollars"]["both"] = rows[:, 3].tolist()
summary["dollars"]["names"] = [label(a, b) for a, b in PAIRS if a[0] == "tau2-bench"]
summary["dollars"]["gap"] = [abs(Y[a].mean() - Y[b].mean()) for a, b in PAIRS if a[0] == "tau2-bench"]

# ---------------------------------------------------------------------------------------------------------------------
section("9. Tasks like these")
share, gain, loss = [], [], []
for a, b in PAIRS:
    n = len(Y[a])
    ra, rb = Y[a].shape[1], Y[b].shape[1]
    wa, wb = moment(Y[a], 1, 1).mean(), moment(Y[b], 1, 1).mean()
    spread_true = max((Y[a].mean(1) - Y[b].mean(1)).var(ddof=1) - wa / ra - wb / rb, 0)

    def total_error(worth, w=wa + wb, s=spread_true, n=n):
        return np.sqrt((s + w / worth) / n)

    share.append((wa + wb) / 4 / (spread_true + (wa + wb) / 4))
    gain.append(1 - total_error(np.median(main["proportional", 13][:, 0])) / total_error(13))
    loss.append(total_error(np.median(main["drop after 2", 13][:, 0])) / total_error(13) - 1)
print(f"   share of the variance that reruns can touch, at 4 runs per task: {med(share)}")
print(f"   standard error at 13 runs per task: proportional rule lowers it by {med(gain, 3)}")
print(f"   dropping settled tasks after 2 runs raises it by {med(loss, 3)}")

Path("results").mkdir(exist_ok=True)
Path("results/summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
