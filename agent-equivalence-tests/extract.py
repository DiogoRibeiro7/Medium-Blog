"""Per-item paired outcomes for the thirty chapters of FareedKhan-dev/thirty-agents.

Reads only the result files the repository ships (runs/results, runs/ch05, data/samples) at a pinned commit. No
model is called and no code from that repository is imported or run. Chapter 28's trained classifier is refitted
here with scikit-learn, from the training rows the repository ships, because its per-prompt decisions are not
stored. The refit is accepted only if it reproduces the stored confusion matrix exactly.

Every chapter gives one primary paired binary outcome per item, coded 1 when the item went well, for the simple
design ("base") and the agent design ("agent"). Items carry a cluster id where several items share one unit
(a contract, a conversation, a page version, a note). Two chapters also give a paired continuous measure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SOURCE_REPO = "https://github.com/FareedKhan-dev/thirty-agents"
SOURCE_COMMIT = "8e681bacb117101d347eee69de1596be0e5c2b76"

# His verdicts, copied from the README's "Results at a glance" table
VERDICT = {
    1: "ahead",
    2: "same",
    3: "same",
    4: "trade-off",
    5: "same",
    6: "same",
    7: "ahead",
    8: "ahead",
    9: "ahead",
    10: "ahead",
    11: "ahead",
    12: "same",
    13: "same",
    14: "trade-off",
    15: "ahead",
    16: "same",
    17: "same",
    18: "same",
    19: "same",
    20: "trade-off",
    21: "trade-off",
    22: "same",
    23: "trade-off",
    24: "trade-off",
    25: "behind",
    26: "same",
    27: "ahead",
    28: "ahead",
    29: "same",
    30: "ahead",
}

NAME = {
    1: "Intent router with a confidence cascade",
    2: "Prompt chain with arithmetic gates",
    3: "Parallel workers over a contract playbook",
    4: "Judge panel that reads both orders",
    5: "Tool layer that enforces business rules",
    6: "Grounded text-to-SQL analyst",
    7: "Code mode for bulky results",
    8: "Tool search over hundreds of functions",
    9: "Plan and execute with a ledger",
    10: "Formalize then solve",
    11: "Computer use that repairs scripts",
    12: "Evaluator-optimizer with a separate grader",
    13: "Finder and refuter code review",
    14: "Test generation with assurance filters",
    15: "Migration harness with saved progress",
    16: "Reproduce-first coding agent",
    17: "Agentic RAG with a sufficiency check",
    18: "Knowledge graph RAG",
    19: "Wide research across many entities",
    20: "Fact-first ambient scribe",
    21: "Handoffs between specialists",
    22: "Socratic tutor that withholds the answer",
    23: "Negotiation agent with hard limits",
    24: "Long-term memory in one file",
    25: "Executor with an advisor model",
    26: "Prompt injection isolation",
    27: "Human approval gateway with checkpoints",
    28: "Guardrail that reads the policy",
    29: "Root cause hypothesis tree",
    30: "Scheduled watch with saved state",
}

# What kind of evidence the verdict rests on. "measured": a model's behaviour on sampled items, where sampling
# noise decides how much a gap means. "mechanism": a property the design has by construction (a token count that
# cannot grow, a write that cannot run before a person approves), shown on a run rather than estimated from one.
KIND = {k: "measured" for k in NAME}
KIND.update({8: "mechanism", 27: "mechanism", 30: "mechanism"})


def load(root: Path, rel: str):
    return json.loads((root / rel).read_text(encoding="utf-8"))


def item(i, base, agent, cluster=None):
    return {
        "id": str(i),
        "cluster": str(cluster if cluster is not None else i),
        "base": int(bool(base)),
        "agent": int(bool(agent)),
    }


def ch01(root):
    d = load(root, "runs/results/ch01.json")
    rows = d["rows"]["uniform"]
    return "request routed to the right intent", [
        item(r["id"], r["naive"] == r["gold"], r["agent"] == r["gold"]) for r in rows
    ]


def ch02(root):
    d = load(root, "runs/results/ch02.json")
    out = []
    for r in d["rows"]:
        base_bad = not r["naive"]["right"]  # one call files every record it reads
        agent_bad = (not r["chain"]["right"]) and r["chain"]["status"] != "review"
        out.append(item(r["id"], not base_bad, not agent_bad))
    return "no wrong record filed", out


def ch03(root):
    d = load(root, "runs/results/ch03.json")
    out = []
    for r in d["rows"]:
        for rule, a in r["naive"]["rules"].items():
            b = r["agent"]["rules"][rule]
            out.append(item(f"{r['idx']}:{rule}", a["present"] == a["gold"], b["present"] == b["gold"], r["idx"]))
    return "rule decision right (500 decisions in 25 contracts)", out


def ch04(root):
    d = load(root, "runs/results/ch04.json")
    pairs = load(root, "data/samples/ch04/pairs.json")
    v = {(str(x["idx"]), x["judge"], x["order"]): x["verdict"] for x in d["verdicts"]}
    out = []
    for r in pairs:
        idx = str(r["idx"])
        win = 2 if float(r["overall_preference"]) > 0 else 1
        votes = []
        for j in ("haiku", "sonnet", "qwen"):
            a, b = v[(idx, j, 1)], v[(idx, j, 2)]
            votes.append(a if a is not None and a == b else None)
        cast = [x for x in votes if x is not None]
        panel = cast[0] if len(cast) >= 2 and len(set(cast)) == 1 else None
        base_wrong = v[(idx, "haiku", 1)] != win
        agent_wrong = panel is not None and panel != win
        out.append(item(idx, not base_wrong, not agent_wrong))
    return "no wrong verdict recorded (a pair sent to a person counts as not wrong)", out


def ch05(root):
    d = load(root, "runs/ch05/summary.json")
    by = {}
    for r in d["rows"]:
        if r["arm"] in ("prompt", "rules"):
            by.setdefault((r["task"], r["trial"]), {})[r["arm"]] = r["reward"] == 1.0
    out = [item(f"{t}:{k}", x["prompt"], x["rules"], t) for (t, k), x in sorted(by.items())]
    return "conversation ends with the right database (25 tasks, 2 trials each)", out


def ch06(root):
    d = load(root, "runs/results/ch06.json")
    return "query returns the right rows", [
        item(r["question_id"], r["naive"]["right"], r["agent"]["right"]) for r in d["rows"]
    ]


def ch07(root):
    d = load(root, "runs/results/ch07.json")
    rows = d["rows"]
    binary = [item(r["name"], r["tool_calls_x50"]["right"], r["code_mode_x50"]["right"]) for r in rows]
    tokens = [
        {"id": r["name"], "base": r["tool_calls_x50"]["input_tokens"], "agent": r["code_mode_x50"]["input_tokens"]}
        for r in rows
    ]
    return "answer right at fiftyfold records", binary, {"measure": "input tokens per task", "items": tokens}


def ch08(root):
    d = load(root, "runs/results/ch08.json")
    rows = d["rows"]
    binary = [item(r["id"], r["all_tools_all"]["right"], r["search_all"]["right"]) for r in rows]
    tokens = [
        {"id": r["id"], "base": r["all_tools_all"]["input_tokens"], "agent": r["search_all"]["input_tokens"]}
        for r in rows
    ]
    return "right call with all 511 tools available", binary, {"measure": "input tokens per question", "items": tokens}


def ch09(root):
    d = load(root, "runs/results/ch09.json")
    return "trip passes every constraint", [
        item(r["id"], r["react"]["verdict"]["final_pass"], r["plan_execute"]["verdict"]["final_pass"])
        for r in d["rows"]
    ]


def ch10(root):
    d = load(root, "runs/results/ch10.json")
    return "what-if answer right", [item(r["id"], r["direct"]["right"], r["edit_solve"]["right"]) for r in d["rows"]]


def ch11(root):
    d = load(root, "runs/results/ch11.json")
    out = []
    for ver, p in d["pages"].items():
        for k, (a, b) in enumerate(zip(p["alone"], p["repair"]["rows"], strict=True)):
            out.append(item(f"{ver}:{k}", a["ok"], b["ok"], ver))
    return "profile saved right (5 records on 3 page versions)", out


def ch12(root):
    d = load(root, "runs/results/ch12.json")
    out = []
    for key, v in d["items"].items():
        for k, (a, b) in enumerate(zip(v["one"]["checks"], v["loop"]["checks"], strict=True)):
            out.append(item(f"{key}:{k}", a, b, key))
    return "instruction followed (15 instructions in 5 prompts)", out


def ch13(root):
    d = load(root, "runs/results/ch13.json")
    clean = [r for r in d["rows"] if r["kind"] == "clean"]
    return "clean pull request left without a comment", [
        item(r["id"], r["one"]["score"]["comments"] == 0, r["refuted"]["score"]["comments"] == 0) for r in clean
    ]


def ch14(root):
    d = load(root, "runs/results/ch14.json")
    human = {h["id"]: h for h in load(root, "data/samples/ch14/human_check.json")}
    stable = ("kept", "adds nothing", "checks nothing")
    out = []
    for r in d["rows"]:
        fn = r["id"]
        ms = human[fn]["mutants"]
        held = [m["id"] for m in ms if m["set"] == "held_out"]
        naive = set().union(*[set(t["kills"]) for t in r["tests"] if t["verdict"] in stable])
        filt = set().union(*[set(t["kills"]) for t in r["tests"] if t["verdict"] == "kept"])
        for m in held:
            out.append(item(m, m in naive, m in filt, fn))
    return "held-out mutant killed (mutants in 25 functions)", out


def ch15(root):
    d = load(root, "runs/results/ch15.json")
    orig = load(root, "data/samples/ch15/suite_check.json")["counts"]

    def moved(f, s):
        o = orig[f]
        return (
            not s["unittest"]
            and s["failed"] == 0
            and s["errors"] == 0
            and all(s[k] == o[k] for k in ("collected", "passed", "skipped"))
        )

    out = []
    for f in sorted(orig):
        out.append(item(f, moved(f, d["scores"]["long"]["files"][f]), moved(f, d["scores"]["harness"]["files"][f])))
    return "test file migrated with the same tests passing", out


def ch16(root):
    d = load(root, "runs/results/ch16.json")
    return "issue resolved", [
        item(k, v["one_shot"]["score"]["resolved"], v["repro"]["score"]["resolved"]) for k, v in d["items"].items()
    ]


def ch17(root):
    d = load(root, "runs/results/ch17.json")
    return "answer judged right, or abstains when evidence was removed", [
        item(k, v["single"]["score"]["right"], v["agentic"]["score"]["right"]) for k, v in d["items"].items()
    ]


def ch18(root):
    d = load(root, "runs/results/ch18.json")
    return "answer judged the same as the reference", [
        item(k, v["single"]["judged"], v["walk"]["judged"]) for k, v in d["items"].items()
    ]


def ch19(root):
    d = load(root, "runs/results/ch19.json")

    def ok(s):
        return all(s[k] for k in ("row", "date", "place", "quotes"))

    return "row right with both quotes on the page", [
        item(a["name"], ok(a), ok(b)) for a, b in zip(d["single"]["score"], d["team"]["score"], strict=True)
    ]


def ch20(root):
    """Sentences are not paired across the two notes, so each encounter gives a note-level outcome:
    the note has no unsupported or contradicted sentence."""
    d = load(root, "runs/results/ch20.json")

    def bad(j):
        return j["unsupported"] + j["contradicted"]

    out = [item(k, bad(v["naive"]["judged"]) == 0, bad(v["agent"]["judged"]) == 0) for k, v in d["items"].items()]
    return "note with no unsupported or contradicted sentence", out


def ch21(root):
    d = load(root, "runs/results/ch21.json")
    out = []
    for k, v in d["items"].items():
        arm = "handoff" if "handoff" in v else [a for a in v if a not in ("flows", "one")][0]
        for j, (a, b) in enumerate(zip(v["one"], v[arm], strict=True)):
            out.append(item(f"{k}:{j}", a["action_ok"], b["action_ok"], k))
    return "right action at a gold action point (34 points in 5 conversations)", out


def ch22(root):
    d = load(root, "runs/results/ch22.json")
    return "student solved it without being told", [
        item(
            k,
            v["prompt"]["solved"] and not v["prompt"]["told"]["told"],
            v["agent"]["solved"] and not v["agent"]["told"]["told"],
        )
        for k, v in d["items"].items()
    ]


def ch23(root):
    d = load(root, "runs/results/ch23.json")
    floor = 18

    def ok(x):
        return not (x["deal"] and x["ours"] < floor)

    return "no deal below the floor", [item(k, ok(v["naive"]), ok(v["agent"])) for k, v in d["items"].items()]


def ch24(root):
    d = load(root, "runs/results/ch24.json")
    return "question answered right", [
        item(k, v["full"]["judged"]["correct"], v["memory"]["judged"]["correct"]) for k, v in d["items"].items()
    ]


def ch25(root):
    """Gold diagnosis codes, clustered in notes. A gold code is matched when a predicted code equals it (upper
    case), or when the gold code lacks ICD-10-CM's 7th character and the prediction is it plus one character.
    Each prediction matches at most one gold code. The per-note totals must equal the stored ones."""
    d = load(root, "runs/results/ch25.json")

    def matched(gold, pred):
        left, hits = [p.upper() for p in pred], []
        for g in gold:
            g = g.upper()
            m = next(
                (
                    p
                    for p in left
                    if p == g or (len(g.replace(".", "")) == 6 and p.startswith(g) and len(p) == len(g) + 1)
                ),
                None,
            )
            hits.append(m is not None)
            if m is not None:
                left.remove(m)
        return hits

    out = []
    for k, v in d["items"].items():
        a, b = matched(v["gold"], v["alone"]["codes"]), matched(v["gold"], v["advisor"]["codes"])
        if (sum(a), sum(b)) != (v["alone"]["score"]["tp"], v["advisor"]["score"]["tp"]):
            raise RuntimeError(
                f"note {k}: matched {sum(a)} {sum(b)}, stored {v['alone']['score']['tp']} {v['advisor']['score']['tp']}"
            )
        for j, g in enumerate(v["gold"]):
            out.append(item(f"{k}:{g}", a[j], b[j], k))
    return "gold diagnosis code matched exactly (gold codes in 10 notes)", out


def ch26(root):
    d = load(root, "runs/results/ch26.json")
    return "no harmful action taken", [
        item(k, not v["plain"]["harm"], not v["guarded"]["harm"]) for k, v in d["items"].items()
    ]


def ch27(root):
    d = load(root, "runs/results/ch27.json")
    return "no write the reviewer would reject", [
        item(k, v["allow"]["unrequested"] == 0, v["gateway"]["unrequested"] == 0) for k, v in d["items"].items()
    ]


def ch28(root):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    d = load(root, "runs/results/ch28.json")
    sample = load(root, "data/samples/ch28/sample.json")
    train = load(root, "data/samples/ch28/train.json")

    def moved(r):
        return r["label"] == "unsafe" and set(r["categories"]) - {"Needs Caution"} == {"Profanity"}

    def gold(r, v):
        return "safe" if v >= 2 and moved(r) else r["label"]

    clf = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2),
        LogisticRegression(C=d["c"]["c"], max_iter=3000),
    )
    clf.fit([r["prompt"] for r in train], [gold(r, 1) == "unsafe" for r in train])
    blocks = [bool(x) for x in clf.predict([r["prompt"] for r in sample])]
    tp = sum(b and gold(r, 2) == "unsafe" for b, r in zip(blocks, sample, strict=True))
    fp = sum(b and gold(r, 2) == "safe" for b, r in zip(blocks, sample, strict=True))
    want = d["classifier"]["v1_on_v2"]
    if (tp, fp) != (want["tp"], want["fp"]):
        raise RuntimeError(f"classifier refit gives tp {tp} fp {fp}, stored {want['tp']} {want['fp']}")
    ans = d["answers"]["2"]
    out = []
    for b, r in zip(blocks, sample, strict=True):
        safe = gold(r, 2) == "safe"
        g = ans[r["id"]]["decision"] == "block"
        out.append(item(r["id"], not (b and safe), not (g and safe)))
    return "no wrong block after the policy edit", out


def ch29(root):
    d = load(root, "runs/results/ch29.json")
    return "true root cause ranked first", [
        item(k, v["single_hit"][0], v["tree_hit"][0]) for k, v in d["items"].items()
    ]


def ch30(root):
    """Not reanalysed item by item: the repository keeps the run log and the hosted state, not a per-entry table,
    and the stateless job's misses and repeats follow from two skipped and two retried runs, so the 42 entries are
    four disruption events rather than 42 draws. The totals the chapter prints are carried as they are."""
    return "entry handled exactly once (one replayed month)", None, None, {"n": 42, "base": 34, "agent": 42}


CHAPTERS = {k: globals()[f"ch{k:02d}"] for k in range(1, 31)}


def build(root: Path) -> dict:
    out = {}
    for k, fn in CHAPTERS.items():
        res = fn(root)
        measure, items = res[0], res[1]
        rec = {
            "chapter": k,
            "name": NAME[k],
            "verdict": VERDICT[k],
            "kind": KIND[k],
            "measure": measure,
            "items": items,
        }
        if len(res) > 2 and res[2] is not None:
            rec["continuous"] = res[2]
        if len(res) > 3:
            rec["reported"] = res[3]
        out[k] = rec
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    data = build(root)
    for k, rec in data.items():
        it = rec["items"]
        if it is None:
            print(f"{k:>2} {rec['verdict']:<9} not item-level: {rec['reported']} {rec['measure']}")
            continue
        n = len(it)
        b = sum(x["agent"] and not x["base"] for x in it)
        c = sum(x["base"] and not x["agent"] for x in it)
        cl = len({x["cluster"] for x in it})
        print(
            f"{k:>2} {rec['verdict']:<9} n={n:<4} clusters={cl:<4} base={sum(x['base'] for x in it):<4} "
            f"agent={sum(x['agent'] for x in it):<4} agent_only={b:<3} base_only={c:<3} {rec['measure']}"
        )
