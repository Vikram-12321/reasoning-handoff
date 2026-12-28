"""
Grade run_far.py's output. Same requirements as grade_transfer.py.
Each number averages tries within a problem first; intervals resample A problems.
"""

import json
import re
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

import run_transfer as R
from grade_transfer import same

CONDS = ["alone", "question", "before", "subject", "own", "official", "twin-question", "twin-before"]
COMPARE = [("MAIN: do the notes help?", "before", "question"), ("SECOND: right method vs same subject", "before", "subject"),
           ("large vs own notes", "before", "own"), ("vs no help at all", "before", "alone"),
           ("same-subject notes", "subject", "question"), ("official solution", "official", "question"),
           ("near-twins, same A's and host", "twin-before", "twin-question")]


def grade(job):
    return same(*job)


def main():
    pairs = {p["id"]: p for p in json.loads((R.OUT / "pairs.json").read_text())}
    far = {f["id"]: f for f in json.loads((R.OUT / "far_pairs.json").read_text())}
    traces = {t["id"]: t for t in R.read(R.OUT / "traces.jsonl")}
    rows = R.read(R.OUT / "far_answers.jsonl")
    gold = lambda r: pairs[r["a"]]["variant_answer"] if r["cond"].startswith("twin") else far[r["id"]]["answer"]
    with Pool() as pool:
        marks = pool.map(grade, [(gold(r), r["text"]) for r in rows], 50)
    print(f"{len(rows)} answers, ${sum(r['usage'].get('cost') or 0 for r in rows):.2f}, hosts {sorted({r['provider'] for r in rows})}")

    def table(keep):
        s = defaultdict(lambda: defaultdict(list))
        for r, m in zip(rows, marks):
            if keep(r):
                s[r["cond"]][r["id"]].append(m)
        return {c: {i: np.mean(v) for i, v in d.items()} for c, d in s.items()}

    owner = {**{f: far[f]["a"] for f in far}, **{p: p for p in pairs}}

    def compare(s, label, x, y):
        by = defaultdict(list)
        for i in s.get(x, {}):
            if i in s.get(y, {}):
                by[owner[i]].append(s[x][i] - s[y][i])
        if len(by) < 5:
            return print(f"  {label}: too few")
        tot, n = np.array([sum(v) for v in by.values()]), np.array([len(v) for v in by.values()])
        pick = np.random.default_rng(0).integers(0, len(n), (10000, len(n)))
        q = np.quantile(tot[pick].sum(1) / n[pick].sum(1), [.025, .975])
        print(f"  {label:<38}{x} - {y}: {100 * tot.sum() / n.sum():+5.1f} [{100 * q[0]:+.1f}, {100 * q[1]:+.1f}]  ({n.sum()} problems, {len(n)} A's)")

    s = table(lambda r: True)
    for c in CONDS:
        z = [r for r in rows if r["cond"] == c]
        print(f"  {c:<14}{np.mean(list(s[c].values())):>6.1%}  {len(s[c])} problems, {len(z)} tries, "
              f"{np.mean([r['finish'] == 'length' for r in z]):.0%} ran out of space")
    for row in COMPARE:
        compare(s, *row)

    print("\nChecks")
    flat = lambda t: re.sub(r"\s", "", re.sub(r"\\[dt]frac", r"\\frac", t))
    leak = {i for i, f in far.items() if re.search(r"(?<![\w.])" + re.escape(flat(f["answer"])) + r"(?!\w)",
            flat(R.before_answer(traces[f["a"]]["reasoning"], pairs[f["a"]]["original_answer"])))}
    print(f"  B's answer appears in the notes on A for {len(leak)} problems")
    far_only = lambda r: not r["cond"].startswith("twin")
    look = np.median([f["look"] for f in far.values()])
    pilot = set(json.loads((R.OUT / "pilot_ids.json").read_text()))
    for label, keep in [("without those", lambda r: r["id"] not in leak), ("finished answers only", lambda r: r["finish"] == "stop"),
                        ("wording less alike (half)", lambda r: far[r["id"]]["look"] <= look),
                        ("wording more alike (half)", lambda r: far[r["id"]]["look"] > look),
                        ("A not in the pilot", lambda r: r["a"] not in pilot)]:
        t = table(lambda r: far_only(r) and keep(r))
        compare(t, label, "before", "question")
        compare(t, label, "before", "subject")
    # Where there is room to help: split on `alone`, which neither side of the comparison uses.
    for label, lo, hi in [("hard for it alone (<1/3 right)", -1, .33), ("middling", .33, .84), ("easy (5+/6 right)", .84 - .01, 2)]:
        t = table(lambda r: far_only(r) and lo < s["alone"].get(r["id"], -9) <= hi)
        compare(t, label, "before", "question")


if __name__ == "__main__":
    main()
