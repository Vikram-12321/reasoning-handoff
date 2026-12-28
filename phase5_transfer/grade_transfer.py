"""
Grade run_transfer.py's output. Needs Python 3.10+ and: pip install numpy "math-verify[antlr4_13_2]"
    python phase5_transfer/grade_transfer.py
"""

import json
import re
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from math_verify import parse, verify

from run_transfer import read

OUT = Path(__file__).resolve().parents[1] / "data" / "transfer"
CONDITIONS = ["alone", "question", "before", "notes20", "notes40", "notes100", "unrelated", "own", "ownfull", "official"]
COMPARE = [  # the first three were fixed before the full run; the rest are for context
    ("MAIN: do the notes help?", "before", "question"),
    ("SECOND: large vs own, answer cut", "before", "own"),
    ("SECOND: large vs own, whole", "notes100", "ownfull"),
    ("right notes vs unrelated notes", "before", "unrelated"),
    ("seeing problem A at all", "question", "alone"),
    ("own notes, answer cut", "own", "question"),
    ("own notes, whole", "ownfull", "question"),
    ("official solution", "official", "question"),
    ("large, whole vs official", "notes100", "official"),
]


def same(gold, text):
    if "\\boxed" not in text:
        return False
    last = text[text.rfind("\\boxed"):]
    gold = str(gold)
    if re.sub(r"\s", "", last).startswith("\\boxed{" + re.sub(r"\s", "", gold) + "}"):
        return True
    return bool(verify(parse(f"\\boxed{{{gold}}}"), parse(last)))


def grade(job):
    right, wrong, text = job
    return same(right, text), same(wrong, text)


def main():
    pairs = {p["id"]: p for p in json.loads((OUT / "pairs.json").read_text())}
    traces = read(OUT / "traces.jsonl")
    rows = read(OUT / "answers.jsonl")
    n = [t["usage"]["completion_tokens"] for t in traces]
    print(f"Large model on A: {len(traces)} traces, {np.mean([same(pairs[t['id']]['original_answer'], t['text']) for t in traces]):.0%} right, "
          f"{np.mean(n):.0f} tokens (median {np.median(n):.0f}), {sum(t['finish'] != 'stop' for t in traces)} unfinished, "
          f"${sum(t['usage'].get('cost') or 0 for t in traces):.3f}")
    cells, copied = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    with Pool() as pool:  # about 13,000 answers in the full run
        marks = pool.map(grade, [(pairs[r["id"]]["variant_answer"], pairs[r["id"]]["original_answer"], r["text"]) for r in rows], 50)
    for r, (right, copy) in zip(rows, marks):
        cells[r["model"], r["cond"]][r["id"]].append(right)
        copied[r["model"], r["cond"]].append(copy)
    pilot = set(json.loads((OUT / "pilot_ids.json").read_text()))
    for model in sorted({m for m, _ in cells}):
        cost = [r["usage"].get("cost") or 0 for r in rows if r["model"] == model]
        cutoff = np.mean([r["finish"] == "length" for r in rows if r["model"] == model])
        print(f"\n{model}: {len(cost)} answers, ${sum(cost):.3f}, {cutoff:.0%} ran out of space")
        for name, keep in [("NEW PROBLEMS (the locked test)", lambda i: i not in pilot), ("pilot problems", lambda i: i in pilot)]:
            score = {c: {i: np.mean(v) for i, v in cells[model, c].items() if keep(i)} for c in CONDITIONS}
            if not score["question"]:
                continue
            print(f"  {name}")
            for c in CONDITIONS:
                if score[c]:
                    tries = sum(len(v) for i, v in cells[model, c].items() if keep(i))
                    print(f"    {c:<10} {np.mean(list(score[c].values())):>6.1%} right   {len(score[c])} problems, {tries} tries   "
                          f"gave A's answer {np.mean(copied[model, c]):.0%}")
            for label, x, y in COMPARE:
                ids = [i for i in score[x] if i in score[y]]
                if ids:
                    d = np.array([score[x][i] - score[y][i] for i in ids])
                    boot = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1)
                    print(f"    {label:<34} {x} - {y}: {100 * d.mean():+5.1f} "
                          f"[{100 * np.quantile(boot, .025):+.1f}, {100 * np.quantile(boot, .975):+.1f}]")


if __name__ == "__main__":
    main()
