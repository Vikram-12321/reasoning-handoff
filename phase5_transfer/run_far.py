"""
The harder transfer test: do the notes still help when the new problem needs the same method
but has a different setup? Pairs come from far_pairs.py; notes on A are the ones already collected.

Conditions (Llama 3.1 8B, all on one host so hosts can't differ between conditions):
    alone, question, before, own, official    as in run_transfer.py
    subject    large-model notes, cut the same way, on a random OTHER problem from the same subject
    twin-question, twin-before    the easy version again (numbers changed), same A problems and host

Fixed before any answers were collected:
    MAIN    before minus question
    SECOND  before minus subject   (is it the method, or just any good worked example nearby?)
    Intervals resample A problems, since one A can have several B problems.

    python3 phase5_transfer/run_far.py --budget 3
"""

import argparse
import json
import random

import run_transfer as R

MODEL = "meta-llama/llama-3.1-8b-instruct"
HOST = {"provider": {"order": ["DeepInfra"], "allow_fallbacks": False}}
CONDS = ["alone", "question", "before", "subject", "own", "official"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--tries", type=int, default=6)
    ap.add_argument("--limit", type=int, help="only the first few pairs, for a quick check")
    ap.add_argument("--workers", type=int, default=150)
    args = ap.parse_args()
    read = lambda name: R.read(R.OUT / name)
    pairs = {p["id"]: p for p in json.loads((R.OUT / "pairs.json").read_text())}
    far = json.loads((R.OUT / "far_pairs.json").read_text())[: args.limit]
    traces = {t["id"]: t for t in read("traces.jsonl") if t["finish"] == "stop" and t["reasoning"]}
    own = {(o["id"], o["try"]): o["text"] for o in read("own_solutions.jsonl") if o["model"] == MODEL}

    jobs = []
    done = {(a["id"], a["cond"], a["try"]) for a in read("far_answers.jsonl")}
    for k in range(args.tries):
        for f in far:
            a = {**pairs[f["a"]], "variant": f["problem"]}
            rivals = sorted(i for i in traces if pairs[i]["type"] == a["type"] and i != a["id"])
            other = random.Random(f"{f['id']}{k}").choice(rivals)
            for c in CONDS:
                if c == "subject":
                    text = R.prompt("before", {**pairs[other], "variant": f["problem"]}, None, traces)
                else:
                    text = R.prompt(c, a, None, traces, own.get((a["id"], k)))
                jobs.append((f["id"], a["id"], c, k, other if c == "subject" else None, text))
        for i in sorted({f["a"] for f in far}):
            for c in ("question", "before"):
                jobs.append((i, i, "twin-" + c, k, None, R.prompt(c, pairs[i], None, traces)))
    jobs = [j for j in jobs if (j[0], j[2], j[3]) not in done]

    def work(j):
        return {"id": j[0], "a": j[1], "cond": j[2], "try": j[3], "other": j[4],
                **R.call(MODEL, j[5], 4000, args.budget, HOST)}
    R.run(jobs, work, R.OUT / "far_answers.jsonl", args.workers)


if __name__ == "__main__":
    main()
