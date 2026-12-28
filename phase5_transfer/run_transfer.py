"""
Phase 5: does a large model's unfinished reasoning pass on the METHOD, or just the answer?

The small model gets the large model's notes on problem A, then has to solve problem B, which
needs the same method but has a different answer. Copying A's answer can't help.

Pairs: A is a problem from the MATH dataset, B is its "simple" variant from MATH-Perturb.

What the small model sees before problem B:
    alone       nothing
    question    problem A only
    notes20     problem A + the first 20% of the large model's reasoning on it (also 40, 100)
    before      problem A + the reasoning up to just before A's answer first appears in it
    unrelated   a DIFFERENT problem + the first 40% of the reasoning on that
    own         problem A + the SMALL model's own solution to it, cut before its answer appears
    ownfull     problem A + the small model's whole solution, its answer included
    official    problem A + the dataset's whole human-written solution (these are short, so cutting
                them before the answer often leaves nothing)

The main test is `before` against `question` (is it the notes, or just seeing a similar problem?)
and against `unrelated` (is it the content, or just having notes?).
`own` asks whether the notes need to come from a large model at all.

Fixed before the full run: the main test is before minus question for Llama 3.1 8B, on problems
that weren't in the 28-problem pilot (data/transfer/pilot_ids.json). The second is
whether large-model notes beat the small model's own: before minus own, and notes100 minus ownfull.

Usage (from the repository folder; OpenRouter key in OPENAI_API_KEY):
    python3 phase5_transfer/run_transfer.py --n 30 --budget 1.0
Stops starting new calls once --budget dollars are spent. Restartable.
Output: data/transfer/traces.jsonl, data/transfer/answers.jsonl (grade with grade_transfer.py)
Saved results are gzipped; new rows go to the plain .jsonl and both are read.
"""

import argparse
import gzip
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "transfer"
LARGE = "qwen/qwen3.5-397b-a17b"
SMALL = {"meta-llama/llama-3.1-8b-instruct": {}, "qwen/qwen3.5-9b": {"reasoning": {"enabled": False}}}
CONDITIONS = ["alone", "question", "notes20", "notes40", "notes100", "before", "unrelated", "own", "ownfull", "official"]
FINISH = "\n\nThink step by step, then put your final answer in \\boxed{}."
lock, spent = threading.Lock(), 0.0


def read(path):
    """Rows from a .jsonl file and from its .gz copy, whichever exist."""
    rows = []
    for p, opener in ((path.with_name(path.name + ".gz"), gzip.open), (path, open)):
        if p.exists():
            with opener(p, "rt") as f:
                rows += [json.loads(l) for l in f]
    return rows


def usable(p):
    squash = lambda s: re.sub(r"\s", "", s or "")
    return (p["match"] >= 75 and "[asy]" not in p["original"] + p["variant"] and p["original_answer"]
            and squash(p["original_answer"]) != squash(p["variant_answer"]))


def cut(text, pct):
    if pct >= 100:
        return text
    k = int(len(text) * pct / 100)
    return text[: max(text.rfind(" ", 0, k), text.rfind("\n", 0, k), 1)]


def before_answer(text, answer):
    """The notes up to the first place A's answer is written, whatever it's doing there.

    A short answer such as 3 also turns up by chance, so this often cuts too early. That is the
    safe direction: the answer is never in what the small model sees."""
    def normal(s):
        s = re.sub(r"\\[dt]frac", r"\\frac", s)
        kept = [(c, i) for i, c in enumerate(s) if not c.isspace()]
        return "".join(c for c, _ in kept), [i for _, i in kept]
    raw = re.sub(r"\\[dt]frac", r"\\frac", text)
    flat, where = normal(raw)
    m = re.search(r"(?<![\w.])" + re.escape(normal(answer)[0]) + r"(?![\w])", flat)
    if not m:
        return raw
    k = where[m.start()]
    return raw[: max(raw.rfind("\n", 0, k), 0)]  # drop the whole line it is on


def boxed(text):
    """Contents of the last \\boxed{...}, or None."""
    i = text.rfind("\\boxed{")
    depth = 0
    for k in range(i + 6, len(text)) if i >= 0 else ():
        depth += (text[k] == "{") - (text[k] == "}")
        if depth == 0:
            return text[i + 7:k]
    return None


def prompt(cond, pair, other, traces, own=None):
    if cond == "alone":
        return pair["variant"] + FINISH
    src = other if cond == "unrelated" else pair
    text = "Here is another problem:\n\n" + src["original"]
    if cond in ("before", "own", "ownfull", "official"):
        if cond == "own":  # hide the answer it gave, and the right one too if it differs
            notes = before_answer(before_answer(own, src["original_answer"]), boxed(own) or src["original_answer"])
        elif cond == "before":
            notes = before_answer(traces[src["id"]]["reasoning"], src["original_answer"])
        else:
            notes = own if cond == "ownfull" else src["original_solution"]
        text += "\n\nHere are an expert's rough notes on that problem. They may be unfinished:\n\n<notes>\n" + notes + "\n</notes>"
    elif cond != "question":
        pct = 40 if cond == "unrelated" else int(cond[5:])
        text += "\n\nHere are an expert's rough notes on that problem. They may be unfinished:\n\n<notes>\n"
        text += cut(traces[src["id"]]["reasoning"], pct) + "\n</notes>"
    return text + "\n\nNow solve this problem, which is not the same one:\n\n" + pair["variant"] + FINISH


def call(model, content, max_tokens, budget, extra):
    global spent
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0.6, "top_p": 0.95, "usage": {"include": True}, **extra}
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                                          "Content-Type": "application/json"})
    error = ""
    for attempt in range(5):
        if spent >= budget:
            raise RuntimeError("budget reached")
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                data = json.loads(r.read())
            if data.get("choices"):
                with lock:
                    spent += (data.get("usage") or {}).get("cost") or 0
                c = data["choices"][0]
                return {"text": c["message"].get("content") or "", "reasoning": c["message"].get("reasoning") or "",
                        "finish": c.get("finish_reason"), "provider": data.get("provider"), "usage": data["usage"]}
            error = str(data)[:200]
        except urllib.error.HTTPError as e:
            error = f"HTTP {e.code}: {e.read().decode()[:200]}"
            if e.code in (400, 401, 402, 403, 404):
                break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ConnectionError) as e:
            error = str(e)
        time.sleep(2 ** attempt * 2)
    raise RuntimeError(error)


def run(jobs, work, path, workers):
    failed = []
    def one(job):
        try:
            row = work(job)
            with lock, open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
        except Exception as e:
            failed.append(str(e)[:160])
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, jobs))
    print(f"{path.name}: {len(jobs) - len(failed)} done, {len(failed)} failed {sorted(set(failed))[:3]}, ${spent:.3f} so far")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=30, help="number of problem pairs")
    ap.add_argument("--tries", type=int, default=2)
    ap.add_argument("--small", nargs="+", default=list(SMALL), choices=list(SMALL))
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS)
    ap.add_argument("--budget", type=float, required=True, help="dollars; stop starting calls after this")
    ap.add_argument("--workers", type=int, default=30)
    args = ap.parse_args()
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set.")
    pairs = [p for p in json.loads((OUT / "pairs.json").read_text()) if usable(p)]
    random.Random(0).shuffle(pairs)
    pairs = pairs[: args.n]

    tpath, apath = OUT / "traces.jsonl", OUT / "answers.jsonl"
    have = {t["id"] for t in read(tpath)}
    # Cheapest full-precision-or-fp8 host for the large model; same weights as the GPQA runs.
    extra = {"provider": {"order": ["DeepInfra", "Parasail"], "allow_fallbacks": False}}
    run([p for p in pairs if p["id"] not in have],
        lambda p: {"id": p["id"], "model": LARGE, **call(LARGE, p["original"] + FINISH, 16000, args.budget, extra)},
        tpath, args.workers)

    traces = {t["id"]: t for t in read(tpath) if t["finish"] == "stop" and t["reasoning"]}
    pairs = [p for p in pairs if p["id"] in traces]
    print(f"{len(pairs)} problems with a complete trace")
    # One fresh attempt at A per try, for the `own` condition.
    opath = OUT / "own_solutions.jsonl"
    have = {(o["id"], o["model"], o["try"]) for o in read(opath)}
    run([(p, m, k) for p in pairs for m in args.small for k in range(args.tries)
         if {"own", "ownfull"} & set(args.conditions) and (p["id"], m, k) not in have],
        lambda j: {"id": j[0]["id"], "model": j[1], "try": j[2],
                   **call(j[1], j[0]["original"] + FINISH, 4000, args.budget, SMALL[j[1]])}, opath, args.workers)
    own = {(o["id"], o["model"], o["try"]): o["text"] for o in read(opath)}

    done = {(a["id"], a["model"], a["cond"], a["try"]) for a in read(apath)}
    jobs = [(p, pairs[(i + 1) % len(pairs)], m, c, k) for k in range(args.tries) for i, p in enumerate(pairs)
            for m in args.small for c in args.conditions
            if (p["id"], m, c, k) not in done and (c not in ("own", "ownfull") or (p["id"], m, k) in own)]

    def answer(job):
        p, other, m, c, k = job
        return {"id": p["id"], "model": m, "cond": c, "try": k, "other": other["id"] if c == "unrelated" else None,
                **call(m, prompt(c, p, other, traces, own.get((p["id"], m, k))), 4000, args.budget, SMALL[m])}
    run(jobs, answer, apath, args.workers)


if __name__ == "__main__":
    main()
