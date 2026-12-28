"""
Pairs for the harder transfer test: same method, different setup.

A is a problem the large model already wrote notes on. B is a real MATH problem (human-written
answer) from the same subject that needs the same key method but isn't a reworded A.

1. Shortlist 24 candidates per A by how alike the written SOLUTIONS are, dropping any whose
   problem text is nearly the same as A's.
2. A model picks up to four that share A's key method and look different on the surface.
3. A second, different model judges each pick on its own, mixed with random same-subject decoys
   so we can see how often it says yes when it shouldn't. Only picks it accepts are kept.

No small-model result is used anywhere here.

    python phase5_transfer/far_pairs.py path/to/math.parquet
The parquet needs problem, level, type and solution columns (all 12,500 MATH problems). Needs pyarrow and numpy.
"""

import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq

import run_transfer as R

PICKER, CHECKER = "deepseek/deepseek-v4-flash", "qwen/qwen3.5-35b-a3b"
OUT = R.OUT / "far_pairs.json"

PICK = """Problem A and its solution:

{a}

Below are numbered candidate problems with solutions. Choose up to FOUR that satisfy BOTH:
1. SAME METHOD: the key idea that cracks A (the specific technique, not just the topic) is also the key idea that cracks the candidate, so someone who had just learned A's solution would know how to start.
2. DIFFERENT SETUP: it isn't A reworded or A with changed numbers. The objects, story or form of the question clearly differ, and the steps must be adapted, not copied.

Be strict. Choosing none is fine. List the best first.

{c}

Reply with JSON only: {{"picks": [{{"n": <number>, "method": "<shared technique in a few words>"}}]}}"""

CHECK = """Here are two maths problems with solutions.

FIRST
{a}

SECOND
{b}

Answer two questions, strictly.
method: does the SAME specific key technique (not just the same topic) crack both? "yes" or "no"
twin: is the second just the first reworded or with changed numbers, so the steps could be copied line by line? "yes" or "no"

Reply with JSON only: {{"method": "yes|no", "twin": "yes|no"}}"""


def words(s):
    return re.findall(r"\\?[a-z]+|\^|_|[+=<>|/-]", re.sub(r"\d+", " ", s.lower()))


def vectors(texts):
    docs = [Counter(w := words(t)) + Counter(zip(w, w[1:])) for t in texts]
    df = Counter(k for d in docs for k in d)
    vocab = {k: i for i, k in enumerate(k for k, n in df.items() if n > 1)}
    m = np.zeros((len(docs), len(vocab)), np.float32)
    for r, d in enumerate(docs):
        for k, n in d.items():
            if k in vocab:
                m[r, vocab[k]] = (1 + np.log(n)) * np.log(len(docs) / df[k])
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


def ask(model, text, extra):
    try:
        out = R.call(model, text, 16000, 1.5, extra)["text"]
    except RuntimeError as e:
        print("call failed:", str(e)[:120])
        return None
    found = re.search(r"\{.*\}", out, re.S)
    try:
        return json.loads(re.sub(r'\\(?!["\\/])', r"\\\\", found.group(0)))
    except (AttributeError, json.JSONDecodeError):
        return None


def main():
    pairs = {p["id"]: p for p in json.loads((R.OUT / "pairs.json").read_text())}
    traces = R.read(R.OUT / "traces.jsonl")
    As = [pairs[t["id"]] for t in traces if t["finish"] == "stop" and t["reasoning"]]
    originals = {re.sub(r"\s", "", p["original"]) for p in pairs.values()}
    table = [{**r, "unique_id": f"math{k}", "subject": r["type"], "answer": R.boxed(r["solution"].replace("\\fbox", "\\boxed"))}
             for k, r in enumerate(pq.read_table(sys.argv[1]).to_pylist())]
    math = [r for r in table
            if int(re.sub(r"\D", "", str(r["level"])) or 0) >= 3 and "[asy]" not in r["problem"] + r["solution"]
            and r["answer"] and re.sub(r"\s", "", r["problem"]) not in originals]
    show = lambda p, s: f"Problem: {p}\nSolution: {s[:1500]}"

    jobs = []
    for subject in sorted({a["type"] for a in As}):
        a_s, b_s = [a for a in As if a["type"] == subject], [r for r in math if r["subject"] == subject]
        sol = vectors([a["original_solution"] for a in a_s] + [r["solution"] for r in b_s])
        prob = vectors([a["original"] for a in a_s] + [r["problem"] for r in b_s])
        n = len(a_s)
        sims, looks = sol[:n] @ sol[n:].T, prob[:n] @ prob[n:].T
        for i, a in enumerate(a_s):
            order = [j for j in np.argsort(-sims[i]) if looks[i, j] < 0.6 and b_s[j]["answer"] != a["original_answer"]]
            jobs.append((a, [b_s[j] for j in order[:24]], b_s, {b_s[j]["unique_id"]: float(looks[i, j]) for j in order[:24]}))
        print(f"{subject}: {n} A problems, {len(b_s)} candidates")

    def pick(job):
        a, cand, _, _ = job
        listing = "\n\n".join(f"[{k + 1}] {show(c['problem'], c['solution'][:700])}" for k, c in enumerate(cand))
        got = ask(PICKER, PICK.format(a=show(a["original"], a["original_solution"]), c=listing), {"reasoning": {"effort": "low"}})
        try:
            return [(cand[int(p["n"]) - 1], p.get("method", "")) for p in got["picks"][:4] if 1 <= int(p["n"]) <= len(cand)]
        except (TypeError, KeyError, ValueError):
            return None

    with ThreadPoolExecutor(120) as pool:
        picks = list(pool.map(pick, jobs))
        again = [i for i, p in enumerate(picks) if p is None]
        for i, p in zip(again, pool.map(pick, [jobs[i] for i in again])):
            picks[i] = p
    print(f"picker: {sum(p is None for p in picks)} unreadable, {sum(len(p or []) for p in picks)} picks, ${R.spent:.2f}")

    rng, used, todo = random.Random(0), set(), []
    for rank in range(4):  # every A gets its first choice before anyone gets a second
        for (a, _, _, looks), p in zip(jobs, picks):
            if p and len(p) > rank and p[rank][0]["unique_id"] not in used:
                b, method = p[rank]
                used.add(b["unique_id"])
                todo.append((a, b, method, looks[b["unique_id"]]))
    decoys = [(a, rng.choice(pool_), "decoy", 0.0) for a, _, pool_, _ in rng.sample(jobs, 80)]

    def check(t):
        return ask(CHECKER, CHECK.format(a=show(t[0]["original"], t[0]["original_solution"]), b=show(t[1]["problem"], t[1]["solution"])),
                   {"reasoning": {"enabled": False}})
    with ThreadPoolExecutor(60) as pool:
        marks = list(pool.map(check, todo + decoys))
    ok = lambda m: bool(m) and m.get("method") == "yes" and m.get("twin") == "no"
    real, fake = marks[:len(todo)], marks[len(todo):]
    print(f"checker: accepts {np.mean([ok(m) for m in real]):.0%} of {len(real)} picks, {np.mean([ok(m) for m in fake]):.0%} of {len(fake)} decoys; "
          f"calls {np.mean([bool(m) and m.get('twin') == 'yes' for m in real]):.0%} of picks twins, ${R.spent:.2f}")
    rows = [{"id": f"{a['id']}>{b['unique_id']}", "a": a["id"], "type": a["type"], "level": b["level"], "method": method, "look": round(look, 3),
             "problem": b["problem"], "answer": b["answer"], "solution": b["solution"]}
            for (a, b, method, look), m in zip(todo, real) if ok(m)]
    OUT.write_text(json.dumps(rows, indent=1))
    print(f"kept {len(rows)} pairs over {len({r['a'] for r in rows})} A problems", Counter(r["type"] for r in rows))


if __name__ == "__main__":
    main()
