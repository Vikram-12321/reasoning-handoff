"""
Phase 2 trial: completion curves on a small set of GPQA questions.

For each selected question, take the large model's correct thinking trace, cut it
at 0%, 10%, ..., 100%, and let the small model continue from that point. Then
check whether the small model's final answer is correct.

How the hand-off works: we build the raw chat prompt by hand (Qwen chat format),
open the assistant's <think> block, paste in the first X% of the large model's
thinking, and call a plain text-completion endpoint. The small model therefore
"believes" it wrote that thinking itself and simply keeps going.

Usage (from the repository folder):
    python3 phase2_completion_curves/run_trial.py                 # 20 questions, 0..100% step 10
    python3 phase2_completion_curves/run_trial.py --n 5 --levels 0,50,100
    python3 phase2_completion_curves/run_trial.py --samples 3     # 3 tries per point (less noisy)
    python3 phase2_completion_curves/run_trial.py --report        # just print the curve from saved results
    python3 phase2_completion_curves/run_trial.py --find-hard     # all 168 questions at 0%, 3 tries; saves the hard ones
    python3 phase2_completion_curves/run_trial.py --questions hard --samples 3   # full curve on just the hard ones
    python3 phase2_completion_curves/run_trial.py --questions easy --samples 3 --levels 10,20,30,40,50,60,70,80,90
                                                                  # the rest (0% already comes from --find-hard)

Needs OPENAI_API_KEY set to an OpenRouter key (same as run_eval.sh).
The run can be stopped and restarted: finished calls are saved and skipped.
"""

import argparse
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACES = ROOT / "data" / "traces" / "gpqa_diamond_qwen3.5-397b.jsonl"
TRACES_REST = TRACES.with_name(TRACES.stem + "_rest.jsonl")  # made by extract_traces.py --rest
OUT_DIR = ROOT / "data" / "completions"

# Qwen chat format. The trace text stored in Phase 1 starts right after "<think>".
PROMPT_TEMPLATE = "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>"


# ---------------------------------------------------------------- prompt building

def cut_thinking(thinking: str, fraction: float) -> str:
    """First `fraction` of the thinking, cut at a whitespace boundary so we never split a word.

    Cuts are by characters (a tokenizer isn't installed locally); for a trial this is close
    enough, since characters and tokens track each other closely in English/LaTeX text.
    """
    if fraction <= 0:
        return ""
    if fraction >= 1:
        return thinking
    cut = int(len(thinking) * fraction)
    space = thinking.rfind(" ", 0, cut)
    newline = thinking.rfind("\n", 0, cut)
    boundary = max(space, newline)
    return thinking[: boundary if boundary > 0 else cut]


def build_prompt(trace: dict, fraction: float) -> str:
    user = trace["prompt_messages"][-1]["content"]
    return PROMPT_TEMPLATE.format(user=user) + cut_thinking(trace["thinking"], fraction)


# ---------------------------------------------------------------- grading

LETTER_PATTERNS = [
    re.compile(r"\(([A-D])\)"),                                   # "(C)" — same rule lm_eval used for the large model
    re.compile(r"answer\s*(?:is|:)\s*\**\s*\(?([A-D])\b", re.I),  # "Answer: C", "the answer is **C"
]


def grade(generated: str, finish_reason: str):
    """Return (predicted_letter or None, finished: bool).

    OpenRouter providers split the model's thinking off into a separate `reasoning` field,
    so `generated` is usually just the final answer. If a raw "</think>" does appear, only
    the text after it counts. If the model hit the token limit, the attempt counts as wrong.
    """
    if finish_reason == "length":
        return None, False
    answer = generated.split("</think>", 1)[1] if "</think>" in generated else generated
    for pat in LETTER_PATTERNS:
        found = pat.findall(answer)
        if found:
            return f"({found[-1].upper()})", True
    return None, True


# ---------------------------------------------------------------- API

def complete(prompt: str, args) -> dict:
    body = {
        "model": args.model,
        "prompt": prompt,
        "max_tokens": args.max_tokens,
        "temperature": 0.6, "top_p": 0.95, "top_k": 20,  # same settings as the large-model run
        "stop": ["<|im_end|>"],
        "include_reasoning": True,  # return the small model's own thinking so we can inspect the hand-off
    }
    if args.provider:
        body["provider"] = {"order": [args.provider], "allow_fallbacks": False}
    req = urllib.request.Request(
        args.base_url.rstrip("/") + "/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                 "Content-Type": "application/json"},
    )
    last_err = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=args.timeout) as r:
                data = json.loads(r.read())
            if "choices" not in data:
                raise RuntimeError(f"unexpected response: {str(data)[:300]}")
            choice = data["choices"][0]
            return {"text": choice.get("text") or "",
                    "reasoning": choice.get("reasoning") or "",
                    "finish_reason": choice.get("finish_reason"),
                    "usage": data.get("usage"),
                    "provider": data.get("provider")}
        except (urllib.error.URLError, TimeoutError, RuntimeError, json.JSONDecodeError) as e:
            last_err = e
            if isinstance(e, urllib.error.HTTPError) and e.code in (400, 401, 402, 403, 404):
                raise RuntimeError(f"HTTP {e.code}: {e.read().decode()[:300]}") from e
            time.sleep(2 ** attempt * 3)
    raise RuntimeError(f"gave up after retries: {last_err}")


# ---------------------------------------------------------------- run + report

def select_traces(which: str, n: int, seed: int, hard_file: Path):
    traces = [json.loads(l) for l in open(TRACES_REST if which == "rest" else TRACES)]
    if which in ("all", "rest"):
        return traces
    if which in ("hard", "easy"):
        if not hard_file.exists():
            sys.exit(f"{hard_file} not found — run with --find-hard first.")
        hard = set(json.loads(hard_file.read_text())["doc_ids"])
        return [t for t in traces if (t["doc_id"] in hard) == (which == "hard")]
    rng = random.Random(seed)
    return sorted(rng.sample(traces, min(n, len(traces))), key=lambda t: t["doc_id"])


def write_hard_list(screen_out: Path, hard_file: Path, max_correct: int):
    """From a 0%-only screening run, list the questions the small model usually gets wrong alone."""
    per_q = defaultdict(list)
    for r in load_done(screen_out).values():
        if r["prefill_pct"] == 0:
            per_q[r["doc_id"]].append(r["correct"])
    hard = sorted(d for d, v in per_q.items() if sum(v) <= max_correct)
    hard_file.write_text(json.dumps({
        "rule": f"small model correct in at most {max_correct} of its tries with no help (0% prefill)",
        "screened_questions": len(per_q),
        "doc_ids": hard,
    }, indent=2))
    print(f"\nHard questions: {len(hard)} of {len(per_q)} screened -> {hard_file}")
    print(f"Next: python3 phase2_completion_curves/run_trial.py --questions hard --samples 3")


def load_done(path: Path):
    done = {}
    if path.exists():
        for line in open(path):
            r = json.loads(line)
            done[(r["doc_id"], r["prefill_pct"], r["sample"])] = r
    return done


def report(path: Path):
    rows = list(load_done(path).values())
    if not rows:
        print(f"No results yet in {path}")
        return
    by_level = defaultdict(list)
    for r in rows:
        by_level[r["prefill_pct"]].append(r["correct"])
    questions = len({r["doc_id"] for r in rows})
    print(f"\nCompletion curve — {rows[0]['small_model']} continuing {rows[0]['large_model']}")
    print(f"{questions} questions, results in {path.relative_to(ROOT)}\n")
    print("  prefill   accuracy   (correct/tries)")
    for pct in sorted(by_level):
        v = by_level[pct]
        acc = sum(v) / len(v)
        bar = "█" * round(acc * 30)
        print(f"  {pct:>5}%   {acc:6.1%}  {bar:<30} ({sum(v)}/{len(v)})")
    unfinished = sum(1 for r in rows if not r["finished_thinking"])
    if unfinished:
        print(f"\n  Note: {unfinished} attempts hit the token limit before answering (counted as wrong).")
    no_letter = sum(1 for r in rows if r["finished_thinking"] and r["predicted"] is None)
    if no_letter:
        print(f"  Note: {no_letter} attempts finished but no answer letter could be found (counted as wrong).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--find-hard", action="store_true",
                    help="screen ALL questions at 0%% only and save the ones the small model fails alone")
    ap.add_argument("--questions", choices=["random", "all", "hard", "easy", "rest"], default="random",
                    help="random: --n random questions; all: all 168; hard: the list made by --find-hard; "
                         "easy: every question not on that list; "
                         "rest: the ones the large model was marked wrong on")
    ap.add_argument("--hard_max_correct", type=int, default=2,
                    help="with --find-hard: 'hard' means at most this many correct out of --samples")
    ap.add_argument("--n", type=int, default=20, help="number of questions (default 20)")
    ap.add_argument("--levels", default="0,10,20,30,40,50,60,70,80,90,100", help="prefill percentages")
    ap.add_argument("--samples", type=int, default=None,
                    help="tries per question per level (default 3 with --find-hard, else 1)")
    ap.add_argument("--seed", type=int, default=0, help="which questions get picked")
    ap.add_argument("--model", default="qwen/qwen3.5-9b")
    # Pinned so every call runs on the same serving setup (the test run got two different providers).
    # Parasail also returns token probabilities, which Phase 3 will need. Use --provider "" to unpin.
    ap.add_argument("--provider", default="Parasail", help="OpenRouter provider to pin")
    ap.add_argument("--base_url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--max_tokens", type=int, default=32768,
                    help="max tokens the small model may write (thinking + answer)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--report", action="store_true", help="only print the curve from saved results")
    args = ap.parse_args()

    name = args.model.split("/")[-1]
    hard_file = OUT_DIR / f"hard_questions_{name}.json"
    if args.find_hard:
        args.questions, args.levels = "all", "0"
        args.samples = args.samples or 3
        if args.samples <= args.hard_max_correct:
            sys.exit("--samples must be larger than --hard_max_correct, or every question counts as hard.")
        default_out = OUT_DIR / f"screen_{name}.jsonl"
    elif args.questions == "random":
        default_out = OUT_DIR / f"trial_{name}.jsonl"
    else:
        default_out = OUT_DIR / f"curve_{args.questions}_{name}.jsonl"
    args.samples = args.samples or 1
    out = args.out or default_out
    if args.report:
        report(out)
        return
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set (needs an OpenRouter key).")

    levels = [int(x) for x in args.levels.split(",")]
    traces = select_traces(args.questions, args.n, args.seed, hard_file)
    done = load_done(out)
    jobs = [(t, pct, s) for t in traces for pct in levels for s in range(args.samples)
            if (t["doc_id"], pct, s) not in done]
    print(f"{len(traces)} questions x {len(levels)} levels x {args.samples} samples "
          f"= {len(traces) * len(levels) * args.samples} calls ({len(jobs)} still to do)")
    print(f"Questions (doc_id): {[t['doc_id'] for t in traces]}")

    out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def run(job):
        t, pct, s = job
        prefix = cut_thinking(t["thinking"], pct / 100)
        resp = complete(build_prompt(t, pct / 100), args)
        predicted, finished = grade(resp["text"], resp["finish_reason"])
        return {
            "doc_id": t["doc_id"], "domain": t["domain"], "prefill_pct": pct, "sample": s,
            "prefill_chars": len(prefix), "trace_chars": len(t["thinking"]),
            "target": t["target"], "predicted": predicted, "correct": predicted == t["target"],
            "finished_thinking": finished, "finish_reason": resp["finish_reason"],
            "usage": resp["usage"], "provider": resp["provider"],
            "small_model": args.model, "large_model": t["large_model"],
            "reasoning": resp["reasoning"],
            "generated": resp["text"],
        }

    failures = 0
    with ThreadPoolExecutor(args.workers) as pool, open(out, "a") as f:
        futures = {pool.submit(run, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            t, pct, s = futures[fut]
            try:
                r = fut.result()
            except Exception as e:
                failures += 1
                print(f"[{i}/{len(jobs)}] doc {t['doc_id']} @ {pct}%: FAILED — {e}")
                continue
            with lock:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
            mark = "✓" if r["correct"] else "✗"
            print(f"[{i}/{len(jobs)}] doc {r['doc_id']:>3} @ {pct:>3}%: {mark} "
                  f"predicted {r['predicted']} (target {r['target']})")

    if failures:
        print(f"\n{failures} calls failed; re-run the same command to retry just those.")
    report(out)
    if args.find_hard:
        if failures:
            print("Not writing the hard-question list until every call has succeeded.")
        else:
            write_hard_list(out, hard_file, args.hard_max_correct)


if __name__ == "__main__":
    main()
