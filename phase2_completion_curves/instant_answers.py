"""
Early-stopping control: what if the LARGE model stopped part-way and answered by itself?

Give the large model the first 0%, 10%, ... of its own thinking, close the thinking, and prompt
"The correct answer is **(" so it must name a letter at once. This is the same cut and the same prompt that
phase3_uncertainty/probe_answers.py uses for the small model. If handing off to the small model
does no better than this, the handoff is just early stopping.

Usage (from the repository folder; needs an OpenRouter key in OPENAI_API_KEY):
    python3 phase2_completion_curves/instant_answers.py --limit 3   # test
    python3 phase2_completion_curves/instant_answers.py             # all 198, 0-60%, about $1.55
Restartable: finished calls are saved and skipped.

Output: data/completions/instant_<model>.jsonl
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from run_trial import OUT_DIR, TRACES, TRACES_REST, build_prompt

PROBE = "\n</think>\n\nThe correct answer is **("


def ask(prompt, args):
    # Don't request logprobs: OpenRouter then sends the prompt as a chat message, which ruins the test.
    body = {"model": args.model, "prompt": prompt, "max_tokens": 1, "temperature": 0,
            "provider": {"order": [args.provider], "allow_fallbacks": False}}
    req = urllib.request.Request("https://openrouter.ai/api/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                                          "Content-Type": "application/json"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                data = json.loads(r.read())
            if "choices" in data:
                return data
            error = str(data)[:300]
        except urllib.error.HTTPError as e:
            error = f"HTTP {e.code}: {e.read().decode()[:300]}"
            if e.code in (400, 401, 402, 403, 404):
                break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            error = str(e)
        time.sleep(2 ** attempt)
    raise RuntimeError(error)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen/qwen3.5-397b-a17b")
    ap.add_argument("--provider", default="Parasail")
    ap.add_argument("--levels", default="0,10,20,30,40,50,60")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set (needs an OpenRouter key).")

    traces = [json.loads(l) for p in (TRACES, TRACES_REST) for l in open(p)][: args.limit]
    out = OUT_DIR / f"instant_{args.model.split('/')[-1]}.jsonl"
    done = {(r["doc_id"], r["prefill_pct"]) for r in map(json.loads, open(out))} if out.exists() else set()
    jobs = [(t, pct) for t in traces for pct in map(int, args.levels.split(",")) if (t["doc_id"], pct) not in done]
    print(f"{len(jobs)} calls to do -> {out.name}")

    def run(job):
        t, pct = job
        data = ask(build_prompt(t, pct / 100) + PROBE, args)
        choice = data["choices"][0]
        letter = (choice.get("text") or "").strip()
        return {"doc_id": t["doc_id"], "prefill_pct": pct, "target": t["target"], "predicted": f"({letter})",
                "correct": f"({letter})" == t["target"], "is_letter": letter in list("ABCD"),
                "usage": data.get("usage"),
                "provider": data.get("provider"), "model": args.model}

    failed, spent, odd = 0, 0.0, 0
    with ThreadPoolExecutor(args.workers) as pool, open(out, "a") as f:
        for i, fut in enumerate(as_completed([pool.submit(run, j) for j in jobs]), 1):
            try:
                r = fut.result()
            except Exception as e:
                failed += 1
                print(f"FAILED: {e}", flush=True)
                continue
            spent += (r["usage"] or {}).get("cost") or 0
            odd += not r["is_letter"]
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 100 == 0:
                print(f"{i}/{len(jobs)}, ${spent:.2f}", flush=True)
    print(f"Done. {failed} failed, {odd} not a letter, ${spent:.3f} spent")


if __name__ == "__main__":
    main()
