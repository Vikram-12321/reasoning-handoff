"""
Answer surprise: does each stretch of the large model's thinking change what the small
model believes the ANSWER is?

score_traces.py measures surprise about the next word. This script measures it about the
answer. The small model reads the large model's thinking, and at each checkpoint we pause it,
close the thinking, and prompt "The correct answer is **(" to read its probabilities for
A, B, C and D. Then it carries on reading as if we had never asked.

From those probabilities p_t (worked out later, no GPU needed):

  answer surprise  = KL(p_t || p_t-1)     how far the last stretch moved its answer
  confidence       = max p_t, or the entropy of p_t

Checkpoints are every --every tokens (what a live system could do), plus the exact points
where Phase 2 cut the traces, so results can be matched to the completions we already have.

GPU needs are the same as score_traces.py (>= 40 GB for the 9B model). Install:

    pip install torch "transformers==5.27.1" accelerate numpy

Usage (from the repository folder):
    python3 phase3_uncertainty/probe_answers.py --limit 2 --check   # test: 2 traces + self-check
    python3 phase3_uncertainty/probe_answers.py                     # all 198 traces

Output (restartable; finished traces are skipped):
    data/metrics/<model>/answer_probs.jsonl   one row per trace
        probes: [{token, pct, p: [A, B, C, D], letter_mass}, ...]
        pct is the Phase 2 handoff point, or null for a regular checkpoint
        p sums to 1; letter_mass is how much probability the four letters had before that.
        A low letter_mass means the prompt isn't working and p shouldn't be trusted.
"""

import argparse
import copy
import json
import sys
import time

import numpy as np

from score_traces import LEVELS, PROMPT_TEMPLATE, ROOT, TRACES, cut_point

LETTERS = "ABCD"
PROBE = "\n</think>\n\nThe correct answer is **("


def probe_tokens(tok):
    """Token ids of the probe, and of the four letters exactly as they'd be written after it."""
    base = tok(PROBE, add_special_tokens=False)["input_ids"]
    letters = []
    for letter in LETTERS:
        ids = tok(PROBE + letter, add_special_tokens=False)["input_ids"]
        if ids[:-1] != base:
            sys.exit(f"The tokenizer merges '{letter}' into the probe; change PROBE.")
        letters.append(ids[-1])
    return base, letters


def checkpoints(thinking, starts, every):
    """{token count: Phase 2 percentage, or None for a regular checkpoint}"""
    n = len(starts)
    points = {k: None for k in range(0, n, every)}
    for pct in LEVELS:  # same token positions as handoff_points.jsonl
        points[int(np.searchsorted(starts, cut_point(thinking, pct)))] = pct
    return dict(sorted(points.items()))


def letter_probs(logits, letters):
    import torch

    p = torch.softmax(logits.float(), dim=-1)[letters]
    mass = float(p.sum())
    return [float(v) for v in p / p.sum()], mass


def probe_one(model, tok, trace, every, chunk, device, probe, letters):
    """Read one trace, pausing at every checkpoint. Returns (rows, prefix ids, thinking ids)."""
    import torch

    prefix = tok(PROMPT_TEMPLATE.format(user=trace["prompt_messages"][-1]["content"]),
                 add_special_tokens=False)["input_ids"]
    enc = tok(trace["thinking"], add_special_tokens=False, return_offsets_mapping=True)
    think, starts = enc["input_ids"], np.array([o[0] for o in enc["offset_mapping"]])
    ids = torch.tensor([prefix + think], device=device)
    suffix = torch.tensor([probe], device=device)

    rows, past, pos = [], None, 0
    with torch.inference_mode():
        for token, pct in checkpoints(trace["thinking"], starts, every).items():
            end = len(prefix) + token
            while pos < end:
                stop = min(pos + chunk, end)
                past = model(input_ids=ids[:, pos:stop], past_key_values=past, use_cache=True,
                             logits_to_keep=1).past_key_values
                pos = stop
            # Ask on a COPY of the model's memory. This model has recurrent layers, whose
            # memory can't be rolled back, so asking on the original would leave the question in it.
            out = model(input_ids=suffix, past_key_values=copy.deepcopy(past), use_cache=True,
                        logits_to_keep=1)
            p, mass = letter_probs(out.logits[0, -1], letters)
            rows.append({"token": token, "pct": pct, "p": p, "letter_mass": mass})
            del out
    return rows, prefix, think


def self_check(model, rows, prefix, think, device, probe, letters):
    """Re-read from scratch at three checkpoints; pausing must not change the answer."""
    import torch

    worst = 0.0
    for r in (rows[0], rows[len(rows) // 2], rows[-1]):
        ids = torch.tensor([prefix + think[:r["token"]] + probe], device=device)
        with torch.inference_mode():
            p, _ = letter_probs(model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1], letters)
        worst = max(worst, max(abs(a - b) for a, b in zip(p, r["p"])))
    return worst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B", help="Hugging Face model id or local path")
    ap.add_argument("--every", type=int, default=250, help="tokens between regular checkpoints")
    ap.add_argument("--limit", type=int, default=None, help="only the first N traces (for a test)")
    ap.add_argument("--check", action="store_true", help="compare with re-reading from scratch")
    ap.add_argument("--chunk", type=int, default=2048, help="tokens per forward pass (lower if out of memory)")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    paths = (TRACES, TRACES.with_name(TRACES.stem + "_rest.jsonl"))
    traces = [json.loads(l) for path in paths for l in open(path)]
    traces = traces[: args.limit] if args.limit else traces

    out_path = ROOT / "data" / "metrics" / args.model.rstrip("/").split("/")[-1] / "answer_probs.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for row in map(json.loads, open(out_path)):
            if row["every"] != args.every:
                sys.exit(f"{out_path.name} was made with --every {row['every']}; use that, or move the file.")
            done.add(row["doc_id"])
    # With --check, redo the selected traces (without saving them twice) so there is something to compare.
    todo = traces if args.check else [t for t in traces if t["doc_id"] not in done]
    print(f"{len(traces)} traces selected, {len(todo)} to do -> {out_path.relative_to(ROOT)}")
    if not todo:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("Warning: no GPU found. This will be very slow for a 9B model.", file=sys.stderr)
    tok = AutoTokenizer.from_pretrained(args.model)
    probe, letters = probe_tokens(tok)
    cfg = AutoConfig.from_pretrained(args.model)
    cls = AutoModelForImageTextToText if hasattr(cfg, "vision_config") else AutoModelForCausalLM
    model = cls.from_pretrained(args.model, dtype=getattr(torch, args.dtype), device_map=device)
    model.eval()
    print(f"Loaded {type(model).__name__} on {device}")

    began, probes = time.time(), 0
    with open(out_path, "a") as f:
        for i, t in enumerate(todo, 1):
            t0 = time.time()
            rows, prefix, think = probe_one(model, tok, t, args.every, args.chunk, device, probe, letters)
            if t["doc_id"] not in done:
                f.write(json.dumps({"doc_id": t["doc_id"], "every": args.every, "trace_tokens": len(think),
                                    "target": t["target"], "large_correct": t.get("large_correct", True),
                                    "small_model": args.model, "probes": rows}) + "\n")
                f.flush()
            probes += len(rows)
            right = LETTERS.index(t["target"].strip("()"))
            left = (time.time() - began) / i * (len(todo) - i) / 60
            print(f"[{i}/{len(todo)}] doc {t['doc_id']:>3}: {len(rows):>3} probes, P(right answer) "
                  f"{rows[0]['p'][right]:.2f} -> {rows[-1]['p'][right]:.2f}, lowest letter mass "
                  f"{min(r['letter_mass'] for r in rows):.2f}, {time.time() - t0:.0f}s, ~{left:.0f} min left",
                  flush=True)
            if args.check:
                gap = self_check(model, rows, prefix, think, device, probe, letters)
                print(f"    self-check: largest difference {gap:.4f} ({'ok' if gap < 0.05 else 'TOO BIG, stop here'})")
    print(f"Done: {len(todo)} traces, {probes} probes in {(time.time() - began) / 60:.1f} min")


if __name__ == "__main__":
    main()
