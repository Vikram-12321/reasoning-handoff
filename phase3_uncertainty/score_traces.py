"""
Phase 3: how surprised is the small model by the big model's thinking, word by word?

For every big-model trace, the small model reads the question and the big model's full
thinking in one go (no generation). At each token of the thinking we record:

  surprise  = -log P(actual next token)   (low = "I'd have written that too")
  entropy   = uncertainty of the small model's whole next-token guess (low = confident)

From those we build, for every handoff point used in Phase 2 (0%, 10%, ... 100%),
the average surprise over the next stretch of thinking. Phase 4 then checks whether
low surprise lines up with the handoff points that actually worked.

Runs on a GPU with the open-weights small model (OpenRouter can't return these numbers).
A 9B model needs one GPU with >= 40 GB of memory (A100 40/80GB, L40S, H100). Install:

    pip install torch transformers accelerate numpy

Usage (from the repository folder):
    python3 phase3_uncertainty/score_traces.py --limit 2          # quick check on 2 traces
    python3 phase3_uncertainty/score_traces.py                    # all 168 traces
    python3 phase3_uncertainty/score_traces.py --questions hard   # just the Phase 2 hard set

Outputs (restartable — finished traces are skipped):
    data/metrics/<model>/tokens/<doc_id>.npz   per-token surprise, entropy, char offsets
    data/metrics/<model>/handoff_points.jsonl  one row per (question, handoff %) for Phase 4
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRACES = ROOT / "data" / "traces" / "gpqa_diamond_qwen3.5-397b.jsonl"
HARD_FILE = ROOT / "data" / "completions" / "hard_questions_qwen3.5-9b.json"

# Same prompt the small model saw in Phase 2 (see phase2_completion_curves/run_trial.py).
PROMPT_TEMPLATE = "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>"
LEVELS = list(range(0, 101, 10))


def cut_point(thinking: str, pct: int) -> int:
    """Character position where Phase 2 cut the trace (same rule as run_trial.cut_thinking)."""
    if pct <= 0:
        return 0
    if pct >= 100:
        return len(thinking)
    cut = int(len(thinking) * pct / 100)
    boundary = max(thinking.rfind(" ", 0, cut), thinking.rfind("\n", 0, cut))
    return boundary if boundary > 0 else cut


def score_one(model, tok, trace, chunk: int, device):
    """Return per-thinking-token arrays: token ids, char start/end, surprise, entropy (nats)."""
    import torch

    prefix = PROMPT_TEMPLATE.format(user=trace["prompt_messages"][-1]["content"])
    thinking = trace["thinking"]
    prefix_ids = tok(prefix, add_special_tokens=False)["input_ids"]
    enc = tok(thinking, add_special_tokens=False, return_offsets_mapping=True)
    think_ids, offsets = enc["input_ids"], enc["offset_mapping"]
    ids = torch.tensor([prefix_ids + think_ids], device=device)
    n_prefix, n_total = len(prefix_ids), len(prefix_ids) + len(think_ids)

    surprise = np.zeros(len(think_ids), dtype=np.float32)
    entropy = np.zeros(len(think_ids), dtype=np.float32)
    past = None
    with torch.inference_mode():
        # Feed the sequence in chunks, reusing the model's memory of earlier chunks, so long
        # traces (up to ~30k tokens) never need the full logits table in memory at once.
        for start in range(0, n_total, chunk):
            end = min(start + chunk, n_total)
            out = model(input_ids=ids[:, start:end], past_key_values=past, use_cache=True)
            past = out.past_key_values
            # Position p predicts token p+1. Keep only predictions of thinking tokens.
            p0, p1 = max(start, n_prefix - 1), min(end, n_total - 1)
            if p1 > p0:
                logp = torch.log_softmax(out.logits[0, p0 - start:p1 - start].float(), dim=-1)
                targets = ids[0, p0 + 1:p1 + 1]
                j0, j1 = p0 + 1 - n_prefix, p1 + 1 - n_prefix
                surprise[j0:j1] = (-logp.gather(1, targets[:, None])[:, 0]).cpu().numpy()
                entropy[j0:j1] = (-(logp.exp() * logp).sum(-1)).cpu().numpy()
                del logp
            del out
    starts = np.array([o[0] for o in offsets], dtype=np.int32)
    ends = np.array([o[1] for o in offsets], dtype=np.int32)
    return np.array(think_ids, dtype=np.int32), starts, ends, surprise, entropy


def handoff_rows(trace, starts, surprise, entropy, window: int):
    """One row per Phase 2 handoff level: the small model's surprise just after that cut."""
    rows = []
    n = len(surprise)
    for pct in LEVELS:
        cut = cut_point(trace["thinking"], pct)
        k = int(np.searchsorted(starts, cut))  # first thinking token at/after the cut
        nxt = slice(k, min(k + window, n))
        rest = slice(k, n)
        seen = slice(0, k)
        mean = lambda a, s: float(a[s].mean()) if a[s].size else None
        rows.append({
            "doc_id": trace["doc_id"], "prefill_pct": pct, "cut_token": k, "trace_tokens": n,
            # The README's "perplexity on the big model's tokens": exp(mean surprise).
            f"ppl_next{window}": math.exp(mean(surprise, nxt)) if k < n else None,
            "ppl_rest": math.exp(mean(surprise, rest)) if k < n else None,
            f"entropy_next{window}": mean(entropy, nxt),
            "ppl_seen": math.exp(mean(surprise, seen)) if k > 0 else None,
        })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B", help="Hugging Face model id or local path")
    ap.add_argument("--questions", choices=["all", "hard", "rest"], default="all",
                    help="rest: the questions the large model was marked wrong on")
    ap.add_argument("--limit", type=int, default=None, help="only the first N traces (for a test)")
    ap.add_argument("--chunk", type=int, default=2048, help="tokens per forward pass (lower if out of memory)")
    ap.add_argument("--window", type=int, default=256, help="tokens after each cut to average over")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    path = TRACES.with_name(TRACES.stem + "_rest.jsonl") if args.questions == "rest" else TRACES
    traces = [json.loads(l) for l in open(path)]
    if args.questions == "hard":
        hard = set(json.loads(HARD_FILE.read_text())["doc_ids"])
        traces = [t for t in traces if t["doc_id"] in hard]
    traces = traces[: args.limit] if args.limit else traces

    out_dir = ROOT / "data" / "metrics" / args.model.split("/")[-1]
    tok_dir = out_dir / "tokens"
    tok_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "handoff_points.jsonl"
    done = set()
    if summary_path.exists():
        done = {json.loads(l)["doc_id"] for l in open(summary_path)}

    todo = [t for t in traces if t["doc_id"] not in done]
    print(f"{len(traces)} traces selected, {len(todo)} still to score -> {out_dir.relative_to(ROOT)}")
    if not todo:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("Warning: no GPU found — this will be very slow for a 9B model.", file=sys.stderr)
    tok = AutoTokenizer.from_pretrained(args.model)
    if not tok.is_fast:
        sys.exit("Need a fast tokenizer (for character offsets).")
    # Qwen3.5 checkpoints are image+text models. Loading them as text-only (AutoModelForCausalLM)
    # doesn't match the checkpoint's weight names, so load the full model and feed it text only.
    cfg = AutoConfig.from_pretrained(args.model)
    cls = AutoModelForImageTextToText if hasattr(cfg, "vision_config") else AutoModelForCausalLM
    model = cls.from_pretrained(args.model, dtype=getattr(torch, args.dtype), device_map=device)
    model.eval()
    print(f"Loaded {type(model).__name__} on {device}")

    with open(summary_path, "a") as f:
        for i, t in enumerate(todo, 1):
            t0 = time.time()
            ids, starts, ends, surprise, entropy = score_one(model, tok, t, args.chunk, device)
            # A working 9B model averages roughly 0.3-1.5 on this text; an untrained or wrongly
            # loaded one sits near log(vocab size) ~ 12. Stop rather than save garbage.
            if surprise.mean() > 5:
                sys.exit(f"doc {t['doc_id']}: mean surprise {surprise.mean():.1f} is far too high — "
                         "the model weights probably did not load correctly. Nothing saved for it.")
            np.savez_compressed(tok_dir / f"{t['doc_id']}.npz", token_ids=ids, char_start=starts,
                                char_end=ends, surprise=surprise, entropy=entropy)
            for row in handoff_rows(t, starts, surprise, entropy, args.window):
                row["small_model"] = args.model
                f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"[{i}/{len(todo)}] doc {t['doc_id']:>3}: {len(ids):>6} tokens, "
                  f"mean surprise {surprise.mean():.2f}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
