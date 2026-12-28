"""
Extract the large model's correct thinking traces from an lm_eval GPQA run.

Reads a samples_*.jsonl file written by lm_eval (--log_samples) and writes one
JSON record per correctly answered question to data/traces/. These records are
the input for Phase 2 (completion curves).

Usage:
    python extract_traces.py                       # latest samples file under gpqa-eval/results
    python extract_traces.py path/to/samples.jsonl
    python extract_traces.py --out data/traces/my_file.jsonl
    python extract_traces.py --rest                # the questions marked wrong, to ..._rest.jsonl

--rest records carry "large_correct": lm_eval's filter takes any "(X)" as the answer, so on two
questions it read a stereo label such as "(S)" from a molecule's name and marked a right answer
wrong. When its pick isn't A-D we use the last answer the model stated instead.

A question counts as correct if the "flexible-extract" filter matched the
target (the "strict-match" filter expects an exact "The answer is (X)" phrase
that Qwen rarely produces, so it scores ~3% and is not used).
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(__file__).parent / "gpqa-eval" / "results"
DEFAULT_OUT = ROOT / "data" / "traces" / "gpqa_diamond_qwen3.5-397b.jsonl"
CORRECT_FILTER = "flexible-extract"
STATED = re.compile(r"(?:answer|choice|option)\b[^\n()]{0,40}\(([A-D])\)", re.I)


def latest_samples_file() -> Path:
    files = sorted(RESULTS_DIR.rglob("samples_*.jsonl"), key=lambda p: p.stat().st_size)
    if not files:
        raise FileNotFoundError(f"No samples_*.jsonl under {RESULTS_DIR}")
    # Prefer the largest (full) run over small --limit test runs.
    return files[-1]


def split_response(resp: str):
    """Return (thinking, answer, think_closed)."""
    start = resp.find("<think>")
    end = resp.find("</think>")
    if start == -1:
        return "", resp.strip(), False
    if end == -1:  # trace was cut off (hit max_tokens) before </think>
        return resp[start + len("<think>"):], "", False
    return resp[start + len("<think>"):end], resp[end + len("</think>"):].strip(), True


def parse_prompt(arg):
    """lm_eval stores the chat messages as a JSON string, sometimes wrapped in a one-item list."""
    if isinstance(arg, list):
        arg = arg[0]
    return json.loads(arg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples", nargs="?", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--rest", action="store_true", help="extract the questions marked wrong instead")
    args = ap.parse_args()
    args.out = args.out or (DEFAULT_OUT.with_name(DEFAULT_OUT.stem + "_rest.jsonl") if args.rest
                            else DEFAULT_OUT)

    path = args.samples or latest_samples_file()
    docs = defaultdict(dict)
    with open(path) as f:
        for line in f:
            e = json.loads(line)
            docs[e["doc_id"]][e["filter"]] = e

    records, skipped = [], defaultdict(list)
    for doc_id in sorted(docs):
        e = docs[doc_id].get(CORRECT_FILTER)
        if e is None:
            skipped["no_filter_entry"].append(doc_id)
            continue
        right = e.get("exact_match", 0.0) == 1.0
        if right == args.rest:
            skipped["right" if right else "wrong"].append(doc_id)
            continue

        resp = e["resps"][0][0]
        thinking, answer, closed = split_response(resp)
        if not closed or not thinking.strip():
            skipped["incomplete_trace"].append(doc_id)
            continue

        predicted = e["filtered_resps"][0]
        if args.rest and predicted not in ("(A)", "(B)", "(C)", "(D)"):
            stated = STATED.findall(answer.replace("*", ""))
            predicted = f"({stated[-1].upper()})" if stated else None

        doc = e["doc"]
        records.append({
            "id": f"gpqa_diamond_{doc_id}",
            "doc_id": doc_id,
            "question": doc.get("Question", "").strip(),
            "choices": [doc.get(f"choice{i}") for i in range(1, 5)],
            "target": e["target"],
            "predicted": predicted,
            "domain": doc.get("High-level domain"),
            "subdomain": doc.get("Subdomain"),
            # Exact chat messages sent to the model, so Phase 2 can rebuild the prompt identically.
            "prompt_messages": parse_prompt(e["arguments"]["gen_args_0"]["arg_0"]),
            "thinking": thinking,
            "answer": answer,
            "thinking_chars": len(thinking),
            "source_file": path.name,
            "large_model": "qwen/qwen3.5-397b-a17b",
            **({"large_correct": predicted == e["target"]} if args.rest else {}),
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    lengths = sorted(r["thinking_chars"] for r in records)
    summary = {
        "source_file": str(path.relative_to(ROOT)),
        "total_questions": len(docs),
        "rest_kept" if args.rest else "correct_kept": len(records),
        "skipped": {k: v for k, v in skipped.items()},
        "thinking_chars": {
            "min": lengths[0], "median": lengths[len(lengths) // 2], "max": lengths[-1],
        } if lengths else {},
        "by_domain": {},
    }
    for r in records:
        summary["by_domain"][r["domain"]] = summary["by_domain"].get(r["domain"], 0) + 1
    summary_path = args.out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"Source  : {path}")
    print(f"Kept    : {len(records)}/{len(docs)} {'other' if args.rest else 'correct'} traces -> {args.out}")
    for k, v in skipped.items():
        print(f"Skipped : {len(v)} {k}")
    print(f"Summary : {summary_path}")


if __name__ == "__main__":
    main()
