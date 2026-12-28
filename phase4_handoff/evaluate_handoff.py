"""
Phase 4: when should the big model hand off to the small one, and what does it save?

Replays handoff rules on the Phase 2 completions, so nothing new is generated and no GPU
is needed. As the big model writes, each rule looks at checkpoints (10%, 20%, ... 90% of
the trace, the points Phase 2 tested) and hands off at the first one it likes. If it never
does, the big model finishes and scores whatever it really scored on that question.

Rules compared:
  fixed %           hand off after X% of the trace. Can't be deployed: nobody knows a trace's
                    length while it is being written. Included as a reference.
  fixed tokens      hand off after N tokens. Deployable; this is the baseline to beat.
  surprise          hand off once the small model's recent surprise drops below a cutoff.
  surprise+tokens   a small logistic model on tokens so far, recent surprise and entropy, and
                    surprise so far; hand off once predicted success is above a cutoff.

The adaptive rules only see tokens written BEFORE the checkpoint. (Phase 3's ppl_next256 looks
past the cut, so a live system couldn't use it without paying for those tokens.)
Each question is scored by a model and cutoff fitted on the other questions.

Limits: rules can only act at the Phase 2 checkpoints, and those are spaced by percentage, so
all rules get a slight hint of trace length. "hard" and "all" leave out the questions the big
model got wrong, so there it is always right; use "full" for real-world accuracy. The big model
answered each question only once.

Question sets: "hard" is the 39 questions the small model missed at least once in the 0%
screening; "all" is all 168. The other 129 were picked because all three screening tries were
right, so mixing those tries with fresh ones for the hard set would flatter the small model.
For "all", the 0% point therefore uses the screening tries for every question. "full" is the whole
benchmark: those 168 plus the 30 that were marked wrong for the big model (2 of them wrongly; see
phase1_trace_generation/extract_traces.py --rest).

Setup and usage (from the repository folder):
    python3 -m venv .venv && .venv/bin/pip install numpy matplotlib
    .venv/bin/python phase4_handoff/evaluate_handoff.py                  # 39 hard questions
    .venv/bin/python phase4_handoff/evaluate_handoff.py --questions all  # all 168
    .venv/bin/python phase4_handoff/evaluate_handoff.py --questions full # all 198

Outputs ("_all" or "_full" is added to the names for those sets):
    data/metrics/<model>/phase4_summary.json
    figures/phase4_accuracy_by_handoff.png, figures/phase4_accuracy_vs_savings.png,
    figures/phase4_total_cost.png
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRACES = ROOT / "data" / "traces" / "gpqa_diamond_qwen3.5-397b.jsonl"
TRACES_REST = TRACES.with_name(TRACES.stem + "_rest.jsonl")
COMPLETIONS = ROOT / "data" / "completions"
LEVELS = list(range(0, 100, 10))  # at 100% there is nothing left to hand off
NEVER = len(LEVELS)               # column index meaning "the big model finishes"
RULES = ["fixed %", "fixed tokens", "surprise", "surprise+tokens"]

# Active parameters (billions) per token: a rough stand-in for compute.
FLOPS = {"big_in": 17.0, "big_out": 17.0, "small_in": 9.0, "small_out": 9.0}
# Parasail list prices on OpenRouter, $ per million tokens (checked 2026-12-25).
PRICE = {"big_in": 0.50, "big_out": 3.60, "small_in": 0.10, "small_out": 0.25}


# ---------------------------------------------------------------- data

def load(files, metrics_dir, window=256, exclude=(), screen=None):
    """Arrays indexed [question, checkpoint] from Phase 2 completions files.

    The published surprise and entropy averages use a 256-token window, so `window` is fixed.
    If `screen` is given, the 0% point of every question in it comes from that file only."""
    traces = {t["doc_id"]: t for path in (TRACES, TRACES_REST) for t in map(json.loads, open(path))}
    screened = [json.loads(l) for l in open(COMPLETIONS / screen)] if screen else []
    screened_docs = {r["doc_id"] for r in screened}
    cuts = {(r["doc_id"], r["prefill_pct"]): r
            for r in map(json.loads, open(metrics_dir / "handoff_points.jsonl"))}
    cells = defaultdict(list)
    for name in files:
        for r in map(json.loads, open(COMPLETIONS / name)):
            if not (r["prefill_pct"] == 0 and r["doc_id"] in screened_docs):
                cells[r["doc_id"], r["prefill_pct"]].append(r)
    for r in screened:
        cells[r["doc_id"], 0].append(r)
    docs = sorted({d for d, _ in cells} - set(exclude))
    Q, L = len(docs), len(LEVELS)
    D = {k: np.zeros((Q, L + 1)) for k in ("acc", "cut", "gen")}
    D.update(docs=docs, total=np.zeros(Q), answer=np.zeros(Q), prompt=np.zeros(Q),
             X=np.full((Q, L, 4), np.nan))
    for q, doc in enumerate(docs):
        n = cuts[doc, 0]["trace_tokens"]
        D["total"][q] = n
        # The big model's answer wasn't tokenized; convert with this trace's own characters/token.
        D["answer"][q] = traces[doc]["answer_chars"] * n / traces[doc]["thinking_chars"]
        D["acc"][q, NEVER], D["cut"][q, NEVER] = traces[doc].get("large_correct", True), n
        for l, pct in enumerate(LEVELS):
            tries, point = cells[doc, pct], cuts[doc, pct]
            k = point["cut_token"]
            if not tries:
                raise SystemExit(f"{files}: no completions for question {doc} at {pct}%")
            D["acc"][q, l] = np.mean([t["correct"] for t in tries])
            D["gen"][q, l] = np.mean([t["usage"]["completion_tokens"] for t in tries])
            D["cut"][q, l] = k
            if l == 0:
                D["prompt"][q] = np.mean([t["usage"]["prompt_tokens"] for t in tries])
            else:
                D["X"][q, l] = (np.log(k), point["surprise_last256"], point["entropy_last256"],
                                point["surprise_so_far"])
    return D


# ---------------------------------------------------------------- rules

def fit_logistic(X, y, ridge=1.0):
    """Ridge logistic regression by Newton's method; y may be a success rate."""
    mu, sd = X.mean(0), X.std(0)
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    w, R = np.zeros(Z.shape[1]), ridge * np.eye(Z.shape[1])
    R[0, 0] = 0
    for _ in range(50):
        p = 1 / (1 + np.exp(-Z @ w))
        step = np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + R, Z.T @ (y - p) - R @ w)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return lambda A: 1 / (1 + np.exp(-(w[0] + (A - mu) / sd @ w[1:])))


def scores(rule, D, model=None):
    """Score per checkpoint; a rule hands off at the first checkpoint with score >= cutoff."""
    Q, L = len(D["docs"]), len(LEVELS)
    if rule == "fixed %":
        return np.tile(np.array(LEVELS, float), (Q, 1))
    if rule == "fixed tokens":
        return D["cut"][:, :L].copy()
    S = np.full((Q, L), -np.inf)  # adaptive rules need some text first, so never act at 0%
    S[:, 1:] = -D["X"][:, 1:, 1] if rule == "surprise" else model(D["X"][:, 1:])
    return S


def decide(S, cutoff):
    ok = S >= cutoff
    return np.where(ok.any(1), ok.argmax(1), NEVER)


def cutoffs(S):
    v = np.unique(S[np.isfinite(S)])
    return np.r_[v[np.linspace(0, len(v) - 1, min(len(v), 200)).astype(int)], np.inf]


def train(D, rows):
    return fit_logistic(D["X"][rows, 1:].reshape(-1, 4), D["acc"][rows, 1:NEVER].reshape(-1))


# ---------------------------------------------------------------- scoring

def cost(D, choice, prices, monitored):
    """Per-question cost of handing off at `choice`, and of the big model doing everything."""
    q = np.arange(len(choice))
    cut, gen, handed = D["cut"][q, choice], D["gen"][q, choice], choice != NEVER
    full = prices["big_in"] * D["prompt"] + prices["big_out"] * (D["total"] + D["answer"])
    c = prices["big_out"] * cut + prices["big_in"] * D["prompt"] * (cut > 0)
    c += np.where(handed, prices["small_out"] * gen, prices["big_out"] * D["answer"])
    # The small model reads the trace at handoff, or all along if its surprise is being watched.
    c += np.where(handed | monitored, prices["small_in"] * (D["prompt"] + cut), 0)
    return c, full


def summarise(D, choice, rule):
    q = np.arange(len(choice))
    out = {"accuracy": D["acc"][q, choice].mean(),
           "big_tokens_saved": 1 - D["cut"][q, choice].sum() / D["total"].sum(),
           "handed_off": float((choice != NEVER).mean())}
    for label, p in (("price_saved", PRICE), ("compute_saved", FLOPS)):
        c, full = cost(D, choice, p, "surprise" in rule)
        out[label] = 1 - c.sum() / full.sum()
    return {k: float(v) for k, v in out.items()}


def sweep(D, S):
    """Accuracy and big-model tokens for each [cutoff, question]."""
    q = np.arange(len(S))
    ch = np.array([decide(S, c) for c in cutoffs(S)])
    return D["acc"][q, ch], D["cut"][q, ch]


def curve(acc, cut, total, W):
    """Accuracy/savings curve for each row of question weights W."""
    return W @ acc.T / W.sum(1, keepdims=True), 1 - W @ cut.T / (W @ total)[:, None]


def at_savings(acc, sav, targets):
    out = []
    for a, s in zip(acc, sav):
        o = np.argsort(s, kind="stable")
        out.append(np.interp(targets, s[o], a[o]))
    return np.array(out)


def auc(score, rate):
    """Chance a success outranks a failure, treating success rates as fractional counts."""
    d = np.sign(score[:, None] - score[None, :]) / 2 + 0.5
    w = rate[:, None] * (1 - rate)[None, :]
    return float((d * w).sum() / w.sum())


# ---------------------------------------------------------------- figures

def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color="#191919", pad=14)
    ax.set_xlabel(xlabel, color="#666666")
    ax.set_ylabel(ylabel, color="#666666")
    ax.grid(color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#666666", length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def figures(curves, by_level, big, what, suffix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    acc = [100 * r["accuracy"] for r in by_level]
    ax.fill_between(LEVELS, *([100 * (big + r["vs_big"][i]) for r in by_level] for i in (1, 2)),
                    color="#257de0", alpha=0.1, lw=0)
    ax.axhline(100 * big, color="#666666", lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.plot(LEVELS, acc, color="#257de0", lw=2, marker="o", ms=8, mec="white", mew=1.5)
    ax.annotate(f"Large model alone: {big:.1%}", (0, 100 * big), (0, 6), textcoords="offset points",
                color="#666666", fontsize=9)
    ax.annotate(f"Small model alone: {acc[0]:.1f}%", (0, acc[0]), (10, -4), textcoords="offset points",
                color="#191919", fontsize=9)
    style(ax, f"Small-model accuracy after a handoff ({what})",
          "Share of the large model's thinking provided (%)", "Accuracy (%)")
    fig.tight_layout()
    fig.savefig(out / f"phase4_accuracy_by_handoff{suffix}.png", dpi=160)

    fig, ax = plt.subplots(figsize=(8, 5))
    for rule, color in zip(RULES, ["#257de0", "#f47230", "#00b894", "#f2a600"]):
        a, s = curves[rule]
        o = np.argsort(s, kind="stable")
        ax.plot(100 * s[o], 100 * a[o], color=color, lw=2, label=rule, solid_capstyle="round")
    style(ax, f"Accuracy vs. large-model thinking saved ({what})",
          "Large-model thinking tokens saved (%)", "Accuracy (%)")
    ax.legend(frameon=False, labelcolor="#666666", loc="lower left")
    fig.tight_layout()
    fig.savefig(out / f"phase4_accuracy_vs_savings{suffix}.png", dpi=160)

    fig, ax = plt.subplots(figsize=(8, 5))
    for key, label, color in (("compute_saved", "Compute (active parameters x tokens)", "#257de0"),
                              ("price_saved", "API price", "#f47230")):
        ax.plot(LEVELS, [100 * (1 - r[key]) for r in by_level], color=color, lw=2, marker="o",
                ms=8, mec="white", mew=1.5, label=label)
    ax.axhline(100, color="#666666", lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.text(0, 101.5, "Large model alone: 100%", color="#666666", fontsize=9, va="bottom")
    ax.set_ylim(bottom=0)
    style(ax, f"Total cost of a handoff, both models included ({what})",
          "Share of the large model's thinking provided (%)", "Cost (% of large model alone)")
    ax.legend(frameon=False, labelcolor="#666666", loc="lower right")
    fig.tight_layout()
    fig.savefig(out / f"phase4_total_cost{suffix}.png", dpi=160)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen3.5-9B")
    ap.add_argument("--questions", choices=["hard", "all", "full"], default="hard")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples of the questions")
    args = ap.parse_args()
    args.window = 256
    mdir = ROOT / "data" / "metrics" / args.model
    name = args.model.lower()
    everything = args.questions != "hard"
    if everything:
        parts = ["hard", "easy"] + ["rest"] * (args.questions == "full")
        D = load([f"curve_{p}_{name}.jsonl" for p in parts], mdir, args.window,
                 screen=f"screen_{name}.jsonl")
    else:
        D = load([f"curve_hard_{name}.jsonl"], mdir, args.window)
    Q = len(D["docs"])
    expected = {"hard": 39, "all": 168, "full": 198}[args.questions]
    if Q != expected:
        raise SystemExit(f"Only {Q} of {expected} questions have Phase 2 results; finish that run first.")
    what, suffix = (f"all {Q} questions", f"_{args.questions}") if everything else (f"{Q} hard questions", "")
    result = {"questions": Q, "window": args.window, "price": PRICE, "flops": FLOPS}

    # Leave one question out: a model per held-out question.
    folds = [np.delete(np.arange(Q), q) for q in range(Q)]
    models = [train(D, f) for f in folds]
    S = {r: scores(r, D) for r in RULES[:3]}
    S["surprise+tokens"] = np.vstack([
        scores("surprise+tokens", {**D, "docs": D["docs"][q:q + 1], "X": D["X"][q:q + 1]}, models[q])
        for q in range(Q)])

    rate = D["acc"][:, 1:NEVER].ravel()
    result["auc"] = {r: auc(S[r][:, 1:].ravel(), rate) for r in RULES}
    print(f"How well each signal ranks successes above failures (0.5 = guessing), {what}:")
    for r, v in result["auc"].items():
        print(f"  {r:<16} {v:.3f}")

    big = D["acc"][:, NEVER].mean()
    result["big_model_accuracy"] = float(big)
    print(f"\nBig model alone: {big:.1%}")
    by_level = [summarise(D, np.full(Q, l), "fixed %") for l in range(len(LEVELS))]
    result["fixed_levels"] = dict(zip(map(str, LEVELS), by_level))
    print("\nHanding every question off at the same point:")
    print("  point  accuracy  big tokens saved  price saved  compute saved")
    for pct, r in zip(LEVELS, by_level):
        print(f"  {pct:>4}%  {r['accuracy']:>7.1%}  {r['big_tokens_saved']:>15.1%}"
              f"  {r['price_saved']:>10.1%}  {r['compute_saved']:>12.1%}")

    # How far each fixed point is from the big model, resampling questions.
    W = np.random.default_rng(0).multinomial(Q, np.ones(Q) / Q, args.boot).astype(float)
    print("\nAccuracy minus the big model's, in points (95% interval):")
    for l, r in enumerate(by_level):
        d = D["acc"][:, l] - D["acc"][:, NEVER]
        r["vs_big"] = [float(v) for v in (d.mean(), *np.quantile(W @ d / Q, [0.025, 0.975]))]
        print("  {:>4}%  {:+.1f} [{:+.1f}, {:+.1f}]".format(LEVELS[l], *(100 * v for v in r["vs_big"])))

    # Where does the surprise rule let the big model keep writing, at about half its tokens saved?
    if big < 1:
        q, right = np.arange(Q), D["acc"][:, NEVER] == 1
        options = [decide(S["surprise"], c) for c in cutoffs(S["surprise"])]
        half = min(options, key=lambda ch: abs(D["cut"][q, ch].sum() / D["total"].sum() - 0.5))
        used = D["cut"][q, half]
        result["surprise_rule_at_half"] = {
            k: float(used[m].sum() / D["total"][m].sum()) for k, m in (("big_right", right), ("big_wrong", ~right))}
        print("\nShare of thinking the surprise rule lets the big model write (about half overall):")
        for k, v in result["surprise_rule_at_half"].items():
            print(f"  {k.replace('_', ' model ')}: {v:.0%}")

    # Deployable test: pick each cutoff on the other questions, apply it to the held-out one.
    print("\nCutoff chosen on the other questions to reach a target accuracy:")
    print("  target  rule              accuracy  big tokens saved  price saved  compute saved")
    result["targets"] = {}
    for target in big * np.array([0.90, 0.95, 0.975] if everything else [0.80, 0.85, 0.90]):
        for rule in RULES:
            choice = np.zeros(Q, int)
            for q, f in enumerate(folds):
                Df = {k: v[f] for k, v in D.items() if k != "docs"}
                Df["docs"] = f
                St = scores(rule, Df, models[q])
                acc, cut = sweep(Df, St)
                means = acc.mean(1)
                # Leaving a question out can put even "never hand off" just under the target.
                ok = np.where(means >= min(target, means.max()))[0]
                best = cutoffs(St)[ok[cut[ok].sum(1).argmin()]]
                choice[q] = decide(S[rule][q:q + 1], best)[0]
            r = result["targets"].setdefault(f"{target:.4f}", {})[rule] = summarise(D, choice, rule)
            print(f"  {target:>6.1%}  {rule:<16}  {r['accuracy']:>7.1%}  {r['big_tokens_saved']:>15.1%}"
                  f"  {r['price_saved']:>10.1%}  {r['compute_saved']:>12.1%}")

    # Same savings, which rule is more accurate? Resample questions for the uncertainty.
    W = np.vstack([np.ones(Q), W])
    targets = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    curves, matched = {}, {}
    for rule in RULES:
        a, s = curve(*sweep(D, S[rule]), D["total"], W)
        curves[rule], matched[rule] = (a[0], s[0]), at_savings(a, s, targets)
    for base in ("fixed tokens", "fixed %"):
        print(f"\nAccuracy gain over '{base}' at equal big-model tokens saved (95% interval):")
        gains = result["gain_vs_" + base.replace(" ", "_").replace("%", "pct")] = {}
        for rule in RULES:
            if rule == base or (base == "fixed %" and rule == "fixed tokens"):
                continue
            d = matched[rule] - matched[base]
            lo, hi = np.quantile(d[1:], [0.025, 0.975], axis=0)
            print(f"  {rule}")
            for i, t in enumerate(targets):
                print(f"    {t:.0%} saved: {matched[rule][0, i]:.1%} vs {matched[base][0, i]:.1%}"
                      f"   gain {100 * d[0, i]:+.1f} points [{100 * lo[i]:+.1f}, {100 * hi[i]:+.1f}]")
            gains[rule] = [dict(saved=float(t), gain=float(d[0, i]), low=float(lo[i]), high=float(hi[i]))
                           for i, t in enumerate(targets)]

    # Second look: the random Phase 2 trial questions that aren't in the hard set.
    if not everything:
        T = load([f"trial_{name}.jsonl"], mdir, args.window, exclude=D["docs"])
        one = np.ones((1, len(T["docs"])))
        full_model = train(D, np.arange(Q))
        print(f"\n{len(T['docs'])} other questions (random trial set), rules trained on the hard set only:")
        result["trial"] = {"questions": len(T["docs"]), "savings": targets.tolist()}
        for rule in RULES:
            m = at_savings(*curve(*sweep(T, scores(rule, T, full_model)), T["total"], one), targets)[0]
            result["trial"][rule] = m.tolist()
            print(f"  {rule:<16} " + "  ".join(f"{t:.0%}: {v:.1%}" for t, v in zip(targets, m)))

    out = mdir / f"phase4_summary{suffix}.json"
    out.write_text(json.dumps(result, indent=1) + "\n")
    figures(curves, by_level, big, what, suffix)
    print(f"\nSaved {out.relative_to(ROOT)} and three charts in figures/")


if __name__ == "__main__":
    main()
