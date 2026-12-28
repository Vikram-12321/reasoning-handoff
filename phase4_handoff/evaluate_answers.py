"""
Phase 4b: does watching the small model's ANSWER work better than watching its next-word surprise?

Uses the answer probabilities from phase3_uncertainty/probe_answers.py. All 198 questions; no GPU.

1. Answer rule. With p_t the small model's probabilities for A-D at token t, and p_prev the same at
   the last regular checkpoint at least 500 tokens earlier:
       C_t = -sum_a p_t(a) ln p_prev(a) = entropy(p_t) + KL(p_t || p_prev)
   This is low only when the small model is confident AND its answer has stopped moving. Hand off
   the first time C_t drops below a cutoff. The rule, the score (mean accuracy gain over a fixed
   token cutoff at 30-70% of large-model tokens saved) and the bar (+2 points) were fixed before
   the results were seen. Rules made of random numbers show how far luck alone can get.
2. Instant answers. Is the small model's reasoning after a handoff doing anything, or can the answer
   already be read off the large model's partial trace?
3. Room to win. A rule that cheats, by seeing two of the tries at every point and whether the large
   model is right, scored on another try. Roughly the best any handoff rule could do here.

Usage (from the repository folder):
    .venv/bin/python phase4_handoff/evaluate_answers.py
Output: data/metrics/<model>/phase4_answers_summary.json
"""

import json
from collections import defaultdict

import numpy as np

import evaluate_handoff as E

MODEL = "Qwen3.5-9B"
MDIR = E.ROOT / "data" / "metrics" / MODEL
CURVES = [f"curve_{p}_{MODEL.lower()}.jsonl" for p in ("hard", "easy", "rest")]
SCREEN = f"screen_{MODEL.lower()}.jsonl"
SAVED = np.array([0.3, 0.4, 0.5, 0.6, 0.7])
LAG = 500


def interval(v):
    return [float(x) for x in np.quantile(v, [0.025, 0.975])]


def answer_score(D, probes):
    """C_t at every handoff point after 0%."""
    out = np.zeros((len(D["docs"]), 9))
    for q, doc in enumerate(D["docs"]):
        row = probes[doc]
        at = {r["pct"]: r for r in row["probes"] if r["pct"] is not None}
        for l in range(1, 10):
            now = at[10 * l]
            assert now["token"] == D["cut"][q, l], "probe and completion were cut at different places"
            before = [r for r in row["probes"]
                      if r["token"] % row["every"] == 0 and r["token"] <= max(0, now["token"] - LAG)][-1]
            out[q, l - 1] = -(np.array(now["p"]) * np.log(np.clip(before["p"], 1e-6, 1))).sum()
    return out


def as_rule(score):
    return np.c_[np.full(len(score), -np.inf), -score]  # never hands off at 0%


def instant_cost(D, l, prices):
    """Large model writes up to checkpoint l; the small one reads it and gives a letter."""
    c = prices["big_out"] * D["cut"][:, l] + prices["big_in"] * D["prompt"] * (l > 0)
    c = c + prices["small_in"] * (D["prompt"] + D["cut"][:, l] + 8) + prices["small_out"]
    return 1 - c.sum() / E.cost(D, np.full(len(c), l), prices, False)[1].sum()


def cheating_rule(D, tries, rng, repeats=60):
    q, runs = np.arange(len(tries)), []
    for _ in range(repeats):
        seen, held = np.zeros_like(D["acc"]), np.zeros_like(D["acc"])
        seen[:, E.NEVER] = held[:, E.NEVER] = D["acc"][:, E.NEVER]
        for i, row in enumerate(tries):
            for l, t in enumerate(row):
                t = rng.permutation(t)
                held[i, l], seen[i, l] = t[0], t[1:].mean()
        acc, saved = [], []
        for price in np.r_[0, np.geomspace(1e-3, 3, 150)]:
            ch = (seen - price * D["cut"] / D["total"].mean() - 1e-9 * D["cut"]).argmax(1)
            acc.append(held[q, ch].mean())
            saved.append(1 - D["cut"][q, ch].sum() / D["total"].sum())
        o = np.argsort(saved)
        runs.append(np.interp(SAVED, np.array(saved)[o], np.array(acc)[o]))
    return np.mean(runs, axis=0)


def main():
    D = E.load(CURVES, MDIR, 256, screen=SCREEN)
    probes = {r["doc_id"]: r for r in map(json.loads, open(MDIR / "answer_probs.jsonl"))}
    Q, big = len(D["docs"]), D["acc"][:, E.NEVER]
    if Q != 198 or set(probes) != set(D["docs"]):
        raise SystemExit("Need completions and answer probabilities for all 198 questions.")
    W = np.vstack([np.ones(Q), np.random.default_rng(0).multinomial(Q, np.ones(Q) / Q, 2000)]).astype(float)
    result = {}

    def by_savings(S, weights=W):
        return E.at_savings(*E.curve(*E.sweep(D, S), D["total"], weights), SAVED)

    base = by_savings(E.scores("fixed tokens", D))
    rules = {"next-word surprise": E.scores("surprise", D), "answer rule": as_rule(answer_score(D, probes))}
    print("1. Accuracy at 30/40/50/60/70% of large-model tokens saved, and mean gain in points")
    print(f"  {'fixed tokens':<20}", np.round(100 * base[0], 1))
    for name, S in rules.items():
        r = by_savings(S)
        gain = 100 * (r - base).mean(1)
        result[name] = {"accuracy": r[0].tolist(), "mean_gain": float(gain[0]), "interval": interval(gain[1:])}
        print(f"  {name:<20}", np.round(100 * r[0], 1), "gain {:+.1f} [{:+.1f}, {:+.1f}]".format(gain[0], *interval(gain[1:])))
    rng = np.random.default_rng(1)
    luck = [100 * (by_savings(as_rule(rng.random((Q, 9))), W[:1])[0] - base[0]).mean() for _ in range(400)]
    result["random rules"] = {"mean_gain": float(np.mean(luck)), "interval": interval(luck)}
    print("  400 random rules: middle 95% [{:+.1f}, {:+.1f}]".format(*interval(luck)))

    print("\n2. Small model answers instantly vs. finishes the reasoning")
    print("  point  instant  finish  price saved (instant/finish)  compute saved (instant/finish)")
    result["instant"] = {}
    for l, pct in enumerate(E.LEVELS):
        ok = np.array([next(r["right"] for r in probes[d]["probes"] if r["pct"] == pct) for d in D["docs"]])
        fin = E.summarise(D, np.full(Q, l), "fixed %")
        r = {"instant": float(ok.mean()), "finish": fin["accuracy"],
             "price_saved": float(instant_cost(D, l, E.PRICE)), "compute_saved": float(instant_cost(D, l, E.FLOPS)),
             "instant_vs_big": interval(W[1:] @ (ok - big) / Q)}
        result["instant"][str(pct)] = r
        print(f"  {pct:>4}%  {r['instant']:>7.1%}  {r['finish']:>6.1%}  {r['price_saved']:>12.0%} / {fin['price_saved']:<12.0%}"
              f"  {r['compute_saved']:>12.0%} / {fin['compute_saved']:.0%}")

    screened = [json.loads(l) for l in open(E.COMPLETIONS / SCREEN)]
    use_screen, cells = {r["doc_id"] for r in screened}, defaultdict(list)
    for r in [json.loads(l) for name in CURVES for l in open(E.COMPLETIONS / name)]:
        if r["prefill_pct"] or r["doc_id"] not in use_screen:
            cells[r["doc_id"], r["prefill_pct"]].append(float(r["correct"]))
    for r in screened:
        cells[r["doc_id"], 0].append(float(r["correct"]))
    best = cheating_rule(D, [[cells[d, pct] for pct in E.LEVELS] for d in D["docs"]], np.random.default_rng(0))
    result["cheating rule"] = {"accuracy": best.tolist(), "mean_gain": float(100 * (best - base[0]).mean())}
    print("\n3. Cheating rule: mean gain {:+.1f} points".format(result["cheating rule"]["mean_gain"]))

    solo = D["acc"][:, 0]
    groups = {"small always right": solo == 1, "small sometimes right": (solo > 0) & (solo < 1),
              "small never, large right": (solo == 0) & (big == 1), "neither": (solo == 0) & (big == 0)}
    result["groups"] = {}
    print("   Small model alone:         questions  share of large-model thinking  alone -> with 60%")
    for name, m in groups.items():
        g = {"questions": int(m.sum()), "token_share": float(D["total"][m].sum() / D["total"].sum()),
             "alone": float(solo[m].mean()), "with_60": float(D["acc"][m, 6].mean())}
        result["groups"][name] = g
        print(f"   {name:<26} {g['questions']:>9}  {g['token_share']:>29.0%}  {g['alone']:.0%} -> {g['with_60']:.0%}")

    out = MDIR / "phase4_answers_summary.json"
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"\nSaved {out.relative_to(E.ROOT)}")


if __name__ == "__main__":
    main()
