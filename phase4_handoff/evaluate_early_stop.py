"""
Is a handoff any better than stopping the large model early and making it answer?

Compares, at the same cut: the large model answering at once, the small model answering at once,
and the small model carrying on reasoning. Costs are API prices relative to the large model alone.
Intervals resample questions. Needs numpy.

    python phase4_handoff/evaluate_early_stop.py
"""

import json

import numpy as np

import evaluate_answers as X
import evaluate_handoff as E

LEVELS = range(0, 70, 10)


def main():
    D = E.load(X.CURVES, X.MDIR, 256, screen=X.SCREEN)
    docs, n = D["docs"], len(D["docs"])
    probes = {r["doc_id"]: r for r in map(json.loads, open(X.MDIR / "answer_probs.jsonl"))}
    instant = {(r["doc_id"], r["prefill_pct"]): r["correct"]
               for r in map(json.loads, open(E.COMPLETIONS / "instant_qwen3.5-397b-a17b.jsonl"))}
    finishes = D["acc"][:, :len(LEVELS)]
    large = np.array([[instant[d, p] for p in LEVELS] for d in docs], float)

    def small_right(d, pct):
        return next(r["right"] for r in probes[d]["probes"] if r["pct"] == pct)
    small = np.array([[small_right(d, p) for p in LEVELS] for d in docs], float)

    price = E.PRICE
    full = (price["big_in"] * D["prompt"] + price["big_out"] * (D["total"] + D["answer"])).sum()
    weights = np.random.default_rng(0).multinomial(n, np.ones(n) / n, 4000) / n

    print(f"{n} questions. Small model alone {finishes[:, 0].mean():.1%}, large model alone {D['acc'][:, 10].mean():.1%}")
    print("cut   large instant  small instant  small finishes   finishes - large instant    price: stop early, hand off")
    for i, pct in enumerate(LEVELS):
        diff = finishes[:, i] - large[:, i]
        lo, hi = np.quantile(weights @ diff, [.025, .975])
        stop = (price["big_in"] * D["prompt"] + price["big_out"] * (D["cut"][:, i] + 4)).sum() / full
        stop = f"{stop:.0%}" if pct else "-"
        hand = E.cost(D, np.full(n, i), price, False)[0].sum() / full
        print(f"{pct:>3}%  {large[:, i].mean():>12.1%}  {small[:, i].mean():>13.1%}  {finishes[:, i].mean():>14.1%}   "
              f"{100 * diff.mean():+6.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]           {stop}, {hand:.0%}")


if __name__ == "__main__":
    main()
