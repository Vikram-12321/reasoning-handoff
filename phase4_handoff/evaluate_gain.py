"""
How much does a handoff add over the small model working alone?

Two versions: every try counted, and only the tries that finished (a try that runs out of space is
marked wrong, and the small model runs out less often when it is given a head start).
Intervals resample questions. Needs numpy.

    python phase4_handoff/evaluate_gain.py
"""

import json
from collections import defaultdict

import numpy as np

import evaluate_answers as X
import evaluate_handoff as E


def main():
    D = E.load(X.CURVES, X.MDIR, screen=X.SCREEN)
    docs, n = D["docs"], len(D["docs"])
    screen = [json.loads(l) for l in open(E.COMPLETIONS / X.SCREEN)]
    screened, tries = {r["doc_id"] for r in screen}, defaultdict(list)
    for r in [json.loads(l) for name in X.CURVES for l in open(E.COMPLETIONS / name)]:
        if r["prefill_pct"] or r["doc_id"] not in screened:  # same 0% tries as evaluate_handoff
            tries[r["doc_id"], r["prefill_pct"]].append(r)
    for r in screen:
        tries[r["doc_id"], 0].append(r)

    def finished(doc, pct):
        ok = [r["correct"] for r in tries[doc, pct] if r["finish_reason"] != "length"]
        return np.mean(ok) if ok else np.nan
    done = np.array([[finished(d, p) for p in E.LEVELS] for d in docs])
    W = np.random.default_rng(0).multinomial(n, np.ones(n) / n, 10000) / n

    def gain(a, b):
        keep = ~np.isnan(a) & ~np.isnan(b)
        d = np.where(keep, a - b, 0)
        lo, hi = np.quantile((W @ d) / (W @ keep), [.025, .975])
        return f"{100 * d.sum() / keep.sum():+5.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
    print("cut   gain over small alone   finished tries only     minus large model alone")
    for l, pct in list(enumerate(E.LEVELS))[1:]:
        print(f"{pct:>3}%  {gain(D['acc'][:, l], D['acc'][:, 0]):<22}  {gain(done[:, l], done[:, 0]):<22}  "
              f"{gain(D['acc'][:, l], D['acc'][:, E.NEVER])}")


if __name__ == "__main__":
    main()
