"""Exploratory (2026-12-07): MB-32's recorded accuracy, the check that paper/note.md §4.10 named on 2026-12-03.

MB-30's accuracy at update 100 was read post hoc (analysis/mb30_accuracy.py): 64 x 1 minus 8 x 8 = +0.042,
p = 0.03 uncorrected. The note said the same comparison on MB-32's seeds 3 to 5 is the check. This is that
comparison, with the same statistic (pooled seed sd over the five arms, Student t), on the new seeds alone and
on all six. One comparison was named in advance (64 x 1 minus 8 x 8); the others are printed beside it.
Not gated; no label changes.

    uv run --with numpy --with scipy python analysis/mb32_accuracy.py
"""
import glob
import json

import numpy as np
from scipy import stats

new = json.load(open(glob.glob("experiments/2026-12-03-MB-32-*/out/summary.json")[0]))
old = json.load(open(glob.glob("experiments/2026-11-22-MB-30-*/out/summary.json")[0]))


def by_arm(runs):
    acc = {}
    for r in runs:
        acc.setdefault(r["arm"], []).append(r["accuracy_end"])
    return {a: np.array(v) for a, v in acc.items()}


def read(acc, name):
    n = len(next(iter(acc.values())))
    df = sum(len(v) - 1 for v in acc.values())
    sp = np.sqrt(sum(((v - v.mean()) ** 2).sum() for v in acc.values()) / df)
    t, se = stats.t.ppf(.975, df), sp * np.sqrt(2 / n)
    print(f"\n{name}: {n} seeds an arm, pooled seed sd {sp:.4f} (df {df})")
    for a, v in acc.items():
        print(f"  {a:8s} {np.round(v, 4)}  mean {v.mean():.4f}  sd {v.std(ddof=1):.4f}")
    for a, b in [("b64_g1", "b64_g8"), ("b64_g1", "b64_g4"), ("b64_g1", "b32_g1"), ("b64_g1", "b16_g1")]:
        diff = acc[a].mean() - acc[b].mean()
        print(f"  {a} - {b}: {diff:+.4f}  95% [{diff - t * se:+.4f}, {diff + t * se:+.4f}]  t = {diff / se:.2f}  "
              f"p = {2 * stats.t.sf(abs(diff / se), df):.3f}")


a_new, a_old = by_arm(new["runs"]), by_arm(old["runs"])
read(a_old, "MB-30, seeds 0 to 2 (as analysis/mb30_accuracy.py)")
read(a_new, "MB-32, seeds 3 to 5 (the check)")
read({a: np.concatenate([a_old[a], a_new[a]]) for a in a_old}, "seeds 0 to 5")
kl = {a: np.array(old["outcomes"][a] + new["outcomes_new"][a]) for a in a_old}
allk = np.concatenate([kl[a] for a in a_old])
alla = np.concatenate([np.concatenate([a_old[a], a_new[a]]) for a in a_old])
r, p = stats.pearsonr(allk, alla)
print(f"\nacross the 30 runs, held-out KL against accuracy at update 100: r = {r:.2f} (p = {p:.4f})")
