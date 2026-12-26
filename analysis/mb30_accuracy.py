"""Exploratory, post hoc (2026-12-03): what MB-30's recorded accuracy says about grouping by prompt.

MB-30 gated on held-out KL. Each run also recorded accuracy on 256 held-out GSM8K prompts at update 100
(reported, not gated). This reads it by arm, so the paper can say what accuracy does and does not show.
Not pre-registered; no label changes.
"""
import glob
import json

import numpy as np
from scipy import stats

d = json.load(open(glob.glob("experiments/2026-11-22-MB-30-*/out/summary.json")[0]))
acc, kl = {}, d["outcomes"]
for r in d["runs"]:
    acc.setdefault(r["arm"], []).append(r["accuracy_end"])
acc = {a: np.array(v) for a, v in acc.items()}
n_items = 256
print("arm      accuracy at update 100 by seed      mean    seed sd")
for a, v in acc.items():
    print(f"{a:8s} {np.round(v, 4)}  {v.mean():.4f}  {v.std(ddof=1):.4f}")
df = sum(len(v) - 1 for v in acc.values())
sp = np.sqrt(sum(((v - v.mean()) ** 2).sum() for v in acc.values()) / df)
print(f"pooled seed sd {sp:.4f} (df {df}); binomial sd of one run at p = 0.62 on {n_items} prompts: {np.sqrt(.62 * .38 / n_items):.4f}")
t = stats.t.ppf(.975, df)
se = sp * np.sqrt(2 / 3)
print(f"se of a difference of two 3-seed means {se:.4f}; smallest difference detectable at 80% power: {(t + stats.t.ppf(.8, df)) * se:.4f}")
for a, b in [("b64_g1", "b64_g8"), ("b64_g1", "b64_g4"), ("b64_g1", "b32_g1"), ("b64_g1", "b16_g1")]:
    diff = acc[a].mean() - acc[b].mean()
    p = 2 * stats.t.sf(abs(diff / se), df)
    print(f"{a} - {b}: {diff:+.4f}  95% [{diff - t * se:+.4f}, {diff + t * se:+.4f}]  t = {diff / se:.2f}  p = {p:.3f}")
x = np.log2([16, 32, 64])
y = np.array([acc[f"b{b}_g1"].mean() for b in (16, 32, 64)])
sl, ic = np.polyfit(x, y, 1)
print(f"accuracy ruler: {ic:.4f} + {sl:.4f} per doubling (ruler means {np.round(y, 4)})")
for a in ("b64_g8", "b64_g4"):
    print(f"{a}: accuracy reads like {2 ** ((acc[a].mean() - ic) / sl):.1f} separate-prompt samples (point estimate, no interval: ruler slope is {sl / (sp * np.sqrt(1 / 3) / np.sqrt(((x - x.mean()) ** 2).sum())):.1f} se from 0)")
allk = np.concatenate([kl[a] for a in acc]); alla = np.concatenate([acc[a] for a in acc])
r, p = stats.pearsonr(allk, alla)
print(f"across the 15 runs, held-out KL against accuracy: r = {r:.2f} (p = {p:.4f})")
