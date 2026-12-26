"""MB-32 power and false-void check, run before lock (2026-12-03). No training; seconds on a laptop.

    python power32.py            writes power32.out.txt beside this file

Question: if three more seeds (3, 4, 5) of MB-30's five arms are run, how often does MB-30's frozen reading
(score30.read_arm and score30.label) give each label, and how often do checks 1 and 2 void the card?

Two readings are simulated:
  new   the three new seeds alone (an independent replication of MB-30)
  six   MB-30's three observed seeds kept as they are, plus three simulated ones (the pooled reading)

Truths for the arm means (held-out KL per token):
  ruler      MB-30's observed ruler means (0.14801, 0.14563, 0.13551): the ruler is taken as bent, as observed
  predicted  the clustered arms sit where the design-effect formula puts them on the piecewise ruler
             (8 x 8 at N = 31, 16 x 4 at N = 44)
  no cost    both clustered arms sit on the 64 x 1 mean
Seed noise: 'per-arm' uses MB-30's per-arm seed sds; 'pooled' uses 0.00295 for every arm.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-11-22-MB-30-distillation-samples-in-training"))
import score30 as s  # noqa: E402

OBS = {"b16_g1": [0.152, 0.1436, 0.14843], "b32_g1": [0.14977, 0.14261, 0.14451], "b64_g1": [0.13397, 0.13717, 0.13539],
       "b64_g4": [0.14327, 0.14101, 0.13925], "b64_g8": [0.14806, 0.1458, 0.14347]}
RULER_MEAN = {"b16_g1": 0.14801, "b32_g1": 0.14563, "b64_g1": 0.13551}
SD_ARM = {"b16_g1": 0.00422, "b32_g1": 0.00371, "b64_g1": 0.00160, "b64_g4": 0.00202, "b64_g8": 0.00229}
RHOS = [0.1428, 0.1470, 0.1547, 0.1560]
PRED = {arm: [s.B / (1 + (g - 1) * r) for r in RHOS] for arm, g in s.CLUSTERED.items()}


def on_piecewise(n):
    x = np.log2(n)
    lo, hi = ("b16_g1", "b32_g1") if x <= 5 else ("b32_g1", "b64_g1")
    x0 = 4 if x <= 5 else 5
    return RULER_MEAN[lo] + (x - x0) * (RULER_MEAN[hi] - RULER_MEAN[lo])


TRUTH = {"predicted": {**RULER_MEAN, "b64_g8": on_piecewise(31), "b64_g4": on_piecewise(44)},
         "no cost": {**RULER_MEAN, "b64_g8": RULER_MEAN["b64_g1"], "b64_g4": RULER_MEAN["b64_g1"]}}


def one(ys):
    means = {k: float(np.mean(v)) for k, v in ys.items()}
    sd, _ = s.pooled(ys)
    z = (means["b16_g1"] - means["b64_g1"]) / (sd * np.sqrt(1 / len(ys["b16_g1"]) + 1 / len(ys["b64_g1"])))
    void = not (z > s.SLOPE_Z and means["b16_g1"] > means["b32_g1"] > means["b64_g1"])
    out = {"void": void}
    for arm in s.CLUSTERED:
        r = s.read_arm(ys, arm, n_draw=3000)
        out[arm] = s.label(*r["ci95"], PRED[arm])
        d = means[arm] - means["b64_g1"]
        out[arm + "_diff_clear"] = d - 2.228 * sd * np.sqrt(2 / len(ys[arm])) > 0 if len(ys[arm]) == 3 else d - 2.060 * sd * np.sqrt(2 / len(ys[arm])) > 0
    return out


def run(truth, noise, reading, n_sim=1500, seed=0):
    rng = np.random.default_rng(seed)
    tally = {}
    for _ in range(n_sim):
        new = {k: (TRUTH[truth][k] + rng.normal(0, SD_ARM[k] if noise == "per-arm" else 0.00295, 3)).tolist() for k in OBS}
        ys = new if reading == "new" else {k: OBS[k] + new[k] for k in OBS}
        o = one(ys)
        for k, v in o.items():
            key = (k, v if isinstance(v, str) else bool(v))
            tally[key] = tally.get(key, 0) + 1
    return {k: v / n_sim for k, v in sorted(tally.items(), key=str)}


def q1_rates(d_true, noise, n_sim=4000, seed=1):
    """Question 1's label (score32.q1_label) on three new seeds when 8 x 8 truly sits d_true above 64 x 1."""
    import score32 as m
    rng = np.random.default_rng(seed)
    truth = {**RULER_MEAN, "b64_g8": RULER_MEAN["b64_g1"] + d_true, "b64_g4": on_piecewise(44)}
    t = {}
    for _ in range(n_sim):
        new = {k: (truth[k] + rng.normal(0, SD_ARM[k] if noise == "per-arm" else (noise if isinstance(noise, float) else 0.00295), 3)).tolist() for k in OBS}
        # score30.difference draws 2M t values a call; its interval is d +/- 2.228 s sqrt(2/3), computed directly here
        sd, _ = s.pooled(new)
        d = np.mean(new["b64_g8"]) - np.mean(new["b64_g1"])
        h = 2.228 * sd * np.sqrt(2 / 3)
        lab = m.q1_label(d - h, d + h)
        t[lab] = t.get(lab, 0) + 1
    return {k: v / n_sim for k, v in sorted(t.items())}


def main():
    lines = [f"predicted ranges: 8 x 8 {min(PRED['b64_g8']):.1f} to {max(PRED['b64_g8']):.1f}; 16 x 4 {min(PRED['b64_g4']):.1f} to {max(PRED['b64_g4']):.1f}",
             f"truth 'predicted': 8 x 8 mean {TRUTH['predicted']['b64_g8']:.5f}, 16 x 4 mean {TRUTH['predicted']['b64_g4']:.5f}"]
    for truth in TRUTH:
        for noise in ("per-arm", "pooled"):
            for reading in ("new", "six"):
                r = run(truth, noise, reading)
                lines.append(f"\n== truth: {truth} | seed noise: {noise} | reading: {reading} (1,500 simulated cards) ==")
                lines.append(f"  void by check 1 or 2: {r.get(('void', True), 0):.3f}")
                for arm in s.CLUSTERED:
                    labs = {k[1]: v for k, v in r.items() if k[0] == arm}
                    lines.append(f"  {arm}: " + ", ".join(f"{a} {b:.3f}" for a, b in labs.items()) + f" | direct difference from 64 x 1 clear of 0: {r.get((arm + '_diff_clear', True), 0):.3f}")
    lines.append("\n== Question 1 labels (score32.q1_label, three new seeds alone, 4,000 simulated cards a cell) ==")
    for d_true, name in ((on_piecewise(31) - RULER_MEAN["b64_g1"], "predicted size"), (0.005, "half the size"), (0.0025, "a quarter"), (0.0, "no cost")):
        for noise in ("per-arm", "pooled", 0.0044):
            r = q1_rates(d_true, noise)
            lines.append(f"  true difference {d_true:+.4f} ({name}) | noise {noise if isinstance(noise, str) else 'pooled x 1.5'}: " + ", ".join(f"{k} {v:.3f}" for k, v in r.items()))
    txt = "\n".join(lines)
    (HERE / "power32.out.txt").write_text(txt + "\n")
    print(txt)




if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
