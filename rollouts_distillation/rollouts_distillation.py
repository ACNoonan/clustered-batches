"""Section 4.10 of the note and Summary item 10: GRPO rollouts against on-policy distillation.

    python rollouts_distillation/rollouts_distillation.py      (needs numpy)

What is committed for these five experiments, and so what each row starts from:

MB-21 (GRPO rollouts)        analysis/mb21_posthoc.out.json, written by analysis/mb21_posthoc.py from
                             the gradient sketches. The sketches are not in this repository.
MB-26 (stale rollouts)       out/summary.json, one row per reading with its bootstrap interval.
MB-27 (distillation, step 0) out/summary.json, one row per loss form with its bootstrap interval.
MB-30, MB-32 (training)      out/summary.json, which holds each run's outcome (held-out KL per token,
                             mean of updates 80 to 100) and end accuracy. Arm means, differences, the
                             ruler fits and their redraw intervals are recomputed here from those
                             per-run values with the scorers' own seeds. The per-update logs are not
                             in this repository.

Every row is therefore SUMMARY or NOT-HERE. Nothing here is recomputed from gradients.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from check import ROOT, Table, exp_dir, load, main  # noqa: E402

S = "SUMMARY"
W = "§4.10"
SM = "Summary 10"

# Values as the note prints them. Each entry: key -> (section, printed value).
PRINTED = {
    # MB-21, table and text
    "21.groups": (W, "380"), "21.G": (W, "8"),
    "21.g.rho": (W, "−0.0003"), "21.g.deff": (W, "0.998"), "21.g.lo": (W, "0.997"), "21.g.hi": (W, "1.008"),
    "21.u_std.rho": (W, "+0.0007"), "21.u_std.deff": (W, "1.005"), "21.u_std.lo": (W, "1.000"), "21.u_std.hi": (W, "1.015"),
    "21.u_std.lo4": (W, "0.9996"), "21.u_std.hi4": (W, "1.0148"),
    "21.u_mean.rho": (W, "+0.0010"), "21.u_mean.deff": (W, "1.007"), "21.u_mean.lo": (W, "0.999"), "21.u_mean.hi": (W, "1.018"),
    "21.tok.rho_lo": (W, "+0.0011"), "21.tok.rho_hi": (W, "+0.0013"), "21.tok.deff_lo": (W, "1.007"), "21.tok.deff_hi": (W, "1.009"),
    "21.short.group": (W, "67"), "21.short.item": (W, "3320"), "21.short.len": (W, "2"),
    "21.g.M2": (W, "1,057"), "21.g.M2_drop": (W, "180"), "21.u_std.M2": (W, "272"), "21.u_std.M2_drop": (W, "162"),
    "21.drop.rho": (W, "0.00104"), "21.all.rho": (W, "0.00067"),
    "21.drop.deff": (W, "1.0073"), "21.drop.lo": (W, "0.9983"), "21.drop.hi": (W, "1.0158"),
    "21.drop.std_tok": (W, "1.0072"), "21.drop.mean_tok": (W, "1.0086"),
    "21.r.deff": (W, "1.0152"), "21.r.lo": (W, "1.0054"), "21.r.hi": (W, "1.0239"), "21.r.rho": (W, "0.0022"),
    "21.signal": (W, "0.2"), "21.M2_lo": (W, "86"), "21.M2_hi": (W, "272"),
    "21.range_lo": (W, "0.0007"), "21.range_hi": (W, "0.0023"),
    "21.grpo2": (W, "1.01"),
    "21.3b_acc": (W, "0.903"),
    # MB-26
    "26.steps": (W, "16"), "26.kl": (W, "0.54"), "26.deff": (W, "1.016"), "26.lo": (W, "1.004"), "26.hi": (W, "1.028"),
    "26.first3_lo": (W, "1.009"), "26.first3_hi": (W, "1.010"),
    "26.kl10": (W, "12.9"), "26.share": (W, "16%"), "26.noratio": (W, "0.864"),
    "26.ratio_lo": (W, "1.00"), "26.ratio_hi": (W, "1.05"),
    # MB-27
    "27.prompts": (W, "512"), "27.samples": (W, "8"), "27.pre": (W, "6"),
    "27.sf.rho": (W, "0.0305"), "27.sf.deff": (W, "1.213"), "27.sf.lo": (W, "1.198"), "27.sf.hi": (W, "1.230"), "27.sf.worth": (W, "6.6"),
    "27.an.rho": (W, "0.143"), "27.an.deff": (W, "2.00"), "27.an.lo": (W, "1.96"), "27.an.hi": (W, "2.04"), "27.an.worth": (W, "4.0"),
    "27.raw.deff": (W, "1.005"), "27.agree": (W, "6%"),
    "27.range_lo": (W, "1.21"), "27.range_hi": (W, "2.00"),
    "27.deff4": (W, "1.09"), "27.wang": (W, "26"),
    # MB-30
    "30.b16_g1": (W, "0.1480"), "30.b32_g1": (W, "0.1456"), "30.b64_g1": (W, "0.1355"), "30.b64_g8": (W, "0.1458"), "30.b64_g4": (W, "0.1412"),
    "30.g8.n": (W, "23.7"), "30.g8.lo": (W, "12.7"), "30.g8.hi": (W, "38.7"), "30.g8.plo": (W, "30.6"), "30.g8.phi": (W, "32.0"),
    "30.g4.n": (W, "39.4"), "30.g4.lo": (W, "23.9"), "30.g4.hi": (W, "70.9"), "30.g4.plo": (W, "43.6"), "30.g4.phi": (W, "44.8"),
    "30.sd": (W, "0.003"), "30.piece": (W, "30.7"), "30.gn8": (W, "30.7"), "30.gn4": (W, "42.7"),
    "30.rho0": (W, "0.147"), "30.rho30": (W, "0.155"), "30.rho100": (W, "0.156"),
    "30.updates": (W, "100"), "30.seeds": (W, "3"),
    # MB-32
    "32.d8": (W, "+0.0069"), "32.d8.lo": (W, "+0.0024"), "32.d8.hi": (W, "+0.0115"), "32.mb30d": (W, "+0.0103"),
    "32.d4": (W, "+0.0054"), "32.d4.lo": (W, "+0.0009"), "32.d4.hi": (W, "+0.0099"),
    "32.g4.n": (W, "38.6"), "32.g4.lo": (W, "29.2"), "32.g4.hi": (W, "52.5"),
    "32.g8.n": (W, "27.7"), "32.g8.lo": (W, "20.5"), "32.g8.hi": (W, "36.8"),
    "32.six8": (W, "+0.0086"), "32.six4": (W, "+0.0055"),
    "32.piece4": (W, "41.9"), "32.piece8": (W, "33.2"), "32.pred4": (W, "44"), "32.pred8": (W, "31"),
    "32.sd64": (W, "0.0039"), "32.sdpool": (W, "0.0025"), "32.own.lo": (W, "+0.0001"), "32.own.hi": (W, "+0.0138"),
    "32.two_se": (W, "2"),
    # accuracy, read post hoc
    "acc30.64": (W, "0.650"), "acc30.8": (W, "0.608"), "acc30.4": (W, "0.622"), "acc30.d": (W, "4.2"), "acc30.lo": (W, "0.4"), "acc30.hi": (W, "7.9"),
    "acc30.sd": (W, "0.020"), "acc30.df": (W, "10"), "acc30.p": (W, "0.03"), "acc30.r": (W, "−0.75"), "acc30.runs": (W, "15"),
    "acc32.64": (W, "0.626"), "acc32.8": (W, "0.594"), "acc32.d": (W, "3.3"), "acc32.lo": (W, "−1.1"), "acc32.hi": (W, "7.6"), "acc32.p": (W, "0.13"),
    "acc6.d": (W, "3.7"), "acc6.lo": (W, "1.1"), "acc6.hi": (W, "6.3"),
    # Summary item 10
    "s.21": (SM, "1.005"), "s.21drop": (SM, "1.0073"), "s.21r": (SM, "1.0152"),
    "s.27sf": (SM, "1.213"), "s.27sf.lo": (SM, "1.198"), "s.27sf.hi": (SM, "1.230"),
    "s.27an": (SM, "2.00"), "s.27an.lo": (SM, "1.96"), "s.27an.hi": (SM, "2.04"),
    "s.30n": (SM, "23.7"), "s.30lo": (SM, "12.7"), "s.30hi": (SM, "38.7"), "s.30pred": (SM, "31"),
    "s.32d": (SM, "+0.0069"), "s.32lo": (SM, "+0.0024"), "s.32hi": (SM, "+0.0115"),
    "s.32n": (SM, "38.6"), "s.32nlo": (SM, "29.2"), "s.32nhi": (SM, "52.5"), "s.32pred": (SM, "44"),
}


# ---- Student t without scipy ---------------------------------------------------------------------

def _betacf(a, b, x):
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 400):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                    -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
            c = 1.0 + num / c
            c = c if abs(c) > 1e-300 else 1e-300
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return h


def _betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1 - x) / b


def t_two_sided_p(t, df):
    return _betainc(df / 2, 0.5, df / (df + t * t))


def t_quantile_975(df):
    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_two_sided_p(mid, df) > 0.05 else (lo, mid)
    return (lo + hi) / 2


# ---- the training scorer (ported from MB-30's score30.py) -----------------------------------------

RULER = {"b16_g1": 16, "b32_g1": 32, "b64_g1": 64}
CLUSTERED = {"b64_g8": 8, "b64_g4": 4}
ARMS = list(RULER) + list(CLUSTERED)
B = 64


def fit(means):
    x = np.log2([RULER[k] for k in RULER])
    b, a = np.polyfit(x, np.array([means[k] for k in RULER]), 1)
    return a, b


def pooled(ys):
    df = sum(len(v) - 1 for v in ys.values())
    return float(np.sqrt(sum((len(v) - 1) * np.var(v, ddof=1) for v in ys.values()) / df)), df


def piecewise(means, y):
    x = np.log2([RULER[k] for k in RULER])
    m = [means[k] for k in RULER]
    i = 0 if y >= m[1] else 1
    return float(2.0 ** (x[i] + (y - m[i]) / (m[i + 1] - m[i]) * (x[i + 1] - x[i])))


def read_arm(ys, arm, n_draw=20000, seed=1):
    """N_eff on the straight-line ruler, with the scorer's redraw interval (same seed, same order of draws)."""
    means = {k: float(np.mean(v)) for k, v in ys.items()}
    a, b = fit(means)
    s, df = pooled(ys)
    rng = np.random.default_rng(seed)
    d = {k: means[k] + s / np.sqrt(len(ys[k])) * rng.standard_t(df, n_draw) for k in list(RULER) + [arm]}
    x = np.log2([RULER[k] for k in RULER])
    Y = np.stack([d[k] for k in RULER])
    bb = ((x - x.mean())[:, None] * (Y - Y.mean(0))).sum(0) / ((x - x.mean()) ** 2).sum()
    aa = Y.mean(0) - bb * x.mean()
    ok = bb < 0
    ne = np.sort(np.where(ok, 2.0 ** np.clip((d[arm] - aa) / np.where(ok, bb, -1.0), -20, 20), np.inf))
    return float(2.0 ** ((means[arm] - a) / b)), float(ne[int(0.025 * n_draw)]), float(ne[int(0.975 * n_draw)])


def difference(ys, arm, ref="b64_g1"):
    """Arm mean minus the 64 x 1 arm's, pooled-sd Student-t interval. The scorer took its t quantile from
    2 million seeded draws; the same draws are made here."""
    s, df = pooled(ys)
    d = float(np.mean(ys[arm]) - np.mean(ys[ref]))
    tq = float(np.percentile(np.random.default_rng(7).standard_t(df, 2_000_000), 97.5))
    h = tq * s * math.sqrt(1 / len(ys[arm]) + 1 / len(ys[ref]))
    return d, d - h, d + h


def acc_by_arm(runs):
    acc = {}
    for r in runs:
        acc.setdefault(r["arm"], []).append(r["accuracy_end"])
    return acc


def acc_read(acc, a="b64_g1", b="b64_g8"):
    """The post-hoc accuracy comparison: pooled seed sd over the five arms, exact Student t."""
    s, df = pooled(acc)
    n = len(acc[a])
    se = s * math.sqrt(2 / n)
    d = float(np.mean(acc[a]) - np.mean(acc[b]))
    tq = t_quantile_975(df)
    return {"d": d, "lo": d - tq * se, "hi": d + tq * se, "p": t_two_sided_p(d / se, df), "sd": s, "df": df}


# ---- rows ----------------------------------------------------------------------------------------

KNOWN = {'26.ratio_hi': 'the highest of the 40 readings is 1.06 (clipped Dr. GRPO weighting, 4 stale steps); the note prints 1.00 to 1.05',
         '21.range_hi': "the largest reading is 0.0022; the note's 0.0023 is a last-digit slip", '21.grpo2': "the GRPO design effect is 1.005, which rounds to 1.00; the note's table in the same section prints 1.005", 'acc30.lo': 'the low end is 0.45, which rounds to 0.5; the note truncated it'}


def P(t, key, what, value, source, level=S, note="", known=""):
    where, printed = PRINTED[key]
    t.row(where, what, printed, value, source, level, note, KNOWN.get(key, known))


def mb21(t):
    f = ROOT / "analysis" / "mb21_posthoc.out.json"
    d = load(f)
    A, D = d["all_groups"], d["short_group_dropped"]
    P(t, "21.groups", "MB-21 mixed groups", d["P"], f)
    P(t, "21.G", "MB-21 rollouts per group", d["G"], f)
    t.info(W, "MB-21 groups entering the estimate", f"{A['u_std']['groups_used']} of {d['P']} (whole blocks of 16)", f)
    for k, name in (("g", "raw log-probability gradient"), ("u_std", "GRPO"), ("u_mean", "Dr. GRPO")):
        P(t, f"21.{k}.rho", f"MB-21 {name}: rho", A[k]["rho"], f)
        P(t, f"21.{k}.deff", f"MB-21 {name}: DEFF at G = 8", A[k]["deff"], f)
        P(t, f"21.{k}.lo", f"MB-21 {name}: interval, low end", A[k]["deff_ci95"][0], f)
        P(t, f"21.{k}.hi", f"MB-21 {name}: interval, high end", A[k]["deff_ci95"][1], f)
    P(t, "21.u_std.lo4", "MB-21 GRPO: interval as in the text, low end", A["u_std"]["deff_ci95"][0], f)
    P(t, "21.u_std.hi4", "MB-21 GRPO: interval as in the text, high end", A["u_std"]["deff_ci95"][1], f)
    tok = [A["u_std_tok"], A["u_mean_tok"]]
    P(t, "21.tok.rho_lo", "MB-21 token-level loss: rho, low end", min(x["rho"] for x in tok), f)
    P(t, "21.tok.rho_hi", "MB-21 token-level loss: rho, high end", max(x["rho"] for x in tok), f)
    P(t, "21.tok.deff_lo", "MB-21 token-level loss: DEFF, low end", min(x["deff"] for x in tok), f)
    P(t, "21.tok.deff_hi", "MB-21 token-level loss: DEFF, high end", max(x["deff"] for x in tok), f)

    (grp, lengths, _, item), = d["lengths_le_3"]
    P(t, "21.short.group", "post hoc: mixed group with the short rollout", grp, f)
    P(t, "21.short.item", "post hoc: its GSM8K index", item, f)
    P(t, "21.short.len", "post hoc: tokens in the short rollout", min(lengths), f)
    P(t, "21.g.M2", "post hoc: M2 of g, all groups", A["g"]["M2"], f)
    P(t, "21.g.M2_drop", "post hoc: M2 of g, group removed", D["g"]["M2"], f)
    P(t, "21.u_std.M2", "post hoc: M2 of u_std, all groups", A["u_std"]["M2"], f)
    P(t, "21.u_std.M2_drop", "post hoc: M2 of u_std, group removed", D["u_std"]["M2"], f)
    P(t, "21.drop.rho", "post hoc: primary rho, group removed", D["u_std"]["rho"], f)
    P(t, "21.all.rho", "post hoc: primary rho, all groups", A["u_std"]["rho"], f)
    t.info(W, "post hoc: 'raises the primary correlation by about a third'",
           f"removed/all = {D['u_std']['rho'] / A['u_std']['rho']:.2f}: the rise is {100 * (D['u_std']['rho'] / A['u_std']['rho'] - 1):.0f}% of the "
           f"all-groups value and {100 * (1 - A['u_std']['rho'] / D['u_std']['rho']):.0f}% of the new value", f)
    P(t, "21.drop.deff", "post hoc: DEFF_u, group removed", D["u_std"]["deff"], f)
    P(t, "21.drop.lo", "post hoc: DEFF_u interval, low end", D["u_std"]["deff_ci95"][0], f)
    P(t, "21.drop.hi", "post hoc: DEFF_u interval, high end", D["u_std"]["deff_ci95"][1], f)
    P(t, "21.drop.std_tok", "post hoc: token-sum GRPO weighting, group removed", D["u_std_tok"]["deff"], f)
    P(t, "21.drop.mean_tok", "post hoc: token-sum Dr. GRPO weighting, group removed", D["u_mean_tok"]["deff"], f)
    P(t, "21.r.deff", "post hoc: raw reward, no baseline: DEFF", A["r"]["deff"], f)
    P(t, "21.r.lo", "post hoc: raw reward interval, low end", A["r"]["deff_ci95"][0], f)
    P(t, "21.r.hi", "post hoc: raw reward interval, high end", A["r"]["deff_ci95"][1], f)
    P(t, "21.r.rho", "post hoc: raw reward rho", A["r"]["rho"], f)
    t.info(W, "'the zero-sum group baseline halves' the correlation",
           f"rho raw reward {A['r']['rho']:.5f}; Dr. GRPO {A['u_mean']['rho']:.5f}; GRPO {A['u_std']['rho']:.5f}", f)
    P(t, "21.signal", "shared signal per prompt, squared norm (c of u_std; raw reward reads "
      f"{A['r']['c']:.3f})", A["u_std"]["c"], f)
    m2 = [A[k]["M2"] for k in ("r", "u_std")]
    P(t, "21.M2_lo", "per-rollout squared norm, low end (raw reward)", min(m2), f)
    P(t, "21.M2_hi", "per-rollout squared norm, high end (GRPO)", max(m2), f)
    rw = [A[k]["rho"] for k in ("u_std", "u_mean", "u_std_tok", "u_mean_tok", "r", "r_tok")]
    P(t, "21.range_lo", "rho 'here', reward-weighted readings, low end", min(rw), f)
    P(t, "21.range_hi", "rho 'here', reward-weighted readings, high end", max(rw), f,
      note="the largest reward-weighted rho in the file is the raw-reward one")
    P(t, "21.grpo2", "'GRPO (1.01)': the GRPO design effect at two decimals", A["u_std"]["deff"], f,
      note=f"the all-groups primary; with the short group removed it is {D['u_std']['deff']:.4f}")
    P(t, "21.3b_acc", "3B run: accuracy at which too few groups were mixed", None, "experiments/…MB-21…", "NOT-HERE",
      note="no output of the 3B run is committed")
    P(t, "s.21", "MB-21 design effect of a group of 8", A["u_std"]["deff"], f)
    P(t, "s.21drop", "MB-21 without the 2-token outlier", D["u_std"]["deff"], f)
    P(t, "s.21r", "MB-21 raw reward, no group baseline", A["r"]["deff"], f)


def mb26(t):
    f = exp_dir("MB-26") / "out" / "summary.json"
    d = load(f)
    rows = d["rows"]
    get = lambda lr, arm, step, kind, w: next(r for r in rows if (r["lr"], r["arm"], r["t"], r["kind"], r["w"]) == (lr, arm, step, kind, w))  # noqa: E731
    p = get("1e-06", "stale", 16, "clip", "u_std_tok")
    assert p == d["primary"]
    P(t, "26.steps", "MB-26 primary reading: stale steps", p["t"], f)
    P(t, "26.kl", "MB-26 drift after 16 steps at 1e-6, nats per rollout", p["kl_per_rollout"], f)
    P(t, "26.deff", "MB-26 clipped surrogate: DEFF", p["deff"], f)
    P(t, "26.lo", "MB-26 clipped surrogate: interval, low end", p["deff_ci95"][0], f)
    P(t, "26.hi", "MB-26 clipped surrogate: interval, high end", p["deff_ci95"][1], f)
    first = [get("1e-06", "stale", s, "clip", "u_std_tok")["deff"] for s in (1, 2, 3)]
    P(t, "26.first3_lo", "MB-26 first three stale steps: DEFF, low end", min(first), f)
    P(t, "26.first3_hi", "MB-26 first three stale steps: DEFF, high end", max(first), f)
    t.info(SM, "'stays within 1.02 after 16 optimizer steps on stale rollouts'",
           f"primary DEFF {p['deff']:.4f}; its interval reaches {p['deff_ci95'][1]:.4f}; "
           f"mean-token weighting reads {get('1e-06', 'stale', 16, 'clip', 'u_std')['deff']:.4f}", f)
    P(t, "26.kl10", "MB-26 at 1e-5: drift after one step, nats per rollout", get("1e-05", "stale", 1, "raw", "g")["kl_per_rollout"], f)
    P(t, "26.share", "MB-26 at 1e-5, one step: share of the raw gradient siblings have in common, %", 100 * get("1e-05", "stale", 1, "raw", "g")["s"], f)
    P(t, "26.noratio", "MB-26 at 1e-5, one step: reading with the importance ratio dropped", get("1e-05", "stale", 1, "raw", "u_std_tok")["deff"], f,
      note=f"token-sum weighting; mean-token weighting reads {get('1e-05', 'stale', 1, 'raw', 'u_std')['deff']:.4f}")
    with_ratio = [r["deff"] for r in rows if r["lr"] == "1e-05" and r["kind"] in ("clip", "is")]
    P(t, "26.ratio_lo", f"MB-26 at 1e-5, ratio in place: lowest of {len(with_ratio)} readings", min(with_ratio), f,
      note="every clipped-surrogate and importance-weighted reading at 1e-5: both arms, all steps, all five weightings")
    no_mean = [r["deff"] for r in rows if r["lr"] == "1e-05" and r["kind"] in ("clip", "is") and "u_mean" not in r["w"]]
    P(t, "26.ratio_hi", f"MB-26 at 1e-5, ratio in place: highest of {len(with_ratio)} readings", max(with_ratio), f,
      note=f"the highest is the clipped Dr. GRPO weighting after 4 stale steps; without the two Dr. GRPO weightings the highest is {max(no_mean):.4f}")


def mb27(t):
    f = exp_dir("MB-27") / "out" / "summary.json"
    d = load(f)
    row = {(r["kind"], r["norm"]): r for r in d["rows"]}
    sf, an, raw = row["sf", "sum"], row["an", "sum"], row["raw", "sum"]
    P(t, "27.prompts", "MB-27 prompts", d["prompts"], f)
    P(t, "27.samples", "MB-27 samples per prompt", d["check"]["samples"] / d["check"]["prompts"], f)
    n_pre = sum(v["passed"] for v in d["preconditions"].values())
    P(t, "27.pre", "MB-27 preconditions passed", None, f, "NOT-HERE",
      note=f"the summary records {n_pre} of {len(d['preconditions'])} passed; the sixth is the job's self-test, whose log is not committed")
    for k, r, name in (("sf", sf, "score-function form"), ("an", an, "analytic KL")):
        P(t, f"27.{k}.rho", f"MB-27 {name}: rho", r["rho"], f)
        P(t, f"27.{k}.deff", f"MB-27 {name}: DEFF at G = 8", r["deff"], f)
        P(t, f"27.{k}.lo", f"MB-27 {name}: interval, low end", r["deff_ci95"][0], f)
        P(t, f"27.{k}.hi", f"MB-27 {name}: interval, high end", r["deff_ci95"][1], f)
        P(t, f"27.{k}.worth", f"MB-27 {name}: effective prompts per 8 samples", 8 / r["deff"], f)
    P(t, "27.raw.deff", "MB-27 raw unweighted score (control): DEFF", raw["deff"], f)
    idn = d["check"]["5_identity"]
    P(t, "27.agree", "MB-27 sibling inner products across forms: largest gap, %",
      100 * max(abs(idn["sa_over_aa"] - 1), abs(idn["ss_over_aa"] - 1)), f)
    P(t, "27.range_lo", "distillation range, low end (score-function form)", sf["deff"], f)
    P(t, "27.range_hi", "distillation range, high end (analytic KL)", an["deff"], f)
    P(t, "27.deff4", "score-function form at 4 samples a prompt: 1 + 3 rho", 1 + 3 * sf["rho"], f)
    P(t, "27.wang", "4 prompts x 64 samples at the analytic rho: 256 / (1 + 63 rho)", 256 / (1 + 63 * an["rho"]), f)
    P(t, "s.27sf", "MB-27 score-function form: DEFF", sf["deff"], f)
    P(t, "s.27sf.lo", "MB-27 score-function form: low end", sf["deff_ci95"][0], f)
    P(t, "s.27sf.hi", "MB-27 score-function form: high end", sf["deff_ci95"][1], f)
    P(t, "s.27an", "MB-27 analytic KL: DEFF", an["deff"], f)
    P(t, "s.27an.lo", "MB-27 analytic KL: low end", an["deff_ci95"][0], f)
    P(t, "s.27an.hi", "MB-27 analytic KL: high end", an["deff_ci95"][1], f)
    return round(an["rho"], 4)


def training(t, rho27):
    f30 = exp_dir("MB-30") / "out" / "summary.json"
    f32 = exp_dir("MB-32") / "out" / "summary.json"
    d30, d32 = load(f30), load(f32)
    old, new = d30["outcomes"], d32["outcomes_new"]
    assert d32["outcomes_old"] == old, "MB-32's copy of the old seeds differs from MB-30's outcomes"
    six = {k: list(old[k]) + list(new[k]) for k in ARMS}
    note = "from the per-run outcomes in the summary"

    # MB-30, seeds 0 to 2
    m = {k: float(np.mean(old[k])) for k in ARMS}
    P(t, "30.updates", "MB-30 updates per run", min(r["steps"] for r in d30["runs"]), f30)
    P(t, "30.seeds", "MB-30 seeds per arm", min(len(v) for v in old.values()), f30)
    for k in ARMS:
        P(t, f"30.{k}", f"MB-30 held-out KL, arm {k}", m[k], f30, note=note)
    P(t, "30.sd", "MB-30 pooled seed sd", pooled(old)[0], f30, note=note)
    rhos = [rho27] + [d30["rho"][k]["rho"] for k in ("t0", "t30", "t100")]
    pred = {g: sorted(B / (1 + (g - 1) * r) for r in rhos) for g in (8, 4)}
    for arm, g, tag in (("b64_g8", 8, "g8"), ("b64_g4", 4, "g4")):
        n, lo, hi = read_arm(old, arm)
        name = f"{64 // g} x {g}"
        P(t, f"30.{tag}.n", f"MB-30 {name}: effective separate-prompt samples", n, f30, note=note)
        P(t, f"30.{tag}.lo", f"MB-30 {name}: redraw interval, low end", lo, f30, note="20,000 redraws, the scorer's seed")
        P(t, f"30.{tag}.hi", f"MB-30 {name}: redraw interval, high end", hi, f30)
        P(t, f"30.{tag}.plo", f"MB-30 {name}: predicted, low end", pred[g][0], f30,
          note="64 / (1 + (G - 1) rho) over MB-27's rho and the three probe readings stored in the summary")
        P(t, f"30.{tag}.phi", f"MB-30 {name}: predicted, high end", pred[g][-1], f30)
        if arm == "b64_g8":
            P(t, "s.30n", "MB-30 8 x 8: effective samples", n, f30)
            P(t, "s.30lo", "MB-30 8 x 8: low end", lo, f30)
            P(t, "s.30hi", "MB-30 8 x 8: high end", hi, f30)
    P(t, "30.piece", "MB-30 8 x 8: joining the three ruler points", piecewise(m, m["b64_g8"]), f30, note=note)
    g2 = d30["grad_noise"]["mean_sq_norm"]
    V, S0 = np.polyfit(np.array([1 / RULER[k] for k in RULER]), np.array([g2[k] for k in RULER]), 1)
    P(t, "30.gn8", "MB-30 8 x 8: read from squared gradient norms", V / (g2["b64_g8"] - S0), f30,
      note="from each arm's mean squared gradient norm as the scorer stored it; per-update norms are not committed")
    P(t, "30.gn4", "MB-30 16 x 4: read from squared gradient norms", V / (g2["b64_g4"] - S0), f30)
    for k, key in (("t0", "30.rho0"), ("t30", "30.rho30"), ("t100", "30.rho100")):
        P(t, key, f"MB-30 rho probe at update {d30['rho'][k]['t']}", d30["rho"][k]["rho"], f30, note="read from the summary; the probe's sketches are not committed")
    mid = lambda g: (pred[g][0] + pred[g][-1]) / 2  # noqa: E731
    P(t, "s.30pred", "8 x 8 predicted (middle of the predicted range)", mid(8), f30)
    P(t, "s.32pred", "16 x 4 predicted (middle of the predicted range)", mid(4), f30)
    P(t, "32.pred8", "8 x 8 predicted (middle of the predicted range)", mid(8), f30)
    P(t, "32.pred4", "16 x 4 predicted (middle of the predicted range)", mid(4), f30)

    # MB-32, seeds 3 to 5 alone
    d8, d4, d8old = difference(new, "b64_g8"), difference(new, "b64_g4"), difference(old, "b64_g8")
    P(t, "32.d8", "MB-32 8 x 8 minus 64 x 1, seeds 3-5", d8[0], f32, note=note)
    P(t, "32.d8.lo", "MB-32 8 x 8 minus 64 x 1: low end", d8[1], f32)
    P(t, "32.d8.hi", "MB-32 8 x 8 minus 64 x 1: high end", d8[2], f32)
    P(t, "32.mb30d", "MB-30's 8 x 8 minus 64 x 1, seeds 0-2", d8old[0], f30, note=note)
    t.info(W, "'the new seeds give two thirds of MB-30's difference'", f"{d8[0]:.4f} / {d8old[0]:.4f} = {d8[0] / d8old[0]:.2f}", f32)
    P(t, "32.d4", "MB-32 16 x 4 minus 64 x 1, seeds 3-5", d4[0], f32, note=note)
    P(t, "32.d4.lo", "MB-32 16 x 4 minus 64 x 1: low end", d4[1], f32)
    P(t, "32.d4.hi", "MB-32 16 x 4 minus 64 x 1: high end", d4[2], f32)
    P(t, "s.32d", "MB-32 held-out KL above 64 separate prompts", d8[0], f32)
    P(t, "s.32lo", "MB-32 difference: low end", d8[1], f32)
    P(t, "s.32hi", "MB-32 difference: high end", d8[2], f32)
    P(t, "32.sd64", "MB-32 seed sd of the 64 x 1 arm, new seeds", float(np.std(new["b64_g1"], ddof=1)), f32, note=note)
    P(t, "32.sdpool", "MB-32 pooled seed sd, new seeds", pooled(new)[0], f32, note=note)
    two = {k: new[k] for k in ("b64_g1", "b64_g8")}
    s2, df2 = pooled(two)
    h = t_quantile_975(df2) * s2 * math.sqrt(2 / 3)
    P(t, "32.own.lo", "MB-32 difference with only the two arms' own spread: low end", d8[0] - h, f32,
      note=f"Student t on {df2} degrees of freedom, the two arms' pooled sd")
    P(t, "32.own.hi", "MB-32 difference with only the two arms' own spread: high end", d8[0] + h, f32)

    # six seeds
    m6 = {k: float(np.mean(six[k])) for k in ARMS}
    for arm, tag, name in (("b64_g4", "g4", "16 x 4"), ("b64_g8", "g8", "8 x 8")):
        n, lo, hi = read_arm(six, arm)
        P(t, f"32.{tag}.n", f"six seeds, {name}: effective separate-prompt samples", n, f32, note=note)
        P(t, f"32.{tag}.lo", f"six seeds, {name}: low end", lo, f32)
        P(t, f"32.{tag}.hi", f"six seeds, {name}: high end", hi, f32)
        if arm == "b64_g4":
            P(t, "s.32n", "six seeds, 16 x 4 trains like", n, f32)
            P(t, "s.32nlo", "six seeds, 16 x 4: low end", lo, f32)
            P(t, "s.32nhi", "six seeds, 16 x 4: high end", hi, f32)
    P(t, "32.six8", "six seeds, 8 x 8 minus 64 x 1", m6["b64_g8"] - m6["b64_g1"], f32, note=note)
    P(t, "32.six4", "six seeds, 16 x 4 minus 64 x 1", m6["b64_g4"] - m6["b64_g1"], f32, note=note)
    P(t, "32.piece4", "six seeds, 16 x 4: joining the ruler points", piecewise(m6, m6["b64_g4"]), f32, note=note)
    P(t, "32.piece8", "six seeds, 8 x 8: joining the ruler points", piecewise(m6, m6["b64_g8"]), f32, note=note)
    s6, _ = pooled(six)
    P(t, "32.two_se", "six seeds: the two clustered arms differ by, standard errors",
      (m6["b64_g8"] - m6["b64_g4"]) / (s6 * math.sqrt(2 / 6)), f32, note="pooled seed sd over the five arms")

    # the stored aggregates must agree with what was recomputed
    chk = [(d30["arms"]["b64_g8"]["n_eff"], read_arm(old, "b64_g8")[0]), (d30["arms"]["b64_g8"]["ci95"][0], read_arm(old, "b64_g8")[1]),
           (d32["q2"]["ci95"][1], read_arm(six, "b64_g4")[2]), (d32["q1"]["ci95"][0], d8[1]), (d30["pooled_sd"], pooled(old)[0])]
    worst = max(abs(a - b) / abs(a) for a, b in chk)
    t.info(W, "recomputed against the scorers' stored aggregates", f"largest relative difference over {len(chk)} values: {worst:.1e}", f32)

    # accuracy at update 100, read post hoc
    a30, a32 = acc_by_arm(d30["runs"]), acc_by_arm(d32["runs"])
    a6 = {k: a30[k] + a32[k] for k in a30}
    acc_note = "each run's accuracy at update 100 as stored in the summary; the note's analysis script is not in analysis/"
    r30, r32, r6 = acc_read(a30), acc_read(a32), acc_read(a6)
    P(t, "acc30.runs", "MB-30 runs with a recorded accuracy", len(d30["runs"]), f30)
    P(t, "acc30.64", "MB-30 accuracy, 64 x 1", float(np.mean(a30["b64_g1"])), f30, note=acc_note)
    P(t, "acc30.8", "MB-30 accuracy, 8 x 8", float(np.mean(a30["b64_g8"])), f30)
    P(t, "acc30.4", "MB-30 accuracy, 16 x 4", float(np.mean(a30["b64_g4"])), f30)
    P(t, "acc30.d", "MB-30 accuracy difference, points", 100 * r30["d"], f30)
    P(t, "acc30.lo", "MB-30 accuracy difference: low end", 100 * r30["lo"], f30)
    P(t, "acc30.hi", "MB-30 accuracy difference: high end", 100 * r30["hi"], f30)
    P(t, "acc30.sd", "MB-30 accuracy: pooled seed sd", r30["sd"], f30)
    P(t, "acc30.df", "MB-30 accuracy: degrees of freedom", r30["df"], f30)
    P(t, "acc30.p", "MB-30 accuracy difference: p", r30["p"], f30)
    kl = np.concatenate([old[k] for k in ARMS])
    ac = np.concatenate([a30[k] for k in ARMS])
    P(t, "acc30.r", "MB-30: accuracy against held-out KL over the 15 runs, r", float(np.corrcoef(kl, ac)[0, 1]), f30)
    P(t, "acc32.64", "MB-32 accuracy, 64 x 1", float(np.mean(a32["b64_g1"])), f32, note=acc_note)
    P(t, "acc32.8", "MB-32 accuracy, 8 x 8", float(np.mean(a32["b64_g8"])), f32)
    P(t, "acc32.d", "MB-32 accuracy difference, points", 100 * r32["d"], f32)
    P(t, "acc32.lo", "MB-32 accuracy difference: low end", 100 * r32["lo"], f32)
    P(t, "acc32.hi", "MB-32 accuracy difference: high end", 100 * r32["hi"], f32)
    P(t, "acc32.p", "MB-32 accuracy difference: p", r32["p"], f32)
    P(t, "acc6.d", "six seeds: accuracy difference, points", 100 * r6["d"], f32)
    P(t, "acc6.lo", "six seeds: accuracy difference, low end", 100 * r6["lo"], f32)
    P(t, "acc6.hi", "six seeds: accuracy difference, high end", 100 * r6["hi"], f32)


def build():
    t = Table("Sections 4.10 and Summary item 10: GRPO rollouts against on-policy distillation")
    mb21(t)
    mb26(t)
    rho27 = mb27(t)
    training(t, rho27)
    used = {(r[0], r[2]) for r in t.rows}
    assert all((w, p) in used for w, p in PRINTED.values()), "a printed value has no row"
    return t


if __name__ == "__main__":
    main(build)
