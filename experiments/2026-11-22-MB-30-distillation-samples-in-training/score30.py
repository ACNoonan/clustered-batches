"""MB-30 scorer, run on the laptop.

    python score30.py --runs RUNS/main [--out out]     reads each run's run.json and rho/rho_t*.json, labels the card
    python score30.py --selftest

Outcome of a run: its held-out KL per token, averaged over the five evaluations at updates 80, 85, 90, 95, 100.

Ruler: the three arms with 1 sample per prompt (16, 32, 64 samples per update). A straight line is fitted to the
arm means against log2(samples per update):  y = a + b·log2(N).  A clustered arm with mean outcome y_c reads

    N_eff = 2 ^ ((y_c − a) / b)

the number of separate-prompt samples per update that reaches the same outcome. The prediction is
N_pred = 64 / (1 + (G − 1)·rho), over the rho readings (MB-27's step 0, and this run's updates 0, 30 and 100).

Interval: the seed-to-seed standard deviation s is pooled over the five arms (equal-variance assumption; the per-arm
values are printed). Each arm mean is redrawn as mean + s/√n · t (Student t on the pooled degrees of freedom), the
line refitted and N_eff re-read, 20,000 times; the interval is the 2.5th to 97.5th percentile. A redraw in which the
ruler has no downward slope gives no N_eff; if more than 2.5% of redraws do that, the interval is unbounded.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RULER = {"b16_g1": 16, "b32_g1": 32, "b64_g1": 64}
CLUSTERED = {"b64_g8": 8, "b64_g4": 4}
PRIMARY = "b64_g8"
B, WINDOW, MB27_RHO, MB27_KL = 64, (80, 100), 0.1428, 0.198
SLOPE_Z = 3.0                  # check 1: 16 against 64 per update must differ by this many standard errors


def outcome(run):
    v = [e["held_kl_per_token"] for e in run["evals"] if WINDOW[0] <= e["t"] <= WINDOW[1]]
    assert len(v) == 5, "evaluations at updates 80, 85, 90, 95 and 100"
    return float(np.mean(v))


def fit(means):
    x = np.log2([RULER[k] for k in RULER])
    y = np.array([means[k] for k in RULER])
    b, a = np.polyfit(x, y, 1)
    return a, b


def pooled(ys):
    df = sum(len(v) - 1 for v in ys.values())
    return float(np.sqrt(sum((len(v) - 1) * np.var(v, ddof=1) for v in ys.values()) / df)), df


def piecewise(means, y):
    """N_eff from joining the ruler's three means with straight segments in log2(N) (the nearer segment is extended
    beyond the ends). Reported beside the straight-line reading."""
    x = np.log2([RULER[k] for k in RULER])
    m = [means[k] for k in RULER]
    i = 0 if y >= m[1] else 1
    if m[i + 1] >= m[i]:
        return None
    return float(2.0 ** (x[i] + (y - m[i]) / (m[i + 1] - m[i]) * (x[i + 1] - x[i])))


def read_arm(ys, arm, n_draw=20000, seed=1, per_arm=False):
    """per_arm: each arm mean is redrawn with its own seed sd (Student t on its own n − 1), not the pooled one."""
    means = {k: float(np.mean(v)) for k, v in ys.items()}
    a, b = fit(means)
    s, df = pooled(ys)
    rng = np.random.default_rng(seed)
    keys = list(RULER) + [arm]
    if per_arm:
        d = {k: means[k] + np.std(ys[k], ddof=1) / np.sqrt(len(ys[k])) * rng.standard_t(len(ys[k]) - 1, n_draw) for k in keys}
    else:
        d = {k: means[k] + s / np.sqrt(len(ys[k])) * rng.standard_t(df, n_draw) for k in keys}
    x = np.log2([RULER[k] for k in RULER])
    Y = np.stack([d[k] for k in RULER])                              # [3, n_draw]
    bb = ((x - x.mean())[:, None] * (Y - Y.mean(0))).sum(0) / ((x - x.mean()) ** 2).sum()
    aa = Y.mean(0) - bb * x.mean()
    ok = bb < 0
    ne = np.sort(np.where(ok, 2.0 ** np.clip((d[arm] - aa) / np.where(ok, bb, -1.0), -20, 20), np.inf))   # no slope: counted in the upper tail
    undefined = float(1 - ok.mean())
    lo, hi = (0.0, float("inf")) if undefined > 0.025 else (float(ne[int(0.025 * n_draw)]), float(ne[int(0.975 * n_draw)]))
    return {"n_eff": float(2.0 ** ((means[arm] - a) / b)) if b < 0 else None, "ci95": [lo, hi], "redraws_without_slope": undefined}


def label(lo, hi, pred):
    holds_pred = lo <= max(pred) and hi >= min(pred)
    holds_64 = lo <= B <= hi
    if holds_pred and not holds_64:
        return "CONVERTS"
    if holds_64 and not holds_pred:
        return "NO COST"
    if not holds_64 and not holds_pred:
        return "COST, NOT THE PREDICTED SIZE" if hi < B else "UNRESOLVED"
    return "UNRESOLVED"


def grad_noise(g2):
    """An independent record of the same thing, from the updates themselves. A step's squared gradient norm before
    clipping averages  S + V/N  (S: the true gradient's squared size, V: one sample's variance, N: separate samples).
    S and V are fitted on the three ruler arms against 1/N; a clustered arm's mean then reads N = V/(mean − S).
    Reported, not gated: S and V drift over the run, and the arms' students differ late on."""
    x = np.array([1 / RULER[k] for k in RULER])
    V, S = np.polyfit(x, np.array([g2[k] for k in RULER]), 1)
    return {"S": float(S), "V": float(V), "mean_sq_norm": g2,
            "n_eff": {k: (float(V / (g2[k] - S)) if g2[k] > S and V > 0 else None) for k in CLUSTERED if k in g2}}


def difference(ys, arm):
    """The clustered arm's mean outcome minus the 64 x 1 arm's, with a pooled-sd Student-t 95% interval (the t quantile from 2 million draws). No ruler."""
    s, df = pooled(ys)
    d = float(np.mean(ys[arm]) - np.mean(ys["b64_g1"]))
    h = float(np.percentile(np.random.default_rng(7).standard_t(df, 2_000_000), 97.5) * s * np.sqrt(1 / len(ys[arm]) + 1 / len(ys["b64_g1"])))
    return {"difference": d, "ci95": [d - h, d + h]}


def score(ys, rhos):
    means = {k: float(np.mean(v)) for k, v in ys.items()}
    s, df = pooled(ys)
    a, b = fit(means)
    res = {"means": means, "seed_sd": {k: float(np.std(v, ddof=1)) for k, v in ys.items()}, "pooled_sd": s, "df": df,
           "ruler": {"a": a, "b_per_doubling": b, "residual_at_32": means["b32_g1"] - (a + b * 5)},
           "slope_z": (means["b16_g1"] - means["b64_g1"]) / (s * np.sqrt(1 / len(ys["b16_g1"]) + 1 / len(ys["b64_g1"]))),
           "monotone": bool(means["b16_g1"] > means["b32_g1"] > means["b64_g1"]), "arms": {}}
    for arm, g in CLUSTERED.items():
        pred = [B / (1 + (g - 1) * r) for r in rhos.values()]
        r = read_arm(ys, arm)
        res["arms"][arm] = {**r, "G": g, "minus_64x1": difference(ys, arm), "label_at_mb27_rho": label(*r["ci95"], [B / (1 + (g - 1) * MB27_RHO)]), "n_eff_piecewise": piecewise(means, means[arm]),
                            "ci95_per_arm_spread": read_arm(ys, arm, per_arm=True)["ci95"], "predicted": {k: B / (1 + (g - 1) * v) for k, v in rhos.items()},
                            "predicted_range": [min(pred), max(pred)], "label": label(*r["ci95"], pred)}
    return res


def load(runs):
    runs = Path(runs)
    ys, info, g2 = {}, [], {}
    for f in sorted(runs.glob("b*_s*/run.json")):
        d = json.loads(f.read_text())
        arm = f.parent.name.rsplit("_s", 1)[0]
        g2.setdefault(arm, []).append(float(np.mean([s["grad_norm"] ** 2 for s in d["steps"]])))
        info.append({"run": f.parent.name, "arm": arm, "diverged": d["diverged"], "kl0": d["evals"][0]["held_kl_per_token"] if d["evals"][0]["t"] == 0 else None,
                     "truncated": float(np.mean([s["truncated"] for s in d["steps"]])),
                     "identical_siblings": float(np.mean([s["groups_with_identical_siblings"] for s in d["steps"]])),
                     "accuracy_end": d["evals"][-1]["held_accuracy"], "accuracy_start": d["evals"][0]["held_accuracy"] if d["evals"][0]["t"] == 0 else None,
                     "clipped": int(sum(s["grad_norm"] > 1.0 for s in d["steps"])), "steps": len(d["steps"])})
        if d["diverged"] is None and len(d["steps"]) == 100:
            ys.setdefault(arm, []).append(outcome(d))
    rho = {f"t{json.loads(f.read_text())['t']}": json.loads(f.read_text()) for f in sorted((runs / "rho").glob("rho_t*.json"))}
    return ys, info, rho, {k: float(np.mean(v)) for k, v in g2.items()}


def preconditions(res, info, rho, ys):
    kl0 = [r["kl0"] for r in info if r["kl0"] is not None]
    r0 = rho.get("t0", {})
    ctl = [(v["controls"]["shuffled"] / v["controls"]["shuffled_se"], v["controls"]["copies"]) for v in rho.values()]
    return {
        "1 the ruler has a slope": {
            "passed": bool(res["slope_z"] > SLOPE_Z), "observed": {"slope_z": res["slope_z"], "means": {k: res["means"][k] for k in RULER}},
            "would_fail_if": "batch size does not change progress at this learning rate (the regime is not noise-limited): 16 and 64 per update end at the same held-out KL"},
        "2 the ruler is monotone through 32": {
            "passed": res["monotone"], "observed": res["ruler"],
            "would_fail_if": "32 per update does not fall between 16 and 64: seed noise is as large as the ruler's span"},
        "3 every run completed, none diverged, 3 seeds per arm": {
            "passed": bool(all(len(ys.get(k, [])) == 3 for k in list(RULER) + list(CLUSTERED)) and all(r["diverged"] is None for r in info)),
            "observed": {k: len(v) for k, v in ys.items()}, "would_fail_if": "a run diverged or stopped early"},
        "4 step 0 matches MB-27 and is the same in every run": {
            "passed": bool(len(kl0) >= 5 and abs(np.mean(kl0) - MB27_KL) < 0.005 and max(kl0) - min(kl0) < 2e-3),
            "observed": {"mean": float(np.mean(kl0)), "spread": float(max(kl0) - min(kl0))},
            "would_fail_if": "the trainer's student, teacher, template or positions differ from MB-27's (KL before any update away from 0.198 nats per token), or runs do not start from one student"},
        "5 a prompt's samples are separate draws": {
            "passed": bool(max(r["identical_siblings"] for r in info) < 0.02 and max(r["truncated"] for r in info) < 0.15),
            "observed": {"max_groups_with_identical_siblings": max(r["identical_siblings"] for r in info), "max_truncated": max(r["truncated"] for r in info)},
            "would_fail_if": "the sampler returns one draw repeated within a prompt (the clustered arm would then be trivially worse), or far more samples hit the 512-token cap than the pilot's 6 to 7%"},
        "6 the rho probe reproduces MB-27 at update 0 and its controls read 0 and 1": {
            "passed": bool(r0 and abs(r0["rho"] - MB27_RHO) < 3 * np.hypot(r0["rho_se"], 0.0028) and all(abs(z) < 3 and abs(c - 1) < 1e-6 for z, c in ctl)),
            "observed": {"rho_t0": r0.get("rho"), "se": r0.get("rho_se"), "controls": ctl},
            "would_fail_if": "the probe on the untrained student, on new prompts and samples, reads a rho away from MB-27's 0.143, or reads a prompt share where rows were shuffled"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--runs")
    ap.add_argument("--out", default=str(HERE / "out"))
    cfg = ap.parse_args()
    if cfg.selftest:
        return selftest()
    ys, info, rho, g2 = load(cfg.runs)
    rhos = {"MB-27 step 0": MB27_RHO, **{k: v["rho"] for k, v in rho.items()}}
    res = score(ys, rhos)
    pre = preconditions(res, info, rho, ys)
    ok = all(v["passed"] for v in pre.values())
    res.update({"grad_noise": grad_noise(g2), "preconditions": pre, "runs": info, "rho": rho, "outcomes": ys,
                "label": res["arms"][PRIMARY]["label"] if ok else "VOID: precondition failed"})
    out = Path(cfg.out)
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    for k, v in pre.items():
        print(json.dumps({"MB30-PRE": k, "passed": v["passed"], "observed": v["observed"]}))
    for arm, v in res["arms"].items():
        print(json.dumps({"MB30-ARM": arm, **v}))
    print("MB30-LABEL", res["label"])


def selftest():
    """Planted ruler y = 0.15 − 0.01·log2(N), seed sd 0.001. A clustered arm planted at N = 32 must read near 32 and
    label CONVERTS against a prediction of 32; planted at 64 it must label NO COST; with no ruler slope the
    interval is unbounded and the label UNRESOLVED."""
    rng = np.random.default_rng(0)
    mk = lambda n, sd=0.001: (0.15 - 0.01 * np.log2(n) + rng.normal(0, sd, 3)).tolist()  # noqa: E731
    base = {k: mk(n) for k, n in RULER.items()}
    a = score({**base, "b64_g8": mk(32), "b64_g4": mk(45)}, {"x": MB27_RHO})
    assert 26 < a["arms"]["b64_g8"]["n_eff"] < 39 and a["arms"]["b64_g8"]["label"] == "CONVERTS", a["arms"]
    assert a["slope_z"] > SLOPE_Z and a["monotone"] and abs(a["arms"]["b64_g8"]["n_eff_piecewise"] - a["arms"]["b64_g8"]["n_eff"]) < 6
    assert abs(piecewise({"b16_g1": 3.0, "b32_g1": 2.0, "b64_g1": 1.5}, 1.75) - 2 ** 5.5) < 1e-9
    w = a["arms"]["b64_g8"]["ci95_per_arm_spread"]
    assert w[0] < a["arms"]["b64_g8"]["n_eff"] < w[1]
    b = score({**base, "b64_g8": mk(64), "b64_g4": mk(64)}, {"x": MB27_RHO})
    assert b["arms"]["b64_g8"]["label"] == "NO COST", b["arms"]
    c = score({**base, "b64_g8": mk(12), "b64_g4": mk(64)}, {"x": MB27_RHO})
    assert c["arms"]["b64_g8"]["label"] == "COST, NOT THE PREDICTED SIZE", c["arms"]
    flat = {k: (0.14 + rng.normal(0, 0.001, 3)).tolist() for k in list(RULER) + list(CLUSTERED)}
    d = score(flat, {"x": MB27_RHO})
    assert d["arms"]["b64_g8"]["label"] == "UNRESOLVED" and d["arms"]["b64_g8"]["ci95"][1] == float("inf") and d["slope_z"] < SLOPE_Z
    gn = grad_noise({"b16_g1": 4 + 200 / 16, "b32_g1": 4 + 200 / 32, "b64_g1": 4 + 200 / 64, "b64_g8": 4 + 200 / 32, "b64_g4": 4 + 200 / 45})
    assert abs(gn["n_eff"]["b64_g8"] - 32) < 1e-6 and abs(gn["n_eff"]["b64_g4"] - 45) < 1e-6 and abs(gn["S"] - 4) < 1e-9
    dd = difference({**base, "b64_g8": mk(32)}, "b64_g8")
    assert dd["ci95"][0] > 0 and abs(dd["difference"] - 0.01) < 0.004, dd
    assert label(28, 50, [32, 36]) == "CONVERTS" and label(40, 70, [32]) == "NO COST" and label(30, 70, [32]) == "UNRESOLVED"
    print(f"MB30-SCORE-SELFTEST-OK planted 32: read {a['arms']['b64_g8']['n_eff']:.1f} {[round(x, 1) for x in a['arms']['b64_g8']['ci95']]} CONVERTS; "
          f"planted 64: {b['arms']['b64_g8']['n_eff']:.1f} {[round(x, 1) for x in b['arms']['b64_g8']['ci95']]} NO COST; flat ruler UNRESOLVED")


if __name__ == "__main__":
    main()
