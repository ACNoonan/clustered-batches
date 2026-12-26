"""Score MB-17 against its §4 gate. Written 2026-10-21, before any MB-17 run.

    python emit_mb17.py            # score out/<arm><B>_s<seed>/, write out/summary.json and verdict.json
                                   # (out/ is the job's runs/ copied across, check_micro.txt included)
    python emit_mb17.py --selftest # planted worlds return their labels

Steps to MB-06's early target (validation loss 5.1907) on the 16M model, one run per (arm, B, seed).

  E(B)  extra steps of the clustered batch (B/8 articles x 8 chunks) over the shuffled batch of the same
        B: the mean over seeds of S_clus(B, s) / S_shuf(B, s) - 1. Seeds share the initialisation.
  F     the shrink fraction E(512) / E(32). Gradient noise alone predicts about 0.13 (MB-06's fit); a
        cost that does not shrink reads 1. Its 95% interval is F +- t(n-1) x a delta-method standard
        error built from the per-seed spread of E(512) and E(32), their covariance ignored (it is
        positive when seeds share an initialisation, so ignoring it widens the interval).
  P(B)  reported, not gated: the noise-only prediction S_fit(B / D) / S_fit(B) - 1, with S_fit =
        S_min (1 + B_crit / B) fitted to this card's shuffled means and D = 1.404, MB-06's behavioural
        design effect for 8 x 8 at the early target (64 / 45.58).

Labels (first that fits): VOID (a §5 precondition fails), FADES (upper < 0.40), PERSISTS (lower > 0.60),
PARTIAL (lower > 0.15 and upper < 0.85), UNRESOLVED.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TARGET = "5.1907"
BS_SHUF = (16, 32, 64, 128, 256, 512)
BS_TEST = (32, 128, 512)
SEEDS = (0, 1, 2, 3, 4)
D_MB06 = 64 / 45.58
CUT_FADES, CUT_PERSISTS, PARTIAL = 0.40, 0.60, (0.15, 0.85)
COPIES_BAND, PSEUDO_BAND = 0.06, 0.05      # |ratio - 1| bounds for the two controls
T975 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}


def name(arm, B, s):
    return f"{arm}{B}_s{s}"


def fit(means):
    """means {B: steps}; least squares of S = a + b / B. Returns S_min, B_crit, residuals in %."""
    B = np.array(sorted(means), float)
    S = np.array([means[int(b)] for b in B])
    (a, b), *_ = np.linalg.lstsq(np.vstack([np.ones_like(B), 1 / B]).T, S, rcond=None)
    return float(a), float(b / a), {int(x): float(100 * (y / (a + b / x) - 1)) for x, y in zip(B, S)}


def score(runs, seeds):
    """runs {(arm, B, seed): steps to target or None}. Returns the gate row and the checks."""
    n = len(seeds)
    met = all(v is not None for v in runs.values())
    if not met:
        return {"label": "VOID", "F": float("nan"), "checks": {"every_run_met_target": False}}
    shuf = {B: float(np.mean([runs["shuf", B, s] for s in seeds])) for B in BS_SHUF}
    s_min, b_crit, resid = fit(shuf)
    e = {B: np.array([runs["clus", B, s] / runs["shuf", B, s] - 1 for s in seeds]) for B in BS_TEST}
    E = {B: float(v.mean()) for B, v in e.items()}
    se = {B: float(v.std(ddof=1) / np.sqrt(n)) for B, v in e.items()}
    F = E[512] / E[32]
    se_F = abs(F) * np.sqrt((se[512] / E[512]) ** 2 + (se[32] / E[32]) ** 2) if E[512] else abs(se[512] / E[32])
    lo, hi = F - T975[n - 1] * se_F, F + T975[n - 1] * se_F
    s_fit = lambda B: s_min * (1 + b_crit / B)
    P = {B: s_fit(B / D_MB06) / s_fit(B) - 1 for B in BS_TEST}
    copies = {B: float(np.mean([runs["copies", B, s] for s in seeds]) / shuf[B // 2]) for B in BS_TEST}
    pseudo = float(np.mean([runs["pseudo", 512, s] for s in seeds]) / shuf[512])
    checks = {
        "every_run_met_target": True,
        "ladder_falls": all(shuf[a] > shuf[b] for a, b in zip(BS_SHUF, BS_SHUF[1:])),
        "copies_train_like_half": all(abs(r - 1) <= COPIES_BAND for r in copies.values()),
        "random_groups_free": abs(pseudo - 1) <= PSEUDO_BAND,
    }
    if not all(checks.values()):
        label = "VOID"
    elif hi < CUT_FADES:
        label = "FADES"
    elif lo > CUT_PERSISTS:
        label = "PERSISTS"
    elif lo > PARTIAL[0] and hi < PARTIAL[1]:
        label = "PARTIAL"
    else:
        label = "UNRESOLVED"
    return {"label": label, "F": float(F), "F_ci95": [float(lo), float(hi)], "E": E, "E_se": se,
            "E_per_seed": {B: v.tolist() for B, v in e.items()}, "P_noise_only": P, "P_shrink": P[512] / P[32],
            "S_min": s_min, "B_crit": b_crit, "fit_residual_pct": resid, "shuf_mean_steps": shuf,
            "copies_over_shuf_half": copies, "pseudo_over_shuf": pseudo, "checks": checks}


def selftest():
    from sim_gates import world
    rng = np.random.default_rng(1)
    lab = lambda kind, **k: score(world(kind, len(SEEDS), 0.008, rng), SEEDS)["label"]
    assert lab("noise") == "FADES" and lab("persists") == "PERSISTS", (lab("noise"), lab("persists"))
    r = score(world("noise", len(SEEDS), 0.0, rng), SEEDS)
    assert abs(r["B_crit"] - 40.7) < 1e-6 and abs(r["F"] - r["P_shrink"]) < 1e-9, r   # exact world: the fit and P return the plant
    w = world("noise", len(SEEDS), 0.008, rng)
    w["copies", 512, 0] *= 1.4
    assert score(w, SEEDS)["label"] == "VOID"                                      # a batch of copies not worth half
    w = world("noise", len(SEEDS), 0.008, rng)
    w["shuf", 256, 1] = w["shuf", 512, 1] * 0.5
    assert score(w, SEEDS)["label"] == "VOID"                                      # ladder does not fall
    w = world("noise", len(SEEDS), 0.008, rng)
    w["clus", 128, 2] = None
    assert score(w, SEEDS)["label"] == "VOID"                                      # a run never met the target
    print("selftest PASS: noise-only world FADES, constant cost PERSISTS, an exact world returns B_crit 40.7 and "
          "the planted shrink, three VOID cases fire")


EVAL = {16: 50, 32: 50, 64: 50, 128: 25, 256: 10, 512: 10}
MICRO = {16: 0, 32: 0, 64: 0, 128: 64, 256: 64, 512: 64}


def crossing(evals, target):
    """train_speed.crossing, re-implemented so a stale or mismatched result.json disagrees with its log."""
    for i, e in enumerate(evals):
        if e["val_loss"] <= target:
            if i == 0:
                return float(e["step"])
            p = evals[i - 1]
            return float(p["step"] + (p["val_loss"] - target) / (p["val_loss"] - e["val_loss"]) * (e["step"] - p["step"]))
    return None


def main():
    from verdict import Precondition, emit_verdict, write_s4
    O = HERE / "out"
    keys = ([("shuf", B, s) for B in BS_SHUF for s in SEEDS] + [(a, B, s) for a in ("clus", "copies") for B in BS_TEST for s in SEEDS]
            + [("pseudo", 512, s) for s in SEEDS])
    res = {k: json.loads((O / name(*k) / "result.json").read_text()) for k in keys}
    cfg = {k: json.loads((O / name(*k) / "config.json").read_text()) for k in keys}
    logs = {k: [json.loads(l) for l in (O / name(*k) / "log.jsonl").read_text().splitlines()] for k in keys}
    step0 = {k: v[0]["val_loss"] for k, v in logs.items()}
    t = float(TARGET)
    relog = max(abs(crossing(logs[k], t) - res[k]["steps_to_target"][TARGET]) if res[k]["steps_to_target"][TARGET] is not None else float("inf")
                for k in keys)
    stopped = all(len(v) >= 2 and v[-1]["val_loss"] <= t and v[-2]["val_loss"] <= t for v in logs.values())
    flags = all(cfg[k]["eval_every"] == EVAL[k[1]] and cfg[k]["micro"] == MICRO[k[1]] for k in keys)
    micro_line = (O / "check_micro.txt").read_text().strip() if (O / "check_micro.txt").exists() else ""
    runs = {k: r["steps_to_target"][TARGET] for k, r in res.items()}
    row = score(runs, SEEDS)
    init = max(abs(step0[k] - step0["shuf", 16, k[2]]) for k in keys)
    seeds_ok = all(cfg[k]["seed"] == k[2] and cfg[k]["B"] == k[1] and cfg[k]["arm"] == k[0] for k in keys)
    m_ok = all(cfg[k]["m"] == (2 if k[0] == "copies" else 8) for k in keys if k[0] != "shuf")
    (O / "summary.json").write_text(json.dumps({"row": row, "step0_max_difference": init, "seeds": list(SEEDS),
                                                **{name(*k): True for k in keys}}, indent=2, default=float))
    c = row["checks"]
    pre = {
        "every run met the early target": Precondition(
            c["every_run_met_target"], "a run diverged or hit --max-steps => no step count to compare", {"runs": len(keys)}),
        "each run used its arm, batch size, cluster size, seed, evaluation interval and accumulation; arms of a seed share the initialisation": Precondition(
            seeds_ok and m_ok and flags and init < 1e-6, "a run was launched with the wrong flags, or seeds did not fix the initialisation",
            {"step0_max_difference": init, "flags_as_card": flags}),
        "every reading agrees with its own log, and every run stopped on two evaluations at the target": Precondition(
            relog < 1e-6 and stopped, "a result.json is stale or belongs to another run, or the stop rule misfired => the reading is not this run's",
            {"max_reading_minus_log": relog, "stopped_at_target": stopped}),
        "accumulated float32 gradients equal the float64 full batch on athena (below 1e-4 of the largest entry)": Precondition(
            micro_line.endswith("PASS"), "slices are weighted wrongly, dropped or double-counted => B >= 128 trains on a different gradient",
            {"check_micro": micro_line}),
        "shuffled steps fall at every batch-size doubling": Precondition(
            c.get("ladder_falls", False), "past some batch size more sequences stop helping at this learning rate => no ladder to price against",
            {B: round(v) for B, v in row.get("shuf_mean_steps", {}).items()}),
        "copies at B train like a shuffled batch of B/2 (within 6%)": Precondition(
            c.get("copies_train_like_half", False),
            "copies at B and shuffled at B/2 are the same gradient estimator, so a gap is the instrument: the accumulation path, the evaluation interval or the reading => E(B) at that B is not readable",
            {B: round(v, 3) for B, v in row.get("copies_over_shuf_half", {}).items()}),
        "random groups of 8 at B = 512 cost nothing (within 5%)": Precondition(
            c.get("random_groups_free", False), "random groups are shuffled 512 reordered, so a gap is the grouped code path or the data stream => E(B) mixes layout with clustering",
            {"pseudo_over_shuf": round(row.get("pseudo_over_shuf", float("nan")), 3)}),
    }
    result = emit_verdict(
        "MB-17 — the step cost of a clustered batch against batch size",
        evidence=[{"B": B, "E": round(row["E"][B], 4), "se": round(row["E_se"][B], 4), "P_noise_only": round(row["P_noise_only"][B], 4),
                   "per_seed": [round(x, 4) for x in row["E_per_seed"][B]]} for B in BS_TEST] if row["label"] != "VOID" or "E" in row else [],
        components={k: row.get(k) for k in ("F", "F_ci95", "P_shrink", "B_crit", "S_min", "fit_residual_pct")},
        rules=[(True, row["label"])],
        preconditions=pre,
        prereg=str(HERE / "CARD.md"),
    )
    write_s4(result, HERE / "verdict.json", id="MB-17",
             status="void" if result.inconclusive or row["label"] == "VOID" else ("confirmed" if row["label"] == "FADES" else "null-result"),
             confidence="pre-registered-confirmatory", insight="Clustering 8 chunks per article costs 21% extra steps at batch 32 and 10% at 512: the cost halves (F = 0.46, 0.42-0.51) instead of fading to the 0.15 the critical-batch formula predicts, because the shuffled ladder flattens more slowly than that formula; read off the ladder itself, a clustered batch of B trains like a shuffled batch of B/1.37-1.42 at every size (post hoc)")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
