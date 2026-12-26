"""MB-33 scorer. Frozen at lock, before any run exists.   python score33.py <runs dir>   (or --selftest)

Reads meas_*/result.json, meas_*/clusters.npz, train_*/log.jsonl and train_*/adam_check_*.json; writes
out/summary.json and verdict.json. Labels and preconditions are the card's "Lock" section.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARTS = ("embed", "blocks")
BAND = (0.85, 1.15)
N_BOOT = 5000
# Reference values, fixed at lock. Validation loss of the original runs at the saved steps:
LOSS_REF = {"16m_s0": {1500: 5.1912, 5000: 4.4380}, "16m_s1": {1500: 5.1979, 5000: 4.4454},      # MB-06, mb-athena-speed shuf64
            "16m_s2": {1500: 5.1948, 5000: 4.4419}, "124m_s0": {1500: 4.78396, 6000: 3.92720}}   # MB-29 pilot s64_lr3
LOSS_TOL = 0.03
# Raw rho, m = 8, held-out, (value, se): MB-06 pre-lock check (seed 90, 64 clusters) and mb-athena-mb29meas.
RHO_REF = {("16m", 1500): (0.0553, 0.0033), ("16m", 5000): (0.0505, 0.0043),
           ("124m", 1500): (0.0508, 0.0031), ("124m", 6000): (0.0322, 0.0025)}
# The referee (reported): behavioural batch size of 8 articles x 8 chunks, early and late target.
REFEREE = {"16m": {"early (step 1,500)": (1500, 45.6), "late (step 5,000)": (5000, 49.1)},
           "124m": {"early (step 1,500)": (1500, 46.3), "late (step 6,000)": (6000, 50.3)}}


def rho_of(w, g2, G, idx, m):
    c = w[idx].mean() / (m * (m - 1))
    M2 = g2[idx].sum() / (len(idx) * m)
    return (c - G) / (M2 - G)


def load(run, m, kind, frame):
    z = np.load(run / "clusters.npz")
    k = lambda p, x: z[f"{m}/{kind}/{frame}/{p}/{x}"]
    return sum(k(p, "within") for p in PARTS), sum(k(p, "g2") for p in PARTS), float(sum(k(p, "G") for p in PARTS))


def pooled_ratio(runs, m, kind, frame, rng, n_boot=N_BOOT):
    """Mean over seeds of rho in `frame`, over the mean over seeds of raw rho. Every seed is measured on the same
    clusters (one measurement seed), so one redraw of clusters is applied to every seed and both frames: the interval
    is over articles, given these trained models."""
    num = [load(r, m, kind, frame) for r in runs]
    den = [load(r, m, kind, "raw") for r in runs]
    n = len(num[0][0])
    assert all(len(t[0]) == n for t in num + den)
    full = [np.arange(n)] * len(num)

    def stat(idx):
        a = np.mean([rho_of(*t, i, m) for t, i in zip(num, idx)])
        b = np.mean([rho_of(*t, i, m) for t, i in zip(den, idx)])
        return a / b, a, b
    point, a, b = stat(full)
    boots = np.array([stat([rng.integers(0, n, n)] * len(num))[0] for _ in range(n_boot)])
    return {"ratio": float(point), "ci95": [float(x) for x in np.percentile(boots, [2.5, 97.5])],
            "rho_frame": float(a), "rho_raw": float(b), "seeds": len(runs)}


def label(ci):
    if BAND[0] <= ci[0] and ci[1] <= BAND[1]:
        return "SAME"
    if ci[0] > 1 or ci[1] < 1:
        return "DIFFERS"
    return "UNRESOLVED"


def selftest():
    assert label([0.9, 1.1]) == "SAME" and label([1.02, 1.10]) == "SAME" and label([1.2, 1.5]) == "DIFFERS"
    assert label([0.5, 0.8]) == "DIFFERS" and label([0.8, 1.1]) == "UNRESOLVED" and label([1.1, 1.3]) == "DIFFERS"
    rng = np.random.default_rng(0)       # planted world: frame rho is 1.5 x raw rho; the pooled ratio must find it
    import tempfile
    runs = []
    for s in range(3):
        d = Path(tempfile.mkdtemp())
        K, m, arr = 128, 8, {}
        for frame, rho in (("raw", 0.05), ("adam", 0.075)):
            g = rng.normal(size=(K, 1, 200)) * np.sqrt(rho) + rng.normal(size=(K, m, 200)) * np.sqrt(1 - rho)
            ssum = g.sum(1)
            g2 = (g ** 2).sum((1, 2))
            arr[f"8/heldout/{frame}/embed/within"], arr[f"8/heldout/{frame}/embed/g2"] = (ssum ** 2).sum(1) - g2, g2
            arr[f"8/heldout/{frame}/embed/G"] = np.array(0.0)
            for x, v in (("within", np.zeros(K)), ("g2", np.zeros(K)), ("G", np.array(0.0))):
                arr[f"8/heldout/{frame}/blocks/{x}"] = v
        np.savez(d / "clusters.npz", **arr)
        runs.append(d)
    r = pooled_ratio(runs, 8, "heldout", "adam", rng, 400)
    assert 1.2 < r["ratio"] < 1.8 and label(r["ci95"]) == "DIFFERS", r
    print("SCORE33-SELFTEST-OK labels at their edges; a planted ratio of 1.5 reads", round(r["ratio"], 2), "DIFFERS")


def main():
    if "--selftest" in sys.argv:
        return selftest()
    R = Path(sys.argv[1])
    rng = np.random.default_rng(33)
    res = lambda name, step: json.loads((R / f"meas_{name}_{step}" / "result.json").read_text())
    units = [("16m", f"16m_s{s}", st) for s in range(3) for st in (1500, 5000)] + [("124m", "124m_s0", st) for st in (1500, 6000)]
    cells, pre = {}, {}
    for size, steps in (("16m", (1500, 5000)), ("124m", (1500, 6000))):
        names = [n for sz, n, _ in units if sz == size]
        names = sorted(set(names))
        for st in steps:
            runs = [R / f"meas_{n}_{st}" for n in names]
            for m in (8, 16):
                for kind in ("heldout", "trained"):
                    for frame in ("adam", "guha", "ones"):
                        cells[f"{size}/{st}/m{m}/{kind}/{frame}"] = pooled_ratio(runs, m, kind, frame, rng)
    primary = cells["16m/5000/m8/heldout/adam"]
    lab = label(primary["ci95"])

    # 1 the retrain is the same model
    loss_obs, loss_ok = {}, True
    for _, name, st in units:
        ev = {json.loads(l)["step"]: json.loads(l)["val_loss"] for l in open(R / f"train_{name}" / "log.jsonl")}
        loss_obs[f"{name}@{st}"] = round(ev[st] - LOSS_REF[name][st], 5)
        loss_ok &= abs(ev[st] - LOSS_REF[name][st]) <= LOSS_TOL
    rho_obs, rho_ok = {}, True
    for (size, st), (ref, se_ref) in RHO_REF.items():
        rs = [res(n, st)["m"]["8"]["heldout"]["frames"]["raw"]["all"] for sz, n, s in units if sz == size and s == st]
        mean, se = np.mean([r["rho"] for r in rs]), np.mean([r["se"] for r in rs])   # same clusters in every seed: no 1/sqrt(seeds)
        z = (mean - ref) / np.hypot(se, se_ref)
        rho_obs[f"{size}@{st}"] = {"rho_raw": round(float(mean), 5), "ref": ref, "z": round(float(z), 2)}
        rho_ok &= abs(z) <= 3
    pre["1 the retrain is the same model"] = {
        "passed": bool(loss_ok and rho_ok), "observed": {"val_loss_minus_original": loss_obs, "raw_rho": rho_obs},
        "would_fail_if": "the trainer, data or flags drifted since MB-06 and MB-29's pilot: validation loss at a saved step more than "
                         "0.03 nats from the original run's, or raw rho more than 3 combined standard errors from the earlier measurement"}
    # 2 P = 1 through the scaling path equals raw
    worst = max(abs(res(n, st)["m"][m][k]["frames"]["ones"]["all"]["rho"] - res(n, st)["m"][m][k]["frames"]["raw"]["all"]["rho"])
                for _, n, st in units for m in ("8", "16") for k in ("heldout", "trained", "pseudo"))
    pre["2 a frame of ones reproduces the raw number"] = {
        "passed": bool(worst <= 1e-6), "observed": {"max_abs_difference": worst},
        "would_fail_if": "the scaling code path computes something other than the raw estimator when P = 1"}
    # 3 controls in every frame
    zs, cps = [], []
    for _, n, st in units:
        r = res(n, st)["m"]["8"]
        for f in ("raw", "adam", "guha"):
            a = r["pseudo"]["frames"][f]["all"]
            zs.append(abs(a["rho"]) / a["se"])
            cps.append(abs(r["copies"]["frames"][f]["all"]["rho"] - 1))
    pre["3 controls read 0 and 1 in every frame"] = {
        "passed": bool(max(zs) <= 4 and max(cps) <= 1e-4), "observed": {"max_random_groups_z": round(max(zs), 2), "max_copies_error": max(cps), "readings": len(zs)},
        "would_fail_if": "scaling breaks the estimator's centring (random groups of 8 chunks from 8 articles read more than 4 of their own "
                         "standard errors from 0, m = 8) or its normalisation (copies of one chunk read away from 1)"}
    # 4 the saved state is AdamW's
    chk = {f"{n}@{st}": json.loads((R / f"train_{n}" / f"adam_check_{st}.json").read_text()) for _, n, st in units}
    pre["4 the saved moments are the ones AdamW stepped with"] = {
        "passed": bool(all(c["max_abs_error"] <= 2e-6 * max(1.0, c["max_abs_weight"]) and c["max_abs_update"] >= 1e-5 for c in chk.values())),
        "observed": {k: [c["max_abs_error"], c["max_abs_update"], c["max_abs_weight"]] for k, c in chk.items()},
        "would_fail_if": "the wrong tensor was saved, or the parameter order is off: the step recomputed by hand from the saved "
                         "moments misses the weights AdamW produced by more than 2e-6 (a wrong second moment misses by about lr = 3e-4)"}

    referee = {}
    for size, d in REFEREE.items():
        names = sorted({n for sz, n, _ in units if sz == size})
        for when, (st, behav) in d.items():
            c = cells[f"{size}/{st}/m8/heldout/adam"]
            referee[f"{size} {when}"] = {"behavioural": behav, "raw_predicts": 64 / (1 + 7 * c["rho_raw"]),
                                         "adam_predicts": 64 / (1 + 7 * c["rho_frame"]),
                                         "guha_predicts": 64 / (1 + 7 * cells[f"{size}/{st}/m8/heldout/guha"]["rho_frame"])}
    parts, lowv, info = {}, {}, {}
    for _, n, st in units:
        r = res(n, st)
        h = r["m"]["8"]["heldout"]
        parts[f"{n}@{st}"] = {f: {p: h["frames"][f][p]["rho"] for p in PARTS} for f in ("raw", "adam", "guha")}
        lowv[f"{n}@{st}"] = h["low_v_share_of_M2"]
        info[f"{n}@{st}"] = r["frame_info"]
    void = not all(p["passed"] for p in pre.values())
    out = {"label": "VOID" if void else lab, "label_if_valid": lab, "primary": primary, "band": BAND, "cells": cells,
           "referee": referee, "rho_by_part": parts, "low_v_share_of_M2": lowv, "frame_info": info, "preconditions": pre}
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out/summary.json").write_text(json.dumps(out, indent=2))
    sys.path.insert(0, str(Path("verdict-harness")))
    from verdict import Precondition, emit_verdict, write_s4
    result = emit_verdict(
        "MB-33 — is the same-article gradient correlation the same size in the frame AdamW updates in?",
        evidence=[{"primary": primary}, {"referee": referee}, {k: v for k, v in cells.items() if k.endswith("m8/heldout/adam")}],
        components={"primary 16M step 5,000": lab},
        rules=[(True, f"rho after AdamW scaling over raw rho, 16M step 5,000, held-out, m = 8, 3 seeds: {primary['ratio']:.3f} "
                      f"({primary['ci95'][0]:.3f} to {primary['ci95'][1]:.3f}) against the band {BAND[0]} to {BAND[1]}: {lab}")],
        preconditions={k: Precondition(v["passed"], v["would_fail_if"], json.dumps(v["observed"])) for k, v in pre.items()},
        prereg=str(HERE / "CARD.md"))
    write_s4(result, HERE / "verdict.json", id="MB-33", status="void" if result.inconclusive else "confirmed",
             confidence="pre-registered-confirmatory",
             insight=f"After AdamW's per-coordinate scaling the same-article gradient correlation is {primary['ratio']:.2f} times its raw value "
                     f"({primary['ci95'][0]:.2f} to {primary['ci95'][1]:.2f}) in the 16M model at step 5,000")
    print("MB33-SCORED", out["label"], json.dumps(primary), json.dumps(referee))


if __name__ == "__main__":
    main()
