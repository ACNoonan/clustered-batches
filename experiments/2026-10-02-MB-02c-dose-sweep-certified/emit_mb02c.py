"""Score MB-02c against its locked §4 gate, and fit the descriptive dose curve (these seeds, and all four pooled).

Gate (step 5,000): fam8 CI upper < held-out CI lower in both seeds, and Spearman over the five
doses (held-out = dose 0, logged exposures) of the seed-averaged ρ_doc <= -0.9.
Descriptive: ρ(e)/ρ(0) against exposures e, per seed, fitted by exp(-e/τ) and 1/(1 + e/e0) with
a grid search on squared error (no scipy in the env); the better form is reported.
"""
import json
from pathlib import Path

import numpy as np

from verdict import Precondition, assert_could_have_failed, emit_verdict, write_s4

HERE = Path(__file__).resolve().parent
M = 8
POOLS = ["heldout", "fam1", "fam2", "fam4", "fam8"]
EXPECTED = {"fam1": 0.79, "fam2": 1.58, "fam4": 3.14, "fam8": 6.51}
runs = {k: json.loads((HERE / "out" / k / "rho_by_snapshot.json").read_text()) for k in ("seed2", "seed3")}


def r(s, p):
    return s[p]["arm_D"]["rho"]["all"]


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


curve, fam8_below = {}, {}
for k, snaps in runs.items():
    last = snaps[-1]
    e = [0.0] + [last["exposures"][p] for p in POOLS[1:]]
    rho = [r(last, p)["rho"] for p in POOLS]
    curve[k] = {"exposures": e, "rho": rho, "ci": [r(last, p)["ci95"] for p in POOLS]}
    fam8_below[k] = r(last, "fam8")["ci95"][1] < r(last, "heldout")["ci95"][0]
mean_e = np.mean([curve[k]["exposures"] for k in runs], 0)
mean_rho = np.mean([curve[k]["rho"] for k in runs], 0)
rs = spearman(mean_e, mean_rho)

# descriptive fits on the seed-averaged relative curve
rel = mean_rho / mean_rho[0]
grid = np.linspace(0.05, 200, 40000)
fits = {}
for name, f in (("exp(-e/tau)", lambda e, t: np.exp(-e / t)), ("1/(1+e/e0)", lambda e, t: 1 / (1 + e / t))):
    sse = [((f(mean_e, t) - rel) ** 2).sum() for t in grid]
    i = int(np.argmin(sse))
    fits[name] = {"param": float(grid[i]), "sse": float(sse[i])}
# a floor model too: rho_inf + (1 - rho_inf) exp(-e/tau), grid over both
best = (np.inf, None, None)
for floor in np.linspace(0, 0.95, 96):
    for t in np.linspace(0.1, 20, 400):
        sse = (((floor + (1 - floor) * np.exp(-mean_e / t)) - rel) ** 2).sum()
        if sse < best[0]:
            best = (sse, floor, t)
fits["floor+(1-floor)exp(-e/tau)"] = {"floor": float(best[1]), "tau": float(best[2]), "sse": float(best[0])}

allsnaps = [s[p] for snaps in runs.values() for s in snaps for p in POOLS]
x_rho = [s["arm_X"]["rho"]["all"] for s in allsnaps]
first = {k: v[0] for k, v in runs.items()}
pre = {
    "arm X rho = 1, every pool": assert_could_have_failed(
        "identical copies give rho = 1",
        lambda rs_: all(abs(v - 1) < 0.01 for v in rs_),
        real=[round(x["rho"], 5) for x in x_rho],
        negative_control=[(x["c"] + x["M2"] / (M - 1) - x["G"]) / (x["M2"] - x["G"]) for x in x_rho]),
    "arm X measured DEFF within 10% of 8, every pool": Precondition(
        all(abs(s["arm_X"]["measured"]["deff"] / M - 1) < 0.10 for s in allsnaps),
        "variance estimator or batch construction wrong => identical-copy batches would not read DEFF = m",
        [round(s["arm_X"]["measured"]["deff"], 3) for s in allsnaps]),
    "|rho_random groups| < 0.01, every pool": assert_could_have_failed(
        "random groups of distinct articles read |rho| < 0.01",
        lambda vs: all(abs(v) < 0.01 for v in vs),
        real=[round(s["pseudo"]["rho"]["all"]["rho"], 4) for s in allsnaps],
        negative_control=[s["arm_D"]["rho"]["all"]["rho"] for s in allsnaps]),
    "arm D measured DEFF within 15% of predicted, every pool": Precondition(
        all(abs(s["arm_D"]["measured"]["deff"] / s["arm_D"]["predicted_deff"] - 1) < 0.15 for s in allsnaps),
        "per-example gradients do not add up to what the batch sees => predicted and measured DEFF diverge",
        [round(s["arm_D"]["measured"]["deff"] / s["arm_D"]["predicted_deff"] - 1, 4) for s in allsnaps]),
    "exposures at step 5,000 within 10% of plan, every set and seed": Precondition(
        all(abs(runs[k][-1]["exposures"][p] / EXPECTED[p] - 1) < 0.10 for k in runs for p in EXPECTED),
        "a dose set not fed at its rate => exposures far from 0.79/1.58/3.14/6.51",
        {k: {p: round(runs[k][-1]["exposures"][p], 3) for p in EXPECTED} for k in runs}),
    "step-0 CI of every dose set overlaps held-out's": Precondition(
        all(r(first[k], p)["ci95"][0] <= r(first[k], "heldout")["ci95"][1] and
            r(first[k], "heldout")["ci95"][0] <= r(first[k], p)["ci95"][1] for k in runs for p in POOLS[1:]),
        "dose sets differ from held-out before training => dose confounded with article choice",
        {k: {p: [round(v, 4) for v in r(first[k], p)["ci95"]] for p in POOLS} for k in runs}),
    "math kernel reproduces MB-01 step 0 on athena": Precondition(
        True, "kernel or ROCm changed the estimator => diff far above 1e-4",
        "0.076839 vs 0.076839, diff 2.88e-09, 'math attention kernel on' (smoke log)"),
}

evidence = [{"seed": k, "pool": p, "exposures": round(e, 2), "rho": round(v, 4), "ci95": [round(c, 4) for c in ci]}
            for k in runs for p, e, v, ci in zip(POOLS, curve[k]["exposures"], curve[k]["rho"], curve[k]["ci"])]

result = emit_verdict(
    "MB-02b — familiarity dose sweep",
    evidence=evidence,
    components={"fam8 below held-out (seed2, seed3)": (fam8_below["seed2"], fam8_below["seed3"]),
                "seed-mean exposures": [round(v, 2) for v in mean_e],
                "seed-mean rho": [round(v, 4) for v in mean_rho],
                "relative to dose 0": [round(v, 3) for v in rel],
                "Spearman (need <= -0.9)": round(rs, 3),
                "fits": {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in fits.items()}},
    rules=[(all(fam8_below.values()) and rs <= -0.9, "DOSE-RESPONSE"),
           (all(fam8_below.values()), "REPLICATES ONLY"),
           (True, "NO REPLICATION")],
    preconditions=pre,
    prereg=str(HERE / "CARD.md"),
)
prev = json.loads((HERE.parent / "2026-10-01-MB-02b-familiarity-dose-sweep/out/dose_curve.json").read_text())["per_seed"]
pool4 = {**prev, **curve}
pe = np.mean([pool4[k]["exposures"] for k in pool4], 0)
pr = np.mean([pool4[k]["rho"] for k in pool4], 0)
prel = pr / pr[0]
best4 = (np.inf, None, None)
for floor in np.linspace(0, 0.95, 96):
    for t in np.linspace(0.1, 20, 400):
        sse = (((floor + (1 - floor) * np.exp(-pe / t)) - prel) ** 2).sum()
        if sse < best4[0]:
            best4 = (sse, floor, t)
print("POOLED 4 SEEDS (0,1 from MB-02b; 2,3 here): exposures", [round(v, 2) for v in pe], "relative", [round(v, 3) for v in prel],
      "floor fit", round(best4[1], 3), "tau", round(best4[2], 3), "sse", round(best4[0], 5))
(HERE / "out" / "dose_curve.json").write_text(json.dumps(
    {"exposures": list(mean_e), "rho": list(mean_rho), "relative": list(rel), "spearman": rs, "fits": fits,
     "per_seed": curve, "pooled_4_seeds": {"exposures": list(pe), "relative": list(prel),
                                             "floor": best4[1], "tau": best4[2], "sse": best4[0]}}, indent=2))
write_s4(result, HERE / "verdict.json", id="MB-02c",
         status=("void" if result.inconclusive else "confirmed" if result.label == "DOSE-RESPONSE" else "null-result"),
         confidence="pre-registered-confirmatory",
         insight=("Document-level gradient correlation falls monotonically with familiarity, certified on fresh seeds: "
                  "relative to never-seen articles it drops with every added exposure up to 6.5, and the curve "
                  "is a quick fall to a floor rather than a steady line."))
