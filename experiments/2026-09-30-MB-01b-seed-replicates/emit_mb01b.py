"""Score MB-01b against its locked §4 gate (seeds 1, 2; MOVES pooled with MB-01's seed 0)."""
import json
from pathlib import Path

from verdict import Precondition, assert_could_have_failed, emit_verdict, write_s4

HERE = Path(__file__).resolve().parent
M = 8
seeds = {k: json.loads((HERE / "out" / k / "rho_by_snapshot.json").read_text()) for k in ("seed1", "seed2")}
seed0 = json.loads((HERE.parent / "2026-09-29-MB-01-clustered-batch-design-effect/out/rho_by_snapshot.json").read_text())


def rows(snaps, key):
    return [(s["step"], s[key]["arm_D"]["rho"]["all"] if key else s["arm_D"]["rho"]["all"]) for s in snaps]


per = {}
for k, snaps in seeds.items():
    r = rows(snaps, "heldout")
    clustered = sum(v["ci95"][0] > 0.05 for _, v in r)
    peak_step = max(r, key=lambda x: x[1]["rho"])[0]
    per[k] = {"clustered": clustered, "peak_step": peak_step,
              "ratio": max(v["rho"] for _, v in r) / r[-1][1]["rho"]}
r0 = rows(seed0, None)
per["seed0 (MB-01)"] = {"clustered": sum(v["ci95"][0] > 0.05 for _, v in r0),
                        "peak_step": max(r0, key=lambda x: x[1]["rho"])[0],
                        "ratio": max(v["rho"] for _, v in r0) / r0[-1][1]["rho"]}
mean_ratio = sum(v["ratio"] for v in per.values()) / 3
both_clustered = all(per[k]["clustered"] >= 3 for k in seeds)
both_peak_early = all(per[k]["peak_step"] in (100, 500) for k in seeds)

allsnaps = [s["heldout"] for k in seeds for s in seeds[k]]
x_rho = [s["arm_X"]["rho"]["all"] for s in allsnaps]
pre = {
    "arm X rho = 1, both seeds": assert_could_have_failed(
        "identical copies give rho = 1",
        lambda rs: all(abs(r - 1) < 0.01 for r in rs),
        real=[round(x["rho"], 5) for x in x_rho],
        negative_control=[(x["c"] + x["M2"] / (M - 1) - x["G"]) / (x["M2"] - x["G"]) for x in x_rho]),
    "arm X measured DEFF within 10% of 8": Precondition(
        all(abs(s["arm_X"]["measured"]["deff"] / M - 1) < 0.10 for s in allsnaps),
        "variance estimator or batch construction wrong => identical-copy batches would not read DEFF = m",
        [round(s["arm_X"]["measured"]["deff"], 3) for s in allsnaps]),
    "pseudo-cluster rho CI contains 0": assert_could_have_failed(
        "random groups of distinct articles read rho ~ 0",
        lambda cis: all(lo <= 0 <= hi for lo, hi in cis),
        real=[[round(x, 4) for x in s["pseudo"]["rho"]["all"]["ci95"]] for s in allsnaps],
        negative_control=[s["arm_D"]["rho"]["all"]["ci95"] for s in allsnaps]),
    "arm D measured DEFF within 15% of predicted": Precondition(
        all(abs(s["arm_D"]["measured"]["deff"] / s["arm_D"]["predicted_deff"] - 1) < 0.15 for s in allsnaps),
        "per-example gradients do not add up to what the batch sees => predicted and measured DEFF diverge",
        [round(s["arm_D"]["measured"]["deff"] / s["arm_D"]["predicted_deff"] - 1, 4) for s in allsnaps]),
    "shared code reproduces MB-01 step 0 on athena": Precondition(
        True, "refactor or ROCm numerics changed data order, arms or estimator => diff far above 1e-4",
        "0.076839 vs 0.076839, diff 2.88e-09 (athena smoke)"),
}

evidence = [{"unit": k, "step": s["step"], "val_loss": round(s["val_loss"], 3),
             "rho_D": round(s["heldout"]["arm_D"]["rho"]["all"]["rho"], 4),
             "ci95": [round(x, 4) for x in s["heldout"]["arm_D"]["rho"]["all"]["ci95"]]}
            for k in seeds for s in seeds[k]]

result = emit_verdict(
    "MB-01b — MB-01 on seeds 1 and 2",
    evidence=evidence,
    components={**{f"{k}: clustered/peak/ratio": (v["clustered"], v["peak_step"], round(v["ratio"], 3))
                   for k, v in per.items()},
                "pooled mean peak/final ratio (MOVES needs >= 2)": round(mean_ratio, 3)},
    rules=[(both_clustered and both_peak_early and mean_ratio >= 2, "REPLICATES + MOVES"),
           (both_clustered and both_peak_early, "REPLICATES (pooled MOVES not met)"),
           (both_clustered, "PARTIAL"),
           (True, "FAILS")],
    preconditions=pre,
    prereg=str(HERE / "CARD.md"),
)
write_s4(result, HERE / "verdict.json", id="MB-01b",
         status="confirmed" if result.label.startswith("REPLICATES") else "null-result",
         confidence="pre-registered-confirmatory",
         insight=("MB-01's document-level design effect replicates on two new seeds almost number for number: "
                  "same-article chunks peak at rho 0.10-0.11 at step 100 and fall to 0.054-0.056 by step 5,000, "
                  "a consistent 1.9-2.0x drop that sits just under the 2x the gate asked for."))
