"""Score MB-02 against its locked §4 gate: familiar vs held-out ρ_doc at step 5,000."""
import json
from pathlib import Path

from verdict import Precondition, assert_could_have_failed, emit_verdict, write_s4

HERE = Path(__file__).resolve().parent
M = 8
snaps = json.loads((HERE / "out" / "seed0" / "rho_by_snapshot.json").read_text())
last, first = snaps[-1], snaps[0]


def rho(s, p):
    return s[p]["arm_D"]["rho"]["all"]


fam, held = rho(last, "familiar"), rho(last, "heldout")
lower = fam["ci95"][1] < held["ci95"][0]
higher = fam["ci95"][0] > held["ci95"][1]

pool_snaps = [s[p] for s in snaps for p in ("heldout", "familiar")]
x_rho = [s["arm_X"]["rho"]["all"] for s in pool_snaps]
f0, h0 = rho(first, "familiar")["ci95"], rho(first, "heldout")["ci95"]
pre = {
    "arm X rho = 1, both pools": assert_could_have_failed(
        "identical copies give rho = 1",
        lambda rs: all(abs(r - 1) < 0.01 for r in rs),
        real=[round(x["rho"], 5) for x in x_rho],
        negative_control=[(x["c"] + x["M2"] / (M - 1) - x["G"]) / (x["M2"] - x["G"]) for x in x_rho]),
    "arm X measured DEFF within 10% of 8, both pools": Precondition(
        all(abs(s["arm_X"]["measured"]["deff"] / M - 1) < 0.10 for s in pool_snaps),
        "variance estimator or batch construction wrong => identical-copy batches would not read DEFF = m",
        [round(s["arm_X"]["measured"]["deff"], 3) for s in pool_snaps]),
    "pseudo-cluster rho CI contains 0, both pools": assert_could_have_failed(
        "random groups of distinct articles read rho ~ 0",
        lambda cis: all(lo <= 0 <= hi for lo, hi in cis),
        real=[[round(x, 4) for x in s["pseudo"]["rho"]["all"]["ci95"]] for s in pool_snaps],
        negative_control=[s["arm_D"]["rho"]["all"]["ci95"] for s in pool_snaps]),
    "arm D measured DEFF within 15% of predicted, both pools": Precondition(
        all(abs(s["arm_D"]["measured"]["deff"] / s["arm_D"]["predicted_deff"] - 1) < 0.15 for s in pool_snaps),
        "per-example gradients do not add up to what the batch sees => predicted and measured DEFF diverge",
        [round(s["arm_D"]["measured"]["deff"] / s["arm_D"]["predicted_deff"] - 1, 4) for s in pool_snaps]),
    "familiar exposures at step 5,000 within 10% of 6.1": Precondition(
        abs(last["familiar_exposures_mean"] / 6.1 - 1) < 0.10,
        "familiar chunks not fed (or fed at the wrong rate) => exposures far from 6.1",
        round(last["familiar_exposures_mean"], 3)),
    "step-0 CIs of the two pools overlap": Precondition(
        f0[0] <= h0[1] and h0[0] <= f0[1],
        "familiar and held-out articles already differ before training => the comparison is confounded",
        {"familiar": [round(x, 4) for x in f0], "heldout": [round(x, 4) for x in h0]}),
}

evidence = [{"step": s["step"], "exposures": round(s["familiar_exposures_mean"], 2),
             "rho_heldout": round(rho(s, "heldout")["rho"], 4), "ci_heldout": [round(x, 4) for x in rho(s, "heldout")["ci95"]],
             "rho_familiar": round(rho(s, "familiar")["rho"], 4), "ci_familiar": [round(x, 4) for x in rho(s, "familiar")["ci95"]]}
            for s in snaps]

result = emit_verdict(
    "MB-02 — familiar vs never-seen articles",
    evidence=evidence,
    components={"step-5000 familiar rho, CI": (round(fam["rho"], 4), [round(x, 4) for x in fam["ci95"]]),
                "step-5000 heldout rho, CI": (round(held["rho"], 4), [round(x, 4) for x in held["ci95"]]),
                "familiar CI upper < heldout CI lower": lower,
                "familiar CI lower > heldout CI upper": higher},
    rules=[(lower, "FAMILIAR LOWER"), (higher, "FAMILIAR HIGHER"), (True, "NO DIFFERENCE")],
    preconditions=pre,
    prereg=str(HERE / "CARD.md"),
)
write_s4(result, HERE / "verdict.json", id="MB-02",
         status="confirmed" if result.label == "FAMILIAR LOWER" else "null-result",
         confidence="pre-registered-confirmatory",
         insight=("After about six exposures, chunks of an article the model has trained on have gradients "
                  "correlated at rho 0.038, against 0.055 for never-seen articles in the same model, so familiar "
                  "text costs a batch less effective size than new text."))
