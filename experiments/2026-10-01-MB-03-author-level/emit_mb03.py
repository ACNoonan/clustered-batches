"""Score MB-03 against its locked (amended) §4 gate."""
import json
from pathlib import Path

from verdict import Precondition, assert_could_have_failed, emit_verdict, write_s4

HERE = Path(__file__).resolve().parent
M = 8
runs = {k: json.loads((HERE / "out" / k / "rho_by_snapshot.json").read_text()) for k in ("seed0", "seed1")}


def rho(s, arm):
    return s[arm]["rho"]["all"]


per = {}
for k, snaps in runs.items():
    per[k] = {
        "author_clustered": sum(rho(s, "AUTH")["ci95"][0] > 0.01 for s in snaps),
        "author_negligible": all(rho(s, "AUTH")["ci95"][1] < 0.005 for s in snaps),
        "doc_beyond_author": sum(rho(s, "DOC")["ci95"][0] > rho(s, "AUTH")["ci95"][1] for s in snaps),
        "nest_within_15pct": all(abs(s["NEST"]["measured"]["deff"] / s["NEST"]["predicted_deff"] - 1) < 0.15 for s in snaps),
    }
author_clustered = all(v["author_clustered"] >= 2 for v in per.values())
author_negligible = all(v["author_negligible"] for v in per.values())

allsnaps = [s for snaps in runs.values() for s in snaps]
x_rho = [rho(s, "X") for s in allsnaps]
pre = {
    "arm X rho = 1": assert_could_have_failed(
        "identical copies give rho = 1",
        lambda rs: all(abs(v - 1) < 0.01 for v in rs),
        real=[round(x["rho"], 5) for x in x_rho],
        negative_control=[(x["c"] + x["M2"] / (M - 1) - x["G"]) / (x["M2"] - x["G"]) for x in x_rho]),
    "arm X measured DEFF within 10% of 8": Precondition(
        all(abs(s["X"]["measured"]["deff"] / M - 1) < 0.10 for s in allsnaps),
        "reference batch or variance estimator wrong => identical-copy batches would not read DEFF = m",
        [round(s["X"]["measured"]["deff"], 3) for s in allsnaps]),
    "|rho_random groups| < 0.01": assert_could_have_failed(
        "random groups of distinct authors read |rho| < 0.01",
        lambda vs: all(abs(v) < 0.01 for v in vs),
        real=[round(rho(s, "pseudo")["rho"], 4) for s in allsnaps],
        negative_control=[rho(s, "DOC")["rho"] for s in allsnaps]),
    "DOC and AUTH measured DEFF within 15% of 1 + 7 rho": Precondition(
        all(abs(s[a]["measured"]["deff"] / s[a]["predicted_deff"] - 1) < 0.15 for s in allsnaps for a in ("DOC", "AUTH")),
        "per-example gradients do not add up to what the batch sees, or the reference is wrong",
        [[a, round(s[a]["measured"]["deff"] / s[a]["predicted_deff"] - 1, 3)] for s in allsnaps for a in ("DOC", "AUTH")]),
    "loss falls by >= 3 nats": Precondition(
        all(r[0]["val_loss"] - r[-1]["val_loss"] >= 3 for r in runs.values()),
        "model did not train on PG-19 => every snapshot measures an untrained net",
        {k: [round(r[0]["val_loss"], 2), round(r[-1]["val_loss"], 2)] for k, r in runs.items()}),
}

evidence = [{"seed": k, "step": s["step"], "val_loss": round(s["val_loss"], 2),
             "rho_doc": round(rho(s, "DOC")["rho"], 4), "ci_doc": [round(v, 4) for v in rho(s, "DOC")["ci95"]],
             "rho_author": round(rho(s, "AUTH")["rho"], 4), "ci_author": [round(v, 4) for v in rho(s, "AUTH")["ci95"]],
             "nest_pred": round(s["NEST"]["predicted_deff"], 3), "nest_meas": round(s["NEST"]["measured"]["deff"], 3),
             "X_meas": round(s["X"]["measured"]["deff"], 3)}
            for k, snaps in runs.items() for s in snaps]

result = emit_verdict(
    "MB-03 — author level on PG-19",
    evidence=evidence,
    components={**{f"{k}": v for k, v in per.items()},
                "AUTHOR-CLUSTERED (both seeds, >= 2 of 3)": author_clustered,
                "AUTHOR-NEGLIGIBLE (both seeds, all)": author_negligible},
    rules=[(author_clustered, "AUTHOR-CLUSTERED"), (author_negligible, "AUTHOR-NEGLIGIBLE"), (True, "NEITHER")],
    preconditions=pre,
    prereg=str(HERE / "CARD.md"),
)
write_s4(result, HERE / "verdict.json", id="MB-03",
         status="void" if result.inconclusive else ("confirmed" if result.label == "AUTHOR-CLUSTERED" else "null-result"),
         confidence="pre-registered-confirmatory",
         insight=("Same-author chunks from different PG-19 books correlate at rho 0.014-0.026 after training against "
                  "0.053-0.056 for same-book chunks, but the run is void: the reference batch my amendment chose was "
                  "sampled differently from every other arm, so the measured design effects cannot be trusted."))
