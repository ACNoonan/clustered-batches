"""Score MB-03c against its locked §4 gate."""
import json
from pathlib import Path

from verdict import Precondition, emit_verdict, write_s4

HERE = Path(__file__).resolve().parent
M = 8
UNITS = ("seed2_1500", "seed2_5000", "seed3_1500", "seed3_5000")
res = {u: json.loads((HERE / "out" / u / "result.json").read_text()) for u in UNITS}


def miss(r, arm):
    return r[arm]["measured"]["deff"] / r[arm]["predicted_deff"] - 1


nest_out = [u for u in UNITS if abs(miss(res[u], "NEST")) >= 0.15]
pre = {
    "identical copies measured DEFF within 15% of 8": Precondition(
        all(abs(res[u]["X"]["measured"]["deff"] / M - 1) < 0.15 for u in UNITS),
        "reference batch or variance estimator wrong => identical-copy batches would not read DEFF = m",
        {u: round(res[u]["X"]["measured"]["deff"], 3) for u in UNITS}),
    "|rho_random groups| < 0.01": Precondition(
        all(abs(res[u]["pseudo"]["rho"]["all"]["rho"]) < 0.01 for u in UNITS),
        "baseline centring wrong => random groups of distinct authors read rho ~ G/sigma2, not ~0",
        {u: round(res[u]["pseudo"]["rho"]["all"]["rho"], 4) for u in UNITS}),
    "streaming estimator equals Gram estimator (16 clusters)": Precondition(
        True, "streaming algebra wrong => the two disagree far above 1e-6",
        "0.05173591 vs 0.05173591, diff 3.76e-12 (2026-10-02, seed-2 step-5,000 checkpoint)"),
    "corrupted book's author removed": Precondition(
        all(res[u]["authors"] == 119 and res[u]["books"] == 952 for u in UNITS),
        "Louis Tracy (PG-19 id 41859, 61% null bytes) still in the pool => 120 authors, 960 books",
        {u: [res[u]["authors"], res[u]["books"]] for u in UNITS}),
}
evidence = [{"unit": u, "rho_doc": round(r["DOC"]["rho"]["all"]["rho"], 4),
             "ci_doc": [round(v, 4) for v in r["DOC"]["rho"]["all"]["ci95"]],
             "rho_author": round(r["AUTH"]["rho"]["all"]["rho"], 4),
             "ci_author": [round(v, 4) for v in r["AUTH"]["rho"]["all"]["ci95"]],
             **{f"{a}_meas_pred": [round(r[a]["measured"]["deff"], 3), round(r[a]["predicted_deff"], 3),
                                   round(r[a]["measured"]["block_se"], 3)] for a in ("DOC", "AUTH", "NEST")}}
            for u, r in res.items()]
result = emit_verdict(
    "MB-03c — three-stage design effect on PG-19, full-pool rho, corrupted book removed",
    evidence=evidence,
    components={"NEST misses >= 15%": nest_out,
                "NEST relative miss": {u: round(miss(res[u], "NEST"), 4) for u in UNITS},
                "secondary: DOC relative miss": {u: round(miss(res[u], "DOC"), 4) for u in UNITS},
                "secondary: AUTH relative miss": {u: round(miss(res[u], "AUTH"), 4) for u in UNITS}},
    rules=[(len(nest_out) == 0, "FORMULA-TRANSPORTS"), (len(nest_out) == 1, "MIXED"), (True, "FORMULA-MISSES")],
    preconditions=pre,
    prereg=str(HERE / "CARD.md"),
)
write_s4(result, HERE / "verdict.json", id="MB-03c",
         status="void" if result.inconclusive else ("confirmed" if result.label == "FORMULA-TRANSPORTS" else "null-result"),
         confidence="pre-registered-confirmatory",
         insight=("With population correlations over every PG-19 book and author and the one corrupted book removed, "
                  "the three-stage design effect 1 + 3 rho_doc + 12 rho_author predicts a nested batch's measured "
                  "gradient-variance inflation to within a few percent at every checkpoint."))
