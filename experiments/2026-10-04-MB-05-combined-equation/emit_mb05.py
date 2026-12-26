"""Score MB-05 against its locked §4 gate. Writes out/summary.json (the commitments' artifact)."""
import json
import math
from pathlib import Path

from verdict import Precondition, emit_verdict, write_s4

HERE = Path(__file__).resolve().parent
UNITS = ["mb01_seed0_0", "mb01_seed0_100", "mb01_seed0_500", "mb01_seed0_1500", "mb01_seed0_5000",
         "mb01b_seed1_1500", "mb01b_seed1_5000", "mb01b_seed2_1500", "mb01b_seed2_5000"]
res = {u: json.loads((HERE / "out" / u / "result.json").read_text()) for u in UNITS}
pred = json.loads((HERE / "predictions.json").read_text())

rows = {}
for u in UNITS:
    r, p = res[u], pred[u]
    m = r["A"]["deff"]
    rows[u] = {
        "measured": m, "block_se": r["A"]["block_se"], "predicted": p["combined_pred"],
        "miss": m / p["combined_pred"] - 1,
        "miss_chunks_only": m / p["chunk_only"] - 1, "miss_tokens_only": m / p["token_only"] - 1,
        "X": r["X"]["deff"],
        "near": r["B"]["rho_bins"][-1], "far": r["B"]["rho_bins"][-2],
        "near_minus_far": r["B"]["near_minus_far"], "near_minus_far_se": r["B"]["near_minus_far_se"],
        "rho_by_lag": r["B"]["rho_bins"][:-1],
        "pseudo_max": max(abs(x) for x in r["B"]["pseudo_rho_bins"]),
        "exact": max(r["check_exact"].values()),
    }
(HERE / "out" / "summary.json").write_text(json.dumps(rows, indent=2))

n_hold = sum(abs(v["miss"]) < 0.075 for v in rows.values())
diffs = [v["near_minus_far"] for v in rows.values()]
pooled = sum(diffs) / len(diffs)
pooled_se = math.sqrt(sum(v["near_minus_far_se"] ** 2 for v in rows.values())) / len(diffs)
ci = (pooled - 1.96 * pooled_se, pooled + 1.96 * pooled_se)
n_pos = sum(d > 0 for d in diffs)
A = "COMBINED-HOLDS" if n_hold >= 7 else "COMBINED-MISSES"
B = "FADES" if (ci[0] > 0 and n_pos >= 7) else ("REVERSED" if ci[1] < 0 else "FLAT")

pre = {
    "exactness < 1e-4": Precondition(
        all(v["exact"] < 1e-4 for v in rows.values()),
        "per-token vmap, chunking or the one-position head wrong => relative error far above 1e-4",
        {u: f"{v['exact']:.1e}" for u, v in rows.items()}),
    "identical copies DEFF within 16 ± 10%": Precondition(
        all(abs(v["X"] / 16 - 1) < 0.10 for v in rows.values()),
        "the 2,032-token with-replacement reference or the variance estimator wrong => copies would not read 16",
        {u: round(v["X"], 2) for u, v in rows.items()}),
    "random groups |rho| < 0.01 in every bin": Precondition(
        all(v["pseudo_max"] < 0.01 for v in rows.values()),
        "centring wrong => tokens from different sequences read rho ~ G/sigma2",
        {u: round(v["pseudo_max"], 4) for u, v in rows.items()}),
}
evidence = [{"unit": u, "measured": round(v["measured"], 4), "predicted": v["predicted"], "miss": round(v["miss"], 4),
             "vs_chunks_only": round(v["miss_chunks_only"], 3), "vs_tokens_only": round(v["miss_tokens_only"], 3),
             "near": round(v["near"], 5), "far": round(v["far"], 5),
             "diff": round(v["near_minus_far"], 5), "diff_se": round(v["near_minus_far_se"], 5)} for u, v in rows.items()]
result = emit_verdict(
    "MB-05 — combined equation (A) and fades (B)",
    evidence=evidence,
    components={"A: within 7.5% (need >= 7 of 9)": n_hold,
                "A: largest |miss|": round(max(abs(v["miss"]) for v in rows.values()), 4),
                "B: pooled near - far": round(pooled, 5), "B: pooled SE": round(pooled_se, 5),
                "B: pooled 95% CI": [round(ci[0], 5), round(ci[1], 5)], "B: positive (need >= 7 of 9)": n_pos},
    rules=[(True, f"{A} · {B}")],
    preconditions=pre,
    prereg=str(HERE / "CARD.md"),
)
write_s4(result, HERE / "verdict.json", id="MB-05",
         status="void" if result.inconclusive else ("confirmed" if (A == "COMBINED-HOLDS" and B == "FADES") else "null-result"),
         confidence="pre-registered-confirmatory",
         insight=("A batch's worth in independent tokens follows one equation: the within-sequence factor times the "
                  "chunk-level design effect predicted nine measured batches from earlier experiments' numbers, and "
                  "token gradients correlate more at short range than at long range."))
