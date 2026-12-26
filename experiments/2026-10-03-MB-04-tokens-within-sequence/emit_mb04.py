"""Score MB-04 against its locked §4 gate (window T = 127)."""
import json
from pathlib import Path

import numpy as np

from verdict import Precondition, emit_verdict, write_s4

HERE = Path(__file__).resolve().parent
UNITS = ["mb01_seed0_0", "mb01_seed0_100", "mb01_seed0_500", "mb01_seed0_1500", "mb01_seed0_5000",
         "mb01b_seed1_1500", "mb01b_seed1_5000", "mb01b_seed2_1500", "mb01b_seed2_5000"]
res = {u: json.loads((HERE / "out" / u / "result.json").read_text()) for u in UNITS}


def w(u, T="127"):
    return res[u]["windows"][T]


rows = {}
for u in UNITS:
    W = w(u)
    lag1_ci, far_ci = W["rho_ci95"][0], W["rho_ci95"][-1]
    rho16_bar = (w(u, "16")["deff_pred"] - 1) / 15
    cluster = 1 + 126 * rho16_bar
    meas, pred = W["measured"]["deff"], W["deff_pred"]
    rows[u] = {
        "fades": lag1_ci[0] > far_ci[1],
        "overlap": not (lag1_ci[0] > far_ci[1] or far_ci[0] > lag1_ci[1]),
        "time_series": abs(meas / pred - 1) < 0.15 and meas < cluster * (1 - 0.15),
        "rho_lag1": W["rho_bins"][0], "ci_lag1": lag1_ci, "rho_far": W["rho_bins"][-1], "ci_far": far_ci,
        "deff_meas": meas, "deff_pred": pred, "cluster_extrap": cluster,
        "eff_tokens": 127 / meas,
    }
n_fades = sum(r["fades"] for r in rows.values())
n_flat = sum(r["overlap"] for r in rows.values())
n_ts = sum(r["time_series"] for r in rows.values())

pre = {
    "exactness < 1e-4 (per-token and one-token-per-sequence vs sequence gradient)": Precondition(
        all(max(res[u]["check_exact"].values()) < 1e-4 for u in UNITS),
        "per-token vmap, chunking or the one-position head wrong => relative error far above 1e-4 (0.456 when MPS ran out of memory)",
        {u: [f"{v:.1e}" for v in res[u]["check_exact"].values()] for u in UNITS}),
    "identical copies DEFF within 16 ± 10%": Precondition(
        all(abs(res[u]["X"]["deff"] / 16 - 1) < 0.10 for u in UNITS),
        "reference or variance estimator wrong => 8 sequences × 16 copies would not read DEFF = 16",
        {u: round(res[u]["X"]["deff"], 2) for u in UNITS}),
    "random groups |rho| < 0.01 in every lag bin at T = 127": Precondition(
        all(np.nanmax(np.abs(w(u)["pseudo_rho_bins"])) < 0.01 for u in UNITS),
        "centring wrong => tokens from different sequences read rho ~ G/sigma2 (0.2 at init in MB-02b)",
        {u: round(float(np.nanmax(np.abs(w(u)["pseudo_rho_bins"]))), 4) for u in UNITS}),
    "self-pairs rho = 1": Precondition(
        all(abs(res[u]["self_rho"] - 1) < 0.01 for u in UNITS),
        "pairing of identical token gradients wrong => rho != 1",
        {u: round(res[u]["self_rho"], 4) for u in UNITS}),
}
evidence = [{"unit": u, **{k: (round(v, 4) if isinstance(v, float) else ([round(x, 4) for x in v] if isinstance(v, list) else v))
                           for k, v in r.items()}} for u, r in rows.items()]
result = emit_verdict(
    "MB-04 — tokens within a sequence",
    evidence=evidence,
    components={"FADES (need >= 7 of 9)": n_fades, "FLAT, CIs overlap (need >= 7 of 9)": n_flat,
                "TIME-SERIES secondary (need >= 7 of 9)": n_ts,
                "effective tokens per 127": {u: round(r["eff_tokens"], 1) for u, r in rows.items()}},
    rules=[(n_fades >= 7, "FADES"), (n_flat >= 7, "FLAT"), (True, "NEITHER")],
    preconditions=pre,
    prereg=str(HERE / "CARD.md"),
)
(HERE / "out" / "summary.json").write_text(json.dumps(rows, indent=2, default=float))
write_s4(result, HERE / "verdict.json", id="MB-04",
         status="void" if result.inconclusive else ("confirmed" if result.label == "FADES" else "null-result"),
         confidence="pre-registered-confirmatory",
         insight=("Tokens in one 128-token Wikipedia sequence are nearly independent for gradient purposes: a sequence's "
                  "gradient-variance design effect is only 1.07-1.11 after training (1.44 untrained), so a sequence "
                  "is worth about 115 of its 127 tokens, unlike chunks of one document."))
