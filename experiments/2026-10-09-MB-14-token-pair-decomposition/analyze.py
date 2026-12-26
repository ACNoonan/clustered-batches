"""MB-14's locked §4 gate. Pools each checkpoint's measurement seeds and scores claims A and B.

    python analyze.py            # reads out/<unit>/pairs_s*/, writes out/summary.json

Locked 2026-10-11, before any checkpoint in UNITS was measured by mbde.measure_pairs.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from mbde.measure_pairs import summarize  # noqa: E402

STAGES = ["mb01_seed0_0", "mb01_seed0_100", "mb01_seed0_500", "mb01_seed0_1500", "mb01_seed0_5000"]
TRAINED = ["mb01_seed0_1500", "mb01_seed0_5000", "mb01b_seed1_1500", "mb01b_seed1_5000", "mb01b_seed2_1500", "mb01b_seed2_5000"]
STEP_5000 = ["mb01_seed0_5000", "mb01b_seed1_5000", "mb01b_seed2_5000"]
UNITS = STAGES[:3] + TRAINED
SEEDS = (1, 2, 3)
# ρ_doc at 127 tokens per checkpoint, from MB-08's summary.json (its arm at T = 127)
RHO_MB08 = {"mb01_seed0_0": 0.0696, "mb01_seed0_100": 0.1047, "mb01_seed0_500": 0.0676, "mb01_seed0_1500": 0.0582,
            "mb01_seed0_5000": 0.0498, "mb01b_seed1_1500": 0.0617, "mb01b_seed1_5000": 0.0525,
            "mb01b_seed2_1500": 0.0613, "mb01b_seed2_5000": 0.0533}
A_PULL, A_NOT = 1.05, 1.00          # claim A cuts on V
B_AGREE, B_COUNT = 0.45, 0.55       # claim B cuts on K
NEED = 5                            # of the 6 trained checkpoints
EXACT, RHO_TOL, SHUF_TOL, MIN_STR = 1e-4, 0.15, 0.01, 300


def one(root):
    """Pool one checkpoint's measurement seeds: every seed's groups as one sample of groups."""
    runs = [root / f"pairs_s{s}" for s in SEEDS]
    res = [json.loads((r / "result.json").read_text()) for r in runs]
    assert all(r["groups_done"] == r["groups"] == 100 for r in res), "a seed did not finish its 100 groups"
    zs, off = [], 0
    for r in runs:
        z = dict(np.load(r / "tables.npz"))
        z["group"], z["self_group"] = z["group"] + off, z["self_group"] + off
        off = int(z["group"].max()) + 1
        zs.append(z)
    p = summarize({k: np.concatenate([z[k] for z in zs]) for k in zs[0]}, 2000)
    worst = max([c["entries"][g] for r in res for c in r["checks"] for g in c["entries"]]
                + [v for r in res for c in r["checks"] for g in c["chunks"].values() for v in g.values()])
    bt = p["by_target_class"]
    return {"V": p["V"], "se_V": p["se_boot"]["V"], "K": p["K"], "se_K": p["se_boot"]["K"],
            "V_by_seed": [r["V"] for r in res], "K_by_seed": [r.get("K") for r in res],
            "rho_doc": p["rho_doc"], "se_rho": p["se_boot"]["rho_doc"],
            "share": [b["share"] for b in bt], "count_term": [b["count_term"] for b in bt],
            "agree_term": [b["agree_term"] for b in bt],
            "stranger_pairs": [b["pairs_str"] * p["tables"]["strangers"] for b in bt],
            "V_input": p["V_input"], "V_embed": p["V_embed"], "V_blocks": p["V_blocks"], "embed_share": p["embed_share"],
            "position_share": p["position_share"], "r_prime": p["r_prime"],
            "V_shuffled": p["V_shuffled"], "V_shuffled_expected": p["V_shuffled_expected"],
            "naive": p["naive_same_token_share_on_strangers"], "null_same_token": p["null"]["same_token"],
            "worst_check": worst, "tables": p["tables"], "seconds": [r["seconds"] for r in res]}


def gate(rows):
    tr = [rows[u] for u in TRAINED]
    void = {"exactness": max(r["worst_check"] for r in rows.values()) < EXACT,
            "rho_doc rebuilt": all(abs(rows[u]["rho_doc"] / RHO_MB08[u] - 1) <= RHO_TOL for u in TRAINED),
            "shuffled": all(abs(r["V_shuffled"] - r["V_shuffled_expected"]) <= SHUF_TOL for r in tr),
            "stranger pairs": all(min(r["stranger_pairs"][1:4]) >= MIN_STR for r in tr)}
    n_pull, n_not = sum(r["V"] >= A_PULL for r in tr), sum(r["V"] <= A_NOT for r in tr)
    n_agree, n_count = sum(r["K"] <= B_AGREE for r in tr), sum(r["K"] >= B_COUNT for r in tr)
    A = "PULL-APART" if n_pull >= NEED else "NOT-NEGATIVE" if n_not >= NEED else "UNCLEAR"
    B = "AGREEMENT-LED" if n_agree >= NEED else "COUNT-LED" if n_count >= NEED else "SPLIT"
    return {"void": void, "A": {"outcome": A, "n_pull": n_pull, "n_not": n_not},
            "B": {"outcome": B, "n_agree": n_agree, "n_count": n_count},
            "overall": "VOID" if not all(void.values()) else f"{A}/{B}",
            "V_step_5000_mean": float(np.mean([rows[u]["V"] for u in STEP_5000])),
            "V_by_stage": [rows[u]["V"] for u in STAGES], "K_by_stage": [rows[u]["K"] for u in STAGES]}


if __name__ == "__main__":
    rows = {u: one(HERE / "out" / u) for u in UNITS}
    g = gate(rows)
    (HERE / "out" / "summary.json").write_text(json.dumps({"rows": rows, "gate": g}, indent=1, default=float))
    print(json.dumps(g, indent=1, default=float))
