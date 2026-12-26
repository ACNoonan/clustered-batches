"""MB-08 gate, written before the run. Reads runs/<ckpt>/result.json and deff_seq_inputs.json.

    python analyze.py <runs_dir> [--deff-json FILE] [--out out/summary.json]

Per checkpoint, with rho(T) the cut-chunk correlation and masked(T) the fixed-context one:

    r'    = rho(127) * DEFF_seq(127) / 127
    F(T)  = T * r' / DEFF_seq(T)                the formula
    a(T)  = masked(T) / F(T)                    claim A: 1 if averaging is all that happens
    e(T)  = rho(T) / F(T)                       claim B: the excess of cut chunks

Thresholds are §4 of CARD.md. This file is the gate; the card is its prose.
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINED = ["mb01_seed0_1500", "mb01_seed0_5000", "mb01b_seed1_1500", "mb01b_seed1_5000",
           "mb01b_seed2_1500", "mb01b_seed2_5000"]
STAGES = ["mb01_seed0_0", "mb01_seed0_100", "mb01_seed0_500", "mb01_seed0_1500", "mb01_seed0_5000"]
A_BAND = (0.75, 1.33)
COPIES_TOL, DEFF_TOL = 0.05, 0.05
# Random-groups bound. 0.003 is >= 5 SE on the trained outside checkpoint (SE 0.0004-0.0006 at 160
# clusters). An untrained outside model reads SE up to about 0.0018 at 160 clusters (scaled from 24),
# so steps 0, 100 and 500 get 0.006.
EARLY = {"mb01_seed0_0", "mb01_seed0_100", "mb01_seed0_500"}
PSEUDO_BOUND = lambda name: 0.006 if name in EARLY else 0.003


def one(res, deff, name):
    T = res["T"]
    rp = T["127"]["rho"]["rho"] * deff["127"] / 127
    row = {"rho_127": T["127"]["rho"]["rho"], "r_prime": rp, "void": []}
    for t in ("16", "64"):
        F = int(t) * rp / deff[t]
        row[f"F_{t}"] = F
        row[f"a_{t}"] = T[t]["masked"]["rho"] / F
        row[f"last_over_F_{t}"] = T[t]["last"]["rho"] / F
        row[f"e_{t}"] = T[t]["rho"]["rho"] / F
    for t, e in T.items():
        if abs(e["measured_X"]["deff"] - 8) > 8 * COPIES_TOL:
            row["void"].append(f"copies T={t}: {e['measured_X']['deff']:.3f}")
        if abs(e["pseudo"]["rho"]) >= PSEUDO_BOUND(name):
            row["void"].append(f"random groups T={t}: {e['pseudo']['rho']:.5f}")
        if abs(e["measured_D"]["deff"] / e["predicted_deff"] - 1) > DEFF_TOL:
            row["void"].append(f"measured vs 1+7rho T={t}: {e['measured_D']['deff']:.3f} vs {e['predicted_deff']:.3f}")
    return row


def gate(rows):
    out = {"void": {k: r["void"] for k, r in rows.items() if r["void"]}}
    tr = [rows[k] for k in TRAINED if k in rows]
    in_band = lambda x: A_BAND[0] <= x <= A_BAND[1]
    n_a = sum(in_band(r["a_16"]) and in_band(r["a_64"]) for r in tr)
    out["A"] = {"n_in_band": n_a, "of": len(tr),
                "outcome": "AGGREGATES" if n_a >= 5 else "DOES-NOT-AGGREGATE"}
    n_special = sum(r["e_16"] >= 2 and r["e_16"] > r["e_64"] for r in tr)
    n_plain = sum(r["e_16"] < A_BAND[1] for r in tr)
    out["B"] = {"n_special": n_special, "n_plain": n_plain, "of": len(tr),
                "outcome": "START-SPECIAL" if n_special >= 5 else "START-PLAIN" if n_plain >= 5 else "MIXED"}
    if all(k in rows for k in STAGES):
        e0, e5 = rows[STAGES[0]]["e_16"], rows[STAGES[-1]]["e_16"]
        out["C"] = {"e_16_by_stage": [rows[k]["e_16"] for k in STAGES],
                    "outcome": ("LEARNED" if e0 < 2 and e5 >= 2 * e0
                                else "STRUCTURAL" if e0 >= 0.75 * e5 else "MIXED")}
    # A void control voids the claims that use its checkpoint: trained ones A and B, the stage series C.
    if any(k in out["void"] for k in TRAINED):
        out["A"]["outcome"] = out["B"]["outcome"] = "VOID"
    if "C" in out and any(k in out["void"] for k in STAGES):
        out["C"]["outcome"] = "VOID"
    out["overall"] = "/".join(out[k]["outcome"] for k in "ABC" if k in out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--deff-json", default=str(HERE / "deff_seq_inputs.json"))
    ap.add_argument("--out", default=str(HERE / "out" / "summary.json"))
    a = ap.parse_args()
    deff = json.loads(Path(a.deff_json).read_text())["deff_seq"]
    rows = {p.parent.name: one(json.loads(p.read_text()), deff[p.parent.name], p.parent.name)
            for p in sorted(Path(a.runs).glob("*/result.json")) if p.parent.name in deff}
    summary = {"checkpoints": sorted(rows), "rows": rows, "gate": gate(rows)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(summary, indent=1))
    for k, r in rows.items():
        print(f"{k:20} rho127 {r['rho_127']:.4f}  a16 {r['a_16']:.2f} a64 {r['a_64']:.2f}  "
              f"e16 {r['e_16']:.2f} e64 {r['e_64']:.2f}  {'VOID ' + '; '.join(r['void']) if r['void'] else ''}")
    print(json.dumps(summary["gate"], indent=1))


if __name__ == "__main__":
    main()
