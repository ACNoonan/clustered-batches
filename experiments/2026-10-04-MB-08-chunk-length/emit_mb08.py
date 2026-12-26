"""Score MB-08 against its locked §4 gate. analyze.py is the gate; this wraps it in emit_verdict."""
import json
from pathlib import Path

from analyze import PSEUDO_BOUND, STAGES, TRAINED, gate, one
from verdict import Precondition, emit_verdict, write_s4

HERE = Path(__file__).resolve().parent
UNITS = STAGES[:3] + TRAINED
deff = json.loads((HERE / "deff_seq_inputs.json").read_text())["deff_seq"]
res = {u: json.loads((HERE / "out" / u / "result.json").read_text()) for u in UNITS}
rows = {u: one(res[u], deff[u], u) for u in UNITS}
g = gate(rows)
(HERE / "out" / "summary.json").write_text(json.dumps({"checkpoints": sorted(rows), "rows": rows, "gate": g}, indent=1))

cells = [(u, t, e) for u in UNITS for t, e in res[u]["T"].items()]
pre = {
    "identical copies DEFF within 8 ± 5%": Precondition(
        all(abs(e["measured_X"]["deff"] / 8 - 1) <= 0.05 for _, _, e in cells),
        "the variance estimator or the batch builder wrong => eight copies of one chunk would not read 8",
        [round(min(e["measured_X"]["deff"] for _, _, e in cells), 3), round(max(e["measured_X"]["deff"] for _, _, e in cells), 3)]),
    "random groups |rho| under 0.003 (0.006 at steps 0, 100, 500)": Precondition(
        all(abs(e["pseudo"]["rho"]) < PSEUDO_BOUND(u) for u, _, e in cells),
        "centring wrong, or the bound too loose to tell 0.0075 from zero => chunks of different articles read a nonzero rho",
        {u: round(max(abs(e["pseudo"]["rho"]) for uu, _, e in cells if uu == u), 5) for u in UNITS}),
    "measured DEFF within 5% of 1 + 7 rho": Precondition(
        all(abs(e["measured_D"]["deff"] / e["predicted_deff"] - 1) <= 0.05 for _, _, e in cells),
        "rho and the batch variance measured on different things => the identity 1 + (m - 1) rho would not close",
        round(max(abs(e["measured_D"]["deff"] / e["predicted_deff"] - 1) for _, _, e in cells), 4)),
}
evidence = [{"unit": u, "rho_127": round(r["rho_127"], 4), "F_16": round(r["F_16"], 4), "a_16": round(r["a_16"], 2),
             "a_64": round(r["a_64"], 2), "e_16": round(r["e_16"], 2), "e_64": round(r["e_64"], 2),
             "last_16": round(r["last_over_F_16"], 2), "last_64": round(r["last_over_F_64"], 2)} for u, r in rows.items()]
tr = [rows[u] for u in TRAINED]
result = emit_verdict(
    "MB-08 — averaging (A), the start of a chunk (B), learned (C)",
    evidence=evidence,
    components={"A: both a in 0.75-1.33 (need >= 5 of 6)": g["A"]["n_in_band"],
                "A: a range, trained": [round(min(min(r["a_16"], r["a_64"]) for r in tr), 2),
                                        round(max(max(r["a_16"], r["a_64"]) for r in tr), 2)],
                "B: e(16) >= 2 and above e(64) (need >= 5 of 6)": g["B"]["n_special"],
                "B: e(16) range, trained": [round(min(r["e_16"] for r in tr), 2), round(max(r["e_16"] for r in tr), 2)],
                "B: e(64) range, trained": [round(min(r["e_64"] for r in tr), 2), round(max(r["e_64"] for r in tr), 2)],
                "C: e(16) at steps 0, 100, 500, 1500, 5000": [round(x, 2) for x in g["C"]["e_16_by_stage"]]},
    rules=[(True, g["overall"].replace("/", " · "))],
    preconditions=pre,
    prereg=str(HERE / "CARD.md"),
)
ok = g["overall"] == "AGGREGATES/START-SPECIAL/LEARNED"
write_s4(result, HERE / "verdict.json", id="MB-08",
         status="void" if (result.inconclusive or "VOID" in g["overall"]) else ("confirmed" if ok else "null-result"),
         confidence="pre-registered-confirmatory",
         insight=("With context held fixed, same-document gradient correlation grows with token count as averaging "
                  "predicts, but the low-context start of a chunk carries about four times more document signal than "
                  "that, an excess the model learns between steps 100 and 1,500."))
