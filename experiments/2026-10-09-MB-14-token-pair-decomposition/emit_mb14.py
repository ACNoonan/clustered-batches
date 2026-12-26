"""Score MB-14 against its locked §4 gate. analyze.py is the gate; this wraps it in emit_verdict."""
import json
from pathlib import Path

from analyze import EXACT, MIN_STR, RHO_MB08, RHO_TOL, SHUF_TOL, STAGES, TRAINED, UNITS, gate, one
from verdict import Precondition, emit_verdict, write_s4

HERE = Path(__file__).resolve().parent
rows = {u: one(HERE / "out" / u) for u in UNITS}
g = gate(rows)
(HERE / "out" / "summary.json").write_text(json.dumps({"rows": rows, "gate": g}, indent=1, default=float))
tr = [rows[u] for u in TRAINED]

pre = {
    f"table means and single entries match gradients formed in full, under {EXACT}": Precondition(
        g["void"]["exactness"],
        "a position, a mask or the tied embedding handled wrongly => the closed-form inner products would not match",
        max(r["worst_check"] for r in rows.values())),
    f"rho_doc rebuilt from the cells within {RHO_TOL:.0%} of MB-08's value, trained checkpoints": Precondition(
        g["void"]["rho_doc rebuilt"],
        "sibling and stranger tables sampled on different marginals (MB-03's error) => the cells would not sum to rho_doc",
        {u: [round(rows[u]["rho_doc"], 4), RHO_MB08[u]] for u in TRAINED}),
    f"shuffled target classes bring V within {SHUF_TOL} of the shuffle's expectation": Precondition(
        g["void"]["shuffled"],
        "the bucketing leaks something other than token identity => V would stay high with the labels permuted",
        [[round(r["V_shuffled"], 4), round(r["V_shuffled_expected"], 4)] for r in tr]),
    f"at least {MIN_STR} stranger pairs in each of the three bands K uses": Precondition(
        g["void"]["stranger pairs"],
        "too few same-token stranger pairs in a band => its stranger rate, and so the count term, is noise",
        [round(min(r["stranger_pairs"][1:4])) for r in tr]),
}
evidence = [{"unit": u, "V": round(r["V"], 3), "se_V": round(r["se_V"], 3), "K": round(r["K"], 3), "se_K": round(r["se_K"], 3),
             "rho_doc": round(r["rho_doc"], 4), "different_token_share": round(r["share"][0], 3),
             "V_input": round(r["V_input"], 3), "embed_share": round(r["embed_share"], 3),
             "naive": round(r["naive"], 3), "null_same_token": round(r["null_same_token"], 3)} for u, r in rows.items()]
result = emit_verdict(
    "MB-14 — different-token pairs pull apart (A), agreement against count (B)",
    evidence=evidence,
    components={"A: V >= 1.05 (need >= 5 of 6 trained)": g["A"]["n_pull"],
                "A: V <= 1.00": g["A"]["n_not"],
                "A: V range, trained": [round(min(r["V"] for r in tr), 3), round(max(r["V"] for r in tr), 3)],
                "B: K <= 0.45 (need >= 5 of 6 trained)": g["B"]["n_agree"],
                "B: K >= 0.55": g["B"]["n_count"],
                "B: K range, trained": [round(min(r["K"] for r in tr), 3), round(max(r["K"] for r in tr), 3)],
                "V at step 5,000, mean of training seeds 0-2 (the bet)": round(g["V_step_5000_mean"], 4),
                "V at steps 0, 100, 500, 1500, 5000 (seed 0)": [round(x, 3) for x in g["V_by_stage"]],
                "K at steps 0, 100, 500, 1500, 5000 (seed 0)": [round(x, 3) for x in g["K_by_stage"]]},
    rules=[(True, g["overall"].replace("/", " · "))],
    preconditions=pre,
    prereg=str(HERE / "CARD.md"),
)
INSIGHT = {
    "PULL-APART": "Two chunks of one article agree only on the tokens they both predict; on every other pair of tokens their gradients oppose each other more than two unrelated chunks' do",
    "NOT-NEGATIVE": "Pairs of tokens with different targets do not pull two chunks of one article apart; the outside checkpoint's negative reading did not replicate",
    "UNCLEAR": "Whether tokens with different targets pull two chunks of one article apart is not settled across checkpoints",
    "AGREEMENT-LED": "and most of the shared part comes from the same token's gradients agreeing more within an article, not from the article repeating its tokens more often.",
    "COUNT-LED": "and most of the shared part is the article repeating its tokens more often, which a token count would see without any gradient.",
    "SPLIT": "and the shared part divides between more repeated tokens and stronger agreement per repeat without either leading.",
}
ok = g["overall"] == "PULL-APART/AGREEMENT-LED"
void = result.inconclusive or g["overall"] == "VOID"
write_s4(result, HERE / "verdict.json", id="MB-14",
         status="void" if void else ("confirmed" if ok else "null-result"),
         confidence="pre-registered-confirmatory",
         insight="An instrument control failed, so the token-pair shares are not reported." if void
         else f"{INSIGHT[g['A']['outcome']]}, {INSIGHT[g['B']['outcome']]}")
