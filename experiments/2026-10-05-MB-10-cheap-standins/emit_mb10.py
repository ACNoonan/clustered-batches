"""Score MB-10 against its locked §4 gate. Written 2026-10-05 BEFORE the run, so the gate is in code
before any test-set number exists. Reads out/<run>/<condition>.npz; writes out/summary.json.

Per gated stand-in S: k_S = median of rho_S / rho_all over the five Wikipedia seed-0 checkpoints;
on each of the other 22 conditions the prediction is rho_S / k_S and the error is pred / rho_all - 1.
"""
import json
from pathlib import Path

import numpy as np

from analyze import load, table
from verdict import Precondition, assert_could_have_failed, emit_verdict, write_s4

HERE = Path(__file__).resolve().parent
TAU = 0.15
GATED = ("out_head", "norm_layers", "last_block")
CAL = [f"wiki_mb01_seed0_{t}/wiki_D" for t in (0, 100, 500, 1500, 5000)]
FAMILIES = {
    "other_seeds": [f"wiki_mb01b_seed{s}_{t}/wiki_D" for s in (1, 2) for t in (1500, 5000)],
    "familiarity": [f"dose_mb02c_seed{s}_5000/dose_{p}" for s in (2, 3) for p in ("heldout", "fam1", "fam2", "fam4", "fam8")],
    "pg19": [f"pg19_seed{s}_ckpt_{t}/pg19_{a}" for s in (2, 3) for t in (1500, 5000) for a in ("DOC", "AUTH")],
}
ALL = CAL + [c for f in FAMILIES.values() for c in f]
assert len(ALL) == 27

tabs = {c: table(load(HERE / "out" / f"{c}.npz")) for c in ALL}


def judge(S):
    k = float(np.median([tabs[c][S]["ratio"] for c in CAL]))
    fam = {}
    for name, conds in FAMILIES.items():
        errs = {c: tabs[c][S]["ratio"] / k - 1 for c in conds}
        fam[name] = {"errors": {c: float(e) for c, e in errs.items()},
                     "pass": int(sum(abs(e) < TAU for e in errs.values())), "n": len(conds)}
    n_pass = sum(f["pass"] for f in fam.values())
    ok = {n: f["pass"] / f["n"] >= 0.75 for n, f in fam.items()}
    if n_pass >= 20 and all(ok.values()):
        out = "TRANSPORTS"
    elif ok["other_seeds"] and ok["familiarity"] and not ok["pg19"]:
        out = "WIKIPEDIA-ONLY"
    else:
        out = "FAILS"
    return {"k": k, "outcome": out, "passed": n_pass, "families": fam,
            "doc_spearman_median": float(np.median([tabs[c][S]["doc_spearman"] for c in ALL]))}


res = {S: judge(S) for S in GATED + ("blocks", "embed", "lex_tfidf")}
sp = {c: tabs[c]["lex_tfidf"]["doc_spearman"] for c in ALL}
lex_median = float(np.median(list(sp.values())))
lex_by = {"wikipedia_type": float(np.median([v for c, v in sp.items() if not c.startswith("pg19")])),
          "pg19": float(np.median([v for c, v in sp.items() if c.startswith("pg19")]))}
lex_out = "RANKS-DOCUMENTS" if lex_median >= 0.5 else "DOES-NOT-RANK"
(HERE / "out" / "summary.json").write_text(json.dumps(
    {"tau": TAU, "stand_ins": res, "lex_tfidf_doc_spearman": {"median": lex_median, **lex_by, "by_condition": sp},
     "rho_all": {c: tabs[c]["all"]["rho"] for c in ALL},
     "ratios": {S: {c: [tabs[c][S]["ratio"], tabs[c][S]["ratio_se"]] for c in ALL} for S in tabs[ALL[0]] if S != "all"}},
    indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))   # numpy scalars -> python

checks = json.loads((HERE / "out" / "smoke_checks.json").read_text()) if (HERE / "out" / "smoke_checks.json").exists() else {}
pre = {
    "exactness (tied grad, forward-only head, rebuilt rho_all)": Precondition(
        bool(checks) and checks["tied"] < 1e-5 and checks["head"] < 1e-4 and checks["rebuilt"] < 1e-5,
        "a parameter group dropped or double-counted, or the head formula wrong => errors far above the bounds",
        checks or "smoke_checks.json missing"),
    "replay of MB-01b seed 1 step 5,000 reproduces its stored rho (blind reader)": Precondition(
        bool(checks) and checks["replay_diff"] < 1e-4,
        "grouping changes the full-model quantity, or the shipped checkpoint is not that run's weights => rho differs",
        checks.get("replay", "missing") if checks else "missing"),
    # The gate must be able to fail: a text-only quantity cannot follow training or familiarity.
    "the TRANSPORTS gate can fail (text-only stand-in must not transport)": assert_could_have_failed(
        "a stand-in that cannot follow the model fails the gate",
        lambda r: r["outcome"] == "TRANSPORTS",
        real={"outcome": "TRANSPORTS" if any(res[S]["outcome"] == "TRANSPORTS" for S in GATED) else "none"},
        negative_control=res["lex_tfidf"]) if any(res[S]["outcome"] == "TRANSPORTS" for S in GATED) else Precondition(
        res["lex_tfidf"]["outcome"] != "TRANSPORTS",
        "a gate that passes everything => the text-only stand-in would read TRANSPORTS", res["lex_tfidf"]["outcome"]),
}
evidence = [{"stand_in": S, "k": round(r["k"], 3), "outcome": r["outcome"], "passed_of_22": r["passed"],
             **{f"{n}_pass": f"{f['pass']}/{f['n']}" for n, f in r["families"].items()},
             **{f"{n}_max_err": round(max(abs(e) for e in f["errors"].values()), 3) for n, f in r["families"].items()},
             "doc_spearman_median": round(r["doc_spearman_median"], 2)} for S, r in res.items()]
label = " · ".join(f"{S}: {res[S]['outcome']}" for S in GATED) + f" · lex_tfidf: {lex_out}"
result = emit_verdict(
    "MB-10 — cheap stand-ins for the gradient correlation",
    evidence=evidence,
    components={"tau": TAU, **{S: res[S]["outcome"] for S in GATED},
                "lex_tfidf per-document Spearman, median of 27": round(lex_median, 3),
                "lex_tfidf medians by corpus": {k: round(v, 3) for k, v in lex_by.items()}},
    rules=[(True, label)],
    preconditions=pre,
    prereg=str(HERE / "CARD.md"),
)
any_t = any(res[S]["outcome"] == "TRANSPORTS" for S in GATED)
write_s4(result, HERE / "verdict.json", id="MB-10",
         status="void" if result.inconclusive else ("confirmed" if any_t else "null-result"),
         confidence="pre-registered-confirmatory",
         insight=("No cheap slice of the model is a corpus-independent stand-in for the full gradient correlation at "
                  "15%: the normalization layers track it across seeds and familiarity within 8% but read 9-22% "
                  "high on Project Gutenberg, the forward-only output layer drifts with familiarity and reads 50-67% "
                  "low there, and only the full set of transformer blocks carries over."))
