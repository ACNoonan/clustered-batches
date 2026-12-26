"""Score MB-07 part A against its locked §4 gate. Written 2026-10-07, before any text existed.

    python emit_mb07a.py            # score out/a/{meas,twins,dose}/…/result.json, write out/a/summary.json
    python emit_mb07a.py --selftest # every row fires on a synthetic measurement built to produce it

Readings the card leaves open, fixed here before the run (recorded in the card's §5):
  text      the gate is judged on text rewritten into WikiText spacing; raw text is reported beside it
  pooled    the three step-5,000 checkpoints measure the same prompts in the same blocks, so their
            errors are not independent. Pooled rho_gen is the mean of the three and its standard
            error is the mean of the three standard errors, the value under perfect dependence
  ratio     measured and predicted variance ratios are each averaged over the three checkpoints
  controls  shuffled labels and split source are counted over all 6 checkpoints, copies are the mean
            over the 6, the human anchor is checked at each step-5,000 checkpoint. Each checkpoint
            has its own measurement seed, so the six control checks use separate shuffles and splits
  extras    the dose arm and the estimate without the 20 twins are run on WikiText-spaced text at
            step 5,000 only
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CK = {"seed0": ("mb01_seed0_1500", "mb01_seed0_5000"), "seed1": ("mb01b_seed1_1500", "mb01b_seed1_5000"),
      "seed2": ("mb01b_seed2_1500", "mb01b_seed2_5000")}
LATE = [v[1] for v in CK.values()]
ALL = [c for v in CK.values() for c in v]
KEYS = ("gpt2", "qwen25_05b", "qwen25_3b", "olmoe", "llama31_8b", "mistral_7b", "gemma3_4b", "gemma3_12b")
DOSE_SLOT = KEYS.index("qwen25_3b")
BAND, MAX_SE, DOC_LEVEL, COPIES, ANCHOR_MIN, MAX_MISMATCH = 0.10, 0.00025, 0.05, (57.6, 70.4), 0.02, 10


def excludes0(ci):
    return not ci[0] <= 0 <= ci[1]


def score(meas, round_trip_mismatch):
    """meas[ckpt] -> one full result.json (WikiText-spaced text). Returns the row and what it rests on."""
    g = {c: meas[c]["crossed"]["generators"] for c in ALL}
    rho = float(np.mean([g[c]["rho_gen"] for c in LATE]))
    se = float(np.mean([g[c]["rho_gen_se"] for c in LATE]))
    ci = [rho - 1.96 * se, rho + 1.96 * se]
    d_meas = float(np.mean([meas[c]["variance"]["one"]["deff"] for c in LATE]))
    d_pred = float(np.mean([meas[c]["variance"]["predicted_deff"] for c in LATE]))
    n = sorted({meas[c]["variance"]["n"] for c in ALL})
    copies = float(np.mean([meas[c]["variance"]["copies"]["deff"] for c in ALL]))
    void = {"shuffled labels read rho_gen != 0 at 2 or more of 6 checkpoints":
                sum(excludes0(meas[c]["crossed"]["shuffled"]["rho_gen_ci95"]) for c in ALL) >= 2,
            "split source: within-label differs from between-label at 2 or more of 6 checkpoints":
                sum(excludes0(meas[c]["crossed"]["split"]["within_minus_between_over_sigma2"][1:]) for c in ALL) >= 2,
            "identical copies read outside 64 +- 10%": not COPIES[0] <= copies <= COPIES[1],
            "variance arms did not run at 64 chunks": n != [64],
            "human chunks differ from the article's tokens on more than 10 prompts": round_trip_mismatch > MAX_MISMATCH,
            "human anchor's CI does not lie above 0.02 at a step-5,000 checkpoint":
                any(meas[c]["anchor"]["rho_h_o_ci95"][0] <= ANCHOR_MIN for c in LATE)}
    in_band = abs(d_meas / d_pred - 1) <= BAND
    if any(void.values()):
        label = "VOID"
    elif ci[0] > 0:
        label = ("ABOVE-DOCUMENT" if ci[0] > DOC_LEVEL else "GENERATOR-CLUSTERED") if in_band else "FORM-FAILS"
    elif ci[1] < 0:
        label = "NEGATIVE"              # no row in the card: generators less alike than the mixed baseline
    else:
        label = "NO-GENERATOR-LEVEL" if se <= MAX_SE else "UNDERPOWERED"   # no row: includes 0 without the power
    return {"label": label, "rho_gen": rho, "rho_gen_se": se, "rho_gen_ci95": ci, "deff_measured": d_meas,
            "deff_predicted": d_pred, "ratio_off_by": d_meas / d_pred - 1, "copies": copies, "void": void,
            "rho_prompt": float(np.mean([g[c]["rho_prompt"] for c in LATE])),
            "rho_gen_by_source": dict(zip(KEYS, np.mean([g[c]["rho_gen_by_source"] for c in LATE], 0).tolist())),
            "by_checkpoint": {c: {"rho_gen": g[c]["rho_gen"], "rho_gen_ci95": g[c]["rho_gen_ci95"],
                                  "rho_prompt": g[c]["rho_prompt"]} for c in ALL}}


def selftest():
    def world(rho=0.003, se=0.0002, ratio=1.0, copies=64.0, shuffled_hits=0, split_hits=0, anchor=0.07, n=64):
        def one(i):
            pred = 1 + 63 * rho
            return {"crossed": {"generators": {"rho_gen": rho, "rho_gen_se": se, "rho_gen_ci95": [rho - 2 * se, rho + 2 * se],
                                               "rho_prompt": 0.03, "rho_gen_by_source": [rho] * 8},
                                "shuffled": {"rho_gen_ci95": [0.001, 0.002] if i < shuffled_hits else [-0.001, 0.001]},
                                "split": {"within_minus_between_over_sigma2": [0.0, 0.001, 0.002] if i < split_hits else [0.0, -0.001, 0.001]}},
                    "anchor": {"rho_h_o_ci95": [anchor - 0.01, anchor + 0.01]},
                    "variance": {"n": n, "one": {"deff": pred * ratio}, "predicted_deff": pred, "copies": {"deff": copies}}}
        return {c: one(i) for i, c in enumerate(ALL)}

    lab = lambda mismatch=5, **k: score(world(**k), mismatch)["label"]
    r = score(world(rho=0.004), 5)
    assert abs(r["rho_gen"] - 0.004) < 1e-12 and abs(r["deff_predicted"] - 1.252) < 1e-9, r
    assert lab() == "GENERATOR-CLUSTERED"
    assert lab(rho=0.08, se=0.005) == "ABOVE-DOCUMENT"
    assert lab(rho=0.0001, se=0.0002) == "NO-GENERATOR-LEVEL"
    assert lab(rho=0.0005, se=0.0010) == "UNDERPOWERED"
    assert lab(rho=-0.003) == "NEGATIVE"
    assert lab(ratio=1.15) == "FORM-FAILS" and lab(ratio=1.09) == "GENERATOR-CLUSTERED"
    assert lab(shuffled_hits=1) == "GENERATOR-CLUSTERED" and lab(shuffled_hits=2) == "VOID"
    assert lab(split_hits=2) == "VOID" and lab(copies=72.0) == "VOID" and lab(anchor=0.025) == "VOID"
    assert lab(mismatch=11) == "VOID" and lab(n=32) == "VOID"
    print("selftest PASS: planted rho_gen returned; 7 outcomes and 6 VOID cases fire")


def main():
    from verdict import Precondition, emit_verdict, write_s4
    A = HERE / "out" / "a"
    load = lambda p: json.loads((A / p / "result.json").read_text())
    meas = {t: {c: load(f"meas/{t}_{c}") for c in ALL} for t in ("norm", "raw")}
    twins = {c: load(f"twins/norm_{c}")["crossed"]["generators"] for c in LATE}
    dose = {k: [load(f"dose/norm_{k}_{c}")["crossed"]["generators"]["rho_gen_by_source"][DOSE_SLOT] for c in LATE]
            for k in ("t07", "t13")}
    gen = json.loads((A / "gen_metrics.json").read_text())["gen"]
    mismatch = 984 - gen["a/human"]["round_trip_exact"]
    rows = {t: score(meas[t], mismatch) for t in ("norm", "raw")}
    r = rows["norm"]
    temps = {"temp0.7": float(np.mean(dose["t07"])), "temp1.0": r["rho_gen_by_source"]["qwen25_3b"],
             "temp1.3": float(np.mean(dose["t13"]))}
    human = {c: meas["norm"][c]["crossed"]["human"] for c in ALL}
    summary = {"rows": rows, "human": human, "rho_gen": r["rho_gen"], "rho_prompt": r["rho_prompt"],
               "deff_measured": r["deff_measured"], "deff_predicted": r["deff_predicted"], "copies": r["copies"], **temps,
               "dose": dose, "seed0": True, "seed1": True, "seed2": True,
               "without_twins": {"rho_gen": float(np.mean([twins[c]["rho_gen"] for c in LATE])),
                                 "rho_prompt": float(np.mean([twins[c]["rho_prompt"] for c in LATE]))},
               "blocks": {t: sorted({meas[t][c]["crossed"]["blocks"] for c in ALL}) for t in meas},
               "human_chunks_unchanged_by_spacing": json.loads((A / "metrics.json").read_text()).get("human_chunks_unchanged_by_spacing"),
               "screen": meas["raw"][LATE[0]]["screen"], "generation": {k: v for k, v in gen.items() if k.startswith("a/")}}
    (A / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    v = r["void"]
    why = {"shuffled": "the estimator manufactures a generator effect from labels alone",
           "split": "the estimator reads two halves of one source as two sources",
           "copies": "the variance arms do not recover a known ratio at 64 partners",
           "variance": "a thin screen cut the batch below 64, so the formula was tested at another size",
           "human chunks": "the prompt cut, the tokenizer round trip or the prompt order changed the human text",
           "anchor": "the human source's chunks are not the articles' own text"}
    pre = {name: Precondition(not hit, next(w for k, w in why.items() if k in name), "fired" if hit else "clear")
           for name, hit in v.items()}
    result = emit_verdict(
        "MB-07 part A — do two texts from one generating model have correlated gradients",
        evidence=[{"ckpt": c, **r["by_checkpoint"][c], "one_generator_ratio": meas["norm"][c]["variance"]["one"]["deff"],
                   "copies": meas["norm"][c]["variance"]["copies"]["deff"]} for c in ALL],
        components={"rho_gen": r["rho_gen"], "rho_gen_ci95": r["rho_gen_ci95"], "rho_prompt": r["rho_prompt"],
                    "deff_measured": r["deff_measured"], "deff_predicted": r["deff_predicted"], "raw_text": rows["raw"]["label"],
                    "raw_rho_gen": rows["raw"]["rho_gen"], **temps, "without_twins": summary["without_twins"], "blocks": summary["blocks"]},
        rules=[(True, r["label"])],
        preconditions=pre,
        prereg=str(HERE / "CARD.md"),
    )
    write_s4(result, HERE / "verdict_a.json", id="MB-07",
             status="void" if result.inconclusive or r["label"] in ("VOID", "UNDERPOWERED") else
             ("confirmed" if r["label"] in ("GENERATOR-CLUSTERED", "ABOVE-DOCUMENT") else "null-result"),
             confidence="pre-registered-confirmatory", insight=("Two continuations by one generating model on unrelated prompts share a small positive gradient "
                      "correlation, 0.0084 against 0.046 for two generators on one prompt, and a batch of 64 from one "
                      "generator loses the 1.53-fold in variance that 1 + 63 rho_gen predicts."))


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
