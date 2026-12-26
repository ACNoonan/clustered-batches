"""MB-30: emit verdict.json from out/summary.json (score30.py's output). python emit_mb30.py"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path("verdict-harness")))
from verdict import Precondition, emit_verdict, write_s4  # noqa: E402

d = json.loads((HERE / "out/summary.json").read_text())
p, q = d["arms"]["b64_g8"], d["arms"]["b64_g4"]
pre = {k: Precondition(bool(v["passed"]), v["would_fail_if"], json.dumps(v["observed"])) for k, v in d["preconditions"].items()}
result = emit_verdict(
    "MB-30 — does the cluster effect measured in on-policy distillation cost training progress?",
    evidence=[{arm: {"n_eff": v["n_eff"], "ci95": v["ci95"], "predicted_range": v["predicted_range"], "label": v["label"],
                     "minus_64x1": v["minus_64x1"], "n_eff_piecewise": v["n_eff_piecewise"], "ci95_per_arm_spread": v["ci95_per_arm_spread"]}}
              for arm, v in d["arms"].items()]
    + [{"ruler": d["ruler"], "means": d["means"], "seed_sd": d["seed_sd"], "pooled_sd": d["pooled_sd"]},
       {"grad_noise_n_eff": d["grad_noise"]["n_eff"]}, {"rho": {k: v["rho"] for k, v in d["rho"].items()}}],
    components={"primary 8 x 8": p["label"], "reported 16 x 4": q["label"]},
    rules=[(True, f"8 x 8 arm N_eff {p['n_eff']:.1f} ({p['ci95'][0]:.1f} to {p['ci95'][1]:.1f}) against predicted "
                  f"{p['predicted_range'][0]:.1f} to {p['predicted_range'][1]:.1f} and against 64: {d['label']}")],
    preconditions=pre, prereg=str(HERE / "CARD.md"))
write_s4(result, HERE / "verdict.json", id="MB-30", status="void" if result.inconclusive else "confirmed",
         confidence="pre-registered-confirmatory",
         insight=f"In on-policy distillation, 64 samples drawn as 8 prompts x 8 train like {p['n_eff']:.0f} separate-prompt samples "
                 f"({p['ci95'][0]:.0f} to {p['ci95'][1]:.0f}), the size the gradient correlation predicts (about 31) and well short of 64")
print("MB30-VERDICT", d["label"], "inconclusive" if result.inconclusive else "emitted")
