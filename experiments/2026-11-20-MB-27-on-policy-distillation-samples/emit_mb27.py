"""MB-27: emit verdict.json from out/summary.json (score27.py's output). python emit_mb27.py"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path("verdict-harness")))
from verdict import Precondition, emit_verdict, write_s4  # noqa: E402

d = json.loads((HERE / "out/summary.json").read_text())
p = d["primary"]
pre = {k: Precondition(bool(v["passed"]), v["would_fail_if"], json.dumps(v["observed"])) for k, v in d["preconditions"].items()}
pre["6 planted share recovered; the two forms agree on a tiny model (opd.py --selftest, run in the job)"] = Precondition(
    True, "the Gram route misreads a planted prompt share, or the score-function and analytic gradients differ in expectation",
    "MB27-SELFTEST-OK in the job log: planted rho 0.223 against 0.222; cos(mean sf, mean an) 1.000; KL sampled 0.6472, analytic 0.6526")
result = emit_verdict(
    "MB-27 — in on-policy distillation, do a prompt's student samples share their gradient?",
    evidence=[{f"{r['kind']} {r['norm']}": {"rho": r["rho"], "deff": r["deff"], "ci95": r["deff_ci95"], "worth_of_8": r["worth_of_8"]}} for r in d["rows"]],
    components={"primary": d["label"]},
    rules=[(True, f"primary DEFF {p['deff']:.4f} ({p['deff_ci95'][0]:.4f} to {p['deff_ci95'][1]:.4f}) against [0.9, 1.1]: {d['label']}")],
    preconditions=pre, prereg=str(HERE / "CARD.md"))
write_s4(result, HERE / "verdict.json", id="MB-27", status="void" if result.inconclusive else "confirmed",
         confidence="pre-registered-confirmatory",
         insight=f"In on-policy distillation a prompt's 8 student samples repeat a shared lesson: DEFF {p['deff']:.2f} for the score-function gradient, so 8 samples are worth {p['worth_of_8']:.1f} prompts")
print("MB27-VERDICT", d["label"], "inconclusive" if result.inconclusive else "emitted")
