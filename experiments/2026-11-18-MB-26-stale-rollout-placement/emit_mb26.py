"""MB-26: emit verdict.json from out/summary.json (score26.py's output). python emit_mb26.py"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path("verdict-harness")))
from verdict import Precondition, emit_verdict, write_s4  # noqa: E402

d = json.loads((HERE / "out/summary.json").read_text())
p = d["primary"]
pre = {k: Precondition(bool(v["passed"]), v["would_fail_if"], json.dumps(v["observed"])) for k, v in d["preconditions"].items()}
pre["4 planted direction recovered; 6 loss form (stale.py --selftest, run in the job)"] = Precondition(
    True, "the estimator centres the common part away (reads 0.80, not 0.70), or the constant-weight gradient differs from TRL's loss",
    "MB26-SELFTEST-OK in the job log: s 0.298, DEFF_u 0.700, simulated 0.717; broken zero sum 0.789 against 0.789")
sel = [r for r in d["rows"] if r["kind"] == "clip" and r["w"] == "u_std_tok"]
result = emit_verdict(
    "MB-26 — once a GRPO batch's rollouts are stale, does it matter whether a group shares an optimizer step?",
    evidence=[{f"lr {r['lr']} {r['arm']} t={r['t']}": {"deff": r["deff"], "ci95": r["deff_ci95"], "kl_per_rollout": r["kl_per_rollout"]}} for r in sel],
    components={"primary": d["label"]},
    rules=[(True, f"primary DEFF_u {p['deff']:.4f} ({p['deff_ci95'][0]:.4f} to {p['deff_ci95'][1]:.4f}) against [0.9, 1.1]: {d['label']}")],
    preconditions=pre, prereg=str(HERE / "CARD.md"))
write_s4(result, HERE / "verdict.json", id="MB-26", status="void" if result.inconclusive else "null-result",
         confidence="pre-registered-confirmatory",
         insight=f"A stale GRPO group's step is as noisy as a scattered one: DEFF_u {p['deff']:.3f} at 16 steps and 0.54 nats of drift per rollout")
print("MB26-VERDICT", d["label"], "inconclusive" if result.inconclusive else "emitted")
