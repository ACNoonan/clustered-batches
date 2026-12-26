"""MB-21 stage 1 preconditions, printed on athena from each run's result.json. The verdict is emitted locally later.

    python check.py --runs R [--smoke]

Each line says what would have shown a failure:
  sketch    the sketch's cosines within 0.05 of the exact ones (fails on a hashing or regeneration bug)
  copies    a group of copies reads rho 1 within 1e-6, every weighting (fails on a wrong pair count or centring)
  shuffled  groups rebuilt across prompts read |rho| below 3 of their own bootstrap se (fails on leakage between
            rows; on 2026-10-24 it caught rebuilt groups that shared prompts across blocks, on synthetic data)
  graded    accuracy between 0.10 and 0.90 at temperature 1 and at least 100 mixed groups (fails on a broken
            grader, a wrong prompt, or sampling that is not the policy)
  ended     under 10% of rollouts hit max-new without an end token (fails if truncation decides the rewards)
  norms     every rollout's sketched ‖g‖² per part within 20% of its exact value, median within 2%, on both
            models (fails on a GPU hashing or regeneration bug the 4-rollout sketch check would miss on 3B)
The copies control cannot fail on real data (c = M² for copies, so rho = 1 for any Gx); it guards the code only.
--smoke exits 1 when sketch, copies, shuffled or norms fails.
"""
import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs")
    ap.add_argument("--smoke", action="store_true")
    cfg = ap.parse_args()
    failed = []
    for run in sorted(Path(cfg.runs).iterdir()):
        f = run / "result.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        if "error" in r:
            print(json.dumps({"MB21-PRE": run.name, "error": r["error"]}))
            continue
        pre = {}
        sc = r["sketch_check"]
        pre["sketch"] = (all(v["max_cosine_error"] < 0.05 for v in sc.values()) if sc else None,
                         {k: round(v["max_cosine_error"], 4) for k, v in sc.items()})
        cops = [r[p][w]["copies"] for p in r if isinstance(r[p], dict) and "g" in r[p] for w in r[p]]
        pre["copies"] = (all(abs(c - 1) < 1e-6 for c in cops), round(max(abs(c - 1) for c in cops), 9))
        sh = [(r[p][w]["shuffled"], r[p][w]["shuffled_se"]) for p in r if isinstance(r[p], dict) and "g" in r[p] for w in r[p]]
        pre["shuffled"] = (all(abs(s) < 3 * se for s, se in sh), [round(s, 4) for s, _ in sh])
        lo, need = (0.0, 4) if cfg.smoke else (0.10, 100)
        pre["graded"] = (lo <= r["accuracy"] <= (1.0 if cfg.smoke else 0.90) and r["groups_mixed"] >= need,
                         {"accuracy": round(r["accuracy"], 4), "mixed": r["groups_mixed"], "of": r["groups_total"]})
        pre["ended"] = (cfg.smoke or r["truncated"] < 0.10, round(r["truncated"], 4))
        nc = r.get("norm_check", {})
        pre["norms"] = (all(v["median_abs_err"] < 0.02 and v["max_abs_err"] < 0.2 for v in nc.values()) if nc else None,
                        {k: [round(v["median_abs_err"], 4), round(v["max_abs_err"], 4)] for k, v in nc.items()})
        for k in ("sketch", "copies", "shuffled", "norms"):
            if pre[k][0] is False:
                failed.append((run.name, k))
        for k, (ok, seen) in pre.items():
            print(json.dumps({"MB21-PRE": run.name, "check": k, "passed": ok, "observed": seen}))
        print(json.dumps({"MB21-PRE-SUMMARY": run.name, "passed": sum(v[0] is True for v in pre.values()), "of": len(pre)}))
    if cfg.smoke and failed:                                 # the smoke must not pass green on a broken instrument
        print("MB21-SMOKE-FAIL", failed)
        sys.exit(1)


if __name__ == "__main__":
    main()
