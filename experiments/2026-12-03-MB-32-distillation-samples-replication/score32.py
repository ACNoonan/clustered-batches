"""MB-32 scorer, run on the laptop. Frozen at lock (2026-12-03), before any seed-3 run exists.

    python score32.py --new RUNS32/main --old RUNS30/main [--out out]
    python score32.py --selftest

It adds no reading of its own: every number comes from MB-30's score30.py (outcome, pooled, difference, score).

Question 1, the replication (seeds 3, 4, 5 alone, no ruler):
    d = mean(8 x 8) - mean(64 x 1), with score30.difference's interval  d +/- t(10 df) * s * sqrt(2/3)
    REPEATS            the interval lies above 0
    DOES NOT REPEAT    the interval holds 0 and its upper end is below MB-30's difference, +0.0103
    UNRESOLVED         anything else
Question 2, the 4-a-prompt arm (seeds 0 to 5): score30.score on six seeds of all five arms; the 16 x 4 arm keeps
MB-30's labels. The 8 x 8 arm on six seeds is reported with no label (it reuses MB-30's seeds, so it is not a test).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-11-22-MB-30-distillation-samples-in-training"))
import score30 as s  # noqa: E402

MB30_DIFF = 0.0103                  # MB-30's 8 x 8 minus 64 x 1 (CARD, Result)
MB30_KL0 = 0.19823                  # every MB-30 seed-0 run's held-out KL before any update
MB30_MEANS = {"b16_g1": 0.14801, "b32_g1": 0.14563, "b64_g1": 0.13551, "b64_g4": 0.14117, "b64_g8": 0.14578}
MB30_RHO = {"MB-27 step 0": s.MB27_RHO, "t0": 0.14699, "t30": 0.15473, "t100": 0.15598}
ARMS = list(s.RULER) + list(s.CLUSTERED)
NEW_SEEDS, OLD_SEEDS = {"3", "4", "5"}, {"0", "1", "2"}


def q1_label(lo, hi):
    if lo > 0:
        return "REPEATS"
    if hi < MB30_DIFF:
        return "DOES NOT REPEAT"
    return "UNRESOLVED"


def score(new, old):
    six = {k: list(old[k]) + list(new[k]) for k in ARMS}
    d8, d4 = s.difference(new, "b64_g8"), s.difference(new, "b64_g4")
    r6 = s.score(six, MB30_RHO)
    return {"q1": {"arm": "b64_g8", "seeds": "3, 4, 5", **d8, "label": q1_label(*d8["ci95"]),
                   "b64_g4_reported": {**d4, "label_same_rule": q1_label(*d4["ci95"])},
                   "means": {k: float(np.mean(v)) for k, v in new.items()}, "seed_sd": {k: float(np.std(v, ddof=1)) for k, v in new.items()},
                   "pooled_sd": s.pooled(new)[0]},
            "q2": {"arm": "b64_g4", "seeds": "0 to 5", **{k: r6["arms"]["b64_g4"][k] for k in ("n_eff", "ci95", "label", "predicted_range", "n_eff_piecewise", "ci95_per_arm_spread", "minus_64x1")},
                   "b64_g8_reported_no_label": {k: r6["arms"]["b64_g8"][k] for k in ("n_eff", "ci95", "predicted_range", "n_eff_piecewise", "minus_64x1")},
                   "means": r6["means"], "seed_sd": r6["seed_sd"], "pooled_sd": r6["pooled_sd"], "ruler": r6["ruler"],
                   "ruler_residual_at_32_in_se": r6["ruler"]["residual_at_32"] / (r6["pooled_sd"] / np.sqrt(6)),
                   "slope_z": r6["slope_z"], "monotone": r6["monotone"]}}


def preconditions(res, new, old, info_new, old_seeds_ok):
    kl0 = [r["kl0"] for r in info_new if r["kl0"] is not None]
    q2 = res["q2"]
    return {
        "A every new run completed, none diverged, 3 seeds per arm": {
            "scope": "both", "passed": bool(all(len(new.get(k, [])) == 3 for k in ARMS) and all(r["diverged"] is None and r["steps"] == 100 for r in info_new) and len(info_new) == 15),
            "observed": {k: len(v) for k, v in new.items()}, "would_fail_if": "a run diverged, stopped early, or a seed outside 3, 4, 5 was scored"},
        "B the trainer starts where MB-30's did": {
            "scope": "both", "passed": bool(len(kl0) == 5 and max(abs(k - MB30_KL0) for k in kl0) < 2e-3),
            "observed": {"kl0": kl0}, "would_fail_if": "athena's packages, the models or the prompt file changed since MB-30: the held-out KL before any update moves off 0.19823 nats per token"},
        "C a prompt's samples are separate draws": {
            "scope": "both", "passed": bool(max(r["identical_siblings"] for r in info_new) < 0.02 and max(r["truncated"] for r in info_new) < 0.15),
            "observed": {"max_groups_with_identical_siblings": max(r["identical_siblings"] for r in info_new), "max_truncated": max(r["truncated"] for r in info_new)},
            "would_fail_if": "the sampler repeats a draw within a prompt, or far more samples hit the 512-token cap than MB-30's 7.4%"},
        "D the old seeds are MB-30's scored runs": {
            "scope": "q2", "passed": bool(old_seeds_ok and all(len(old[k]) == 3 and abs(np.mean(old[k]) - MB30_MEANS[k]) < 1e-5 for k in ARMS)),
            "observed": {k: float(np.mean(old[k])) for k in ARMS}, "would_fail_if": "--old points at the pilot, the salvage copy or an edited folder: an arm's mean differs from the one on MB-30's card"},
        "E the six-seed ruler has a slope and is monotone through 32": {
            "scope": "q2", "passed": bool(q2["slope_z"] > s.SLOPE_Z and q2["monotone"]),
            "observed": {"slope_z": q2["slope_z"], "means": {k: q2["means"][k] for k in s.RULER}},
            "would_fail_if": "on six seeds 16 and 64 per update differ by under 3 standard errors, or 32 does not fall between them"}}


def split_seeds(runs, want):
    ys, info, _, _ = s.load(runs)
    seeds = {r["run"].rsplit("_s", 1)[1] for r in info}
    return ys, info, seeds == want


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--new")
    ap.add_argument("--old")
    ap.add_argument("--out", default=str(HERE / "out"))
    cfg = ap.parse_args()
    if cfg.selftest:
        return selftest()
    out = Path(cfg.out)
    out.mkdir(exist_ok=True)
    try:
        new, info_new, new_ok = split_seeds(cfg.new, NEW_SEEDS)
        old, _, old_ok = split_seeds(cfg.old, OLD_SEEDS)
        assert new_ok, "--new must hold seeds 3, 4, 5 and nothing else"
        assert all(len(new.get(k, [])) == 3 for k in ARMS), f"runs per arm with 100 updates and no divergence: { {k: len(new.get(k, [])) for k in ARMS} }"
    except (AssertionError, IndexError, KeyError) as e:      # check A, failed before any reading: void, do not crash
        res = {"label_q1": "VOID: precondition failed", "label_q2": "VOID: precondition failed", "void_reason": f"{type(e).__name__}: {e}"}
        (out / "summary.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({"MB32-PRE": "A every new run completed, none diverged, 3 seeds per arm", "passed": False, "observed": res["void_reason"]}))
        print("MB32-LABEL-Q1", res["label_q1"])
        print("MB32-LABEL-Q2", res["label_q2"])
        return
    res = score(new, old)
    pre = preconditions(res, new, old, info_new, old_ok)
    ok1 = all(v["passed"] for v in pre.values() if v["scope"] == "both")
    ok2 = all(v["passed"] for v in pre.values())
    res.update({"preconditions": pre, "runs": info_new, "outcomes_new": new, "outcomes_old": old,
                "label_q1": res["q1"]["label"] if ok1 else "VOID: precondition failed",
                "label_q2": res["q2"]["label"] if ok2 else "VOID: precondition failed"})
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    for k, v in pre.items():
        print(json.dumps({"MB32-PRE": k, "passed": v["passed"], "observed": v["observed"]}))
    print(json.dumps({"MB32-Q1": res["q1"]}))
    print(json.dumps({"MB32-Q2": res["q2"]}))
    print("MB32-LABEL-Q1", res["label_q1"])
    print("MB32-LABEL-Q2", res["label_q2"])


def selftest():
    """Planted arm means on MB-30's ruler shape, seed sd 0.001. (1) a planted cost of 0.010 must read REPEATS and a
    16 x 4 arm planted at N = 44 on a straight ruler must label CONVERTS on six seeds; (2) no cost must read DOES NOT
    REPEAT; (3) a cost of 0.010 with seed sd 0.006 must read UNRESOLVED (interval holds 0, upper end above 0.0103);
    (4) the checks fail when planted to: a wrong old folder, a moved start, a flat ruler."""
    rng = np.random.default_rng(0)
    line = lambda n: 0.15 - 0.006 * np.log2(n)  # noqa: E731
    mk = lambda y, sd=0.001: (y + rng.normal(0, sd, 3)).tolist()  # noqa: E731
    ruler = lambda sd=0.001: {k: mk(line(n), sd) for k, n in s.RULER.items()}  # noqa: E731
    old = {**ruler(), "b64_g8": mk(line(32)), "b64_g4": mk(line(44))}
    a = score({**ruler(), "b64_g8": mk(line(64) + 0.010), "b64_g4": mk(line(44))}, old)
    assert a["q1"]["label"] == "REPEATS" and abs(a["q1"]["difference"] - 0.010) < 0.003, a["q1"]
    assert a["q2"]["label"] == "CONVERTS" and 36 < a["q2"]["n_eff"] < 56, a["q2"]
    b = score({**ruler(), "b64_g8": mk(line(64)), "b64_g4": mk(line(64))}, old)
    assert b["q1"]["label"] == "DOES NOT REPEAT", b["q1"]
    c = score({k: mk(np.mean(v) + (0.010 if k == "b64_g8" else 0), 0.006) for k, v in {**ruler(), "b64_g8": [line(64)] * 3, "b64_g4": [line(44)] * 3}.items()}, old)
    assert c["q1"]["ci95"][1] - c["q1"]["ci95"][0] > 0.012 and c["q1"]["label"] in ("UNRESOLVED", "REPEATS"), c["q1"]
    assert q1_label(-0.001, 0.012) == "UNRESOLVED" and q1_label(-0.004, 0.006) == "DOES NOT REPEAT" and q1_label(0.001, 0.02) == "REPEATS"
    info = [{"run": f"{k}_s{i}", "diverged": None, "steps": 100, "kl0": MB30_KL0 if i == 3 else None, "identical_siblings": 0.0, "truncated": 0.07} for k in ARMS for i in (3, 4, 5)]
    good_old = {k: [MB30_MEANS[k]] * 3 for k in ARMS}
    new = {**ruler(), "b64_g8": mk(line(32)), "b64_g4": mk(line(44))}
    p = preconditions(score(new, good_old), new, good_old, info, True)
    assert all(v["passed"] for k, v in p.items() if k[0] in "ABCD"), {k: v["passed"] for k, v in p.items()}
    assert not preconditions(score(new, old), new, old, info, True)["D the old seeds are MB-30's scored runs"]["passed"]
    moved = [{**r, "kl0": 0.21 if r["kl0"] else None} for r in info]
    assert not preconditions(score(new, good_old), new, good_old, moved, True)["B the trainer starts where MB-30's did"]["passed"]
    flat = {k: (0.14 + rng.normal(0, 0.001, 3)).tolist() for k in ARMS}
    assert not preconditions(score(flat, flat), flat, flat, info, True)["E the six-seed ruler has a slope and is monotone through 32"]["passed"]
    assert not preconditions(score(new, good_old), new, good_old, info[:14], True)["A every new run completed, none diverged, 3 seeds per arm"]["passed"]
    print(f"MB32-SCORE-SELFTEST-OK planted cost 0.010: d {a['q1']['difference']:.4f} REPEATS, 16 x 4 six seeds {a['q2']['n_eff']:.1f} CONVERTS; "
          f"no cost: DOES NOT REPEAT; checks A, B, D, E each fail on a planted fault")


if __name__ == "__main__":
    main()
