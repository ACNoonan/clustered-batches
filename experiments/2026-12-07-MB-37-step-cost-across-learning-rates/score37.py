"""MB-37 scorer and run list. Frozen at lock, before any run exists.

    python score37.py arms                               name arm B m cap, one line per arm
    python score37.py targets --runs R --lr 1e-3 [--steps 1500 5000] [--pilots 90 91 92]
                                                         on the box: targets from the pilots, written to R/lr<lr>/targets.json
    python score37.py --runs R [--smoke] [--verdict]     table and out/summary.json; --verdict on the laptop
    python score37.py --selftest | --sim

Reader: MB-06's and MB-29's (score29.b_behav): the behavioural batch size of an arm is the batch size at which the
seed's own shuffled ladder (B = 24, 32, 48, 64, log steps against log B) needs the arm's steps.
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-11-22-MB-29-step-cost-at-124m"))
from score29 import b_behav, ci  # noqa: E402

LRS = ("1e-4", "1e-3")
PILOTS, SEEDS, LADDER = (90, 91, 92), (0, 1, 2), (24, 32, 48, 64)
STEPS = {"early": 1500, "late": 5000}
RUNS = {"shuf64": ("shuf", 64, 8, 7500), "shuf48": ("shuf", 48, 8, 9000), "shuf32": ("shuf", 32, 8, 12000),
        "shuf24": ("shuf", 24, 8, 15000), "clus8": ("clus", 64, 8, 10000), "pseudo8": ("pseudo", 64, 8, 7500)}
CONTROL = (60.8, 67.2)          # random groups 8 x 8, MB-06's and MB-29's band
MIN_SLOPE = 0.25                # steps must fall at least as 32^-0.25 from B = 32 to 64, or the ladder cannot place a batch
MB06 = {"early": {"mean": 45.58, "per_seed": [46.37, 44.29, 46.07]}, "late": {"mean": 49.09, "per_seed": [49.14, 48.27, 49.85]}}   # lr 3e-4
REPLAY = {"5.1907": 1501.0, "4.4365": 5022.0}     # MB-06 shuf64 seed 0, steps to its two targets (rounded); tolerance 2%
Z = 1.96


def key(t):
    return str(float(t))


def label_of(mean, c, band):
    """MB-29's labels with one change, on the card: an interval that holds 64 and also reaches the band is UNRESOLVED."""
    if band[0] <= mean <= band[1] and not (c[0] <= 64 <= c[1]):
        return "DEFF-PREDICTS"
    if c[0] <= 64 <= c[1]:
        return "NO-COST" if c[0] > band[1] else "UNRESOLVED"
    if c[0] > band[1]:
        return "COSTS-LESS"
    if c[1] < band[0]:
        return "COSTS-MORE"
    return "UNRESOLVED"


def bands(rho):
    """rho: {"early": (mean, se), "late": (mean, se)}. Early: 64 / (1 + 7 rho) at the ends of rho's 95% interval at
    step 1,500. Late: from the early band's low end to the high end of the step-5,000 band (training to the late
    target passes through both), as MB-29 built its bands."""
    b = lambda r: 64 / (1 + 7 * r)
    e = (b(rho["early"][0] + Z * rho["early"][1]), b(rho["early"][0] - Z * rho["early"][1]))
    l = (b(rho["late"][0] + Z * rho["late"][1]), b(rho["late"][0] - Z * rho["late"][1]))
    return {"early": e, "late": (min(e[0], l[0]), max(e[1], l[1]))}


def score_cell(st, band):
    """st[name][seed] = steps to one target at one learning rate (None = not met)."""
    missing = [f"{k}_s{s}" for k in RUNS for s in SEEDS if st[k][s] is None]
    row = {"missing": missing, "band": list(band)}
    if missing:
        return {**row, "label": "VOID"}
    mean_steps = {b: sum(st[f"shuf{b}"][s] for s in SEEDS) / 3 for b in LADDER}
    row["ladder_mean_steps"] = mean_steps
    row["slope_32_64"] = math.log(mean_steps[32] / mean_steps[64]) / math.log(2)
    mono = all(st[f"shuf{a}"][s] > st[f"shuf{b}"][s] for s in SEEDS for a, b in zip(LADDER, LADDER[1:]))
    row["ladder_monotone_every_seed"] = mono
    if not mono or row["slope_32_64"] < MIN_SLOPE:
        return {**row, "label": "LADDER-FLAT"}
    for a in ("clus8", "pseudo8"):
        per = [b_behav({b: st[f"shuf{b}"][s] for b in LADDER}, st[a][s]) for s in SEEDS]
        m, c = ci(per)
        row[a] = {"per_seed": per, "mean": m, "ci95": c, "steps": [st[a][s] for s in SEEDS]}
    row["control_ok"] = CONTROL[0] <= row["pseudo8"]["mean"] <= CONTROL[1]
    row["label"] = label_of(row["clus8"]["mean"], row["clus8"]["ci95"], band) if row["control_ok"] else "VOID"
    return row


def pilot_targets(R, lr, steps, pilots):
    per = {}
    for p in pilots:
        ev = {e["step"]: e["val_loss"] for e in map(json.loads, open(Path(R) / f"lr{lr}" / f"pilot_s{p}" / "log.jsonl"))}
        per[p] = [ev[0], ev[steps[0]], ev[steps[1]]]
    ok = all(all(math.isfinite(x) for x in v) and v[0] > v[1] > v[2] for v in per.values())
    mean = lambda i: sum(v[i] for v in per.values()) / len(per)
    return {"lr": lr, "ok": ok, "early": round(mean(1), 4) if ok else None, "late": round(mean(2), 4) if ok else None,
            "per_pilot": {str(k): v for k, v in per.items()}, "steps": list(steps)}


def pilot_rho(R, lr):
    """Held-out rho, m = 8, at steps 1,500 and 5,000: mean over the three pilots. The pilots are measured on the same
    clusters, so the article error does not shrink with pilots (mean of the per-pilot se); the spread between pilots
    is added in quadrature."""
    out, raw = {}, {}
    for t, st in STEPS.items():
        rs = [json.loads((Path(R) / f"lr{lr}" / f"meas_s{p}_{st}" / "result.json").read_text())["m"]["8"] for p in PILOTS]
        rho = [r["heldout"]["all"]["rho"] for r in rs]
        m = sum(rho) / 3
        se_art = sum(r["heldout"]["all"]["se"] for r in rs) / 3
        var_b = sum((x - m) ** 2 for x in rho) / 2
        out[t] = (m, math.sqrt(se_art ** 2 + var_b / 3))
        raw[t] = {"rho": rho, "se_articles": se_art, "pseudo_z": [abs(r["pseudo"]["all"]["rho"]) / r["pseudo"]["all"]["se"] for r in rs],
                  "copies_error": [abs(r["copies"]["all"]["rho"] - 1) for r in rs]}
    return out, raw


def sim(n=4000):
    import random
    rnd = random.Random(37)
    rho = {"early": (0.055, 0.004), "late": (0.050, 0.005)}
    band = bands(rho)["early"]
    print("band used", [round(x, 1) for x in band], "(rho 0.055, se 0.004); seed noise 0.005 and arm noise 0.010 in log steps are MB-06's sizes")
    for alpha in (0.6, 0.4, 0.3, 0.2):
        for arm_sd in (0.010, 0.020):
            for truth in (sum(band) / 2, 64.0, 56.0, 38.0):
                labs = []
                for _ in range(n):
                    st = {}
                    for s in SEEDS:
                        j = rnd.gauss(0, 0.005)
                        f = lambda b, sd=arm_sd: 30000 * math.exp(j + rnd.gauss(0, sd)) * b ** -alpha
                        for b in LADDER:
                            st.setdefault(f"shuf{b}", {})[s] = f(b)
                        st.setdefault("clus8", {})[s] = f(truth)
                        st.setdefault("pseudo8", {})[s] = f(64.0)
                    labs.append(score_cell(st, band)["label"])
                print(f"slope {alpha} arm noise {arm_sd} true B {truth:5.1f}: " + ", ".join(f"{k} {labs.count(k) / n:.3f}" for k in sorted(set(labs))))


def selftest():
    def world(b8, bp=64.0, alpha=0.6, jit=(1.0, 1.01, 0.99), arm=(1.0, 1.0, 1.0)):
        f = lambda b, j: 30000.0 * j * b ** -alpha
        return {**{f"shuf{b}": {s: f(b, jit[s]) for s in SEEDS} for b in LADDER},
                "clus8": {s: f(b8, jit[s] * arm[s]) for s in SEEDS}, "pseudo8": {s: f(bp, jit[s]) for s in SEEDS}}
    band = (45.0, 49.0)
    r = score_cell(world(47.0), band)
    assert abs(r["clus8"]["mean"] - 47.0) < 1e-6 and r["label"] == "DEFF-PREDICTS", r
    assert score_cell(world(55.0), band)["label"] == "COSTS-LESS" and score_cell(world(40.0), band)["label"] == "COSTS-MORE"
    assert score_cell(world(64.0, arm=(1.0, 1.01, 0.99)), band)["label"] == "NO-COST"
    assert score_cell(world(50.0, arm=(1.0, 1.1, 0.9)), band)["label"] == "UNRESOLVED"       # holds 64 and reaches the band
    assert score_cell(world(47.0, bp=55.0), band)["label"] == "VOID"
    assert score_cell(world(47.0, alpha=0.1), band)["label"] == "LADDER-FLAT"
    w = world(47.0)
    w["shuf24"][1] = None
    assert score_cell(w, band)["label"] == "VOID"
    b = bands({"early": (0.055, 0.004), "late": (0.035, 0.004)})
    assert b["early"][0] < 64 / (1 + 7 * 0.055) < b["early"][1] and b["late"][0] == b["early"][0] and b["late"][1] > b["early"][1]
    assert key("5.1900") == "5.19" and key(4.4365) == "4.4365"
    print("SCORE37-SELFTEST-OK the reader recovers 47.0; every label fires at a planted world; a flat ladder, a failed control and a missing run are caught")


def load(R, lr, smoke):
    d = Path(R) / f"lr{lr}"
    tg = json.loads((d / "targets.json").read_text())
    seeds = (0,) if smoke else SEEDS
    steps = {}
    for t in STEPS:
        k = "10.6" if smoke else key(tg[t])
        steps[t] = {name: {s: (json.loads((d / f"{name}_s{s}" / "result.json").read_text())["steps_to_target"][k] if s in seeds else None)
                           for s in SEEDS} for name in RUNS}
    return tg, steps


def main():
    if "--selftest" in sys.argv:
        return selftest()
    if "--sim" in sys.argv:
        return sim()
    if len(sys.argv) > 1 and sys.argv[1] == "arms":
        for k, (arm, B, m, cap) in RUNS.items():
            print(k, arm, B, m, cap)
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--lr")
    ap.add_argument("--steps", type=int, nargs=2, default=[1500, 5000])
    ap.add_argument("--pilots", type=int, nargs="+", default=list(PILOTS))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--verdict", action="store_true")
    cfg = ap.parse_args()
    if cfg.cmd == "targets":
        t = pilot_targets(cfg.runs, cfg.lr, cfg.steps, cfg.pilots)
        (Path(cfg.runs) / f"lr{cfg.lr}" / "targets.json").write_text(json.dumps(t, indent=1))
        print("MB37-TARGETS", json.dumps(t), flush=True)
        return 0 if t["ok"] else 3
    if cfg.smoke:
        tg, steps = load(cfg.runs, LRS[-1], True)
        n = sum(v[0] is not None for st in steps.values() for v in st.values())
        print("MB37-SCORE smoke: targets", tg["early"], tg["late"], "parsed", sum(len(st) for st in steps.values()), "cells,", n, "met the smoke target")
        return 0
    R = Path(cfg.runs)
    cells, rhos, tgs, pre_rho = {}, {}, {}, []
    for lr in LRS:
        d = R / f"lr{lr}"
        if not (d / "targets.json").exists() or not json.loads((d / "targets.json").read_text())["ok"]:
            for t in STEPS:
                cells[f"{lr}/{t}"] = {"label": "VOID", "missing": ["the pilots did not train at this rate"]}
            continue
        tg, steps = load(R, lr, False)
        rho, raw = pilot_rho(R, lr)
        bd = bands(rho)
        rhos[lr], tgs[lr] = {"rho": {t: list(v) for t, v in rho.items()}, "detail": raw, "bands": {t: list(v) for t, v in bd.items()}}, tg
        pre_rho += [max(raw[t]["pseudo_z"]) <= 4 and max(raw[t]["copies_error"]) <= 1e-3 for t in STEPS]
        for t in STEPS:
            cells[f"{lr}/{t}"] = {**score_cell(steps[t], bd[t]), "target": tg[t], "rho": list(rho[t]),
                                  "predicted": 64 / (1 + 7 * rho[t][0]), "steps": steps[t]}
    labels = {k: v["label"] for k, v in cells.items()}
    rep = json.loads((R / "replay_3e-4" / "result.json").read_text())["steps_to_target"]
    rep_d = {k: abs(rep[k] / v - 1) if rep.get(k) else None for k, v in REPLAY.items()}
    mc21 = {t: {"3e-4 (MB-06)": MB06[t], **{lr: cells[f"{lr}/{t}"].get("clus8") for lr in LRS}} for t in STEPS}
    pre = {
        "0 the trainer and data are MB-06's": {
            "passed": all(v is not None and v <= 0.02 for v in rep_d.values()), "observed": rep_d,
            "would_fail_if": "the trainer, the data or the machine moved since MB-06: shuffled 64, seed 0, lr 3e-4 reaches MB-06's two targets more than 2% of the steps away from 1,501 and 5,022"},
        "1 rho's controls read 0 and 1 in the pilots": {
            "passed": bool(pre_rho) and all(pre_rho), "observed": {lr: {t: {"max_random_groups_z": max(r["detail"][t]["pseudo_z"]), "max_copies_error": max(r["detail"][t]["copies_error"])} for t in STEPS} for lr, r in rhos.items()},
            "would_fail_if": "the correlation estimator is off in a pilot's weights: 64 random groups read more than 4 standard errors from 0 (false void about 0.1% over 12 readings), or copies read away from 1"},
    }
    summary = {"labels": labels, "cells": cells, "pilot_rho": rhos, "targets": tgs, "mc21_behavioural_batch_by_rate": mc21,
               "replay_3e-4": {"steps": rep, "relative_difference": rep_d}, "control_band": CONTROL, "min_slope": MIN_SLOPE,
               "preconditions": pre}
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out/summary.json").write_text(json.dumps(summary, indent=2, default=float))
    for k, v in cells.items():
        print("MB37-SCORE", k, v["label"], {a: (round(v[a]["mean"], 2), [round(x, 2) for x in v[a]["ci95"]]) for a in ("clus8", "pseudo8") if a in v},
              "band", [round(x, 1) for x in v.get("band", [])], "slope", round(v.get("slope_32_64", float("nan")), 3))
    if not cfg.verdict:
        return 0
    sys.path.insert(0, str(Path("verdict-harness")))
    from verdict import Precondition, emit_verdict, write_s4
    n_ok = sum(v == "DEFF-PREDICTS" for v in labels.values())
    line = f"8 articles x 8 chunks against 64 / (1 + 7 rho) at learning rates 1e-4 and 1e-3, early and late: DEFF-PREDICTS in {n_ok} of 4 cells; " + ", ".join(f"{k} {v}" for k, v in labels.items())
    result = emit_verdict(
        "MB-37 — does the design effect predict the step cost of clustering at other learning rates?",
        evidence=[{k: {x: v.get(x) for x in ("label", "clus8", "pseudo8", "band", "slope_32_64", "target")}} for k, v in cells.items()],
        components=labels, rules=[(True, line)],
        preconditions={k: Precondition(v["passed"], v["would_fail_if"], json.dumps(v["observed"], default=float)) for k, v in pre.items()},
        prereg=str(HERE / "CARD.md"))
    resolved = [v for v in labels.values() if v not in ("VOID", "UNRESOLVED", "LADDER-FLAT")]
    write_s4(result, HERE / "verdict.json", id="MB-37", status="void" if result.inconclusive else ("confirmed" if resolved else "null-result"),
             confidence="pre-registered-confirmatory", insight=line)
    print("MB37-SCORED", json.dumps(labels))


if __name__ == "__main__":
    main()
