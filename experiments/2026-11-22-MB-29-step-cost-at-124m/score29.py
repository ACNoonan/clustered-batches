"""Score MB-29 against its locked gate. Written 2026-11-24, before the 27 runs.

    python score29.py --runs <dir>               table and summary.json; no verdict (runs on athena)
    python score29.py --runs <dir> --verdict     also emit the verdict (laptop; needs verdict.py)
    python score29.py arms [--smoke]             the run list: name arm B m max_steps targets...
    python score29.py --selftest

The reader is MB-06's (emit_mb06.py): the behavioural batch size of an arm is the batch size at which the seed's own
shuffled ladder (log steps against log B, straight segments, end segments extended) needs the arm's steps.
Differences from MB-06, all on the card: the gated ladder is B = 24, 32, 48, 64 (B = 16 is run for the early target
only and reported); each clustered arm gets its own label at each target; the bands come from rho_doc measured at
steps 1,500 and 6,000 of the pilot.
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = (0, 1, 2)
LADDER = (24, 32, 48, 64)
TARGETS = {"early": "4.784", "late": "3.927"}
BANDS = {"early": {"clus8": (45.7, 48.6), "clus16": (33.8, 38.2)},
         "late": {"clus8": (45.7, 54.1), "clus16": (33.8, 47.0)}}
CONTROL = {"pseudo8": (60.8, 67.2), "copies2": (38.0, 42.0)}
CLUS = ("clus8", "clus16")
T2 = 4.303  # Student t, 97.5%, 2 degrees of freedom
# name: (arm, B, m, max_steps, targets). Caps: shuffled runs get 1.5 x the pilot's 384,000 sequences; B = 64 arms
# worth fewer sequences get the cap of the shuffled batch they could plausibly behave like (48 or about 38).
RUNS = {
    "shuf64": ("shuf", 64, 8, 9000, ("early", "late")), "shuf48": ("shuf", 48, 8, 12000, ("early", "late")),
    "shuf32": ("shuf", 32, 8, 18000, ("early", "late")), "shuf24": ("shuf", 24, 8, 24000, ("early", "late")),
    "shuf16": ("shuf", 16, 8, 9000, ("early",)),
    "clus8": ("clus", 64, 8, 12000, ("early", "late")), "clus16": ("clus", 64, 16, 15000, ("early", "late")),
    "pseudo8": ("pseudo", 64, 8, 12000, ("early", "late")), "copies2": ("copies", 80, 2, 15000, ("early", "late")),
}
GATED = [k for k in RUNS if k != "shuf16"]


def b_behav(curve, steps):
    pts = sorted((math.log(b), math.log(s)) for b, s in curve.items())
    y = math.log(steps)
    seg = next((i for i in range(len(pts) - 1) if pts[i][1] >= y >= pts[i + 1][1]), None)
    if seg is None:
        seg = 0 if y > pts[0][1] else len(pts) - 2
    (x0, y0), (x1, y1) = pts[seg], pts[seg + 1]
    return math.exp(x0 + (y - y0) * (x1 - x0) / (y1 - y0))


def ci(xs):
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    h = T2 * sd / math.sqrt(len(xs))
    return m, [m - h, m + h]


def label_of(mean, c, band):
    if c[0] <= 64 <= c[1]:
        return "NO-COST"
    if band[0] <= mean <= band[1]:
        return "DEFF-PREDICTS"
    if c[0] > band[1]:
        return "COSTS-LESS"
    if c[1] < band[0]:
        return "COSTS-MORE"
    return "UNRESOLVED"       # the mean is outside the band and the interval reaches into it


def read(st, ladder):
    """Per-arm behavioural batch sizes off the per-seed curves over `ladder`. None if a curve is not monotone."""
    curves = {s: {b: st[f"shuf{b}"][s] for b in ladder} for s in SEEDS}
    if not all(curves[s][a] > curves[s][b] for s in SEEDS for a, b in zip(ladder, ladder[1:])):
        return None
    out = {}
    for a in (*CLUS, *CONTROL):
        per = [b_behav(curves[s], st[a][s]) for s in SEEDS]
        m, c = ci(per)
        out[a] = {"per_seed": per, "mean": m, "ci95": c, "steps": [st[a][s] for s in SEEDS]}
    return out


def score(steps, targets=TARGETS, bands=BANDS):
    """steps[target][name][seed]; None means the target was not met. Labels per clustered arm per target."""
    out = {}
    for t in targets:
        st = steps[t]
        missing = [f"{k}_s{s}" for k in GATED for s in SEEDS if st[k][s] is None]
        row = {"missing": missing}
        if missing:
            row["labels"] = {a: "VOID" for a in CLUS}
            # reported, not gated: the reading off B = 32, 48, 64 when only shuffled 24 fell short
            if all(m.startswith("shuf24_") for m in missing):
                r3 = read(st, LADDER[1:])
                if r3:
                    row["reported_ladder_32_48_64"] = r3
            out[t] = row
            continue
        row["ladder_mean_steps"] = {b: sum(st[f"shuf{b}"][s] for s in SEEDS) / 3 for b in LADDER}
        row["slope_32_64"] = math.log(row["ladder_mean_steps"][32] / row["ladder_mean_steps"][64]) / math.log(2)
        r = read(st, LADDER)
        row["ladder_monotone_every_seed"] = r is not None
        if r is None:
            row["labels"] = {a: "VOID" for a in CLUS}
            out[t] = row
            continue
        row.update(r)
        row["controls_ok"] = all(CONTROL[a][0] <= r[a]["mean"] <= CONTROL[a][1] for a in CONTROL)
        row["labels"] = {a: label_of(r[a]["mean"], r[a]["ci95"], bands[t][a]) if row["controls_ok"] else "VOID" for a in CLUS}
        if "shuf16" in st and all(st["shuf16"][s] is not None for s in SEEDS):
            row["shuf16_steps"] = [st["shuf16"][s] for s in SEEDS]
        out[t] = row
    return out


def selftest():
    """Known-answer and known-bad inputs for the reader and the gate."""
    def world(b8, b16, bp=64.0, bc=40.0, alpha=0.9, jitter=(1.0, 1.01, 0.99), arm_jit=(1.0, 1.0, 1.0)):
        st = {}
        for t, base in (("early", 60000.0), ("late", 250000.0)):
            f = lambda b, j: base * j * b ** -alpha
            st[t] = {**{f"shuf{b}": {s: f(b, jitter[s]) for s in SEEDS} for b in (16, *LADDER)},
                     "clus8": {s: f(b8, jitter[s] * arm_jit[s]) for s in SEEDS},
                     "clus16": {s: f(b16, jitter[s] * arm_jit[s]) for s in SEEDS},
                     "pseudo8": {s: f(bp, jitter[s]) for s in SEEDS}, "copies2": {s: f(bc, jitter[s]) for s in SEEDS}}
        return st
    r = score(world(50.0, 40.0))
    assert abs(r["late"]["clus8"]["mean"] - 50.0) < 1e-6 and abs(r["late"]["copies2"]["mean"] - 40.0) < 1e-6, r
    assert r["late"]["labels"] == {"clus8": "DEFF-PREDICTS", "clus16": "DEFF-PREDICTS"}, r["late"]["labels"]
    assert r["early"]["labels"] == {"clus8": "COSTS-LESS", "clus16": "COSTS-LESS"}, r["early"]["labels"]   # 50 > 48.6, 40 > 38.2
    assert score(world(30.0, 20.0))["late"]["labels"] == {"clus8": "COSTS-MORE", "clus16": "COSTS-MORE"}
    assert score(world(58.0, 58.0))["late"]["labels"] == {"clus8": "COSTS-LESS", "clus16": "COSTS-LESS"}
    w = score(world(64.0, 64.0, arm_jit=(1.0, 1.02, 0.98)))
    assert w["late"]["labels"]["clus8"] == "NO-COST", w["late"]
    u = score(world(55.0, 40.0, arm_jit=(1.0, 1.04, 0.96)))        # mean just above the band, interval reaching in
    assert u["late"]["labels"]["clus8"] == "UNRESOLVED", u["late"]["clus8"]
    assert score(world(50.0, 40.0, bp=55.0))["late"]["labels"]["clus8"] == "VOID"      # the grouped sampler changes something
    assert score(world(50.0, 40.0, bc=32.0))["late"]["labels"]["clus8"] == "VOID"      # the reader does not recover 40
    assert score(world(50.0, 40.0, alpha=0.0))["late"]["labels"]["clus8"] == "VOID"    # batch size does not matter
    bad = world(50.0, 40.0)
    bad["late"]["shuf24"][1] = None
    b = score(bad)
    assert b["late"]["labels"]["clus8"] == "VOID" and abs(b["late"]["reported_ladder_32_48_64"]["clus8"]["mean"] - 50.0) < 1e-6
    assert b["early"]["labels"]["clus8"] == "COSTS-LESS"
    bad["late"]["clus16"][0] = None
    assert "reported_ladder_32_48_64" not in score(bad)["late"]
    print("SCORE29-SELFTEST-OK reader recovers 50.0 and 40.0; six labels and four VOID cases fire; the 3-knot reading is reported when only shuffled 24 falls short")


def load(runs, smoke):
    targets = {"early": "10.6", "late": "10.6"} if smoke else TARGETS
    seeds = (0,) if smoke else SEEDS
    steps = {t: {} for t in targets}
    for k, (_, _, _, _, ts) in RUNS.items():
        for s in SEEDS:
            p = Path(runs) / f"{k}_s{s}" / "result.json"
            r = json.loads(p.read_text())["steps_to_target"] if s in seeds else None
            for t in targets:
                if t in ts:
                    steps[t].setdefault(k, {})[s] = None if r is None else r[targets[t]]
    return steps, targets


def main():
    if "--selftest" in sys.argv:
        return selftest()
    if len(sys.argv) > 1 and sys.argv[1] == "arms":
        for k, (arm, B, m, cap, ts) in RUNS.items():
            print(k, arm, B, m, cap, *(TARGETS[t] for t in ts))
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--smoke", action="store_true", help="seed 0 only at the trainer's smoke target; parses every file, no labels")
    ap.add_argument("--verdict", action="store_true")
    ap.add_argument("--out", default=None)
    cfg = ap.parse_args()
    steps, targets = load(cfg.runs, cfg.smoke)
    if cfg.smoke:
        n = sum(v[0] is not None for st in steps.values() for v in st.values())
        print("MB29-SCORE smoke: parsed", sum(len(st) for st in steps.values()), "cells,", n, "met the smoke target")
        return 0
    rows = score(steps)
    summary = {"targets": TARGETS, "bands": BANDS, "control": CONTROL, "rows": rows, "steps": steps}
    out = Path(cfg.out) if cfg.out else HERE / "out" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, default=float))
    for t, r in rows.items():
        print("MB29-SCORE", t, "missing", r["missing"], "labels", r["labels"])
        for a in (*CLUS, *CONTROL):
            src = r if a in r else r.get("reported_ladder_32_48_64", {})
            if a in src:
                print("MB29-SCORE  ", t, a, "mean", round(src[a]["mean"], 2), "ci95", [round(x, 2) for x in src[a]["ci95"]],
                      "per seed", [round(x, 2) for x in src[a]["per_seed"]], "" if a in r else "(3-knot ladder, reported)")
    if not cfg.verdict:
        return 0
    from verdict import Precondition, emit_verdict, write_s4
    pre = {
        "random groups 8 x 8 read 60.8-67.2 at both targets": Precondition(
            all("pseudo8" in r and CONTROL["pseudo8"][0] <= r["pseudo8"]["mean"] <= CONTROL["pseudo8"][1] for r in rows.values()),
            "the grouped sampler changes something besides clustering => it would not train like shuffled 64",
            {t: round(r["pseudo8"]["mean"], 2) if "pseudo8" in r else None for t, r in rows.items()}),
        "copies 40 x 2 read 38.0-42.0 at both targets": Precondition(
            all("copies2" in r and CONTROL["copies2"][0] <= r["copies2"]["mean"] <= CONTROL["copies2"][1] for r in rows.values()),
            "reading a batch size off the ladder is wrong => a batch worth exactly 40, between the 32 and 48 knots, would not read 40",
            {t: round(r["copies2"]["mean"], 2) if "copies2" in r else None for t, r in rows.items()}),
        "shuffled steps fall as the batch grows from 24 to 64, in every seed": Precondition(
            all(r.get("ladder_monotone_every_seed", False) for r in rows.values()),
            "batch size does not limit training here, or seed noise swamps it => nothing can be read off the ladder",
            {t: {b: round(v) for b, v in r["ladder_mean_steps"].items()} if "ladder_mean_steps" in r else None for t, r in rows.items()}),
        "every gated run met both targets inside its cap": Precondition(
            not any(r["missing"] for r in rows.values()),
            "an arm too slow for the target (shuffled 24 at the late target is the one at risk) => no crossing to read",
            {t: r["missing"] for t, r in rows.items()}),
    }
    label = "; ".join(f"{t} {a}: {r['labels'][a]}" for t, r in rows.items() for a in CLUS)
    result = emit_verdict(
        "MB-29 — does a clustered batch cost training steps in a 124M model, as the design effect predicts",
        evidence=[{"target": t, "arm": a, "mean": round(r[a]["mean"], 2), "ci95": [round(x, 2) for x in r[a]["ci95"]],
                   "per_seed": [round(x, 2) for x in r[a]["per_seed"]]} for t, r in rows.items() for a in (*CLUS, *CONTROL) if a in r],
        components={t: {"labels": r["labels"], "bands": BANDS[t], "slope_32_64": round(r.get("slope_32_64", float("nan")), 3)}
                    for t, r in rows.items()},
        rules=[(True, label)],
        preconditions=pre,
        prereg=str(HERE / "CARD.md"),
    )
    labels = {v for r in rows.values() for v in r["labels"].values()}
    write_s4(result, HERE / "verdict.json", id="MB-29",
             status="void" if result.inconclusive or labels == {"VOID"} else ("confirmed" if labels == {"DEFF-PREDICTS"} else "null-result"),
             confidence="pre-registered-confirmatory", insight="(written with the result)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
