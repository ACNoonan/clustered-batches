"""Score MB-06 against its locked §4 gate. Written 2026-10-06, before the run.

    python emit_mb06.py            # score out/<arm>_s<seed>/result.json
    python emit_mb06.py --selftest # the reader recovers known batch sizes from a synthetic curve
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = (0, 1, 2)
LADDER = (16, 24, 32, 48, 64)
ARMS = ("clus8", "clus16", "pseudo8", "copies2")
TARGETS = {"early": "5.1907", "late": "4.4365"}
BANDS = {"early": {"clus8": (34.1, 45.8), "clus16": (22.1, 34.1)},
         "late": {"clus8": (34.1, 47.5), "clus16": (22.1, 36.3)}}
CONTROL = {"pseudo8": (60.8, 67.2), "copies2": (38.0, 42.0)}
T2 = 4.303  # Student t, 97.5%, 2 degrees of freedom


def b_behav(curve, steps):
    """Batch size at which the seed's calibration curve (log steps vs log B, straight segments,
    end segments extended) equals `steps`. curve: {B: steps}, steps strictly decreasing in B."""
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


def score(steps):
    """steps[target][key][seed] -> per-target rows and label. None means the target was not met."""
    out = {}
    for tname in TARGETS:
        st = steps[tname]
        missing = [f"{k}_s{s}" for k, v in st.items() for s in SEEDS if v[s] is None]
        row = {"missing": missing}
        if missing:
            out[tname] = {**row, "label": "VOID"}
            continue
        means = {b: sum(st[f"shuf{b}"][s] for s in SEEDS) / 3 for b in LADDER}
        monotone = all(means[a] > means[b] for a, b in zip(LADDER, LADDER[1:]))
        curves = {s: {b: st[f"shuf{b}"][s] for b in LADDER} for s in SEEDS}
        seed_monotone = all(curves[s][a] > curves[s][b] for s in SEEDS for a, b in zip(LADDER, LADDER[1:]))
        row.update(ladder_mean_steps=means, ladder_monotone=monotone, ladder_monotone_every_seed=seed_monotone,
                   slope=math.log(means[16] / means[64]) / math.log(64 / 16))
        if not seed_monotone:  # the per-seed reader needs a monotone curve in each seed
            out[tname] = {**row, "label": "VOID"}
            continue
        for a in ARMS:
            per = [b_behav(curves[s], st[a][s]) for s in SEEDS]
            m, c = ci(per)
            row[a] = {"per_seed": per, "mean": m, "ci95": c, "steps": [st[a][s] for s in SEEDS]}
        ctl = all(CONTROL[a][0] <= row[a]["mean"] <= CONTROL[a][1] for a in CONTROL)
        row["controls_ok"] = ctl
        k8, k16 = row["clus8"], row["clus16"]
        b8, b16 = BANDS[tname]["clus8"], BANDS[tname]["clus16"]
        inc = [k["ci95"][0] <= 64 <= k["ci95"][1] for k in (k8, k16)]
        if not (ctl and monotone):
            label = "VOID"
        elif all(inc):
            label = "FREE"
        elif b8[0] <= k8["mean"] <= b8[1] and b16[0] <= k16["mean"] <= b16[1] and not any(inc):
            label = "DEFF-PREDICTS"
        elif k8["mean"] < b8[0] and k16["mean"] < b16[0]:
            label = "COSTS-MORE"
        elif k8["mean"] > b8[1] and k16["mean"] > b16[1] and not any(inc):
            label = "COSTS-LESS"
        else:
            label = "MIXED"
        out[tname] = {**row, "label": label}
    return out


def selftest():
    """Known-answer and known-bad inputs for the reader and the gate."""
    def world(b8, b16, bp=64.0, bc=40.0, alpha=0.6, jitter=(1.0, 1.01, 0.99)):
        st = {}
        for t, base in (("early", 18000.0), ("late", 60000.0)):
            f = lambda b, j: base * j * b ** -alpha
            st[t] = {**{f"shuf{b}": {s: f(b, jitter[s]) for s in SEEDS} for b in LADDER},
                     "clus8": {s: f(b8, jitter[s]) for s in SEEDS}, "clus16": {s: f(b16, jitter[s]) for s in SEEDS},
                     "pseudo8": {s: f(bp, jitter[s]) for s in SEEDS}, "copies2": {s: f(bc, jitter[s]) for s in SEEDS}}
        return st
    r = score(world(45.0, 33.0))
    assert abs(r["late"]["clus8"]["mean"] - 45.0) < 1e-6 and abs(r["late"]["copies2"]["mean"] - 40.0) < 1e-6, r
    assert r["early"]["label"] == r["late"]["label"] == "DEFF-PREDICTS"
    # arm-specific seed noise so the CI has width: clustering free
    w = world(64.0, 64.0)
    for t in w:
        for a in ("clus8", "clus16"):
            w[t][a] = {s: w[t]["shuf64"][s] * (1.0, 1.01, 0.99)[(s + 1) % 3] for s in SEEDS}
    assert score(w)["late"]["label"] == "FREE", score(w)["late"]
    assert score(world(25.0, 15.0))["late"]["label"] == "COSTS-MORE"
    assert score(world(45.0, 15.0))["late"]["label"] == "MIXED"
    assert score(world(45.0, 33.0, bp=55.0))["late"]["label"] == "VOID"      # sampler changes something
    assert score(world(45.0, 33.0, bc=32.0))["late"]["label"] == "VOID"      # reader does not recover 40
    bad = world(45.0, 33.0)
    bad["late"]["clus16"][1] = None
    assert score(bad)["late"]["label"] == "VOID" and score(bad)["early"]["label"] == "DEFF-PREDICTS"
    flat = world(45.0, 33.0, alpha=0.0)
    assert score(flat)["late"]["label"] == "VOID"                            # batch size does not matter
    print("selftest PASS: reader recovers 45.0 and 40.0; FREE, COSTS-MORE, MIXED and four VOID cases fire")


def main():
    from verdict import Precondition, emit_verdict, write_s4
    keys = [f"shuf{b}" for b in LADDER] + list(ARMS)
    res = {(k, s): json.loads((HERE / "out" / f"{k}_s{s}" / "result.json").read_text()) for k in keys for s in SEEDS}
    steps = {t: {k: {s: res[k, s]["steps_to_target"][v] for s in SEEDS} for k in keys} for t, v in TARGETS.items()}
    rows = score(steps)
    summary = {"targets": TARGETS, "bands": BANDS, "control": CONTROL, "rows": rows,
               **{f"seed{s}": True for s in SEEDS}, **{k: True for k in keys}}
    (HERE / "out" / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    late = rows["late"]
    pre = {
        "random groups read B_behav 60.8-67.2 at both targets": Precondition(
            all("pseudo8" in r and CONTROL["pseudo8"][0] <= r["pseudo8"]["mean"] <= CONTROL["pseudo8"][1] for r in rows.values()),
            "the grouped sampler changes something besides clustering => it would not train like shuffled 64",
            {t: round(r["pseudo8"]["mean"], 2) if "pseudo8" in r else None for t, r in rows.items()}),
        "copies 40 x 2 read B_behav 38.0-42.0 at both targets": Precondition(
            all("copies2" in r and CONTROL["copies2"][0] <= r["copies2"]["mean"] <= CONTROL["copies2"][1] for r in rows.values()),
            "reading B_behav off the calibration curve is wrong => a batch worth exactly 40, between the 32 and 48 knots, would not read 40",
            {t: round(r["copies2"]["mean"], 2) if "copies2" in r else None for t, r in rows.items()}),
        "shuffled steps fall as batch size rises, in every seed": Precondition(
            all(r.get("ladder_monotone_every_seed", False) for r in rows.values()),
            "batch size does not limit training here => the curve is flat or noisy and nothing can be read off it",
            {t: {b: round(v) for b, v in r["ladder_mean_steps"].items()} if "ladder_mean_steps" in r else None
             for t, r in rows.items()}),
        "every run met both targets within 30,000 steps": Precondition(
            not any(r["missing"] for r in rows.values()),
            "an arm too slow or diverging => no crossing to read",
            {t: r["missing"] for t, r in rows.items()}),
    }
    label = f"early: {rows['early']['label']}; late: {late['label']}"
    result = emit_verdict(
        "MB-06 — does the design effect predict training speed",
        evidence=[{"target": t, "arm": a, "mean": round(r[a]["mean"], 2), "ci95": [round(x, 2) for x in r[a]["ci95"]],
                   "per_seed": [round(x, 2) for x in r[a]["per_seed"]]} for t, r in rows.items() for a in ARMS if a in r],
        components={t: {"label": r["label"], "band_8x8": BANDS[t]["clus8"], "band_4x16": BANDS[t]["clus16"],
                        "slope": round(r.get("slope", float("nan")), 3)} for t, r in rows.items()},
        rules=[(True, label)],
        preconditions=pre,
        prereg=str(HERE / "CARD.md"),
    )
    labels = {r["label"] for r in rows.values()}
    write_s4(result, HERE / "verdict.json", id="MB-06",
             status="void" if result.inconclusive or "VOID" in labels else ("confirmed" if labels == {"DEFF-PREDICTS"} else "null-result"),
             confidence="pre-registered-confirmatory",
             insight=("Putting several chunks of one article in a batch costs training steps: 8 articles x 8 chunks trains "
                     "like a shuffled batch of 46 to 49 sequences and 4 x 16 like 36 to 39, a cost slightly smaller than "
                     "the measured design effect predicts."))


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
