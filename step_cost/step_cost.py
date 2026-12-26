"""Section 4.8 of the note: what a clustered batch costs in training steps.

    python step_cost/step_cost.py

MB-06 (16M model) and MB-17 (batch sizes 32 to 512) are recomputed from the per-run training logs:
each run's step of first crossing the target validation loss is re-derived from its log.jsonl, the
behavioural batch size is read off that seed's shuffled ladder, and the intervals are Student-t
over seeds. MB-29 (124M model), MB-37 (learning rates), MB-33 and MB-36 (AdamW frame) ship only the
per-seed table their scorer wrote (out/summary.json), so their rows start from per-seed steps where
those are in the summary and from the summary's own aggregates otherwise. The per-run logs of those
four are not in this repository.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from check import Table, exp_dir, load, main, mean_ci  # noqa: E402

T3 = 4.303  # Student t, 97.5%, 2 degrees of freedom


def crossing(evals, target):
    """Step at which validation loss first meets `target`, interpolated between two evaluations."""
    for i, e in enumerate(evals):
        if e["val_loss"] <= target:
            if i == 0:
                return float(e["step"])
            p = evals[i - 1]
            return float(p["step"] + (p["val_loss"] - target) / (p["val_loss"] - e["val_loss"]) * (e["step"] - p["step"]))
    return None


def b_behav(curve, steps):
    """Batch size at which a seed's shuffled ladder (log steps against log B, straight segments,
    end segments extended) needs `steps` steps. curve: {B: steps}."""
    pts = sorted((math.log(b), math.log(s)) for b, s in curve.items())
    y = math.log(steps)
    seg = next((i for i in range(len(pts) - 1) if pts[i][1] >= y >= pts[i + 1][1]), None)
    if seg is None:
        seg = 0 if y > pts[0][1] else len(pts) - 2
    (x0, y0), (x1, y1) = pts[seg], pts[seg + 1]
    return math.exp(x0 + (y - y0) * (x1 - x0) / (y1 - y0))


def steps_from_logs(out: Path, run: str, target: float):
    """Crossing step from the run's log, checked against the value the training script stored."""
    evals = [json.loads(l) for l in (out / run / "log.jsonl").read_text().splitlines() if l.strip()]
    s = crossing(evals, target)
    stored = load(out / run / "result.json")["steps_to_target"]
    key = next(k for k in stored if abs(float(k) - target) < 1e-9)
    assert s is not None and abs(s - stored[key]) < 1e-6 * max(1.0, s), (run, target, s, stored[key])
    return s


def rho_back(b, m):
    """The correlation that makes 64 / (1 + (m - 1) rho) equal the behavioural batch size b."""
    return (64 / b - 1) / (m - 1)


def mb06(t: Table):
    d = exp_dir("MB-06")
    out = d / "out"
    src = out
    targets = {"early": 5.1907, "late": 4.4365}
    ladder = (16, 24, 32, 48, 64)
    seeds = (0, 1, 2)
    S = {tn: {arm: [steps_from_logs(out, f"{arm}_s{s}", tv) for s in seeds]
              for arm in [f"shuf{b}" for b in ladder] + ["clus8", "clus16", "pseudo8", "copies2"]}
         for tn, tv in targets.items()}
    beh = {tn: {arm: [b_behav({b: S[tn][f"shuf{b}"][i] for b in ladder}, S[tn][arm][i]) for i in range(3)]
                for arm in ("clus8", "clus16", "pseudo8", "copies2")} for tn in targets}
    t.info("§4.8 MB-06", "runs whose crossing step was re-derived from log.jsonl",
           f"{sum(len(v) for v in S['early'].values())} runs x 2 targets, all equal to the stored result.json", src)

    printed = {("early", "clus8"): ("45.6", "42.8", "48.4"), ("late", "clus8"): ("49.1", "47.1", "51.1"),
               ("early", "clus16"): ("35.8", "34.2", "37.3"), ("late", "clus16"): ("38.5", "38.0", "39.0")}
    name = {"clus8": "8 x 8", "clus16": "4 x 16"}
    means = {}
    for (tn, arm), (pm, plo, phi) in printed.items():
        m, (lo, hi) = mean_ci(beh[tn][arm], T3)
        means[tn, arm] = m
        t.row("§4.8 MB-06", f"{name[arm]} behaves like, {tn} target", pm, m, src, "RAW")
        t.rng("§4.8 MB-06", f"{name[arm]} 95% interval, {tn}", plo, phi, lo, hi, src, "RAW")

    mean = lambda xs: sum(xs) / len(xs)
    late = S["late"]
    t.row("§4.8 MB-06", "late target, shuffled 64: steps", "5,062", mean(late["shuf64"]), src, "RAW")
    t.row("§4.8 MB-06", "late target, 8 x 8: steps", "5,872", mean(late["clus8"]), src, "RAW")
    t.row("§4.8 MB-06", "late target, 8 x 8: extra steps %", "16%", 100 * (mean(late["clus8"]) / mean(late["shuf64"]) - 1), src, "RAW")
    t.row("§4.8 MB-06", "late target, 4 x 16: steps", "6,854", mean(late["clus16"]), src, "RAW")
    t.row("§4.8 MB-06", "late target, 4 x 16: extra steps %", "35%", 100 * (mean(late["clus16"]) / mean(late["shuf64"]) - 1), src, "RAW")

    bands = {("early", "clus8"): (34.1, 45.8), ("late", "clus8"): (34.1, 47.5),
             ("early", "clus16"): (22.1, 34.1), ("late", "clus16"): (22.1, 36.3)}
    above = sorted(means[k] - bands[k][1] for k in bands if means[k] > bands[k][1])
    t.info("§4.8 MB-06", "means above their band", f"{len(above)} of 4 (note: three of the four)", src)
    t.rng("§4.8 MB-06", "distance above the band, sequences", "1.6", "2.2", above[0], above[-1], src, "RAW",
          "bands as printed in the note; means recomputed")
    rb = {tn: sorted(rho_back(means[tn, a], m) for a, m in (("clus8", 8), ("clus16", 16))) for tn in targets}
    t.rng("§4.8 MB-06", "read back as a correlation, early", "0.053", "0.058", rb["early"][0], rb["early"][1], src, "RAW")
    t.rng("§4.8 MB-06", "read back as a correlation, late", "0.043", "0.044", rb["late"][0], rb["late"][1], src, "RAW")
    for step, p in (("1500", "0.055"), ("5000", "0.051")):
        f = out / "precheck" / f"meas_{step}" / "result.json"
        t.row("§4.8 MB-06", f"measured rho_doc, clusters of 8, step {step}", p, load(f)["m"]["8"]["rho"]["rho"], f, "SUMMARY",
              "the pilot's gradient measurement, as its script stored it")
    t.row("§4.8 MB-06", "control: 40 chunks x 2 copies reads", "40.2", mean_ci(beh["early"]["copies2"], T3)[0], src, "RAW")
    t.row("§4.8 MB-06", "control: random groups read, early", "64.4", mean_ci(beh["early"]["pseudo8"], T3)[0], src, "RAW")
    t.row("§4.8 MB-06", "control: random groups read, late", "65.8", mean_ci(beh["late"]["pseudo8"], T3)[0], src, "RAW")
    for tn, p in (("early", "1.48"), ("late", "1.63")):
        slope = math.log(mean(S[tn]["shuf16"]) / mean(S[tn]["shuf64"])) / math.log(4)
        t.row("§4.8 MB-06", f"steps ratio per halving of B, from the 16-to-64 slope, {tn}", p, 2 ** slope, src, "RAW",
              "this is the number the note prints as 'halving from 64 to 32'")
        t.row("§4.8 MB-06", f"halving the shuffled batch 64 to 32 costs, {tn}", p, mean(S[tn]["shuf32"]) / mean(S[tn]["shuf64"]), src, "RAW",
              known="the note's 16M figure is the average per halving over B = 16 to 64; the direct 64-to-32 ratio, "
                    "which is what the 124M figures 1.76 and 1.90 are, is lower")

    # the bands themselves: 64 / DEFF at the five pilot checkpoints
    deff = {}
    for sub, steps in (("precheck2", ("0", "100", "500")), ("precheck", ("1500", "5000"))):
        for st in steps:
            r = load(out / sub / f"meas_{st}" / "result.json")["m"]
            for m in ("8", "16"):
                deff[m, int(st)] = r[m]["measured"]["deff"]
    for m, arm in (("8", "clus8"), ("16", "clus16")):
        early = [64 / deff[m, s] for s in (0, 100, 500, 1500)]
        allc = [64 / deff[m, s] for s in (0, 100, 500, 1500, 5000)]
        t.info("§4.8 MB-06", f"64 / measured DEFF over the pilot checkpoints, clusters of {m}",
               f"steps 0-1,500: {min(early):.1f}-{max(early):.1f}; steps 0-5,000: {min(allc):.1f}-{max(allc):.1f}; "
               f"note's bands {bands['early', arm][0]}-{bands['early', arm][1]} and {bands['late', arm][0]}-{bands['late', arm][1]}",
               out / "precheck2")
    return means


def mb29(t: Table):
    f = exp_dir("MB-29") / "out" / "summary.json"
    d = load(f)
    lvl = "SUMMARY"
    printed = {("early", "clus8"): ("46.3", "45.7", "46.9"), ("late", "clus8"): ("50.3", "49.1", "51.6"),
               ("early", "clus16"): ("35.8", "35.6", "36.1"), ("late", "clus16"): ("41.2", "40.3", "42.1")}
    name = {"clus8": "8 x 8", "clus16": "4 x 16"}
    ladder = (24, 32, 48, 64)
    mean = lambda xs: sum(xs) / len(xs)
    beh = {}
    for tn in ("early", "late"):
        st = d["steps"][tn]
        for arm in ("clus8", "clus16", "pseudo8", "copies2"):
            beh[tn, arm] = [b_behav({b: st[f"shuf{b}"][s] for b in ladder}, st[arm][s]) for s in ("0", "1", "2")]
    t.info("§4.8 MB-29", "level", "behavioural batch sizes recomputed from the per-seed steps in summary.json; "
           "the 27 runs' logs are not in this repository", f)
    for (tn, arm), (pm, plo, phi) in printed.items():
        m, (lo, hi) = mean_ci(beh[tn, arm], T3)
        t.row("§4.8 MB-29", f"{name[arm]} behaves like, {tn} target", pm, m, f, lvl)
        t.rng("§4.8 MB-29", f"{name[arm]} 95% interval, {tn}", plo, phi, lo, hi, f, lvl)
        band = d["bands"][tn][arm]
        t.info("§4.8 MB-29", f"{name[arm]} {tn}: mean inside the locked band {band[0]}-{band[1]}",
               "yes" if band[0] <= m <= band[1] else "NO", f)
    for (tn, arm), p in {("early", "clus8"): "28%", ("late", "clus8"): "23%", ("early", "clus16"): "60%", ("late", "clus16"): "49%"}.items():
        st = d["steps"][tn]
        t.row("§4.8 MB-29", f"{name[arm]} extra steps %, {tn}", p,
              100 * (mean(list(st[arm].values())) / mean(list(st["shuf64"].values())) - 1), f, lvl)
    for (tn, arm, m), p in {("early", "clus8", 8): "0.055", ("early", "clus16", 16): "0.052",
                            ("late", "clus8", 8): "0.039", ("late", "clus16", 16): "0.037"}.items():
        t.row("§4.8 MB-29", f"{name[arm]} read back as a correlation, {tn}", p, rho_back(mean(beh[tn, arm]), m), f, lvl)
    dbl = "the note rounded an already-rounded value (%s to one decimal); the unrounded mean rounds the other way"
    for (tn, arm), p in {("early", "copies2"): "39.8", ("late", "copies2"): "39.6", ("early", "pseudo8"): "63.7", ("late", "pseudo8"): "64.1"}.items():
        v = mean(beh[tn, arm])
        t.row("§4.8 MB-29", f"control {arm} reads, {tn}", p, v, f, lvl, known=(dbl % f"{v:.2f}") if tn == "early" else "")
    for tn, p in (("early", "1.76"), ("late", "1.90")):
        st = d["steps"][tn]
        t.row("§4.8 MB-29", f"halving the shuffled batch 64 to 32 costs, {tn}", p,
              mean(list(st["shuf32"].values())) / mean(list(st["shuf64"].values())), f, lvl)
    for arm, p in (("clus8", "8.4"), ("clus16", "13.2")):
        b = d["bands"]["late"][arm]
        t.row("§4.8 MB-29", f"late band width, {name[arm]}", p, b[1] - b[0], f, lvl)
    for (tn, arm), p in {("early", "clus8"): "1.38", ("early", "clus16"): "1.79", ("late", "clus8"): "1.27", ("late", "clus16"): "1.55"}.items():
        t.row("§4.8 MB-29", f"discount on B = 64, {name[arm]}, {tn}", p, 64 / mean(beh[tn, arm]), f, lvl)
    for what in ("measured rho_doc 0.051 and 0.054 at step 1,500; 0.032 and 0.034 at step 6,000",):
        t.row("§4.8 MB-29", what, "0.051", None, "measure29.py output", "NOT-HERE",
              "the pilot's gradient measurements were not copied off the GPU host; the locked bands built from them are in summary.json")


def mb37(t: Table):
    f = exp_dir("MB-37") / "out" / "summary.json"
    d = load(f)
    ladder = (24, 32, 48, 64)
    printed = {"1e-4/early": ("0.070", "40.6", "45.5", "44.8", "44.3", "45.4"),
               "1e-4/late": ("0.062", "40.6", "47.0", "46.6", "46.4", "46.7"),
               "1e-3/early": ("0.059", "43.6", "47.0", "46.8", "46.3", "47.3"),
               "1e-3/late": ("0.053", "43.6", "48.5", "50.8", "47.1", "54.5")}
    t.info("§4.8 MB-37", "level", "behavioural batch sizes recomputed from the per-seed steps in summary.json; "
           "the runs' logs are not in this repository", f)
    inside = 0
    for cell, (prho, blo, bhi, pm, plo, phi) in printed.items():
        c = d["cells"][cell]
        st = c["steps"]
        beh = [b_behav({b: st[f"shuf{b}"][s] for b in ladder}, st["clus8"][s]) for s in ("0", "1", "2")]
        m, (lo, hi) = mean_ci(beh, T3)
        t.row("§4.8 MB-37", f"{cell}: rho_doc at that rate", prho, c["rho"][0], f, "SUMMARY", "pilot measurement as stored")
        t.rng("§4.8 MB-37", f"{cell}: locked band", blo, bhi, c["band"][0], c["band"][1], f, "SUMMARY")
        t.row("§4.8 MB-37", f"{cell}: 8 x 8 behaves like", pm, m, f, "SUMMARY")
        t.rng("§4.8 MB-37", f"{cell}: 95% interval", plo, phi, lo, hi, f, "SUMMARY")
        inside += c["band"][0] <= m <= c["band"][1]
        if cell == "1e-3/late":
            t.row("§4.8 MB-37", "1e-3/late: mean above its band, chunks", "2.4", m - c["band"][1], f, "SUMMARY")
    t.row("§4.8 MB-37", "means inside their bands, of 4", "3", inside, f, "SUMMARY")
    t.info("§4.8 MB-37", "43 runs", "not recomputable: run logs are not in this repository", f)


def mb17(t: Table):
    d = exp_dir("MB-17")
    out = d / "out"
    target = 5.1907
    seeds = (0, 1, 2, 3, 4)
    bs_shuf, bs_test = (16, 32, 64, 128, 256, 512), (32, 128, 512)
    runs = {("shuf", b, s): steps_from_logs(out, f"shuf{b}_s{s}", target) for b in bs_shuf for s in seeds}
    runs.update({("clus", b, s): steps_from_logs(out, f"clus{b}_s{s}", target) for b in bs_test for s in seeds})
    t.info("§4.8 MB-17", "runs whose crossing step was re-derived from log.jsonl", f"{len(runs)}, all equal to the stored result.json", out)
    mean = lambda xs: sum(xs) / len(xs)
    shuf = {b: mean([runs["shuf", b, s] for s in seeds]) for b in bs_shuf}
    # least squares of S = a + b / B on the six shuffled means: S_min = a, B_crit = b / a
    xs = [1 / b for b in bs_shuf]
    ys = [shuf[b] for b in bs_shuf]
    xm, ym = mean(xs), mean(ys)
    slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / sum((x - xm) ** 2 for x in xs)
    a = ym - slope * xm
    b_crit = slope / a
    s_fit = lambda B: a * (1 + b_crit / B)
    D = 64 / 45.58  # MB-06's behavioural design effect for 8 x 8, early target
    e = {b: [runs["clus", b, s] / runs["shuf", b, s] - 1 for s in seeds] for b in bs_test}
    E = {b: mean(v) for b, v in e.items()}
    se = {b: math.sqrt(sum((x - E[b]) ** 2 for x in v) / (len(v) - 1) / len(v)) for b, v in e.items()}
    P = {b: s_fit(b / D) / s_fit(b) - 1 for b in bs_test}
    F = E[512] / E[32]
    se_F = F * math.sqrt((se[512] / E[512]) ** 2 + (se[32] / E[32]) ** 2)
    lo, hi = F - 2.776 * se_F, F + 2.776 * se_F
    printed = {32: ("2,143", "21.1%", "25.5%", "1.37"), 128: ("1,115", "15.7%", "12.1%", "1.40"), 512: ("726", "9.8%", "3.9%", "1.42")}
    for b, (ps, pe, pp, pd) in printed.items():
        t.row("§4.8 MB-17", f"B = {b}: shuffled steps", ps, shuf[b], out, "RAW")
        t.row("§4.8 MB-17", f"B = {b}: extra steps when clustered %", pe, 100 * E[b], out, "RAW")
        t.row("§4.8 MB-17", f"B = {b}: noise formula's prediction %", pp, 100 * P[b], out, "RAW")
        # implied discount: the shuffled batch size that costs the clustered batch's mean steps, off the mean ladder
        clus = mean([runs["clus", b, s] for s in seeds])
        t.row("§4.8 MB-17", f"B = {b}: implied discount on B (post hoc)", pd, b / b_behav(shuf, clus), out, "RAW",
              "read off the ladder of shuffled means, log-log interpolation")
    t.row("§4.8 MB-17", "cost at 512 over cost at 32", "0.46", F, out, "RAW")
    t.rng("§4.8 MB-17", "its 95% interval", "0.42", "0.51", lo, hi, out, "RAW")
    t.row("§4.8 MB-17", "the noise formula's predicted ratio", "0.15", P[512] / P[32], out, "RAW")


def per_ckpt(x):
    vals = list(x.values()) if isinstance(x, dict) else x
    return [v["ratio"] if isinstance(v, dict) else v for v in vals]


def adamw_frame(t: Table):
    f33 = exp_dir("MB-33") / "out" / "summary.json"
    d = load(f33)
    c = d["cells"]["16m/5000/m8/heldout/adam"]
    t.row("§6 MB-33", "scaled over raw rho_doc at 16M (primary)", "1.59", c["ratio"], f33, "SUMMARY")
    t.rng("§6 MB-33", "its 95% interval", "0.03", "2.52", c["ci95"][0], c["ci95"][1], f33, "SUMMARY")
    t.row("§6 MB-33", "same models, clusters of 16", "0.07", d["cells"]["16m/5000/m16/heldout/adam"]["ratio"], f33, "SUMMARY")
    f36 = exp_dir("MB-36") / "out" / "summary.json"
    d = load(f36)
    p, e = d["primary"], d["embedding"]
    t.row("§6 MB-36", "transformer blocks: scaled rho over raw", "0.832", p["ratio"], f36, "SUMMARY")
    t.rng("§6 MB-36", "its 95% interval", "0.822", "0.842", p["ci95"][0], p["ci95"][1], f36, "SUMMARY")
    pc = per_ckpt(p["per_checkpoint"])
    t.rng("§6 MB-36", "blocks ratio across the 8 checkpoints", "0.796", "0.871", min(pc), max(pc), f36, "SUMMARY")
    t.row("§6 MB-36", "embedding table ratio", "0.94", e["ratio"], f36, "SUMMARY")
    t.rng("§6 MB-36", "its 95% interval", "0.57", "1.55", e["ci95"][0], e["ci95"][1], f36, "SUMMARY")
    ec = per_ckpt(e["per_checkpoint"])
    t.rng("§6 MB-36", "embedding ratio across checkpoints", "0.48", "1.72", min(ec), max(ec), f36, "SUMMARY")
    t.row("§6 MB-36", "checkpoints", "8", len(pc), f36, "SUMMARY")


def build():
    t = Table("Step cost (note §4.8, and the AdamW-frame limitation in §6)")
    mb06(t)
    mb29(t)
    mb37(t)
    mb17(t)
    adamw_frame(t)
    return t


if __name__ == "__main__":
    main(build)
