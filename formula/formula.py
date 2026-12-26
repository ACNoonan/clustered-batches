"""Sections 3, 4.1, 4.3, 4.4 and Appendix A of the note: the design-effect formula for gradients.

    python formula/formula.py

Every number here comes from a gradient measurement on a saved model. The model checkpoints and the
per-example gradients are not in this repository, so the lowest level available is the file each
measurement run wrote for one checkpoint: the correlation, its bootstrap interval and the measured
variance ratio. Rows read from those files are SUMMARY. What this script adds is everything the
note derives from them: predictions from the formula, misses, ranges, pooled values and counts.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from check import Table, exp_dir, load, main  # noqa: E402

L = "SUMMARY"
LAST = "last printed digit: the unrounded value rounds the other way (the note rounded an already-rounded number)"


def docs(t: Table):
    """§4.1 and the §3 controls: rho_doc across training, three seeds (MB-01, MB-01b)."""
    f0 = exp_dir("MB-01") / "out" / "rho_by_snapshot.json"
    b = exp_dir("MB-01b") / "out"
    seeds = {0: load(f0), 1: load(b / "seed1" / "rho_by_snapshot.json"), 2: load(b / "seed2" / "rho_by_snapshot.json")}
    src = {0: f0, 1: b / "seed1" / "rho_by_snapshot.json", 2: b / "seed2" / "rho_by_snapshot.json"}
    # the replicate runs nest the measurement under "heldout"; flatten so all three seeds read alike
    by = {s: {snap["step"]: {**snap, **snap.get("heldout", {})} for snap in snaps} for s, snaps in seeds.items()}
    table = {0: ("10.87", "0.077", "0.074", "0.076", "1.52"), 100: ("6.98", "0.109", "0.109", "0.102", "1.71"),
             500: ("5.93", "0.074", "0.077", "0.076", "1.51"), 1500: ("5.22", "0.061", "0.061", "0.059", "1.42"),
             5000: ("4.72", "0.055", "0.056", "0.054", "1.37")}
    rho = lambda s, st: by[s][st]["arm_D"]["rho"]["all"]["rho"]
    for st, (vl, r0, r1, r2, deff) in table.items():
        t.row("§4.1 Table 1", f"step {st}: validation loss, seed 0", vl, by[0][st]["val_loss"], f0, L)
        for s, p in ((0, r0), (1, r1), (2, r2)):
            t.row("§4.1 Table 1", f"step {st}: rho_doc, seed {s}", p, rho(s, st), src[s], L)
        t.row("§4.1 Table 1", f"step {st}: measured DEFF, seed 0", deff, by[0][st]["arm_D"]["measured"]["deff"], f0, L)
    for s in (0, 1, 2):
        n = sum(by[s][st]["arm_D"]["rho"]["all"]["ci95"][0] > 0.05 for st in table)
        t.row("§4.1", f"snapshots whose interval's low end clears 0.05, seed {s} (of 5)", "4", n, src[s], L)
    t.row("§4.1", "a batch of 64 behaves like, step 100", "37", 64 / by[0][100]["arm_D"]["measured"]["deff"], f0, L)
    t.row("§4.1", "a batch of 64 behaves like, step 5,000", "47", 64 / by[0][5000]["arm_D"]["measured"]["deff"], f0, L)
    ratios = [max(rho(s, st) for st in table) / rho(s, 5000) for s in (0, 1, 2)]
    t.rng("§4.1", "peak over final rho_doc, across seeds", "1.9", "2.0", min(ratios), max(ratios), b, L)
    t.row("§4.1", "pooled peak over final ratio", "1.94", sum(ratios) / 3, b, L)
    for s in (0, 1, 2):
        peak = max(table, key=lambda st: rho(s, st))
        t.row("§4.1", f"step at which rho_doc peaks, seed {s}", "100", peak, src[s], L)
    above = all(by[s][st]["rho_blocks"] > by[s][st]["rho_embed"] for s in (0, 1, 2) for st in (500, 1500, 5000))
    t.info("§4.1", "blocks rho_doc above the embedding table's from step 500 on, all seeds", "yes" if above else "NO", b)

    # §3 controls
    xs = [by[s][st]["arm_X"] for s in by for st in by[s]]
    ps = [by[s][st]["pseudo"]["rho"]["all"]["rho"] for s in by for st in by[s]]
    t.info("§3 controls", "15 checkpoints (3 seeds x 5 steps)", f"{len(xs)} found", b)
    t.rng("§3 controls", "identical copies: rho", "1.00", "1.00", min(x["rho"]["all"]["rho"] for x in xs), max(x["rho"]["all"]["rho"] for x in xs), b, L)
    lo, hi = min(x["measured"]["deff"] for x in xs), max(x["measured"]["deff"] for x in xs)
    t.info("§3 controls", "identical copies: measured DEFF (must be 8)", f"{lo:.2f} to {hi:.2f} across checkpoints", b)
    worst = max(abs(p) for p in ps)
    t.info("§3 controls", "random groups: largest |rho| (bound 0.01)", f"{worst:.4f}, {'inside' if worst < 0.01 else 'OUTSIDE'} the bound", b)
    pm = [abs(by[s][st]["arm_D"]["measured"]["deff"] / by[s][st]["arm_D"]["predicted_deff"] - 1) for s in by for st in by[s]]
    t.info("§3 controls", "measured DEFF against 1 + 7 rho, largest relative gap", f"{100 * max(pm):.1f}%", b)
    t.row("§3", "per-example gradients sum to the batch gradient, relative error 5e-7", "5", None,
          "check_grads.py", "NOT-HERE", "needs the model; experiments/2026-09-29-MB-01-clustered-batch-design-effect/check_grads.py is the check")


def authors(t: Table):
    """§4.3: the first author run (MB-03b), the tail diagnosis, and the clean test (MB-03c)."""
    d = exp_dir("MB-03b")
    snaps = [(s, snap, d / "out" / f"seed{s}" / "rho_by_snapshot.json")
             for s in (2, 3) for snap in load(d / "out" / f"seed{s}" / "rho_by_snapshot.json")]
    nest = [x["NEST"]["measured"]["deff"] for _, x, _ in snaps]
    pred = [x["NEST"]["predicted_deff"] for _, x, _ in snaps]
    t.row("§4.3 MB-03b", "nested batch, measured DEFF (low end)", "1.88", min(nest), d / "out", L)
    t.row("§4.3 MB-03b", "nested batch, measured DEFF (high end)", "2.04", max(nest), d / "out", L,
          known="the largest of the four stored values is 2.035, which rounds to 2.03")
    t.rng("§4.3 MB-03b", "nested batch, predicted DEFF", "1.37", "1.45", min(pred), max(pred), d / "out", L)
    se_b = [x["DOC"]["measured"]["block_se"] for _, x, _ in snaps]
    t.rng("§4.3 MB-03b", "same-book block standard error, with the corrupt file", "0.30", "0.47", min(se_b), max(se_b), d / "out", L)

    tails = (d / "diag_doc_tails.out.txt").read_text()
    scan = (d / "pg19_corruption_scan.txt").read_text()
    g = lambda pat, txt: float(re.search(pat, txt).group(1).replace(",", ""))
    ft, fs = d / "diag_doc_tails.out.txt", d / "pg19_corruption_scan.txt"
    t.row("§4.3 diagnosis", "held-out books", "960", g(r"books (\d+)", tails), ft, L)
    t.row("§4.3 diagnosis", "null bytes in the corrupt file, %", "61%", 100 * g(r"null fraction ([\d.]+)", scan), fs, L)
    t.row("§4.3 diagnosis", "its excess covariance over per-chunk variance", "162", g(r"\n\s+([\d.]+)\s+Louis Tracy", tails), ft, L)
    t.row("§4.3 diagnosis", "works scanned", "2,784", g(r"works scanned (\d+)", scan), fs, L)
    t.row("§4.3 diagnosis", "works flagged", "1", g(r"flagged: (\d+)", scan), fs, L)
    t.row("§4.3 diagnosis", "64-book sample: median rho_doc", "0.066", g(r"median ([\d.]+)", tails), ft, L)
    t.row("§4.3 diagnosis", "64-book sample: 95th percentile", "0.69", g(r"5-95% \[[\d.]+, ([\d.]+)\]", tails), ft, L)
    t.row("§4.3 diagnosis", "population mean, corrupt file in", "0.22", g(r"rho_doc over all 960 books: ([\d.]+)", tails), ft, L)
    t.info("§4.3 diagnosis", "level", "these two text files are the diagnosis scripts' printed output; the book texts are not in this repository", ft)

    c = exp_dir("MB-03c") / "out"
    table = {(2, 1500): ("0.066", "0.029", "1.518", "0.014", "1.546", "−1.8%"), (2, 5000): ("0.064", "0.024", "1.471", "0.010", "1.479", "−0.5%"),
             (3, 1500): ("0.071", "0.029", "1.527", "0.014", "1.555", "−1.8%"), (3, 5000): ("0.067", "0.025", "1.504", "0.010", "1.500", "+0.3%")}
    doc_gap, auth_gap, se_c = [], [], []
    for (s, st), (pd, pa, pm, pse, pp, pmiss) in table.items():
        f = c / f"seed{s}_{st}" / "result.json"
        r = load(f)
        rd, ra = r["DOC"]["rho"]["all"]["rho"], r["AUTH"]["rho"]["all"]["rho"]
        meas = r["NEST"]["measured"]["deff"]
        predicted = 1 + 3 * rd + 12 * ra
        w = f"§4.3 Table 3"
        k = f"seed {s}, step {st}"
        t.row(w, f"{k}: rho_doc", pd, rd, f, L, known=LAST if (s, st) == (2, 1500) else "")
        t.row(w, f"{k}: rho_author", pa, ra, f, L, known=LAST if (s, st) == (3, 1500) else "")
        t.row(w, f"{k}: measured DEFF (4x4x4)", pm, meas, f, L)
        t.row(w, f"{k}: its block standard error", pse, r["NEST"]["measured"]["block_se"], f, L)
        t.row(w, f"{k}: predicted 1 + 3 rho_doc + 12 rho_author", pp, predicted, f, L, "recomputed here from the two correlations")
        t.row(w, f"{k}: miss %", pmiss, 100 * (meas / predicted - 1), f, L)
        doc_gap.append(abs(r["DOC"]["measured"]["deff"] / (1 + 7 * rd) - 1))
        auth_gap.append(abs(r["AUTH"]["measured"]["deff"] / (1 + 7 * ra) - 1))
        se_c.append(r["DOC"]["measured"]["block_se"])
        if (s, st) == (2, 1500):
            t.row("§4.3 MB-03c", "books in the estimate", "952", r["books"], f, L)
            t.row("§4.3 MB-03c", "authors in the estimate", "119", r["authors"], f, L)
    t.info("§4.3 MB-03c", "same-book DEFF against 1 + 7 rho_doc (note: within 3%)", f"largest gap {100 * max(doc_gap):.1f}%", c)
    t.info("§4.3 MB-03c", "same-author DEFF against 1 + 7 rho_author (note: within 2%)", f"largest gap {100 * max(auth_gap):.1f}%", c)
    t.rng("§4.3 MB-03c", "same-book block standard error, corrupt file's author removed", "0.004", "0.016", min(se_c), max(se_c), c, L)


CKPTS = [("mb01_seed0_0", "seed 0, step 0"), ("mb01_seed0_100", "seed 0, step 100"), ("mb01_seed0_500", "seed 0, step 500"),
         ("mb01_seed0_1500", "seed 0, step 1,500"), ("mb01_seed0_5000", "seed 0, step 5,000"),
         ("mb01b_seed1_1500", "seed 1, step 1,500"), ("mb01b_seed1_5000", "seed 1, step 5,000"),
         ("mb01b_seed2_1500", "seed 2, step 1,500"), ("mb01b_seed2_5000", "seed 2, step 5,000")]


def tokens(t: Table):
    """§4.4: tokens within a sequence (MB-04) and the combined equation out of sample (MB-05)."""
    o4 = exp_dir("MB-04") / "out"
    res4 = {u: load(o4 / u / "result.json") for u, _ in CKPTS}
    d127 = {u: r["windows"]["127"]["measured"]["deff"] for u, r in res4.items()}
    for u, p in (("mb01_seed0_0", "1.44"), ("mb01_seed0_500", "1.22"), ("mb01_seed0_5000", "1.11")):
        t.row("§4.4 MB-04", f"127-token sequence design effect, {dict(CKPTS)[u]}", p, d127[u], o4 / u / "result.json", L)
    final = [d127[u] for u in ("mb01_seed0_5000", "mb01b_seed1_5000", "mb01b_seed2_5000")]
    t.rng("§4.4 MB-04", "the same at step 5,000 in all three seeds", "1.11", "1.11", min(final), max(final), o4, L)
    t.row("§4.4 MB-04", "tokens a trained 127-token sequence is worth", "114", 127 / (sum(final) / 3), o4, L)
    for w, p in (("16", "0.03"), ("64", "0.07"), ("127", "0.11")):
        per = [res4[u]["windows"][w]["measured"]["deff"] - 1 for u in ("mb01_seed0_5000", "mb01b_seed1_5000", "mb01b_seed2_5000")]
        t.row("§4.4 MB-04", f"DEFF - 1 after training at T = {w}, seed 0", p, per[0], o4 / "mb01_seed0_5000" / "result.json", L,
              "seeds 0, 1, 2 at step 5,000: " + ", ".join(f"{x:.3f}" for x in per) + f"; mean {sum(per) / 3:.3f}")
    s4 = load(o4 / "summary.json")
    ex = [s4[u]["cluster_extrap"] for u, _ in CKPTS]
    t.rng("§4.4 MB-04", "cluster model extrapolated from the 16-token window", "1.3", "1.9", min(ex), max(ex), o4 / "summary.json", L)

    d5 = exp_dir("MB-05")
    o5 = d5 / "out"
    pred = load(d5 / "predictions.json")
    res5 = {u: load(o5 / u / "result.json") for u, _ in CKPTS}
    diffs = [res5[u]["B"]["near_minus_far"] for u, _ in CKPTS]
    ses = [res5[u]["B"]["near_minus_far_se"] for u, _ in CKPTS]
    pooled = sum(diffs) / 9
    pooled_se = math.sqrt(sum(s * s for s in ses)) / 9
    t.row("§4.4 MB-05", "lags 1-4 minus lags 33-63, pooled over nine checkpoints", "0.0014", pooled, o5, L)
    t.row("§4.4 MB-05", "its standard error", "0.00015", pooled_se, o5, L)
    for u, pd, ps in (("mb01_seed0_0", "−0.0004", "0.0005"), ("mb01_seed0_100", "−0.0009", "0.0004")):
        t.row("§4.4 MB-05", f"difference at {dict(CKPTS)[u]}", pd, res5[u]["B"]["near_minus_far"], o5 / u / "result.json", L)
        t.row("§4.4 MB-05", f"its standard error, {dict(CKPTS)[u]}", ps, res5[u]["B"]["near_minus_far_se"], o5 / u / "result.json", L)
    z = [res5[u]["B"]["near_minus_far"] / res5[u]["B"]["near_minus_far_se"] for u, _ in CKPTS[2:]]
    t.row("§4.4 MB-05", "from step 500 on: difference in standard errors (low end)", "2.6", min(z), o5, L)
    t.row("§4.4 MB-05", "from step 500 on: difference in standard errors (high end)", "5.9", max(z), o5, L,
          known="the largest is 5.97, which rounds to 6.0; the note truncated it")

    table = {"mb01_seed0_0": ("1.757", "1.774", "−1.0%", "1.231", "1.442"), "mb01_seed0_100": ("1.696", "1.756", "−3.4%", "1.327", "1.324"),
             "mb01_seed0_500": ("1.481", "1.485", "−0.3%", "1.222", "1.215"), "mb01_seed0_1500": ("1.368", "1.365", "+0.2%", "1.182", "1.156"),
             "mb01_seed0_5000": ("1.280", "1.296", "−1.2%", "1.165", "1.112"), "mb01b_seed1_1500": ("1.384", "1.378", "+0.4%", "1.182", "1.166"),
             "mb01b_seed1_5000": ("1.289", "1.300", "−0.8%", "1.167", "1.113"), "mb01b_seed2_1500": ("1.356", "1.364", "−0.6%", "1.178", "1.158"),
             "mb01b_seed2_5000": ("1.293", "1.294", "−0.1%", "1.162", "1.113")}
    misses, under, mult_add = [], [], []
    fp = d5 / "predictions.json"
    for u, (pm, pp, pmiss, pc, ptok) in table.items():
        k = dict(CKPTS)[u]
        meas = res5[u]["A"]["deff"]
        # the prediction, rebuilt from MB-04's sequence factor and MB-01/01b's rho_doc
        seq = d127[u]
        rho_doc = pred[u]["rho_doc"]
        combined = seq * (1 + 3 * rho_doc)
        t.row("§4.4 Table 4", f"{k}: measured", pm, meas, o5 / u / "result.json", L, known=LAST if u == "mb01_seed0_1500" else "")
        t.row("§4.4 Table 4", f"{k}: predicted, as written down before the run", pp, pred[u]["combined_pred"], fp, L)
        t.row("§4.4 Table 4", f"{k}: predicted, rebuilt as DEFF_seq(127) x (1 + 3 rho_doc)", pp, combined, o4 / u / "result.json", L)
        t.row("§4.4 Table 4", f"{k}: miss %", pmiss, 100 * (meas / pred[u]["combined_pred"] - 1), fp, L)
        t.row("§4.4 Table 4", f"{k}: chunks only", pc, 1 + 3 * rho_doc, fp, L, known=LAST if u == "mb01_seed0_0" else "")
        t.row("§4.4 Table 4", f"{k}: tokens only", ptok, seq, o4 / u / "result.json", L)
        misses.append(abs(100 * (meas / pred[u]["combined_pred"] - 1)))
        # how far the measurement sits above a one-level prediction, as the scorer defined it
        under += [100 * (meas / (1 + 3 * rho_doc) - 1), 100 * (meas / seq - 1)]
        add = seq + 3 * rho_doc
        mult_add.append(100 * (combined / add - 1))
    t.row("§4.4", "checkpoints within 1.2% (of 9)", "8", sum(round(m, 1) <= 1.2 for m in misses), o5, L)
    t.row("§4.4", "largest miss %", "3.4", max(misses), o5, L)
    t.rng("§4.4", "the measurement exceeds a one-level prediction by, %", "10", "43", min(under), max(under), o5, L)
    t.rng("§4.4", "multiplying against adding the two terms differs by, %", "1", "6", min(mult_add), max(mult_add), o5, L)


def appendix(t: Table):
    """Appendix A: the three instrument failures."""
    t.row("App. A MB-02b", "chance that one of 30 independent 95% checks fails", "0.79", 1 - 0.95 ** 30, "arithmetic", "RAW")
    d = exp_dir("MB-03")
    txt = (d / "diag_reference.out.txt").read_text()
    t.row("App. A MB-03", "reference variance, simple random sample over the arms' marginal", "1.72",
          float(re.search(r"var\(SRS\)/var\(matched\)\s+([\d.]+)", txt).group(1)), d / "diag_reference.out.txt", L)
    xs = [snap["X"]["measured"]["deff"] for s in (0, 1) for snap in load(d / "out" / f"seed{s}" / "rho_by_snapshot.json")]
    srs = float(re.search(r"X vs SRS reference\s+([\d.]+)", txt).group(1))
    t.row("App. A MB-03", "identical copies read (should be 8): lowest, on the saved-model diagnosis", "4.5", srs, d / "diag_reference.out.txt", L)
    t.row("App. A MB-03", "identical copies read (should be 8): highest, in the run", "7.4", max(xs), d / "out", L,
          f"the run's eight checkpoints read {min(xs):.1f} to {max(xs):.1f}")
    x3c = [(load(exp_dir("MB-03c") / "out" / f"seed{s}_{st}" / "result.json")["X"]["measured"]) for s in (2, 3) for st in (1500, 5000)]
    t.info("App. A MB-03", "after the fix, identical copies on the saved models (note: 8.02 ± 0.04 on one)",
           "; ".join(f"{x['deff']:.2f} ± {x['block_se']:.2f}" for x in x3c), exp_dir("MB-03c") / "out")
    o4 = exp_dir("MB-04") / "out"
    s4 = load(o4 / "summary.json")
    se = [(v["ci_lag1"][1] - v["ci_lag1"][0]) / (2 * 1.96) for v in s4.values()]
    t.row("App. A MB-04", "lag-1 standard error (median over 9 checkpoints, from the interval width)", "0.003", sorted(se)[4], o4 / "summary.json", L)
    pairs = [load(o4 / u / "result.json")["windows"]["127"]["pairs"][0] for u, _ in CKPTS]
    t.info("App. A MB-04", "adjacent pairs per checkpoint (note: about 2,000)", f"{min(pairs):.0f} to {max(pairs):.0f}", o4)
    agree = sum(v["rho_lag1"] > v["rho_far"] for v in s4.values())
    t.row("App. A MB-04", "checkpoints where lag 1 exceeds the far lags (of 9)", "9", agree, o4 / "summary.json", L)
    t.row("App. A MB-04", "verdicts that read 'fades' (of 9)", "0", sum(v["fades"] for v in s4.values()), o4 / "summary.json", L)


def build():
    t = Table("The formula (note §3 controls, §4.1, §4.3, §4.4, Appendix A)")
    docs(t)
    authors(t)
    tokens(t)
    appendix(t)
    return t


if __name__ == "__main__":
    main(build)
