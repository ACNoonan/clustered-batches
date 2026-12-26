"""Sections 4.2, 4.5, 4.6, 4.7 and 4.11 of the note: what changes the within-document gradient
correlation rho_doc (familiarity, chunk length, generator, model size, token pairs).

    uv run --with numpy python what_moves_rho/what_moves_rho.py

MB-02c and MB-02b (familiarity) are recomputed from each seed's rho_by_snapshot.json: rho is rebuilt
from the stored moment sums (c, M2, G), then the relative curve and the fits are redone.
MB-08 (chunk length) is recomputed from each checkpoint's result.json and the frozen within-sequence
factors in deff_seq_inputs.json. MB-07 (generator) is recomputed from each checkpoint's result.json.
MB-13 (model size) is recomputed from the per-document sums in raw.npz, with the scorer's bootstrap
seed. MB-14 (token pairs) is recomputed from the per-table cell sums in tables.npz, with the scorer's
bootstrap seed. MB-16, which section 4.6 quotes, is not in this repository.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from check import Table, exp_dir, load, main  # noqa: E402

# ---------------------------------------------------------------------------------------------
# What the note prints. Each entry: key -> (section, printed value or (low, high)).
# ---------------------------------------------------------------------------------------------
PRINTED = {
    # §4.2 familiarity, Table 2
    "exposures": ("§4.2 Table 2", ("0.79", "1.58", "3.13", "6.50")),
    "rel_2seeds": ("§4.2 Table 2", ("0.947", "0.827", "0.767", "0.709")),
    "rel_4seeds": ("§4.2 Table 2", ("0.936", "0.812", "0.758", "0.697")),
    "exposure_range": ("§4.2", ("0.8", "6.5")),
    "spearman": ("§4.2", "−1.0"),
    "fit_floor": ("§4.2", "0.68"),
    "fit_amp": ("§4.2", "0.32"),
    "fit_tau": ("§4.2", "2.2"),
    "fit_better": ("§4.2", ("4", "6")),
    "sum3_seventy": ("Summary 3", "70%"),
    "sum3_exposures": ("Summary 3", "6.5"),
    # §4.5 chunk length
    "a16": ("§4.5", ("0.90", "1.07")),
    "a64": ("§4.5", ("0.99", "1.20")),
    "a_in_band": ("§4.5", "6"),
    "rho16_cut": ("§4.5", ("0.028", "0.031")),
    "F16": ("§4.5", ("0.007", "0.009")),
    "e16": ("§4.5", ("3.2", "4.4")),
    "e64": ("§4.5", ("1.3", "1.6")),
    "e16_stages": ("§4.5", ("1.07", "1.06", "2.00", "3.56", "4.43")),
    "rho16_late": ("§4.5", ("0.028", "0.030")),
    "rho127_late": ("§4.5", ("0.050", "0.053")),
    "cells": ("§4.5", "36"),
    "copies": ("§4.5", ("7.94", "8.12")),
    "pseudo": ("§4.5", "0.0016"),
    "sum6_a": ("Summary 6", ("0.90", "1.20")),
    "sum6_e": ("Summary 6", ("3", "4")),
    # §4.6 generator
    "rho_gen": ("§4.6", "0.0084"),
    "rho_gen_ci": ("§4.6", ("0.0080", "0.0088")),
    "deff_meas": ("§4.6", "1.536"),
    "deff_pred": ("§4.6", "1.529"),
    "gen_min": ("§4.6", "−0.008"),
    "gen_max": ("§4.6", "0.020"),
    "human": ("§4.6", ("−0.016", "−0.011")),
    "raw_gpt2": ("§4.6", "0.094"),
    "raw_gemma12": ("§4.6", "−0.026"),
    "rho_prompt": ("§4.6", "0.046"),
    "mb16_prompt": ("§4.6", "0.078"),
    "mb16_prompt_ci": ("§4.6", ("0.076", "0.081")),
    "mb16_stem": ("§4.6", "0.604"),
    "sum7_rho_gen": ("Summary 7", "0.008"),
    "sum7_within": ("Summary 7", "0.5%"),
    "sum7_prompt_lo": ("Summary 7", "0.046"),
    "sum7_prompt_hi": ("Summary 7", "0.078"),
    # §4.7 model size, Table 5 (rows: size; columns: step 1,000, 10,000, 143,000)
    "table5": ("§4.7 Table 5", {"70m": ("0.079", "0.081", "0.037"), "160m": ("0.060", "0.067", "0.025"),
                                "410m": ("0.055", "0.057", "0.043"), "1.4b": ("0.056", "0.055", "0.064")}),
    "pages": ("§4.7", "1,024"),
    "R": ("§4.7", "1.73"),
    "R_ci": ("§4.7", ("1.63", "1.85")),
    "R_blocks": ("§4.7", "3.59"),
    "R_embed": ("§4.7", "0.47"),
    "R_detok": ("§4.7", "1.65"),
    "rho_big": ("§4.7", "0.064"),
    "sum8_R": ("Summary 8", "1.73"),
    "sum8_big": ("Summary 8", "0.064"),
    "sum8_small": ("Summary 8", "0.037"),
    # §4.11 token pairs
    "K": ("§4.11", ("0.299", "0.316")),
    "K_se": ("§4.11", ("0.008", "0.009")),
    "K_below": ("§4.11", "6"),
    "K_early": ("§4.11", ("0.769", "0.786")),
    "V_5000": ("§4.11", ("1.133", "1.096", "1.108")),
    "V_5000_mean": ("§4.11", "1.112"),
    "V_1500": ("§4.11", ("1.044", "0.973", "1.103")),
    "V_pull": ("§4.11", "4"),
    "pre": ("§4.11", "4"),
    "ckpts": ("§4.11", "9"),
    "sum2_K": ("Summary 2", ("0.299", "0.316")),
    "sum2_V": ("Summary 2", "1.112"),
}

STAGES = ["mb01_seed0_0", "mb01_seed0_100", "mb01_seed0_500", "mb01_seed0_1500", "mb01_seed0_5000"]
TRAINED = ["mb01_seed0_1500", "mb01_seed0_5000", "mb01b_seed1_1500", "mb01b_seed1_5000",
           "mb01b_seed2_1500", "mb01b_seed2_5000"]
LATE = ["mb01_seed0_5000", "mb01b_seed1_5000", "mb01b_seed2_5000"]
MID = ["mb01_seed0_1500", "mb01b_seed1_1500", "mb01b_seed2_1500"]
UNITS = STAGES[:3] + TRAINED


def P(key):
    return PRINTED[key]


def put(t, key, what, value, source, level, note=""):
    """One row whose section and printed value come from the table above."""
    sec, printed = PRINTED[key]
    t.row(sec, what, printed, value, source, level, note)


# ---------------------------------------------------------------------------------------------
# §4.2 familiarity: MB-02c (seeds 2, 3), pooled with MB-02b (seeds 0, 1)
# ---------------------------------------------------------------------------------------------
POOLS = ["heldout", "fam1", "fam2", "fam4", "fam8"]


def rho_from_sums(r):
    """rho from the stored moment sums: same-cluster pair mean c, mean squared norm M2, baseline G."""
    return (r["c"] - r["G"]) / (r["M2"] - r["G"])


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def dose_fits(e, rel):
    """The scorer's grid searches on squared error: one exponential, a hyperbola, floor + exponential."""
    grid = np.linspace(0.05, 200, 40000)
    out = {}
    for name, f in (("exp", lambda t: np.exp(-e[None, :] / t[:, None])), ("hyp", lambda t: 1 / (1 + e[None, :] / t[:, None]))):
        sse = ((f(grid) - rel[None, :]) ** 2).sum(1)
        out[name] = float(sse.min())
    best = (np.inf, None, None)
    for floor in np.linspace(0, 0.95, 96):
        for t in np.linspace(0.1, 20, 400):
            sse = (((floor + (1 - floor) * np.exp(-e / t)) - rel) ** 2).sum()
            if sse < best[0]:
                best = (sse, floor, t)
    out["floor_sse"], out["floor"], out["tau"] = float(best[0]), float(best[1]), float(best[2])
    return out


def familiarity(t: Table):
    c_dir, b_dir = exp_dir("MB-02c") / "out", exp_dir("MB-02b") / "out"
    curve, below, worst = {}, {}, 0.0
    for seed, d in (("seed0", b_dir), ("seed1", b_dir), ("seed2", c_dir), ("seed3", c_dir)):
        last = load(d / seed / "rho_by_snapshot.json")[-1]
        assert last["step"] == 5000
        recs = [last[p]["arm_D"]["rho"]["all"] for p in POOLS]
        rho = [rho_from_sums(r) for r in recs]
        worst = max(worst, max(abs(a - r["rho"]) for a, r in zip(rho, recs)))
        curve[seed] = {"e": [0.0] + [last["exposures"][p] for p in POOLS[1:]], "rho": rho}
        below[seed] = recs[4]["ci95"][1] < recs[0]["ci95"][0]
    t.info("§4.2", "rho rebuilt from stored sums (c - G) / (M2 - G)",
           f"largest difference from the stored rho over 4 seeds x 5 sets: {worst:.1e}", c_dir)

    def pooled(seeds):
        e = np.mean([curve[s]["e"] for s in seeds], 0)
        r = np.mean([curve[s]["rho"] for s in seeds], 0)
        return e, r / r[0]

    e2, rel2 = pooled(("seed2", "seed3"))
    e4, rel4 = pooled(("seed0", "seed1", "seed2", "seed3"))
    sec, vals = P("exposures")
    for p, v in zip(vals, e2[1:]):
        t.row(sec, f"exposures at step 5,000, column {p} (seeds 2, 3)", p, v, c_dir, "RAW",
              known="the value is 3.135, which rounds to 3.14; the note truncated it" if p == "3.13" else "")
    t.info(sec, "exposures, four-seed mean", ", ".join(f"{v:.3f}" for v in e4[1:]), b_dir)
    sec, vals = P("rel_2seeds")
    for p, x, v in zip(vals, P("exposures")[1], rel2[1:]):
        t.row(sec, f"rho_doc relative to never-seen, {x} exposures, seeds 2, 3", p, v, c_dir, "RAW")
    sec, vals = P("rel_4seeds")
    for p, x, v in zip(vals, P("exposures")[1], rel4[1:]):
        t.row(sec, f"rho_doc relative to never-seen, {x} exposures, four seeds", p, v, b_dir, "RAW",
              "seeds 0, 1 from MB-02b and seeds 2, 3 from MB-02c")
    sec, (lo, hi) = P("exposure_range")
    t.rng(sec, "exposures by the end, lowest and highest set", lo, hi, e2[1], e2[4], c_dir, "RAW")

    sec, p = P("spearman")
    for s in ("seed2", "seed3"):
        t.row(sec, f"Spearman of rho_doc against exposures, {s}", p, spearman(curve[s]["e"], curve[s]["rho"]), c_dir, "RAW")
    for s in ("seed0", "seed1"):
        t.row(sec, f"Spearman of rho_doc against exposures, {s}", p, spearman(curve[s]["e"], curve[s]["rho"]), b_dir, "RAW",
              "an MB-02b seed")
    t.info(sec, "6.5-exposure interval lies below the never-seen interval",
           ", ".join(f"{s}: {'yes' if v else 'no'}" for s, v in below.items()),
           c_dir, "intervals are the stored bootstrap intervals; per-cluster data to redo them is not committed")

    f4, f2 = dose_fits(e4, rel4), dose_fits(e2, rel2)
    put(t, "fit_floor", "floor of the floor-plus-exponential fit, four seeds", f4["floor"], b_dir, "RAW")
    sec, p = P("fit_amp")
    t.row(sec, "1 - floor, four seeds", p, 1 - f4["floor"], b_dir, "RAW")
    sec, p = P("fit_tau")
    t.row(sec, "decay constant of the fit, four seeds", p, f4["tau"], b_dir, "RAW")
    t.info(sec, "the same fit on seeds 2, 3 alone", f"floor {f2['floor']:.2f}, decay constant {f2['tau']:.3f}", c_dir)
    r2 = sorted((f2["hyp"] / f2["floor_sse"], f2["exp"] / f2["floor_sse"]))
    r4 = sorted((f4["hyp"] / f4["floor_sse"], f4["exp"] / f4["floor_sse"]))
    sec, (lo, hi) = P("fit_better")
    t.rng(sec, "squared error of the other two forms over the fit's, seeds 2, 3", lo, hi, r2[0], r2[1], c_dir, "RAW",
          "the original scorer fitted the single exponential and the hyperbola on seeds 2, 3 only")
    t.info(sec, "the same ratios on four seeds", f"{r4[0]:.2f} (hyperbola) and {r4[1]:.2f} (single exponential)", b_dir)
    sec, p = P("sum3_seventy")
    t.row(sec, "rho_doc at the highest dose, % of never-seen, four seeds", p, 100 * rel4[4], b_dir, "RAW",
          f"the note says 'about 70%'; seeds 2, 3 alone give {100 * rel2[4]:.1f}")
    sec, p = P("sum3_exposures")
    t.row(sec, "exposures of the highest dose", p, e2[4], c_dir, "RAW")

    # MB-02 (one seed, one familiar set): the note prints no number from it
    last = load(exp_dir("MB-02") / "out" / "seed0" / "rho_by_snapshot.json")[-1]
    fam, held = (last[p]["arm_D"]["rho"]["all"] for p in ("familiar", "heldout"))
    t.info("§4.2", "MB-02, the first run (no number of it is printed)",
           f"step 5,000: familiar {rho_from_sums(fam):.4f} against never-seen {rho_from_sums(held):.4f}, "
           f"{last['familiar_exposures_mean']:.2f} exposures", exp_dir("MB-02") / "out" / "seed0" / "rho_by_snapshot.json")


# ---------------------------------------------------------------------------------------------
# §4.5 chunk length: MB-08
# ---------------------------------------------------------------------------------------------
def chunk_length(t: Table):
    d = exp_dir("MB-08")
    out = d / "out"
    deff = load(d / "deff_seq_inputs.json")["deff_seq"]
    res = {u: load(out / u / "result.json") for u in UNITS}

    # the frozen within-sequence factors against MB-04's per-checkpoint results
    m4 = exp_dir("MB-04") / "out"
    gap = max(abs(load(m4 / u / "result.json")["windows"][T]["measured"]["deff"] - deff[u][T]) for u in UNITS for T in ("16", "64", "127"))
    t.info("§4.5", "within-sequence factors used by the formula (deff_seq_inputs.json)",
           f"largest difference from MB-04's stored windows[T].measured.deff: {gap:.1e} (the inputs are rounded to 4 places)", m4)

    rows = {}
    for u in UNITS:
        T = res[u]["T"]
        rho127 = rho_from_sums(T["127"]["rho"])
        rp = rho127 * deff[u]["127"] / 127
        r = {"rho_127": rho127, "rho_16": rho_from_sums(T["16"]["rho"])}
        for k in ("16", "64"):
            F = int(k) * rp / deff[u][k]
            r[f"F_{k}"] = F
            r[f"a_{k}"] = rho_from_sums(T[k]["masked"]) / F
            r[f"e_{k}"] = rho_from_sums(T[k]["rho"]) / F
        rows[u] = r
    tr = [rows[u] for u in TRAINED]
    late = [rows[u] for u in LATE]
    span = lambda xs: (min(xs), max(xs))
    src = out

    sec, (lo, hi) = P("a16")
    t.rng(sec, "fixed context, measured over formula at 16 tokens, trained", lo, hi, *span([r["a_16"] for r in tr]), src, "RAW")
    sec, (lo, hi) = P("a64")
    t.rng(sec, "fixed context, measured over formula at 64 tokens, trained", lo, hi, *span([r["a_64"] for r in tr]), src, "RAW")
    sec, p = P("a_in_band")
    t.row(sec, "trained checkpoints with both ratios inside 0.75-1.33", p,
          sum(0.75 <= r["a_16"] <= 1.33 and 0.75 <= r["a_64"] <= 1.33 for r in tr), src, "RAW")
    sec, (lo, hi) = P("rho16_cut")
    t.rng(sec, "16-token cut chunk, measured correlation, trained", lo, hi, *span([r["rho_16"] for r in tr]), src, "RAW")
    sec, (lo, hi) = P("F16")
    t.rng(sec, "16-token formula value, trained", lo, hi, *span([r["F_16"] for r in tr]), src, "RAW")
    sec, (lo, hi) = P("e16")
    t.rng(sec, "excess of cut chunks at 16 tokens, trained", lo, hi, *span([r["e_16"] for r in tr]), src, "RAW")
    sec, (lo, hi) = P("e64")
    t.rng(sec, "excess of cut chunks at 64 tokens, trained", lo, hi, *span([r["e_64"] for r in tr]), src, "RAW")
    sec, vals = P("e16_stages")
    for p, u in zip(vals, STAGES):
        t.row(sec, f"excess at 16 tokens, seed 0, step {u.rsplit('_', 1)[1]}", p, rows[u]["e_16"], src, "RAW")
    sec, (lo, hi) = P("rho16_late")
    t.rng(sec, "16-token cut chunk, step 5,000, three seeds", lo, hi, *span([r["rho_16"] for r in late]), src, "RAW")
    sec, (lo, hi) = P("rho127_late")
    t.rng(sec, "127-token chunk, step 5,000, three seeds", lo, hi, *span([r["rho_127"] for r in late]), src, "RAW")

    cells = [(u, k, e) for u in UNITS for k, e in res[u]["T"].items()]
    sec, p = P("cells")
    t.row(sec, "cells (checkpoints x lengths)", p, len(cells), src, "RAW")
    ok = all(abs(e["measured_X"]["deff"] / 8 - 1) <= 0.05 and abs(e["measured_D"]["deff"] / e["predicted_deff"] - 1) <= 0.05
             and abs(rho_from_sums(e["pseudo"])) < (0.006 if u in STAGES[:3] else 0.003) for u, _, e in cells)
    t.info(sec, "the scorer's three controls hold in every cell", "yes" if ok else "NO", src)
    sec, (lo, hi) = P("copies")
    t.rng(sec, "identical copies read (target 8), all cells", lo, hi, *span([e["measured_X"]["deff"] for _, _, e in cells]), src, "RAW",
          "variance ratios as the run stored them; the per-batch draws are not committed")
    sec, p = P("pseudo")
    t.row(sec, "largest |rho| of random groups, trained checkpoints", p,
          max(abs(rho_from_sums(e["pseudo"])) for u, _, e in cells if u in TRAINED), src, "RAW")
    sec, (lo, hi) = P("sum6_a")
    t.rng(sec, "fixed context, measured over formula, both lengths", lo, hi,
          *span([r[k] for r in tr for k in ("a_16", "a_64")]), src, "RAW")
    sec, (lo, hi) = P("sum6_e")
    t.rng(sec, "cut chunks above the rule at 16 tokens, times", lo, hi, *span([r["e_16"] for r in tr]), src, "RAW")


# ---------------------------------------------------------------------------------------------
# §4.6 generator: MB-07 part A
# ---------------------------------------------------------------------------------------------
GEN_KEYS = ("gpt2", "qwen25_05b", "qwen25_3b", "olmoe", "llama31_8b", "mistral_7b", "gemma3_4b", "gemma3_12b")


def generator(t: Table):
    A = exp_dir("MB-07") / "out" / "a"
    src = A / "meas"
    meas = {k: {c: load(A / "meas" / f"{k}_{c}" / "result.json") for c in LATE} for k in ("norm", "raw")}
    g = {c: meas["norm"][c]["crossed"]["generators"] for c in LATE}
    for c in LATE:  # rho_gen rebuilt from the stored sums
        x = g[c]
        assert abs((x["X_within"] - x["G_mix"]) / x["sigma2"] - x["rho_gen"]) < 1e-12, c
    rho = float(np.mean([g[c]["rho_gen"] for c in LATE]))
    se = float(np.mean([g[c]["rho_gen_se"] for c in LATE]))
    d_meas = float(np.mean([meas["norm"][c]["variance"]["one"]["deff"] for c in LATE]))
    d_pred = float(np.mean([meas["norm"][c]["variance"]["predicted_deff"] for c in LATE]))
    by = dict(zip(GEN_KEYS, np.mean([g[c]["rho_gen_by_source"] for c in LATE], 0)))
    by_raw = dict(zip(GEN_KEYS, np.mean([meas["raw"][c]["crossed"]["generators"]["rho_gen_by_source"] for c in LATE], 0)))
    human = [meas["norm"][c]["crossed"]["human"]["rho"] for c in LATE]

    put(t, "rho_gen", "rho_gen pooled over generators, step 5,000, mean of 3 seeds", rho, src, "RAW")
    sec, (lo, hi) = P("rho_gen_ci")
    t.rng(sec, "rho_gen 95% interval", lo, hi, rho - 1.96 * se, rho + 1.96 * se, src, "RAW",
          "1.96 x the mean of the three stored bootstrap standard errors, as the scorer did")
    t.info(sec, "rho_gen by training seed", ", ".join(f"{g[c]['rho_gen']:.4f}" for c in LATE), src)
    t.info(sec, "predicted ratio as 1 + 63 x pooled rho_gen", f"{1 + 63 * rho:.4f}", src)
    put(t, "deff_meas", "one-generator batch of 64, measured variance ratio", d_meas, src, "RAW",
          "mean of the three stored ratios; the per-batch draws are not committed")
    put(t, "deff_pred", "1 + 63 rho_gen, as stored per checkpoint and averaged", d_pred, src, "RAW")
    lo_k, hi_k = min(by, key=by.get), max(by, key=by.get)
    sec, p = P("gen_min")
    t.row(sec, f"lowest generator ({lo_k})", p, by[lo_k], src, "RAW")
    sec, p = P("gen_max")
    t.row(sec, f"highest generator ({hi_k})", p, by[hi_k], src, "RAW")
    t.info(sec, "the lowest and highest generators are the ones the note names",
           "yes" if (lo_k, hi_k) == ("mistral_7b", "gemma3_4b") else "NO", src)
    sec, (lo, hi) = P("human")
    t.rng(sec, "human text, step 5,000, three seeds", lo, hi, min(human), max(human), src, "RAW")
    t.info(sec, "two-size families, smaller against larger",
           f"qwen25 0.5b {by['qwen25_05b']:.4f} against 3b {by['qwen25_3b']:.4f}; "
           f"gemma3 4b {by['gemma3_4b']:.4f} against 12b {by['gemma3_12b']:.4f}", src)
    put(t, "raw_gpt2", "raw text, gpt2", by_raw["gpt2"], src, "RAW")
    put(t, "raw_gemma12", "raw text, gemma3_12b", by_raw["gemma3_12b"], src, "RAW")
    rho_prompt = float(np.mean([g[c]["rho_prompt"] for c in LATE]))
    put(t, "rho_prompt", "same prompt, two generators' continuations: rho_prompt", rho_prompt, src, "RAW")

    gone = "MB-16 has no folder under experiments/"
    put(t, "mb16_prompt", "same-prompt correlation in a model trained on continuations (MB-16)", None, "", "NOT-HERE", gone)
    sec, (lo, hi) = P("mb16_prompt_ci")
    t.row(sec, f"its 95% interval, {lo}-{hi} (MB-16)", f"{lo}", None, "", "NOT-HERE", gone)
    put(t, "mb16_stem", "with a shared 64-token stem (MB-16)", None, "", "NOT-HERE", gone)

    put(t, "sum7_rho_gen", "rho_gen", rho, src, "RAW")
    sec, p = P("sum7_within")
    t.row(sec, "measured ratio against 1 + 63 rho_gen, % off", p, 100 * abs(d_meas / d_pred - 1), src, "RAW")
    put(t, "sum7_prompt_lo", "two samples of one prompt, low end (MB-07)", rho_prompt, src, "RAW")
    put(t, "sum7_prompt_hi", "two samples of one prompt, high end (MB-16)", None, "", "NOT-HERE", gone)


# ---------------------------------------------------------------------------------------------
# §4.7 model size: MB-13
# ---------------------------------------------------------------------------------------------
M = 8
SIZES = ("70m", "160m", "410m", "1.4b")
STEPS = (1000, 10000, 143000)


def sums13(raw, group):
    gs = ("embed", "blocks") if group == "all" else (group,)
    return (sum(raw[f"doc_within_{g}"] for g in gs), sum(raw[f"doc_g2_{g}"] for g in gs),
            float(sum(raw[f"doc_G_{g}"] for g in gs)))


def rho13(within, g2, G, idx):
    c = within[idx].mean() / (M * (M - 1))
    M2 = g2[idx].sum() / (len(idx) * M)
    return (c - G) / (M2 - G)


def ratio13(num, den, group, seed=13, n_boot=2000):
    """rho(num) / rho(den), with documents resampled once for both (the scorer's seed and draws)."""
    a, b = sums13(num, group), sums13(den, group)
    n = len(a[0])
    assert len(b[0]) == n
    full = np.arange(n)
    draws = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    boots = np.array([rho13(*a, d) / rho13(*b, d) for d in draws])
    return float(rho13(*a, full) / rho13(*b, full)), [float(x) for x in np.percentile(boots, [2.5, 97.5])]


def model_size(t: Table):
    out = exp_dir("MB-13") / "out"
    raw = {(s, st, a): dict(np.load(out / f"{s}_step{st}_{a}" / "raw.npz")) for s in SIZES for st in STEPS for a in ("new", "detok")}
    rho = {k: float(rho13(*sums13(v, "all"), np.arange(len(v["pick"])))) for k, v in raw.items()}
    worst = max(abs(rho[s, st, a] - load(out / f"{s}_step{st}_{a}" / "result.json")["DOC"]["all"]["rho"]) for (s, st, a) in raw)
    t.info("§4.7", "rho_doc rebuilt from per-document sums", f"largest difference from the stored rho over 24 conditions: {worst:.1e}", out)

    sec, tab = P("table5")
    for s in SIZES:
        for p, st in zip(tab[s], STEPS):
            t.row(sec, f"rho_doc, {s}, step {st:,}", p, rho[s, st, "new"], out, "RAW")
    docs = {k: len(v["pick"]) for k, v in raw.items() if k[2] == "new"}
    sec, p = P("pages")
    t.row(sec, "pages measured, 70M and 1.4B at the final step", p, docs["70m", 143000, "new"], out, "RAW")
    assert docs["1.4b", 143000, "new"] == docs["70m", 143000, "new"]
    assert np.array_equal(raw["1.4b", 143000, "new"]["pick"], raw["70m", 143000, "new"]["pick"])
    others = sorted({n for k, n in docs.items() if k not in (("70m", 143000, "new"), ("1.4b", 143000, "new"))})
    t.info(sec, "pages measured in the other ten cells of Table 5", ", ".join(str(n) for n in others) + " (a prefix of the same pages)", out)

    num, den = raw["1.4b", 143000, "new"], raw["70m", 143000, "new"]
    R, ci = ratio13(num, den, "all")
    put(t, "R", "rho_doc 1.4B over 70M, final step", R, out, "RAW")
    sec, (lo, hi) = P("R_ci")
    t.rng(sec, "its 95% interval (paired bootstrap over pages, seed 13)", lo, hi, ci[0], ci[1], out, "RAW")
    put(t, "R_blocks", "the same ratio in the transformer blocks", ratio13(num, den, "blocks")[0], out, "RAW")
    put(t, "R_embed", "the same ratio in the embeddings", ratio13(num, den, "embed")[0], out, "RAW")
    put(t, "R_detok", "the same ratio on detokenised WikiText", ratio13(raw["1.4b", 143000, "detok"], raw["70m", 143000, "detok"], "all")[0], out, "RAW")
    put(t, "rho_big", "rho_doc of the 1.4B model, final step", rho["1.4b", 143000, "new"], out, "RAW")
    final = [rho[s, 143000, "new"] for s in SIZES]
    t.info("§4.7", "order of sizes",
           f"final step lowest: {SIZES[int(np.argmin(final))]}; step 1,000 and 10,000, 70m highest: "
           f"{'yes' if all(rho['70m', st, 'new'] == max(rho[s, st, 'new'] for s in SIZES) for st in (1000, 10000)) else 'no'}; "
           f"final over step 10,000: 70m {rho['70m', 143000, 'new'] / rho['70m', 10000, 'new']:.2f}, "
           f"160m {rho['160m', 143000, 'new'] / rho['160m', 10000, 'new']:.2f}, "
           f"1.4b {rho['1.4b', 143000, 'new'] / rho['1.4b', 10000, 'new']:.2f}", out)
    put(t, "sum8_R", "rho_doc 1.4B over 70M, final step", R, out, "RAW")
    put(t, "sum8_big", "rho_doc, 1.4B, final step", rho["1.4b", 143000, "new"], out, "RAW")
    put(t, "sum8_small", "rho_doc, 70M, final step", rho["70m", 143000, "new"], out, "RAW")


# ---------------------------------------------------------------------------------------------
# §4.11 token pairs: MB-14
# ---------------------------------------------------------------------------------------------
T_TOK = 127
N_T, N_P = 5, 4                      # target classes; position bands
N_CELL = N_T * 2 * N_P * N_P
SIB, STR = 0, 1
RHO_MB08 = {"mb01_seed0_1500": 0.0582, "mb01_seed0_5000": 0.0498, "mb01b_seed1_1500": 0.0617,
            "mb01b_seed1_5000": 0.0525, "mb01b_seed2_1500": 0.0613, "mb01b_seed2_5000": 0.0533}  # frozen in the scorer


def pairs_one(root: Path, n_boot=2000, seed=2):
    """One checkpoint: pool the three measurement seeds' tables, then V, K, rho_doc and their
    bootstrap standard errors over groups (the scorer's seed and draw order)."""
    zs, off, worst = [], 0, 0.0
    for s in (1, 2, 3):
        r = load(root / f"pairs_s{s}" / "result.json")
        assert r["groups_done"] == r["groups"] == 100
        worst = max([worst] + [c["entries"][g] for c in r["checks"] for g in c["entries"]]
                    + [v for c in r["checks"] for g in c["chunks"].values() for v in g.values()])
        z = dict(np.load(root / f"pairs_s{s}" / "tables.npz"))
        z["group"], z["self_group"] = z["group"] + off, z["self_group"] + off
        off = int(z["group"].max()) + 1
        zs.append(z)
    z = {k: np.concatenate([x[k] for x in zs]) for k in zs[0]}
    kind, grp = z["kind"], z["group"]
    n_g = int(grp.max()) + 1
    tcls = np.arange(N_CELL) // (2 * N_P * N_P)
    ntab = np.zeros((n_g, 2))
    C = np.zeros((n_g, 2, N_CELL))
    S = np.zeros((n_g, 2, 2, N_CELL))
    Pm = np.zeros((n_g, 2, 2, N_T))
    PE = np.zeros((n_g, 2, 2, N_T))
    cnt_t = np.stack([z["cnt"][:, tcls == k].sum(1) for k in range(N_T)], axis=1) / T_TOK ** 2
    pexp = z["sums"].sum(2)[:, :, None] * cnt_t[:, None, :]
    for k in (SIB, STR):
        m = kind == k
        np.add.at(ntab[:, k], grp[m], 1)
        np.add.at(C[:, k], grp[m], z["cnt"][m])
        np.add.at(S[:, k], grp[m], z["sums"][m])
        np.add.at(Pm[:, k], grp[m], z["perm"][m])
        np.add.at(PE[:, k], grp[m], pexp[m])
    nself = np.bincount(z["self_group"], minlength=n_g).astype(float)
    SELF = np.zeros((n_g, 2))
    np.add.at(SELF, z["self_group"], z["self_tot"])
    same = tcls >= 1
    sel = [tcls == k for k in range(N_T)]

    def est(w, full=False):
        n = (w[:, None] * ntab).sum(0)
        cnt = np.tensordot(w, C, 1) / n[:, None]
        s = np.tensordot(w, S, 1) / n[:, None, None]
        Dall = (s[SIB] - s[STR]).sum(0)
        tot = Dall.sum()
        M2 = (w[:, None] * SELF).sum() / (w * nself).sum() / T_TOK ** 2
        G = s[STR].sum() / T_TOK ** 2
        num = den = 0.0
        for k in (1, 2, 3):
            n_str = cnt[STR][sel[k]].sum()
            num += (cnt[SIB][sel[k]].sum() - n_str) * s[STR][:, sel[k]].sum() / max(n_str, 1e-300)
            den += Dall[sel[k]].sum()
        r = {"V": Dall[same].sum() / tot, "K": num / den, "rho_doc": tot / T_TOK ** 2 / (M2 - G)}
        if full:
            perm = np.tensordot(w, Pm, 1) / n[:, None, None]
            dperm = (perm[SIB] - perm[STR]).sum(0)
            pe = np.tensordot(w, PE, 1) / n[:, None, None]
            dpe = (pe[SIB] - pe[STR]).sum(0)
            r["V_shuffled"], r["V_shuffled_expected"] = dperm[1:].sum() / dperm.sum(), dpe[1:].sum() / dpe.sum()
            r["stranger_pairs"] = [cnt[STR][sel[k]].sum() * int((kind == STR).sum()) for k in range(N_T)]
        return r

    out = est(np.ones(n_g), full=True)
    rng = np.random.default_rng(seed)
    boots = [est(np.bincount(rng.integers(0, n_g, n_g), minlength=n_g).astype(float)) for _ in range(n_boot)]
    out["se_K"] = float(np.std([b["K"] for b in boots], ddof=1))
    out["se_V"] = float(np.std([b["V"] for b in boots], ddof=1))
    out["worst_check"] = worst
    return out


def token_pairs(t: Table):
    out = exp_dir("MB-14") / "out"
    rows = {u: pairs_one(out / u) for u in UNITS}
    stored = load(out / "summary.json")["rows"]
    gap = max(abs(rows[u][k] - stored[u][k]) for u in UNITS for k in ("V", "K", "se_V", "se_K", "rho_doc"))
    t.info("§4.11", "V, K, rho_doc and both standard errors rebuilt from tables.npz",
           f"largest difference from the scorer's summary.json over 9 checkpoints: {gap:.1e}", out)
    tr = [rows[u] for u in TRAINED]
    span = lambda xs: (min(xs), max(xs))

    sec, p = P("ckpts")
    t.row(sec, "checkpoints scored", p, len(rows), out, "RAW")
    sec, (lo, hi) = P("K")
    t.rng(sec, "K, six trained checkpoints", lo, hi, *span([r["K"] for r in tr]), out, "RAW")
    sec, (lo, hi) = P("K_se")
    t.rng(sec, "bootstrap SE of K, six trained checkpoints (seed 2, 2,000 draws)", lo, hi, *span([r["se_K"] for r in tr]), out, "RAW")
    sec, p = P("K_below")
    t.row(sec, "trained checkpoints with K at or below 0.45", p, sum(r["K"] <= 0.45 for r in tr), out, "RAW")
    sec, (lo, hi) = P("K_early")
    t.rng(sec, "K at steps 0 and 100", lo, hi, *span([rows[u]["K"] for u in STAGES[:2]]), out, "RAW")
    t.info(sec, "K at step 500 (not printed)", f"{rows['mb01_seed0_500']['K']:.3f}", out)
    t.info(sec, "1 - K, six trained checkpoints (the note: 'roughly 70%')",
           f"{100 * (1 - max(r['K'] for r in tr)):.1f}% to {100 * (1 - min(r['K'] for r in tr)):.1f}%", out)
    sec, vals = P("V_5000")
    for p, u in zip(vals, LATE):
        t.row(sec, f"V, {u}", p, rows[u]["V"], out, "RAW")
    put(t, "V_5000_mean", "mean V at step 5,000", float(np.mean([rows[u]["V"] for u in LATE])), out, "RAW")
    sec, vals = P("V_1500")
    for p, u in zip(vals, MID):
        t.row(sec, f"V, {u}", p, rows[u]["V"], out, "RAW")
    sec, p = P("V_pull")
    t.row(sec, "trained checkpoints with V at or above 1.05", p, sum(r["V"] >= 1.05 for r in tr), out, "RAW")
    pre = [max(r["worst_check"] for r in rows.values()) < 1e-4,
           all(abs(rows[u]["rho_doc"] / RHO_MB08[u] - 1) <= 0.15 for u in TRAINED),
           all(abs(r["V_shuffled"] - r["V_shuffled_expected"]) <= 0.01 for r in tr),
           all(min(r["stranger_pairs"][1:4]) >= 300 for r in tr)]
    sec, p = P("pre")
    t.row(sec, "preconditions that pass, of 4", p, sum(pre), out, "RAW",
          "exactness uses the differences the run stored; the other three are rebuilt from the tables")
    sec, (lo, hi) = P("sum2_K")
    t.rng(sec, "K, six trained checkpoints", lo, hi, *span([r["K"] for r in tr]), out, "RAW")
    put(t, "sum2_V", "mean V at step 5,000", float(np.mean([rows[u]["V"] for u in LATE])), out, "RAW")


def build() -> Table:
    t = Table("What moves rho_doc: familiarity (4.2), chunk length (4.5), generator (4.6), model size (4.7), token pairs (4.11)")
    familiarity(t)
    chunk_length(t)
    generator(t)
    model_size(t)
    token_pairs(t)
    return t


if __name__ == "__main__":
    main(build)
