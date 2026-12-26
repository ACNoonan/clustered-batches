"""MB-36 scorer. Frozen at lock, before any run exists.

    python score36.py --runs <mb-athena-mb36 outputs> --old <mb-athena-mb33 outputs>
    python score36.py --selftest
    python score36.py --sim --old <mb-athena-mb33 outputs>      label rates, priced on MB-33's saved cluster sums

Primary: R = rho of the transformer blocks in the adamp frame over their raw rho, held-out articles, m = 8. One
reading per (checkpoint, draw of articles); 8 checkpoints x 4 disjoint draws. Pooled on the log scale. A draw is the
same articles at every checkpoint, so the four draw means (each over the 8 checkpoints) are the independent readings:
the interval is mean +- t(3) * sd(draw means) / 2, over draws of articles given these 8 trained models.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
UNITS = [("16m", f"16m_s{s}", st) for s in range(3) for st in (1500, 5000)] + [("124m", "124m_s0", st) for st in (1500, 6000)]
DRAWS = ("s0", "s1", "s2", "s3")
T3 = 3.182
LOW, HIGH, SAME, SD_BAR = 0.70, 0.95, (0.95, 1.05), 0.10
SAME_EACH = (0.90, 1.10)     # every checkpoint for SAME
REFEREE = {("16m", 1500): 45.6, ("16m", 5000): 49.1, ("124m", 1500): 46.3, ("124m", 6000): 50.3}   # MB-06, MB-29: 8 x 8 behavioural batch size
FRAMES = ("adamp", "adampB", "adam", "guha")


def pooled(L):
    """L: checkpoints x draws of log ratios (nan where a rho was not positive)."""
    L = np.asarray(L, float)
    if np.isnan(L).any():
        return {"ratio": None, "ci95": None, "sd_log_between_draws": None, "non_positive_readings": int(np.isnan(L).sum()),
                "per_checkpoint": [None if np.isnan(r).any() else float(np.exp(r.mean())) for r in L]}
    sd_c = L.std(axis=1, ddof=1)                         # between draws, per checkpoint
    d = L.mean(axis=0)                                   # one mean per draw of articles
    mean, se = L.mean(), d.std(ddof=1) / np.sqrt(len(d))
    return {"ratio": float(np.exp(mean)), "ci95": [float(np.exp(mean - T3 * se)), float(np.exp(mean + T3 * se))],
            "sd_log_between_draws": float(sd_c.max()), "sd_log_between_draws_per_checkpoint": [float(x) for x in sd_c],
            "sd_log_of_draw_means": float(d.std(ddof=1)), "per_draw": [float(np.exp(x)) for x in d],
            "non_positive_readings": 0, "per_checkpoint": [float(np.exp(r.mean())) for r in L]}


def label(p):
    if p["ratio"] is None or p["sd_log_between_draws"] > SD_BAR:
        return "UNSTABLE"
    lo, hi = p["ci95"]
    if LOW < lo and hi < HIGH and all(LOW < r < HIGH for r in p["per_checkpoint"]):
        return "LOWERS"
    each = p["per_checkpoint"]
    if SAME[0] <= lo and hi <= SAME[1] and all(SAME_EACH[0] < r < SAME_EACH[1] for r in each):
        return "SAME"
    if lo > SAME[1] and all(r > 1 for r in each):
        return "RAISES"
    if hi <= LOW and all(r < HIGH for r in each):
        return "LOWERS-MORE"
    return "UNRESOLVED"


def stable(p):
    return "UNSTABLE" if p["ratio"] is None or p["sd_log_between_draws"] > SD_BAR else "STABLE"


def logratio(a, b):
    return float(np.log(a / b)) if a > 0 and b > 0 else float("nan")


def rho_of(w, g2, G, idx, m):
    c = w[idx].mean() / (m * (m - 1))
    M2 = g2[idx].sum() / (len(idx) * m)
    return (c - G) / (M2 - G)


def sim(old, n=2000, n_new=180):
    """Four draws of 180 clusters resampled from MB-33's 128 (blocks, m = 8, its adam frame against raw). A draw uses
    the same cluster indices at every checkpoint, as the real draws use the same articles, so a draw's error is shared
    across checkpoints. Recentred so the mean ratio over checkpoints is the planted one; checkpoint-to-checkpoint
    differences are kept as measured. `noise` multiplies each draw's deviation from its checkpoint mean."""
    rng = np.random.default_rng(36)
    z = [np.load(Path(old) / f"meas_{n_}_{st}" / "clusters.npz") for _, n_, st in UNITS]
    arr = [{f: (c[f"8/heldout/{f}/blocks/within"], c[f"8/heldout/{f}/blocks/g2"], float(c[f"8/heldout/{f}/blocks/G"])) for f in ("raw", "adam")} for c in z]
    base = np.array([logratio(rho_of(*a["adam"], np.arange(128), 8), rho_of(*a["raw"], np.arange(128), 8)) for a in arr])
    draws = np.empty((n, 8, 4))
    for i in range(n):
        for j in range(4):
            idx = rng.integers(0, 128, n_new)
            for c, a in enumerate(arr):
                draws[i, c, j] = logratio(rho_of(*a["adam"], idx, 8), rho_of(*a["raw"], idx, 8))
    L0 = draws - draws.mean(axis=(0, 2), keepdims=True)
    inside = np.mean([(lambda p: p["ci95"][0] <= 1 <= p["ci95"][1])(pooled(x)) for x in L0])
    print(f"MB-33 blocks ratios per checkpoint {np.round(np.exp(base), 3).tolist()}; sd of a draw's log ratio {draws.std(axis=0).mean():.4f}; "
          f"sd of a draw mean over checkpoints {draws.mean(axis=1).std():.4f}; the interval covers the truth in {inside:.3f} of worlds")
    for truth in (0.83, 0.90, 0.93, 0.95, 0.97, 1.00, 1.04, 1.10):
        for noise in (1, 3, 6):
            dev = (draws - draws.mean(axis=(0, 2), keepdims=True)) * noise
            L = dev + (base - base.mean())[None, :, None] + np.log(truth)
            labs = [label(pooled(x)) for x in L]
            print(f"truth {truth:.2f} noise x{noise}: " + ", ".join(f"{k} {labs.count(k) / n:.3f}" for k in sorted(set(labs))))


def selftest():
    rng = np.random.default_rng(0)
    mk = lambda mu, sd: np.log(mu) + rng.normal(0, sd, (8, 4))
    assert label(pooled(mk(0.83, 0.02))) == "LOWERS" and label(pooled(mk(1.0, 0.02))) == "SAME"
    assert label(pooled(mk(1.2, 0.02))) == "RAISES" and label(pooled(mk(0.5, 0.02))) == "LOWERS-MORE"
    assert label(pooled(mk(0.83, 0.5))) == "UNSTABLE" and label(pooled(mk(0.95, 0.02))) == "UNRESOLVED"
    L = mk(0.83, 0.01)
    L[3] += np.log(1.2)                      # one checkpoint out of the band: not LOWERS even with a tight pooled interval
    assert label(pooled(L)) == "UNRESOLVED", pooled(L)
    L = mk(1.0, 0.005)
    L[:4] += np.log(1.12)
    L[4:] += np.log(0.89)                    # half the checkpoints up, half down: the mean is 1 and it is not SAME
    assert label(pooled(L)) == "UNRESOLVED", pooled(L)
    L = mk(0.83, 0.01)
    L[2] = np.log(0.83) + np.array([0.3, -0.3, 0.2, -0.2])     # one unstable checkpoint is UNSTABLE, however quiet the rest
    assert label(pooled(L)) == "UNSTABLE", pooled(L)
    shared = np.log(0.83) + np.repeat(rng.normal(0, 0.05, (1, 4)), 8, axis=0)      # a draw's error shared by all checkpoints
    p = pooled(shared)
    assert np.log(p["ci95"][1] / p["ci95"][0]) > 0.10, p    # the interval sees it; s_w / sqrt(32) would give a log width of 0.035
    L = mk(0.83, 0.02)
    L[0, 0] = np.nan
    assert label(pooled(L)) == "UNSTABLE" and stable(pooled(L)) == "UNSTABLE" and stable(pooled(mk(2.0, 0.03))) == "STABLE"
    p = pooled(np.log(0.8) * np.ones((8, 4)) + rng.normal(0, 0.03, (8, 4)))
    assert 0.78 < p["ratio"] < 0.82 and 0.02 < p["sd_log_between_draws"] < 0.08 and p["ci95"][0] < p["ratio"] < p["ci95"][1]
    w, g2 = np.full(10, 8 * 7 * 0.3), np.full(10, 8.0)
    assert abs(rho_of(w, g2, 0.0, np.arange(10), 8) - 0.3) < 1e-12
    print("SCORE36-SELFTEST-OK every label at a planted value; one checkpoint out of the band blocks LOWERS; a non-positive reading is UNSTABLE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs")
    ap.add_argument("--old")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--sim", action="store_true")
    cfg = ap.parse_args()
    if cfg.selftest:
        return selftest()
    if cfg.sim:
        return sim(cfg.old)
    R, OLD = Path(cfg.runs), Path(cfg.old)
    J = lambda name, st, f: json.loads((R / f"m36_{name}_{st}" / f"{f}.json").read_text())
    rho = lambda name, st, s, m, frame, part: J(name, st, s)["m"][str(m)]["frames"][frame][part]["rho"]

    def cell(frame, part, m):
        L = [[logratio(rho(n, st, s, m, frame, part), rho(n, st, s, m, "raw", part)) for s in DRAWS] for _, n, st in UNITS]
        return pooled(L)
    cells = {f"{frame}/{part}/m{m}": cell(frame, part, m) for frame in FRAMES for part in ("blocks", "embed", "all") for m in (8, 16)}
    primary, emb = cells["adamp/blocks/m8"], cells["adamp/embed/m8"]
    lab, emb_lab = label(primary), stable(emb)
    primary = {**primary, "label": lab, "checkpoints": [f"{n}@{st}" for _, n, st in UNITS]}
    embedding = {**emb, "label": emb_lab}
    pre = {}
    # 0 the replayed clusters are MB-33's: raw rho on them equals MB-33's stored value
    d = {}
    for _, n, st in UNITS:
        o = json.loads((OLD / f"meas_{n}_{st}" / "result.json").read_text())["m"]
        for m in ("8", "16"):
            for f, part in (("raw", "all"), ("raw", "blocks"), ("adam", "blocks")):
                a, b = J(n, st, "old")["m"][m]["frames"][f][part]["rho"], o[m]["heldout"]["frames"][f][part]["rho"]
                d[f"{n}@{st}/m{m}/{f}/{part}"] = abs(a / b - 1)
    pre["0 the saved models are MB-33's and its held-out clusters are found again"] = {
        "passed": bool(max(d.values()) <= 1e-3), "observed": {"max_relative_difference": max(d.values()), "readings": len(d)},
        "would_fail_if": "a checkpoint, the saved moments or the data changed on athena, or the replay of MB-33's random stream is off by one "
                         "draw (then the m = 16 clusters differ and the excluded articles are the wrong ones): rho on the replayed clusters "
                         "(raw whole vector, raw blocks, and blocks in MB-33's adam frame) moves from MB-33's stored value by more than 0.1%"}
    # 1 ones equals raw
    worst = max(abs(rho(n, st, s, m, "ones", p) - rho(n, st, s, m, "raw", p)) for _, n, st in UNITS for s in ("old", *DRAWS) for m in (8, 16) for p in ("all", "blocks", "embed"))
    pre["1 a frame of ones reproduces the raw number, by part"] = {
        "passed": bool(worst <= 1e-6), "observed": {"max_abs_difference": worst},
        "would_fail_if": "the scaling path or the split into parts computes something other than the raw estimator when P = 1"}
    # 2 controls
    zs, cps = [], []
    for _, n, st in UNITS:
        c = J(n, st, "ctrl")
        for f in ("raw", "adam", "guha", "adamp"):
            for p in ("all", "blocks"):
                a = c["pseudo"]["frames"][f][p]
                zs.append(abs(a["rho"]) / a["se"])
                cps.append(abs(c["copies"]["frames"][f][p]["rho"] - 1))
    pre["2 controls read 0 and 1 in every frame, for the whole vector and the blocks"] = {
        "passed": bool(max(zs) <= 4 and max(cps) <= 1e-4), "observed": {"max_random_groups_z": round(max(zs), 2), "max_copies_error": max(cps), "readings": len(zs)},
        "would_fail_if": "scaling or the split into parts breaks the estimator's centring (64 random groups read more than 4 of their own "
                         "standard errors from 0; false void about 0.4% over 64 readings) or its normalisation (copies read away from 1)"}
    # 3 the advanced frame does not depend on the batch
    a, b = np.array(cells["adamp/blocks/m8"]["per_checkpoint"], float), np.array(cells["adampB/blocks/m8"]["per_checkpoint"], float)
    gap = float(np.nanmax(np.abs(a - b))) if not (np.isnan(a).all() or np.isnan(b).all()) else float("inf")
    pre["3 the advanced second moment gives one blocks ratio whichever batch advances it"] = {
        "passed": bool(gap <= 0.02), "observed": {"max_abs_difference_between_batches": gap},
        "would_fail_if": "one batch of 64 moves the blocks' second moment enough to change the answer, so 'the frame after the step' is "
                         "not one frame: the two batches' blocks ratios differ by more than 0.02 at some checkpoint"}
    # 4 the draws are what the card says
    arts = {s: [set(J(n, st, s)["articles"]["8"]) for _, n, st in UNITS] for s in ("old", *DRAWS)}
    same = all(x == v[0] for v in arts.values() for x in v)
    new = [arts[s][0] for s in DRAWS]
    disjoint = len(set().union(*new)) == sum(len(x) for x in new) == 720 and not (set().union(*new) & (arts["old"][0] | set(J(*UNITS[0][1:], "old")["articles"]["16"])))
    pre["4 four disjoint draws of 180 held-out articles, none measured by MB-33, the same at every checkpoint"] = {
        "passed": bool(same and disjoint), "observed": {"same_at_every_checkpoint": bool(same), "disjoint_and_unused": bool(disjoint), "articles": sum(len(x) for x in new)},
        "would_fail_if": "a draw is short, two draws share an article, a draw holds an article of MB-33's held-out sets, or a checkpoint was measured on other articles"}

    referee = {}
    for size, steps in (("16m", (1500, 5000)), ("124m", (1500, 6000))):
        names = sorted({n for sz, n, _ in UNITS if sz == size})
        for st in steps:
            r = lambda frame, part: float(np.mean([rho(n, st, s, 8, frame, part) for n in names for s in DRAWS]))
            pred = lambda x: 64 / (1 + 7 * x)
            referee[f"{size}@{st}"] = {"behavioural": REFEREE[(size, st)], "raw_all": pred(r("raw", "all")), "raw_blocks": pred(r("raw", "blocks")),
                                       "adamp_blocks": pred(r("adamp", "blocks")), "adamp_all": pred(r("adamp", "all")), "guha_all": pred(r("guha", "all")),
                                       "rho": {f"{f}_{p}": r(f, p) for f in ("raw", "adamp", "adam", "guha") for p in ("all", "blocks", "embed")}}
    adamp_vs_adam = {f"{n}@{st}": float(np.mean([rho(n, st, s, 8, "adamp", "blocks") / rho(n, st, s, 8, "adam", "blocks") for s in DRAWS])) for _, n, st in UNITS}
    per_checkpoint = {f"{n}@{st}": {s: {f"{f}_{p}": rho(n, st, s, 8, f, p) for f in ("raw", "adamp", "adam") for p in ("blocks", "embed", "all")} for s in ("old", *DRAWS)} for _, n, st in UNITS}
    lowv = {f"{n}@{st}": J(n, st, "s0")["m"]["8"]["low_v_share_of_M2"] for _, n, st in UNITS}
    void = not all(p["passed"] for p in pre.values())
    out = {"label": "VOID" if void else lab, "label_if_valid": lab, "primary": primary, "embedding": embedding, "cells": cells,
           "referee": referee, "adamp_over_adam_blocks": adamp_vs_adam, "per_checkpoint": per_checkpoint, "low_v_share_of_M2": lowv, "preconditions": pre}
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out/summary.json").write_text(json.dumps(out, indent=2))
    sys.path.insert(0, str(Path("verdict-harness")))
    from verdict import Precondition, emit_verdict, write_s4
    f3 = lambda x: "not positive" if x is None else f"{x:.3f}"
    line = (f"blocks rho after AdamW scaling (second moment advanced one update) over raw, held-out, m = 8, 8 checkpoints x 4 draws: "
            f"{f3(primary['ratio'])}" + (f" ({primary['ci95'][0]:.3f} to {primary['ci95'][1]:.3f})" if primary["ci95"] else "") + f": {lab}; embedding table {emb_lab}")
    result = emit_verdict(
        "MB-36 — does AdamW's scaling lower the same-document correlation in the transformer blocks by 10 to 20%?",
        evidence=[{"primary": primary}, {"embedding": embedding}, {"referee": referee}, {k: v for k, v in cells.items() if k.endswith("blocks/m8") or k.endswith("blocks/m16")}],
        components={"blocks, m = 8": lab, "embedding table, m = 8": emb_lab},
        rules=[(True, line)],
        preconditions={k: Precondition(v["passed"], v["would_fail_if"], json.dumps(v["observed"])) for k, v in pre.items()},
        prereg=str(HERE / "CARD.md"))
    write_s4(result, HERE / "verdict.json", id="MB-36", status="void" if result.inconclusive else ("null-result" if lab in ("UNRESOLVED", "UNSTABLE") else "confirmed"),
             confidence="pre-registered-confirmatory", insight=line)
    print("MB36-SCORED", out["label"], emb_lab, json.dumps(primary))


if __name__ == "__main__":
    main()
