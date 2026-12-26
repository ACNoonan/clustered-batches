"""MB-26 scorer, run on the laptop after the predictions are recorded.

    python score26.py --runs RUNS/t [--out out]       reads stale.py's block statistics, pools step orders, labels the gate
    python score26.py --selftest

A reading's block statistics (W, Q, K per block of 8 mixed groups) are sums, and the held groups are the same in
every step-order seed, so seeds pool by averaging W, Q and K block by block; the bootstrap then resamples blocks of
prompts once for all seeds. rho = (c − Gx)/(M² − Gx), DEFF = 1 + (G − 1)·rho (analyze.rho_of). The uncentred shared
share is s = c/M² for the unweighted raw gradient, with Gx/M² the part strangers share too.

Primary (CARD §3): gradient `clip`, weighting `u_std_tok`, arm stale, t = 16, lr 1e-6, pooled; FREE if the 95%
interval lies inside [0.9, 1.1], EFFECT if wholly outside, else UNRESOLVED.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-10-24-MB-21-rollout-placement"))
import analyze as an  # noqa: E402

KINDS, WEIGHTS, BLOCK, G = ("raw", "clip", "is"), ("g", "u_std", "u_mean", "u_std_tok", "u_mean_tok"), 8, 8
BAND = (0.9, 1.1)
PRIMARY = ("1e-06", "stale", 16, "clip", "u_std_tok")


def pooled(zs, key):
    W = np.mean([z[f"{key}.W"] for z in zs], 0)
    return {"G": G, "n": np.full(len(W), BLOCK), "W": W, "Q": np.mean([z[f"{key}.Q"] for z in zs], 0),
            "K": np.mean([z[f"{key}.K"] for z in zs], 0)}


def ci(st, n_boot, seed):
    r = an.rho_of(st)
    rng, nb, boot = np.random.default_rng(seed), len(st["n"]), []
    while len(boot) < n_boot:
        pick = rng.integers(0, nb, nb)
        if len(set(pick.tolist())) > 1:
            boot.append(an.rho_of(st, pick))
    lo, hi = np.percentile([b["deff"] for b in boot], [2.5, 97.5])
    r.update(deff_ci95=[float(lo), float(hi)], rho_se=float(np.std([b["rho"] for b in boot], ddof=1)),
             s=r["c"] / r["M2"], s_strangers=r["Gx"] / r["M2"])
    return r


def label(lo, hi):
    if BAND[0] <= lo and hi <= BAND[1]:
        return "FREE"
    if hi < BAND[0] or lo > BAND[1]:
        return "EFFECT"
    return "UNRESOLVED"


def score(runs, n_boot=2000):
    cells = defaultdict(list)
    for f in sorted(Path(runs).glob("lr*_t*.npz")):
        z = np.load(f)
        cells[(f"{float(z['lr']):.0e}", f.stem.split("_")[2], int(z["t"]))].append((int(z["seed"]), z))
    rows = []
    for (lr, arm, t), zs in sorted(cells.items()):
        seeds = [s for s, _ in zs]
        zz = [z for _, z in zs]
        kl = [float(z["drift.kl"].mean()) for z in zz]
        rm = np.concatenate([z["drift.ratio_mean"] for z in zz])
        base = {"lr": lr, "arm": arm, "t": t, "seeds": seeds, "groups": int(zz[0]["rewards"].shape[0]),
                "kl_per_rollout": float(np.mean(kl)), "kl_per_token": float(np.mean([z["drift.kl"].sum() / z["drift.len"].sum() for z in zz])),
                "clipped": float(np.mean([z["drift.clipped"].mean() for z in zz])),
                "ratio_mean": float(rm.mean()), "ratio_se": float(rm.std(ddof=1) / np.sqrt(len(rm) / len(zz)))}
        for k in KINDS:
            for w in WEIGHTS:
                r = ci(pooled(zz, f"{k}.{w}.real"), n_boot, 1)
                per = [an.rho_of(pooled([z], f"{k}.{w}.real"))["deff"] for z in zz]
                sh = ci(pooled(zz, f"{k}.{w}.shuf"), 300, 1)
                rows.append({**base, "kind": k, "w": w, "deff": r["deff"], "deff_ci95": r["deff_ci95"], "rho": r["rho"],
                             "s": r["s"], "s_strangers": r["s_strangers"], "deff_by_seed": per,
                             "shuffled": sh["rho"], "shuffled_se": sh["rho_se"],
                             "copies": an.rho_of(pooled(zz, f"{k}.{w}.copy"))["rho"]})
    return rows


def preconditions(rows, runs, prim):
    """CARD §3's checks 1, 2, 3 and 5 on the pulled readings (4 and 6 are stale.py's selftest, run in the job).
    Many readings are tested at 3 standard errors, so chance failures are expected: a family passes if no more than
    5% of its tests exceed 3 se, none exceeds 5 se, and the primary reading's own test is within 3 se."""
    def family(zs, own):
        zs = np.abs(np.array(zs))
        return bool((zs > 3).mean() <= 0.05 and (zs > 5).sum() == 0 and all(abs(x) < 3 for x in own))
    t0 = json.loads((Path(runs) / "t0_check.json").read_text())
    cells = {(r["lr"], r["arm"], r["t"]): r for r in rows}
    zr = [(c["ratio_mean"] - 1) / c["ratio_se"] for c in cells.values()]
    zs = [(r["shuffled"] / r["shuffled_se"], r is prim or (prim and (r["lr"], r["arm"], r["t"], r["kind"]) == (prim["lr"], prim["arm"], prim["t"], prim["kind"])))
          for r in rows if r["w"] != "g"]
    kl = {}
    for (lr, arm, t), c in cells.items():
        if arm == "stale":
            kl.setdefault(lr, {})[t] = c["kl_per_rollout"]
    grows = all(v[max(v)] > v[min(v)] > 0 for v in kl.values()) and (len(kl) < 2 or kl[max(kl, key=float)][16] > kl[min(kl, key=float)][16])
    return {"1 step 0 reproduces MB-21": {"passed": bool(t0["passed"]), "observed": {k: t0[k] for k in ("cos_min", "logprob_max_err", "deff_bf16", "deff_mb21_same_groups", "deff_float32", "cos_bf16_float32_median")},
                                          "would_fail_if": "tokenisation, template, weights or row mapping differ from MB-21's run: cosines near 0"},
            "2 ratios average to 1": {"passed": family(zr, [(prim["ratio_mean"] - 1) / prim["ratio_se"]] if prim else []), "observed": {"max_abs_z": float(np.max(np.abs(zr))), "n": len(zr)},
                                      "would_fail_if": "the two log-probabilities come from different positions or stacks"},
            "3 shuffled groups read 0": {"passed": family([z for z, _ in zs], [z for z, own in zs if own]), "observed": {"max_abs_z": float(np.max(np.abs([z for z, _ in zs]))), "over_3se": int(sum(abs(z) > 3 for z, _ in zs)), "n": len(zs)},
                                         "would_fail_if": "advantages leak across rebuilt groups"},
            "5 drift grows": {"passed": bool(grows), "observed": {lr: {str(t): round(x, 5) for t, x in sorted(v.items())} for lr, v in kl.items()},
                              "would_fail_if": "a reading was taken on the wrong weights"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--runs")
    ap.add_argument("--out", default=str(HERE / "out"))
    cfg = ap.parse_args()
    if cfg.selftest:
        return selftest()
    rows = score(cfg.runs)
    key = lambda r: (f"{float(r['lr']):.0e}", r["arm"], r["t"], r["kind"], r["w"])  # noqa: E731
    prim = [r for r in rows if key(r) == (f"{float(PRIMARY[0]):.0e}",) + PRIMARY[1:]]
    out = Path(cfg.out)
    out.mkdir(exist_ok=True)
    pre = preconditions(rows, cfg.runs, prim[0] if prim else None)
    for k, v in pre.items():
        print(json.dumps({"MB26-PRE": k, **v}))
    ok = all(v["passed"] for v in pre.values())
    res = {"rows": rows, "primary": prim[0] if prim else None, "preconditions": pre,
           "label": "VOID: primary reading incomplete" if not (prim and len(prim[0]["seeds"]) == 3)
           else "VOID: precondition failed" if not ok else label(*prim[0]["deff_ci95"])}
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    for r in rows:
        if r["w"] in ("u_std_tok", "u_std") or (r["w"] == "g" and r["kind"] == "raw"):
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v] if k in ("deff_ci95", "deff_by_seed") else v)
                              for k, v in r.items() if k in ("lr", "arm", "t", "kind", "w", "deff", "deff_ci95", "s", "s_strangers", "deff_by_seed", "kl_per_rollout", "clipped")}))
    print("MB26-LABEL", res["label"], json.dumps(res["primary"] and {k: res["primary"][k] for k in ("deff", "deff_ci95", "kl_per_rollout")}))


def selftest():
    """Three 'seeds' of synthetic readings on the same prompts with a planted shared share: the pooled DEFF must
    read 1 − s, its interval must cover it, and pooling must equal the mean of the three c, M² and Gx."""
    sys.path.insert(0, str(HERE))
    import stale
    rng = np.random.default_rng(3)
    P, d, sh = 96, 300, 0.25
    r = rng.integers(0, 2, (P, G)).astype(float)
    r[:, 0], r[:, 1] = 0, 1
    L = np.full((P, G), 200.0)
    per = rng.normal(0, np.sqrt(sh / d), (P, 1, d))
    zs = []
    for _ in range(3):
        X = (per + rng.normal(0, np.sqrt((1 - sh) / d), (P, G, d))).reshape(P * G, d)
        zs.append({f"clip.{k}": v for k, v in stale.stats_from_gram(X @ X.T, r, L).items()})
    got = ci(pooled(zs, "clip.u_std_tok.real"), 300, 1)
    one = [an.rho_of(pooled([z], "clip.u_std_tok.real")) for z in zs]
    assert abs(got["c"] - np.mean([o["c"] for o in one])) < 1e-9 * abs(got["c"]) + 1e-12
    s_g = ci(pooled(zs, "clip.g.real"), 50, 1)["s"]          # the share realised in this draw, read without advantages
    assert abs(s_g - sh) < 0.03 and abs(got["deff"] - (1 - s_g)) < 0.01, (got, s_g)
    assert got["deff_ci95"][0] < got["deff"] < got["deff_ci95"][1]
    assert label(*got["deff_ci95"]) == "EFFECT" and label(0.95, 1.05) == "FREE" and label(0.85, 0.95) == "UNRESOLVED"
    print(f"MB26-SCORE-SELFTEST-OK planted share {sh}: pooled DEFF {got['deff']:.3f} {[round(x, 3) for x in got['deff_ci95']]}")


if __name__ == "__main__":
    main()
