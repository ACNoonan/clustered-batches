"""MB-27 scorer, run on the laptop after the predictions are recorded.

    python score27.py --runs RUNS/t [--out out]     reads opd.py's block statistics and checks, labels the gate
    python score27.py --selftest

rho = (c − Gx)/(M² − Gx) and DEFF = 1 + (G − 1)·rho (analyze.rho_of): c is the mean inner product of two samples
of one prompt, Gx that of two samples of different prompts, M² a sample's own squared norm. 8 samples of a prompt
are worth 8/DEFF independent prompts. Bootstrap over blocks of 8 prompts.

Primary (CARD §3): the score-function gradient, token sum, G = 8; FREE if the 95% interval of DEFF lies inside
[0.9, 1.1], EFFECT if wholly outside, else UNRESOLVED.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-10-24-MB-21-rollout-placement"))
import analyze as an  # noqa: E402

KINDS, NORMS, BLOCK, G = ("raw", "sf", "an"), ("mean", "sum"), 8, 8
BAND = (0.9, 1.1)
PRIMARY = ("sf", "sum")


def st_of(z, key):
    W = z[f"{key}.W"]
    return {"G": G, "n": np.full(len(W), BLOCK), "W": W, "Q": z[f"{key}.Q"], "K": z[f"{key}.K"]}


def ci(st, n_boot, seed):
    r = an.rho_of(st)
    rng, nb, boot = np.random.default_rng(seed), len(st["n"]), []
    while len(boot) < n_boot:
        pick = rng.integers(0, nb, nb)
        if len(set(pick.tolist())) > 1:
            boot.append(an.rho_of(st, pick))
    lo, hi = np.percentile([b["deff"] for b in boot], [2.5, 97.5])
    rl, rh = np.percentile([b["rho"] for b in boot], [2.5, 97.5])
    return {"rho": float(r["rho"]), "rho_ci95": [float(rl), float(rh)], "rho_se": float(np.std([b["rho"] for b in boot], ddof=1)),
            "deff": float(r["deff"]), "deff_ci95": [float(lo), float(hi)], "worth_of_8": float(G / r["deff"]),
            "s": float(r["c"] / r["M2"]), "s_strangers": float(r["Gx"] / r["M2"]), "c": float(r["c"]), "M2": float(r["M2"]), "Gx": float(r["Gx"])}


def label(lo, hi):
    if BAND[0] <= lo and hi <= BAND[1]:
        return "FREE"
    if hi < BAND[0] or lo > BAND[1]:
        return "EFFECT"
    return "UNRESOLVED"


def preconditions(chk):
    r, t, k, d = chk["1_raw"], chk["3_teacher"], chk["4_kl"], chk["5_identity"]
    sh = [(c[n]["shuffled"] / c[n]["shuffled_se"], kind == PRIMARY[0] and n == PRIMARY[1], c[n]["copies"])
          for kind, c in chk["2_controls"].items() for n in NORMS]
    rel = abs(k["kl_sampled_per_token"] / k["kl_analytic_per_token"] - 1)
    near = lambda z, ratio: abs(z) < 3 or abs(ratio - 1) < 0.10  # noqa: E731
    return {
        "1 raw score reproduces MB-21": {
            "passed": bool(r["cos_median"] > 0.99 and r["cos_min"] > 0.9 and r["logprob_max_err"] < 0.05
                           and (abs(r["rho"]) < 3 * r["rho_se"] or abs(r["rho"]) < 0.002)),
            "observed": r, "would_fail_if": "tokenisation, template, weights or row mapping differ from MB-21's run: cosines near 0, or a raw rho away from 0"},
        "2 shuffled groups read 0, copies read 1": {
            "passed": bool(all(abs(z) < 4 for z, _, _ in sh) and all(abs(z) < 3 for z, own, _ in sh if own) and all(abs(c - 1) < 1e-6 for _, _, c in sh)),
            "observed": {"max_abs_z": float(max(abs(z) for z, _, _ in sh)), "n": len(sh)},
            "would_fail_if": "the estimator reads a prompt-level share where rows were shuffled across prompts (nothing sums to zero here, so this has teeth for all three gradients)"},
        "3 teacher reads the right tokens": {
            "passed": bool(t["share_right_above_wrong"] > 0.95 and t["first_samples_right_prompt"] - t["first_samples_wrong_prompt"] > 0.3
                           and 0 < k["kl_analytic_per_token"] < 1.0),
            "observed": t, "would_fail_if": "the teacher's positions are misaligned or it sees the wrong prompt: its log-probability of a sample is no higher under the sample's own prompt"},
        "4 sampled KL equals analytic KL": {
            "passed": bool(k["kl_analytic_per_token"] > 0 and (abs(k["z_difference"]) < 3 or rel < 0.02)),
            "observed": k, "would_fail_if": "the samples are not draws from the student as evaluated here, or the two distributions are misaligned: the two KL estimates differ"},
        "5 sibling inner products agree across forms": {
            "passed": bool(d["z_aa_vs_0"] > 5 and d["z_sa_vs_0"] > 5 and d["sa_over_aa"] > 0.5 and near(d["z_sa_minus_aa"], d["sa_over_aa"]) and near(d["z_ss_minus_aa"], d["ss_over_aa"])),
            "observed": d, "would_fail_if": "a sign error (the cross product goes negative) or wrong student positions in one form (the three products differ); it does not test the teacher"}}


def score(runs, n_boot=2000):
    z = np.load(Path(runs) / "opd.npz")
    rows = []
    for k in KINDS:
        for n in NORMS:
            rows.append({"kind": k, "norm": n, **ci(st_of(z, f"{k}.{n}.real"), n_boot, 1)})
    return rows, int(z["lengths"].shape[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--runs")
    ap.add_argument("--out", default=str(HERE / "out"))
    cfg = ap.parse_args()
    if cfg.selftest:
        return selftest()
    rows, prompts = score(cfg.runs)
    chk = json.loads((Path(cfg.runs) / "check.json").read_text())
    pre = preconditions(chk)
    prim = [r for r in rows if (r["kind"], r["norm"]) == PRIMARY][0]
    ok = all(v["passed"] for v in pre.values())
    res = {"rows": rows, "primary": prim, "prompts": prompts, "preconditions": pre, "check": chk,
           "label": "VOID: incomplete (not all 512 prompts)" if prompts != 512 else "VOID: precondition failed" if not ok else label(*prim["deff_ci95"])}
    out = Path(cfg.out)
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    for k, v in pre.items():
        print(json.dumps({"MB27-PRE": k, "passed": v["passed"], "observed": v["observed"]}))
    for r in rows:
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else [round(x, 5) for x in v] if isinstance(v, list) else v) for k, v in r.items()}))
    print("MB27-LABEL", res["label"], json.dumps({k: prim[k] for k in ("rho", "deff", "deff_ci95", "worth_of_8")}))


def selftest():
    """A planted per-prompt share of 0.2 with a common share of 0.1: rho must read 0.222, DEFF 2.556, EFFECT."""
    sys.path.insert(0, str(HERE))
    import opd
    rng = np.random.default_rng(2)
    P, d, mp, mc = 256, 300, 0.2, 0.1
    X = (rng.normal(0, np.sqrt(mc / d), d) + rng.normal(0, np.sqrt(mp / d), (P, 1, d))
         + rng.normal(0, np.sqrt((1 - mp - mc) / d), (P, G, d))).reshape(P * G, d)
    z = opd.stats_from_gram(X @ X.T, np.full((P, G), 50.0))
    got = ci(st_of(z, "sum.real"), 300, 1)
    assert abs(got["rho"] - mp / (1 - mc)) < 0.03 and got["rho_ci95"][0] < mp / (1 - mc) < got["rho_ci95"][1], got
    assert abs(got["deff"] - (1 + 7 * got["rho"])) < 1e-9 and label(*got["deff_ci95"]) == "EFFECT"
    assert label(0.95, 1.05) == "FREE" and label(1.05, 1.2) == "UNRESOLVED"
    flat = ci(st_of(z, "sum.shuf"), 300, 1)
    assert label(*flat["deff_ci95"]) == "FREE", flat
    print(f"MB27-SCORE-SELFTEST-OK planted rho 0.222: read {got['rho']:.3f}, DEFF {got['deff']:.3f} {[round(x, 3) for x in got['deff_ci95']]}; shuffled {flat['deff']:.3f}")


if __name__ == "__main__":
    main()
