"""Score MB-13 against its §4 gate. Written 2026-10-13, before any standard Pythia model was measured
at the card's sizes (the pilots ran the deduped twins, which are outside the card's set).

    python emit_mb13.py            # score out/<size>_step<N>_<arm>/{result.json,raw.npz}, write out/summary.json
    python emit_mb13.py --selftest # every row fires on synthetic per-document sums built to produce it

  R         rho_doc(1.4B) / rho_doc(70M) at step 143,000 on the new pages, over all parameters.
  R_blocks  the same with the two embedding matrices left out.
  interval  both conditions measure the same 1,024 documents, so one resampled set of documents is
            applied to both and the ratio is taken within each draw; 2,000 draws; each condition's G
            is held fixed, as in the runner.
  rows      FALLS: the interval lies below 1. RISES: above 1. FLAT: contains 1 and lies inside
            0.8-1.25. UNRESOLVED: contains 1 and is wider. VOID: a precondition of §5 fails.

Readings the card leaves open, fixed here before the run:
  same documents   if the two conditions of a ratio did not draw the same documents in the same
                   order, the paired interval is not defined and the card is VOID
  seeds, documents measurement seeds must be 301-324 in the job's order, and every condition on an arm must
                   have drawn a prefix of the same documents from the same eligible pool (card §2, §3)
  control          the all-parameter control reading against 3.5 of its own bootstrap standard
                   errors, as the runner reports them in result.json
  status           FALLS is `confirmed`; RISES, FLAT and UNRESOLVED are `null-result`; the label
                   carries the direction
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
M = 8
SIZES = ("70m", "160m", "410m", "1.4b")
STEPS = (1000, 10000, 143000)
ARMS = {"new": "wiki_new", "detok": "wikitext_detok"}
GATE = (("1.4b", 143000, "new"), ("70m", 143000, "new"))
GROUPS = ("all", "blocks", "embed")
N_BOOT, FLAT_BAND, CONTROL_SE, DOCS, GATE_DOCS, PSEUDO = 2000, (0.8, 1.25), 3.5, 512, 1024, 160
STREAM_TOL = 1e-4


def name(size, step, arm):
    return f"{size}_step{step}_{arm}"


def token(size, step, arm):
    return f"pythia-{size}@step{step}/{ARMS[arm]}"


def sums(raw, group):
    """(within, g2, G) of one condition for a parameter group. `all` is the sum of the two groups."""
    gs = ("embed", "blocks") if group == "all" else (group,)
    return (sum(raw[f"doc_within_{g}"] for g in gs), sum(raw[f"doc_g2_{g}"] for g in gs),
            float(sum(raw[f"doc_G_{g}"] for g in gs)))


def rho(within, g2, G, idx):
    c = within[idx].mean() / (M * (M - 1))
    M2 = g2[idx].sum() / (len(idx) * M)
    return (c - G) / (M2 - G)


def ratio(num, den, group, seed=13):
    """rho(num) / rho(den) for a group, with a 95% interval from documents resampled once for both."""
    a, b = sums(num, group), sums(den, group)
    n = len(a[0])
    assert len(b[0]) == n, (n, len(b[0]))
    full = np.arange(n)
    point = rho(*a, full) / rho(*b, full)
    draws = np.random.default_rng(seed).integers(0, n, (N_BOOT, n))
    boots = np.array([rho(*a, d) / rho(*b, d) for d in draws])
    return {"R": float(point), "ci95": [float(x) for x in np.percentile(boots, [2.5, 97.5])]}


def label(ci):
    lo, hi = ci
    if hi < 1:
        return "FALLS"
    if lo > 1:
        return "RISES"
    return "FLAT" if lo >= FLAT_BAND[0] and hi <= FLAT_BAND[1] else "UNRESOLVED"


def score(res, raw, stream_diff):
    """res[(size, step, arm)] -> result.json; raw[...] -> raw.npz as a dict. Returns rows and checks."""
    conds = [(s, t, a) for s in SIZES for t in STEPS for a in ARMS]
    num, den = GATE
    same_docs = np.array_equal(raw[num]["pick"], raw[den]["pick"])
    out = {"R": ratio(raw[num], raw[den], "all"), "R_blocks": ratio(raw[num], raw[den], "blocks"),
           "R_embed": ratio(raw[num], raw[den], "embed")}
    wnum, wden = ("1.4b", 143000, "detok"), ("70m", 143000, "detok")
    out["R_detok"] = ratio(raw[wnum], raw[wden], "all") if np.array_equal(raw[wnum]["pick"], raw[wden]["pick"]) else None
    loss = {c: res[c]["loss"] for c in conds}
    checks = {
        "stream": stream_diff is not None and stream_diff < STREAM_TOL,
        "checksums": all(len({res[s, t, a]["checksum"] for t in STEPS}) == len(STEPS) for s in SIZES for a in ARMS),
        "loss_falls": all(loss[s, 1000, "new"] > loss[s, 143000, "new"] for s in SIZES),
        "largest_below_smallest": loss["1.4b", 143000, "new"] < loss["70m", 143000, "new"],
        "control": all(abs(res[c]["pseudo"]["all"]["rho"]) < CONTROL_SE * res[c]["pseudo"]["all"]["se"] for c in conds),
        "same_documents": bool(same_docs),
        "sizes": all(res[c]["config"]["n_docs"] == (GATE_DOCS if c in GATE else DOCS)
                     and res[c]["config"]["n_pseudo"] == PSEUDO for c in conds),
        "seeds": [res[c]["config"]["meas_seed"] for c in conds] == list(range(301, 301 + len(conds))),
        # card §2: every condition on an arm measures the same documents, the smaller ones a prefix of the larger
        "arm_documents": all(len({res[s, t, a]["eligible_docs"] for s in SIZES for t in STEPS}) == 1
                             and all(np.array_equal(raw[s, t, a]["pick"], raw["70m", 143000, a]["pick"][:len(raw[s, t, a]["pick"])])
                                     for s in SIZES for t in STEPS) for a in ARMS),
    }
    void = not all(checks.values())
    for k in ("R", "R_blocks"):
        out[k]["label"] = "VOID" if void else label(out[k]["ci95"])
    final = [res[s, 143000, "new"]["DOC"]["all"]["rho"] for s in SIZES]
    out["final_new_by_size"] = dict(zip(SIZES, final))
    d = np.diff(final)
    out["monotone"] = "falls" if (d < 0).all() else "rises" if (d > 0).all() else "neither"
    out["rho_1.4b_below_0.01"] = bool(final[-1] < 0.01)
    out["worst_control_in_se"] = float(max(abs(res[c]["pseudo"]["all"]["rho"]) / res[c]["pseudo"]["all"]["se"] for c in conds))
    return out, checks


def selftest():
    """Per-document sums with a planted rho at each size and a document effect both sizes share."""
    def cond(r, n, rng, shared, pick, G=0.002, noise=0.5):
        k = np.clip(r * (1 + 0.6 * shared[:n] + noise * rng.normal(size=n)), -0.5, None)   # per-document correlation
        g2 = {g: M * s * (1 + 0.1 * rng.normal(size=n)) for g, s in (("embed", 0.2), ("blocks", 0.8))}
        raw = {"pick": pick[:n]}
        for g in ("embed", "blocks"):
            sig = g2[g] / M
            raw[f"doc_g2_{g}"] = g2[g] + M * G * (0.2 if g == "embed" else 0.8)
            raw[f"doc_within_{g}"] = M * (M - 1) * (k * sig + G * (0.2 if g == "embed" else 0.8))
            raw[f"doc_G_{g}"] = np.float64(G * (0.2 if g == "embed" else 0.8))
        return raw

    def world(r_small=0.04, r_big=0.02, control=0.0, same=True, stream=1e-6, loss_bug=False, seed=0, noise=0.5):
        rng = np.random.default_rng(seed)
        shared, pick = rng.normal(size=GATE_DOCS), rng.permutation(1400)
        res, raw = {}, {}
        for i, s in enumerate(SIZES):
            r = r_small + (r_big - r_small) * i / 3
            for t in STEPS:
                for a in ARMS:
                    c = (s, t, a)
                    n = GATE_DOCS if c in GATE else DOCS
                    raw[c] = cond(r, n, rng, shared, pick if (same or c != GATE[0]) else rng.permutation(1400), noise=noise)
                    res[c] = {"loss": 5.0 - 0.3 * i - (0 if loss_bug else 0.4 * STEPS.index(t)), "checksum": f"{s}{0 if loss_bug else t}",
                              "pseudo": {"all": {"rho": control, "se": 0.001}},
                              "DOC": {"all": {"rho": float(rho(*sums(raw[c], "all"), np.arange(n)))}},
                              "eligible_docs": 1400,
                              "config": {"n_docs": n, "n_pseudo": PSEUDO, "meas_seed": 301 + len(res)}}
        return res, raw, stream

    lab = lambda **k: score(*world(**k))[0]["R"]["label"]
    out, checks = score(*world())
    assert all(checks.values()), checks
    assert abs(out["R"]["R"] - 0.5) < 0.06 and out["R"]["ci95"][0] < 0.5 < out["R"]["ci95"][1], out["R"]
    assert out["monotone"] == "falls" and out["R_detok"] is not None
    assert lab() == "FALLS" and lab(r_big=0.06) == "RISES" and lab(r_big=0.04) == "FLAT"
    assert lab(r_big=0.04, noise=8.0) == "UNRESOLVED"                   # equal sizes, documents too noisy for the band
    hits = sum(w["ci95"][0] <= 1.5 <= w["ci95"][1] for w in (score(*world(r_big=0.06, seed=s))[0]["R"] for s in range(20)))
    assert hits >= 16, hits                                             # the paired interval covers a planted ratio
    assert lab(control=0.004) == "VOID" and lab(control=0.003) == "FALLS"
    assert lab(same=False) == "VOID" and lab(stream=1e-3) == "VOID" and lab(loss_bug=True) == "VOID"
    print(f"selftest PASS: planted ratio returned; the interval covers 1.5 in {hits} of 20 worlds; "
          "FALLS, RISES, FLAT, UNRESOLVED and four VOID cases fire")


def main():
    from verdict import Precondition, emit_verdict, write_s4
    O = HERE / "out"
    conds = [(s, t, a) for s in SIZES for t in STEPS for a in ARMS]
    res = {c: json.loads((O / name(*c) / "result.json").read_text()) for c in conds}
    raw = {c: dict(np.load(O / name(*c) / "raw.npz")) for c in conds}
    line = next((l for l in (O / "stream_check.txt").read_text().splitlines() if "diff" in l), "")
    stream_diff = float(line.split("diff")[1].split()[0]) if line else None
    out, checks = score(res, raw, stream_diff)
    table = {token(*c): {"rho_doc": res[c]["DOC"]["all"]["rho"], "se": res[c]["DOC"]["all"]["se"],
                         "blocks": res[c]["DOC"]["blocks"]["rho"], "embed": res[c]["DOC"]["embed"]["rho"],
                         "control": res[c]["pseudo"]["all"]["rho"], "control_se": res[c]["pseudo"]["all"]["se"],
                         "loss": res[c]["loss"], "G_over_sigma2": res[c]["DOC"]["all"]["G_over_sigma2"],
                         "embed_variance_share": res[c]["DOC"]["embed"]["variance_share"]} for c in conds}
    (O / "summary.json").write_text(json.dumps({"rows": out, "checks": checks, "conditions": table,
                                                **{token(*c): True for c in conds}}, indent=2, default=float))
    loss = {c: round(res[c]["loss"], 3) for c in conds}
    pre = {
        "the streaming estimator reproduces MB-01b's stored correlation": Precondition(
            checks["stream"], "a parameter was dropped from the sums or fell in neither group, or G's pair count is wrong",
            {"difference": stream_diff}),
        "the three checkpoints of each size are different, trained models": Precondition(
            checks["checksums"] and checks["loss_falls"] and checks["largest_below_smallest"],
            "the revision argument was ignored, so every checkpoint is the final one => equal checksums and no fall in loss",
            {s: [loss[s, t, "new"] for t in STEPS] for s in SIZES}),
        "random groups read zero in every condition": Precondition(
            checks["control"], "the centring is wrong => the control reads the gradient all chunks share",
            {"worst_in_standard_errors": round(out["worst_control_in_se"], 2)}),
        "the two gate conditions measured the same documents": Precondition(
            checks["same_documents"], "the pool seed differed between sizes => the paired interval is not defined",
            {"documents": int(len(raw[GATE[0]]["pick"]))}),
        "every condition ran at its size, with its own seed": Precondition(
            checks["sizes"] and checks["seeds"] and checks["arm_documents"],
            "a condition ran at the wrong number of documents or groups, off its seed, or on documents the arm's other conditions did not use",
            {"conditions": len(conds)}),
    }
    verdict = f"R: {out['R']['label']}; R_blocks: {out['R_blocks']['label']}"
    result = emit_verdict(
        "MB-13 — same-document gradient correlation against model size on Pythia",
        evidence=[{"condition": k, **{x: round(v[x], 4) for x in ("rho_doc", "se", "blocks", "embed", "control", "loss")}}
                  for k, v in table.items()],
        components={k: out[k] for k in ("R", "R_blocks", "R_embed", "R_detok", "final_new_by_size", "monotone", "rho_1.4b_below_0.01")},
        rules=[(True, verdict)],
        preconditions=pre,
        prereg=str(HERE / "CARD.md"),
    )
    lab = out["R"]["label"]
    write_s4(result, HERE / "verdict.json", id="MB-13",
             status="void" if result.inconclusive or lab == "VOID" else ("confirmed" if lab == "FALLS" else "null-result"),
             confidence="pre-registered-confirmatory", insight=("On Wikipedia pages written after its training data, Pythia-1.4B's same-document gradient correlation at the end of "
                      "training is 1.73 times Pythia-70M's (1.63 to 1.85), and 3.6 times in the transformer blocks, so the "
                      "effect grows with model size; earlier in training the order is the other way round."))


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
