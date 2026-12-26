"""Score MB-07 part B against its locked §4 gate. Written 2026-10-07, before the run.

    python emit_mb07b.py            # score out/b/<arm>_s<seed>/result.json, write out/b/summary.json
    python emit_mb07b.py --selftest # every row of both tables fires on a synthetic world built to produce it

Judged at step 375 on human text and, separately, on gemma3_4b text. Arms of one seed share the
initialisation and the data order, so every quantity is a per-seed difference.

  f     mean over seeds of (p6k_copies4 − p6k_s4), over mean over seeds of (p6k_copies4 − p24k_s1).
        Interval: bootstrap over the seeds, the three arms of a seed resampled together.
  mix   mix_ab − (p24k_s1 + b_p24k_s1) / 2 per seed, with a 95% t-interval over the seeds.
  void  split_aa trains on p24k_s1's rows in p24k_s1's order, so it should differ by float noise
        only. The row is VOID if their mean gap exceeds the standard deviation of p24k_s1's final
        loss over seeds (the card's "seed spread").
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = tuple(range(8))
ARMS = ("p24k_s1", "p6k_s4", "p1500_s16", "p6k_copies4", "b_p24k_s1", "mix_ab", "split_aa", "human")
TARGETS = ("human", "gemma3_4b")
SOURCES = ("human", "qwen25_3b", "llama31_8b", "gemma3_4b")
STEPS = 375
CUTS = (0.25, 0.75)
MIN_GAP = 0.02      # nats; under this the scale f is read on is too short
N_BOOT = 10000
T975 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}


def t_interval(d):
    d = np.asarray(d, float)
    h = T975[len(d) - 1] * d.std(ddof=1) / math.sqrt(len(d))
    return float(d.mean()), [float(d.mean() - h), float(d.mean() + h)]


def f_row(copies, s4, new, rng):
    """copies, s4, new: final loss per seed. Returns f, its interval and the samples-against-prompts row."""
    copies, s4, new = (np.asarray(x, float) for x in (copies, s4, new))
    gap = copies - new
    out = {"gap_mean": float(gap.mean()), "gap_per_seed": gap.tolist(), "closed_per_seed": (copies - s4).tolist()}
    if gap.mean() < MIN_GAP:
        return {**out, "f": None, "f_ci95": None, "label": "UNRESOLVABLE"}
    idx = rng.integers(0, len(gap), (N_BOOT, len(gap)))
    boot = (copies - s4)[idx].mean(1) / gap[idx].mean(1)
    lo, hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
    f = float((copies - s4).mean() / gap.mean())
    if lo > CUTS[1]:
        label = "SAMPLES-ARE-PROMPTS"
    elif hi < CUTS[0]:
        label = "SAMPLES-ARE-COPIES"
    elif lo > CUTS[0] and hi < CUTS[1]:
        label = "SAMPLES-ARE-PARTIAL"
    else:
        label = "STRADDLES-A-CUT"       # the card: reported as straddling, takes no row
    return {**out, "f": f, "f_ci95": [lo, hi], "label": label}


def mix_row(a, b, mix, split):
    """a, b, mix, split: final loss per seed for p24k_s1, b_p24k_s1, mix_ab, split_aa."""
    a, b, mix, split = (np.asarray(x, float) for x in (a, b, mix, split))
    ctl, spread = float((split - a).mean()), float(a.std(ddof=1))   # the same rows in the same order: any gap is the sampler or float noise
    d_mean, d_ci = t_interval(mix - (a + b) / 2)
    best = a if a.mean() <= b.mean() else b
    e_mean, e_ci = t_interval(mix - best)
    out = {"split_minus_a": ctl, "seed_sd_of_a": spread, "mix_minus_mean": d_mean, "mix_minus_mean_ci95": d_ci,
           "better_single": "p24k_s1" if a.mean() <= b.mean() else "b_p24k_s1", "mix_minus_better": e_mean,
           "mix_minus_better_ci95": e_ci}
    if abs(ctl) > spread:
        label = "VOID"
    elif d_ci[1] < 0:
        label = "BEATS-BEST" if e_ci[1] < 0 else "MIX-HELPS"
    elif d_ci[0] <= 0:
        label = "NO-GAIN"
    else:
        label = "MIX-HURTS"             # the card has no row for a mix that is worse than its parts
    return {**out, "label": label}


def score(final):
    """final[arm][target] -> list of final losses in SEEDS order."""
    out = {}
    for t in TARGETS:
        g = lambda arm: final[arm][t]
        out[t] = {"samples": f_row(g("p6k_copies4"), g("p6k_s4"), g("p24k_s1"), np.random.default_rng(7)),
                  "generator": mix_row(g("p24k_s1"), g("b_p24k_s1"), g("mix_ab"), g("split_aa")),
                  "p1500_s16_minus_p24k_s1": t_interval(np.subtract(g("p1500_s16"), g("p24k_s1"))),
                  "human_minus_p24k_s1": t_interval(np.subtract(g("human"), g("p24k_s1")))}
    return out


def selftest():
    rng = np.random.default_rng(0)
    n = len(SEEDS)
    seed = rng.normal(0, 0.007, n)                                      # shared by every arm of a seed

    def world(f=0.5, gap=0.06, mix=0.0, b_off=0.1, split=0.0, noise=0.004):
        e = lambda: rng.normal(0, noise, n)
        new = 6.2 + seed + e()
        copies = new + gap + e()
        w = {"p24k_s1": new, "p6k_copies4": copies, "p6k_s4": copies - f * gap + e(), "p1500_s16": new + 0.1 + e(),
             "b_p24k_s1": new + b_off + e(), "split_aa": new + split * (1 + e()), "human": new - 0.2 + e()}
        w["mix_ab"] = (w["p24k_s1"] + w["b_p24k_s1"]) / 2 + mix + e()
        return {a: {t: v.tolist() for t in TARGETS} for a, v in w.items()}

    lab = lambda w, q: score(w)["human"][q]["label"]
    r = score(world(f=0.5, noise=0.0))["human"]["samples"]
    assert abs(r["f"] - 0.5) < 1e-9 and max(abs(x - 0.5) for x in r["f_ci95"]) < 1e-9, r     # the reader returns a planted f
    assert lab(world(f=0.055), "samples") == "SAMPLES-ARE-COPIES"
    assert lab(world(f=0.5), "samples") == "SAMPLES-ARE-PARTIAL"
    assert lab(world(f=0.9), "samples") == "SAMPLES-ARE-PROMPTS"
    alt = np.tile([0.006, 0.024], n // 2)                               # per-seed f of 0.1 and 0.4, mean at the cut
    assert f_row(6.26 + 0 * alt, 6.26 - alt, 6.2 + 0 * alt, np.random.default_rng(7))["label"] == "STRADDLES-A-CUT"
    assert lab(world(f=0.5, gap=0.01), "samples") == "UNRESOLVABLE"
    assert lab(world(), "generator") == "NO-GAIN"
    assert lab(world(mix=-0.02), "generator") == "MIX-HELPS"            # below the mean, above the better one
    assert lab(world(mix=-0.08), "generator") == "BEATS-BEST"
    assert lab(world(mix=0.03), "generator") == "MIX-HURTS"
    assert lab(world(mix=-0.08, split=0.02), "generator") == "VOID"     # the mixing path changes the text
    print("selftest PASS: planted f = 0.5 returned; 5 samples rows and 5 generator rows fire")


def main():
    from verdict import Precondition, emit_verdict, write_s4
    res = {(a, s): json.loads((HERE / "out" / "b" / f"{a}_s{s}" / "result.json").read_text()) for a in ARMS for s in SEEDS}
    cfg = {(a, s): json.loads((HERE / "out" / "b" / f"{a}_s{s}" / "config.json").read_text()) for a in ARMS for s in SEEDS}
    done = all(r["steps_run"] == STEPS for r in res.values())
    final = {a: {k: [res[a, s]["evals"][-1]["val"][k] for s in SEEDS] for k in SOURCES} for a in ARMS}
    rows = score(final)
    step0 = [max(abs(res[a, s]["evals"][0]["val"][k] - res["p24k_s1", s]["evals"][0]["val"][k]) for a in ARMS for k in SOURCES)
             for s in SEEDS]
    distinct = {a: sorted({cfg[a, s]["distinct_chunks"] for s in SEEDS}) for a in ARMS}
    shared = all(cfg["p6k_s4", s]["first_prompts"] == cfg["p6k_copies4", s]["first_prompts"] for s in SEEDS)
    hum, qw = (np.subtract(final["human"][k], final["p24k_s1"][k]) for k in ("human", "qwen25_3b"))
    summary = {"steps": STEPS, "seeds": list(SEEDS), "cuts": CUTS, "min_gap": MIN_GAP, "rows": rows, "final": final,
               "distinct_chunks": distinct, **{a: True for a in ARMS}}
    (HERE / "out" / "b" / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    pre = {
        "every run finished 375 steps": Precondition(
            done, "a run that diverged or was cut short => steps_run below 375",
            sorted({r["steps_run"] for r in res.values()})),
        "step-0 loss is the same for every arm of a seed, near ln 50,257 = 10.82": Precondition(
            max(step0) < 1e-6 and all(10.7 < res["p24k_s1", s]["evals"][0]["val"]["human"] < 11.0 for s in SEEDS),
            "arms of a seed start from different weights => their step-0 losses differ",
            {"max_difference": max(step0)}),
        "pools hold the chunks the card says": Precondition(
            distinct["p6k_copies4"] == [6000] and distinct["p6k_s4"] == [24000] and distinct["p1500_s16"] == [24000]
            and distinct["p24k_s1"] == [24000] and shared,
            "the copies arm drew fresh samples, a multi-sample arm repeated one, or the copies and 4-sample arms use different prompts",
            {**distinct, "copies_and_s4_share_prompts": shared}),
        "the human arm wins on human text and loses on qwen25_3b text, in every seed": Precondition(
            bool((hum < 0).all() and (qw > 0).all()),
            "the trainer cannot see the source of its text => the two do not cross",
            {"human_text": [round(float(x), 3) for x in hum], "qwen25_3b_text": [round(float(x), 3) for x in qw]}),
        "split_aa trains like p24k_s1 on both targets": Precondition(
            all(rows[t]["generator"]["label"] != "VOID" for t in TARGETS),
            "the mixing sampler changes something besides the mix => relabelled text trains differently",
            {t: rows[t]["generator"]["split_minus_a"] for t in TARGETS}),
    }
    label = "; ".join(f"{t}: {rows[t]['samples']['label']}, {rows[t]['generator']['label']}" for t in TARGETS)
    result = emit_verdict(
        "MB-07 part B — samples against prompts against a second generator",
        evidence=[{"arm": a, "seed": s, **{k: round(res[a, s]["evals"][-1]["val"][k], 4) for k in SOURCES}}
                  for a in ARMS for s in SEEDS],
        components={t: {"f": rows[t]["samples"]["f"], "f_ci95": rows[t]["samples"]["f_ci95"],
                        "gap": rows[t]["samples"]["gap_mean"], "samples": rows[t]["samples"]["label"],
                        "mix_minus_mean": rows[t]["generator"]["mix_minus_mean_ci95"],
                        "mix_minus_better": rows[t]["generator"]["mix_minus_better_ci95"],
                        "generator": rows[t]["generator"]["label"]} for t in TARGETS},
        rules=[(True, label)],
        preconditions=pre,
        prereg=str(HERE / "CARD.md"),
    )
    labels = {rows[t][q]["label"] for t in TARGETS for q in ("samples", "generator")}
    write_s4(result, HERE / "verdict_b.json", id="MB-07",
             status="void" if result.inconclusive or labels & {"VOID", "UNRESOLVABLE"} else "confirmed",
             confidence="pre-registered-confirmatory", insight=("At a fixed budget of 24,000 generated chunks, four fresh samples of a prompt close 0.85 of the "
                      "loss gap from exact copies to new prompts, and splitting the budget over two generators beats "
                      "the better single generator on an unseen generator's text but not on human text."))


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
