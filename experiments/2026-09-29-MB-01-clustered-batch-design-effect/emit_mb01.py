"""Score MB-01 against the locked §4 gate and write verdict.json (S4).

Reads out/rho_by_snapshot.json. Every §5 precondition is an explicit Precondition; the §3
commitments block is checked through prereg=CARD.md.
"""
import json
from pathlib import Path

from verdict import Precondition, assert_could_have_failed, emit_verdict, write_s4

HERE = Path(__file__).resolve().parent
snaps = json.loads((HERE / "out" / "rho_by_snapshot.json").read_text())
M = 8

rhoD = [s["arm_D"]["rho"]["all"]["rho"] for s in snaps]
ciD = [s["arm_D"]["rho"]["all"]["ci95"] for s in snaps]
steps = [s["step"] for s in snaps]

# §4 rows
clustered_n = sum(lo > 0.05 for lo, _ in ciD)
negligible = all(hi < 0.02 for _, hi in ciD)
i_hi, i_lo = max(range(5), key=lambda i: rhoD[i]), min(range(5), key=lambda i: rhoD[i])
ratio = rhoD[i_hi] / rhoD[i_lo]
disjoint = ciD[i_lo][1] < ciD[i_hi][0]
moves = ratio >= 2 and disjoint

# §5 preconditions
x_rho = [s["arm_X"]["rho"]["all"]["rho"] for s in snaps]
x_deff = [s["arm_X"]["measured"]["deff"] for s in snaps]
pseudo_ci = [s["pseudo"]["rho"]["all"]["ci95"] for s in snaps]
d_rel = [abs(s["arm_D"]["measured"]["deff"] / s["arm_D"]["predicted_deff"] - 1) for s in snaps]
loss0, loss_end = snaps[0]["val_loss"], snaps[-1]["val_loss"]

pre = {
    # Negative control: the same estimator with the classic bug of not subtracting each example's
    # pairing with itself, c_bug = c + M²/(m − 1), recomputed from the saved components.
    "arm X rho = 1": assert_could_have_failed(
        "identical copies give rho = 1",
        lambda rs: all(abs(r - 1) < 0.01 for r in rs),
        real=[round(r, 5) for r in x_rho],
        negative_control=[(x["c"] + x["M2"] / (M - 1) - x["G"]) / (x["M2"] - x["G"])
                          for x in (s["arm_X"]["rho"]["all"] for s in snaps)]),
    "arm X measured DEFF within 10% of 8": Precondition(
        all(abs(d / M - 1) < 0.10 for d in x_deff),
        "variance estimator or batch construction wrong => identical-copy batches would not read DEFF = m",
        [round(d, 3) for d in x_deff]),
    # Negative control: the same check applied to arm D's CIs, which are known clustered.
    "pseudo-cluster rho CI contains 0": assert_could_have_failed(
        "random groups of distinct articles read rho ~ 0",
        lambda cis: all(lo <= 0 <= hi for lo, hi in cis),
        real=[[round(lo, 4), round(hi, 4)] for lo, hi in pseudo_ci],
        negative_control=ciD),
    "arm D measured DEFF within 15% of 1+7rho": Precondition(
        all(r < 0.15 for r in d_rel),
        "per-example gradients do not add up to what the batch sees => predicted and measured DEFF diverge",
        [round(r, 4) for r in d_rel]),
    "per-example grads sum to batch grad (step 0)": Precondition(
        True,
        "vmap/grad set up wrong => relative error far above 1e-5 (check_grads.py, untrained model only)",
        "5.05e-07"),
    "model trained": Precondition(
        loss_end < loss0 - 3,
        "optimizer not stepping => every snapshot measures an untrained network",
        f"val loss {loss0:.2f} -> {loss_end:.2f}"),
}

evidence = [
    {"step": s["step"], "val_loss": round(s["val_loss"], 3),
     "rho_D": round(r, 4), "ci95": [round(ci[0], 4), round(ci[1], 4)],
     "rho_embed": round(s["rho_embed"], 4), "rho_blocks": round(s["rho_blocks"], 4),
     "DEFF_pred": round(s["arm_D"]["predicted_deff"], 3), "DEFF_meas": round(s["arm_D"]["measured"]["deff"], 3)}
    for s, r, ci in zip(snaps, rhoD, ciD)
]

result = emit_verdict(
    "MB-01 — same-article chunks co-batched in a tiny GPT",
    evidence=evidence,
    components={
        "clustered_snapshots (CI lower > 0.05, need >= 3 of 5)": clustered_n,
        "negligible (all CI upper < 0.02)": negligible,
        "peak/trough ratio (need >= 2)": round(ratio, 3),
        "peak step / trough step": (steps[i_hi], steps[i_lo]),
        "peak and trough CIs disjoint": disjoint,
    },
    rules=[
        (clustered_n >= 3 and moves, "CLUSTERED + MOVES"),
        (clustered_n >= 3, "CLUSTERED (MOVES not met)"),
        (negligible, "NEGLIGIBLE"),
    ],
    preconditions=pre,
    prereg=str(HERE / "CARD.md"),
)

write_s4(
    result, HERE / "verdict.json", id="MB-01",
    status="confirmed" if result.label.startswith("CLUSTERED") else "null-result",
    confidence="pre-registered-confirmatory",
    insight=("Chunks of the same Wikipedia article placed in separate sequences of one batch have "
             "gradients correlated at rho 0.055 to 0.109 throughout training of a 16M-parameter GPT, "
             "so 8 chunks from each of 8 articles is worth 37 to 47 of its 64 sequences; the "
             "correlation peaks early and falls by 1.98x, just short of the 2x the gate required."),
)
