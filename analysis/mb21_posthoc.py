"""Post-hoc re-read of MB-21's q05 sketches (audit, 2026-11-30). Reads only; writes posthoc.json beside this script.
1. baseline: analyze.read as run (must reproduce result.json)
2. the same with every group holding a rollout of <= 3 tokens removed
3. extra weightings: r (reward, no baseline) and r_tok (reward x length), with and without that group
"""
import gzip, json, sys
from pathlib import Path
import numpy as np
JOB = Path.home() / "gpu-jobs/mb-athena-mb21probe"
sys.path.insert(0, str(JOB / "experiments/2026-10-24-MB-21-rollout-placement"))
import analyze as A

run = JOB / "runs/q05"
meta = json.loads((run / "meta.json").read_text())
rewards = np.array(meta["mixed_rewards"], float)
P, G = rewards.shape
with gzip.open(run / "rollouts.jsonl.gz", "rt") as f:
    by_i = {g["i"]: g["rollouts"] for g in map(json.loads, f)}
lengths = np.array([[len(x["ids"]) for x in by_i[i]] for i in meta["mixed_index"]], float)
parts = [np.load(run / f"sketch_{p}.npy", mmap_mode="r") for p in meta["parts"]]
old = json.loads((run / "result.json").read_text())["all"]
BLOCK, NB, SEED = 16, 2000, 1

def one(kind, keep):
    """keep: indices of groups kept (in order). Mirrors analyze.read for one weighting, plus its shuffled control."""
    r, L = rewards[keep], lengths[keep]
    rows = (np.asarray(keep)[:, None] * G + np.arange(G)[None, :])
    if kind == "r": w = r.copy()
    elif kind == "r_tok": w = r * L
    else: w = A.weights(r, kind, L)
    out = A.with_ci(A.block_stats(parts, rows, w, BLOCK), NB, SEED)
    rng = np.random.default_rng(SEED)
    sh = A.shuffled_rows(len(keep), G, rng)            # indices into the kept set's flat order
    flat_rows, flat_w = rows.reshape(-1), w.reshape(-1)
    shb = G * max(1, round(BLOCK / G))
    s = A.with_ci(A.block_stats(parts, flat_rows[sh], flat_w[sh], shb), NB, SEED)
    out["shuffled"], out["shuffled_se"] = s["rho"], s["rho_se"]
    out["groups_used"] = (len(keep) // BLOCK) * BLOCK
    return out

short = sorted(set(np.where(lengths <= 3)[0].tolist()))
res = {"P": P, "G": G, "min_length": float(lengths.min()), "lengths_le_3": [(int(p), lengths[p].tolist(), rewards[p].tolist(), int(meta["mixed_index"][p])) for p in short],
       "length_quantiles": np.percentile(lengths, [0, 1, 5, 50, 95, 100]).tolist()}
allk = list(range(P)); dropk = [p for p in allk if p not in short]
KINDS = ["g", "u_std", "u_mean", "u_std_tok", "u_mean_tok", "r", "r_tok"]
for name, keep in (("all_groups", allk), ("short_group_dropped", dropk)):
    res[name] = {}
    for k in KINDS:
        v = one(k, keep)
        res[name][k] = {x: v[x] for x in ("rho", "deff", "deff_ci95", "c", "M2", "Gx", "shuffled", "shuffled_se", "groups_used")}
        print(json.dumps({"set": name, "w": k, "rho": round(v["rho"], 5), "deff": round(v["deff"], 4), "ci": [round(x, 4) for x in v["deff_ci95"]],
                          "c": round(v["c"], 4), "M2": round(v["M2"], 2), "Gx": round(v["Gx"], 5), "shuf_z": round(v["shuffled"] / v["shuffled_se"], 2), "n": v["groups_used"]}), flush=True)
res["reproduces"] = {k: [old[k]["deff"], res["all_groups"][k]["deff"]] for k in ("g", "u_std", "u_mean", "u_std_tok", "u_mean_tok")}
print(json.dumps({"reproduces": res["reproduces"], "short": res["lengths_le_3"]}))
(Path(__file__).parent / "posthoc.json").write_text(json.dumps(res, indent=1))
