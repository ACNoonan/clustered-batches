"""MB-14 pre-lock check: pool the measurement seeds of mbde.measure_pairs on the outside checkpoint.

    python experiments/2026-10-09-MB-14-token-pair-decomposition/precheck.py <dir with pairs_s*/>

Prints, per seed and pooled, what card §5 asks for: the exactness checks, ρ_doc rebuilt from the
cells, V with its spread across measurement seeds beside the bootstrap SE, and the three controls.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mbde.measure_pairs import summarize  # noqa: E402

KEYS = ("V", "V_input", "V_embed", "V_blocks", "embed_share", "rho_doc", "r_prime", "V_shuffled", "V_shuffled_expected", "V_no_identity",
        "naive_same_token_share_on_strangers")


def main():
    root = Path(sys.argv[1])
    runs = sorted(root.glob("pairs_s*"))
    res = [json.loads((r / "result.json").read_text()) for r in runs]
    out = {"seeds": [r.name for r in runs], "per_seed": {}, "checks_worst": {}}
    for k in KEYS:
        v = np.array([r[k] for r in res])
        out["per_seed"][k] = {"values": v.round(5).tolist(), "mean": float(v.mean()),
                              "seed_sd": float(v.std(ddof=1)) if len(v) > 1 else None,
                              "boot_se_mean": float(np.mean([r["se_boot"][k] for r in res])) if k in res[0]["se_boot"] else None}
    for grp in ("embed", "blocks"):
        out["checks_worst"][grp] = {
            "chunk_self": max(c["chunks"][grp]["self"] for r in res for c in r["checks"]),
            "chunk_cross": max(c["chunks"][grp]["cross"] for r in res for c in r["checks"]),
            "entries": max(c["entries"][grp] for r in res for c in r["checks"])}
    out["null_per_seed"] = [r.get("null") for r in res]
    out["seconds"] = [r["seconds"] for r in res]
    out["peak_gb"] = [r["peak_gb"] for r in res]
    # pooled: every seed's tables as one sample, groups renumbered so the bootstrap resamples all of them
    zs, off = [], 0
    for r in runs:
        z = dict(np.load(r / "tables.npz"))
        z["group"], z["self_group"] = z["group"] + off, z["self_group"] + off
        off = int(z["group"].max()) + 1
        zs.append(z)
    pooled = summarize({k: np.concatenate([z[k] for z in zs]) for k in zs[0]}, 2000)
    out["pooled"] = pooled
    (root / "precheck.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("seeds", "per_seed", "checks_worst", "null_per_seed", "seconds", "peak_gb")}, indent=1))
    print(json.dumps({"pooled": {k: pooled[k] for k in pooled if k not in ("position_pair_share",)}}, indent=1))


if __name__ == "__main__":
    main()
