"""MB-06 pre-lock measurement: ρ_doc and the batch design effect for the trainer's clustered arms.

    python -m mbde.measure_clusters --ckpt runs/shuf64_s90/ckpt_1500.pt --out runs/meas_1500

On the held-out articles of mbde.train_speed's pool (>= 16 chunks), at one frozen checkpoint and
for each cluster size m in --ms:

  rho        centred same-article gradient correlation from --n-clusters clusters of m chunks (GramStats)
  pseudo     the same estimator on groups of m distinct articles; must read ~0
  measured   var(batch gradient) of B/m articles x m chunks over var of the reference batch
  predicted  1 + (m - 1)·rho

plus identical copies (B/4 chunks x 4 copies), which must read 4. The reference draws its B
articles with replacement: the pool has under 1,000 articles, where distinct draws shrink the
variance (MB-02c).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .grads import GramStats, per_example_grads
from .model import GPT
from .run import deff, device, measured_var
from .train_speed import Pool, draw, one_each

B = 64


def rho(model, pool, rng, m, pseudo, n_clusters, n_boot, dev):
    k = min(n_clusters, len(pool.val) // m) if pseudo else n_clusters
    arts = rng.choice(pool.val, k * m if pseudo else k, replace=False)
    st = GramStats(k, m)
    for i in range(k):
        rows = (one_each(pool, arts[i * m:(i + 1) * m], rng) if pseudo
                else rng.choice(pool.of(arts[i]), m, replace=False))
        st.add(per_example_grads(model, pool.tensor(rows, dev)))
    return st.result(n_boot=n_boot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ms", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--K", type=int, default=600)
    ap.add_argument("--n-clusters", type=int, default=64)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--meas-seed", type=int, default=1)
    ap.add_argument("--math-sdpa", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    cfg = ap.parse_args()
    if cfg.smoke:
        cfg.K, cfg.n_clusters, cfg.n_boot = 20, 8, 50
    if cfg.math_sdpa:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        math_kernel = sdpa_kernel(SDPBackend.MATH)  # held: a dropped context manager restores the flags at once
        math_kernel.__enter__()

    dev = device()
    pool = Pool()
    model = GPT().to(dev)
    model.load_state_dict(torch.load(cfg.ckpt, map_location=dev))
    rng = np.random.default_rng(cfg.meas_seed)

    def ref(_, arts, r):
        return one_each(pool, r.choice(arts, B, replace=True), r)

    vS, bS = measured_var(model, pool, pool.val, rng, ref, cfg.K, dev)
    vX, bX = measured_var(model, pool, pool.val, rng, lambda _, a, r: draw(pool, a, "copies", B, 4, r), cfg.K, dev)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"ckpt": cfg.ckpt, "meas_seed": cfg.meas_seed, "K": cfg.K, "n_clusters": cfg.n_clusters,
           "val_articles": len(pool.val), "reference": {"var": vS, "block_vars": bS},
           "copies_4": {"var": vX, "block_vars": bX, **deff(vX, vS, bX, bS)}, "m": {}}
    (out / "result.json").write_text(json.dumps(res, indent=2))  # flushed after every stage
    for m in cfg.ms:
        r = rho(model, pool, rng, m, False, cfg.n_clusters, cfg.n_boot, dev)
        p = rho(model, pool, rng, m, True, cfg.n_clusters, cfg.n_boot, dev)
        vD, bD = measured_var(model, pool, pool.val, rng, lambda _, a, r_: draw(pool, a, "clus", B, m, r_), cfg.K, dev)
        res["m"][str(m)] = {"rho": r["all"], "rho_embed": r["embed"]["rho"], "rho_blocks": r["blocks"]["rho"],
                            "pseudo": p["all"], "measured": {"var": vD, "block_vars": bD, **deff(vD, vS, bD, bS)},
                            "predicted_deff": 1 + (m - 1) * r["all"]["rho"]}
        print(json.dumps({"m": m, "rho": round(r["all"]["rho"], 4), "pseudo": round(p["all"]["rho"], 4),
                          "measured": round(res["m"][str(m)]["measured"]["deff"], 3),
                          "predicted": round(res["m"][str(m)]["predicted_deff"], 3)}), flush=True)
        (out / "result.json").write_text(json.dumps(res, indent=2))
    print("MB-MEASURE-DONE", json.dumps({"copies_4": round(res["copies_4"]["deff"], 3)}), flush=True)


if __name__ == "__main__":
    main()
