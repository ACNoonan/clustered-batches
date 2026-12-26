"""MB-03c: re-measure saved MB-03b checkpoints with full-pool ρ and the corrupted book removed.

    python -m mbde.measure_author_full --ckpt <path> --out <dir> [--smoke]

No training. The held-out authors were never trained on, so removing one of them changes nothing
about the model. Changes from run_author.measure():

  - Louis Tracy is dropped from the pool (PG-19 id 41859, *The Terms of Surrender*, is 61% null
    bytes; MB-03b's diagnosis). AUTH needs 8 works per author, so the whole author goes: 119 left.
  - ρ_doc uses EVERY held-out book, one cluster of 8 chunks per book (952 books), in R_doc
    independent passes. ρ_author uses EVERY held-out author, one cluster of 8 works per author, in
    R_auth independent passes. Each pass has its own baseline G (cross-cluster pairs within the
    pass, from a running total, no Gram matrix), and passes are averaged. CIs bootstrap over units
    within each pass, holding that pass's G fixed (G/σ² ≈ 0.0005 at MB-03b step 5,000).
  - K batches per arm for S, DOC, AUTH, NEST and X (same arms and matched reference as MB-03b).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .grads import per_example_grads
from .model import GPT
from .run import M, deff, device
from .run_author import PG19, measured_var, rho_pseudo_sets

CORRUPT_BOOK_ID = "41859"


def drop_author_of_book(data, book_id):
    import csv
    root = Path(__file__).resolve().parents[2]
    rows = list(csv.DictReader(open(root / "data/pg19/works.csv", encoding="utf-8")))
    a = int(next(r["author_index"] for r in rows if r["book_id"] == book_id))
    for w in data.works_of_author.pop(a):
        data.chunks_of_work.pop(w)
    data.authors = np.array(sorted(data.works_of_author))
    data.held_idx = np.concatenate([data.chunks_of_work[w] for w in sorted(data.chunks_of_work)])
    return a


def stream_pass(model, data, clusters, dev):
    """clusters: list of row arrays (M chunks each). Returns per-cluster scalars and the pass's G."""
    S, within, g2s, sk2s = None, [], [], []
    for rows in clusters:
        g = per_example_grads(model, data.tensor(rows, dev))
        g = torch.cat([g["embed"], g["blocks"]], 1)
        g = g.double() if g.device.type != "mps" else g.float().cpu().double()
        s = g.sum(0)
        g2 = (g * g).sum().item()
        sk2 = (s @ s).item()
        S = s if S is None else S + s
        within.append(sk2 - g2)
        g2s.append(g2)
        sk2s.append(sk2)
    K = len(clusters)
    within, g2s = np.array(within), np.array(g2s)
    G = ((S @ S).item() - sum(sk2s)) / ((K * M) ** 2 - K * M * M)
    return within, g2s, G


def rho_from(within, g2s, G, idx):
    c = within[idx].mean() / (M * (M - 1))
    M2 = g2s[idx].sum() / (len(idx) * M)
    return (c - G) / (M2 - G)


def full_pool_rho(model, data, rng, kind, passes, n_boot, dev):
    rhos, boots, Gs, s2 = [], [], [], []
    for _ in range(passes):
        if kind == "DOC":
            clusters = [rng.choice(data.chunks_of_work[w], M, replace=False) for w in sorted(data.chunks_of_work)]
        else:
            clusters = [np.array([data.chunk_of(rng, w) for w in rng.choice(data.works_of_author[a], M, replace=False)])
                        for a in data.authors]
        within, g2s, G = stream_pass(model, data, clusters, dev)
        n = len(clusters)
        rhos.append(rho_from(within, g2s, G, np.arange(n)))
        boots.append([rho_from(within, g2s, G, rng.integers(0, n, n)) for _ in range(n_boot)])
        Gs.append(G)
        s2.append(g2s.sum() / (n * M) - G)
    b = np.mean(boots, axis=0)
    return {"rho": float(np.mean(rhos)), "ci95": [float(x) for x in np.percentile(b, [2.5, 97.5])],
            "rho_per_pass": [float(r) for r in rhos], "units": len(clusters), "passes": passes,
            "G_over_sigma2": float(np.mean(Gs) / np.mean(s2))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=3000)
    ap.add_argument("--passes-doc", type=int, default=2)
    ap.add_argument("--passes-auth", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--pseudo-groups", type=int, default=150)
    ap.add_argument("--math-sdpa", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    cfg = ap.parse_args()
    if cfg.math_sdpa:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        sdpa_kernel(SDPBackend.MATH).__enter__()
    dev = device()
    data = PG19()
    dropped = drop_author_of_book(data, CORRUPT_BOOK_ID)
    if cfg.smoke:   # a handful of units, a few batches: exercises every code path
        keep = data.authors[:16]
        data.works_of_author = {a: data.works_of_author[a] for a in keep}
        data.chunks_of_work = {w: data.chunks_of_work[w] for a in keep for w in data.works_of_author[a]}
        data.authors = np.array(keep)
        data.held_idx = np.concatenate([data.chunks_of_work[w] for w in sorted(data.chunks_of_work)])
        cfg.K, cfg.passes_doc, cfg.passes_auth, cfg.n_boot, cfg.pseudo_groups = 20, 1, 1, 50, 2
    model = GPT().to(dev)
    model.load_state_dict(torch.load(cfg.ckpt, map_location=dev))
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(1)
    res = {"ckpt": cfg.ckpt, "dropped_author_index": dropped, "authors": int(len(data.authors)),
           "books": int(len(data.chunks_of_work)), "config": vars(cfg)}
    res["DOC"] = {"rho": {"all": full_pool_rho(model, data, rng, "DOC", cfg.passes_doc, cfg.n_boot, dev)}}
    res["AUTH"] = {"rho": {"all": full_pool_rho(model, data, rng, "AUTH", cfg.passes_auth, cfg.n_boot, dev)}}
    res["pseudo"] = {"rho": rho_pseudo_sets(model, data, rng, cfg.pseudo_groups, cfg.n_boot, dev)}
    rd, ra = res["DOC"]["rho"]["all"]["rho"], res["AUTH"]["rho"]["all"]["rho"]
    v = {}
    for name, arm in (("S", data.arm_S), ("DOC", data.arm_DOC), ("AUTH", data.arm_AUTH),
                      ("NEST", data.arm_NEST), ("X", data.arm_X)):
        v[name] = measured_var(model, data, rng, arm, cfg.K, dev)
    res.setdefault("NEST", {})
    res.setdefault("X", {})
    for name in ("DOC", "AUTH", "NEST", "X"):
        res[name]["measured"] = {"var": v[name][0], **deff(v[name][0], v["S"][0], v[name][1], v["S"][1])}
    res["DOC"]["predicted_deff"] = 1 + (M - 1) * rd
    res["AUTH"]["predicted_deff"] = 1 + (M - 1) * ra
    res["NEST"]["predicted_deff"] = 1 + 3 * rd + 12 * ra
    res["X"]["predicted_deff"] = float(M)
    res["S"] = {"var": v["S"][0]}
    res["seconds"] = time.time() - t0
    (out / "result.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({"ckpt": Path(cfg.ckpt).name, "rho_doc": round(rd, 4), "rho_author": round(ra, 4),
                      **{f"{a}_meas_pred": [round(res[a]["measured"]["deff"], 3), round(res[a]["predicted_deff"], 3)]
                         for a in ("DOC", "AUTH", "NEST", "X")},
                      "pseudo": round(res["pseudo"]["rho"]["all"]["rho"], 4), "seconds": round(res["seconds"])}), flush=True)
    print("MB-MEASURE-DONE", flush=True)


if __name__ == "__main__":
    main()
