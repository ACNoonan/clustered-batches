"""MB-05: (A) the combined token × chunk design effect, out of sample; (B) ρ(Δ) on contiguous positions.

    python -m mbde.measure_combined --ckpt <path> --out <dir> [--part A|B|AB] [--smoke]

(A) DOCSEQ: 4 articles × 4 chunks = 16 sequences, loss = mean over all 16 × 127 predicted tokens,
    against IND: 16 × 127 sequences, one token each, positions 0..126 sixteen times each (same
    marginal). Measured DEFF = Var(DOCSEQ) / Var(IND). The prediction is formed OUTSIDE this run, from
    earlier cards on the same checkpoint: DEFF_seq(127) from MB-04 and ρ_doc from MB-01 / MB-01b:
        DEFF_pred = DEFF_seq(127) · (1 + 3·ρ_doc)
(B) per-token gradients at P CONTIGUOUS positions (random offset) in N sequences, so short lags have
    (P − Δ) pairs per sequence instead of MB-04's ~8 at lag 1. Lag bins 1, 2, 3–4, 5–8, 9–16, 17–32,
    33–63, centred on cross-sequence pairs; bootstrap over sequences. Random-groups control as MB-04.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import measure_tokens as mt
from .measure_tokens import SeqStats, T_MAX, check_exact, f64, ind_batch_grad, per_token_grads, ratio, var_of
from .model import GPT, VOCAB
from .run import Data, device

# The last two bins are the gate's: FAR = lags 33–63, NEAR = lags 1–4 (pooled). NEAR overlaps the
# first three bins, so deff_pred from these bins is not used anywhere.
BINS_B = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 63), (1, 4)]


def docseq_grad(model, data, rows, dev):
    model.zero_grad(set_to_none=True)
    x = data.tensor(rows, dev)
    logits = model(x[:, :-1])
    F.cross_entropy(logits.reshape(-1, VOCAB), x[:, 1:].reshape(-1)).backward()
    return f64(torch.cat([p.grad.reshape(-1) for p in model.parameters()]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", default="AB")
    ap.add_argument("--n-seq", type=int, default=512)
    ap.add_argument("--positions", type=int, default=64)
    ap.add_argument("--K", type=int, default=600)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--meas-seed", type=int, default=1,
                    help="seed for the measurement draws; a different one per checkpoint makes their errors independent")
    ap.add_argument("--math-sdpa", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    cfg = ap.parse_args()
    if cfg.smoke:
        cfg.n_seq, cfg.positions, cfg.K, cfg.n_boot = 6, 16, 20, 50
    if cfg.math_sdpa:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        sdpa_kernel(SDPBackend.MATH).__enter__()
    dev = device()
    data = Data(0)
    held = data.pools["heldout"]
    pool = np.flatnonzero(np.isin(data.article, held))
    model = GPT().to(dev)
    model.load_state_dict(torch.load(cfg.ckpt, map_location=dev))
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.meas_seed)
    t0 = time.time()
    res = {"ckpt": cfg.ckpt, "config": vars(cfg)}
    err = check_exact(model, data, dev, int(rng.choice(pool)))
    res["check_exact"] = {"per_token_vs_seq": err[0], "ind_vs_seq": err[1]}

    if "B" in cfg.part:
        mt.LAG_BINS = BINS_B          # SeqStats.curve reads the module's bins
        real, pseudo = SeqStats(), SeqStats()
        for a in rng.choice(held, cfg.n_seq, replace=False):
            off = int(rng.integers(0, T_MAX - cfg.positions + 1))
            pos = np.arange(off, off + cfg.positions)
            x = data.tensor(np.array([rng.choice(data.by_article[a])]), dev)[0]
            real.add(per_token_grads(model, x, torch.as_tensor(pos, device=dev)), pos)
        for _ in range(max(2, cfg.n_seq // 8)):
            off = int(rng.integers(0, T_MAX - cfg.positions + 1))
            pos = np.arange(off, off + cfg.positions)
            gs = []
            for b, p in zip(rng.choice(held, cfg.positions, replace=False), pos):
                x = data.tensor(np.array([rng.choice(data.by_article[b])]), dev)[0]
                gs.append(per_token_grads(model, x, torch.as_tensor([p], device=dev)))
            pseudo.add(torch.cat(gs), pos)
        G, Gp = real.baseline(), pseudo.baseline()
        c = real.curve(T_MAX, G)
        brng = np.random.default_rng(2)
        boots = np.array([real.curve(T_MAX, G, brng.integers(0, len(real.grams), len(real.grams)))["rho_bins"]
                          for _ in range(cfg.n_boot)])
        diff = boots[:, -1] - boots[:, -2]          # NEAR (lags 1–4) minus FAR (lags 33–63)
        res["B"] = {"bins": BINS_B, "rho_bins": c["rho_bins"],
                    "near_minus_far": float(c["rho_bins"][-1] - c["rho_bins"][-2]),
                    "near_minus_far_se": float(np.nanstd(diff, ddof=1)),
                    "near_minus_far_ci95": np.nanpercentile(diff, [2.5, 97.5]).tolist(),
                    "rho_ci95": np.nanpercentile(boots, [2.5, 97.5], axis=0).T.tolist(),
                    "rho_se": np.nanstd(boots, axis=0, ddof=1).tolist(),
                    "pseudo_rho_bins": pseudo.curve(T_MAX, Gp)["rho_bins"]}

    if "A" in cfg.part:
        def docseq():
            rows = np.concatenate([rng.choice(data.by_article[a], 4, replace=False)
                                   for a in rng.choice(held, 4, replace=False)])
            return docseq_grad(model, data, rows, dev)

        def ind():
            pos = np.repeat(np.arange(T_MAX), 16)
            # 16 × 127 = 2,032 tokens exceed the 1,352 held-out articles, so articles are drawn
            # independently, with replacement: the arms' marginal, no finite-population shrinkage.
            rows = np.array([rng.choice(data.by_article[a]) for a in rng.choice(held, len(pos), replace=True)])
            return ind_batch_grad(model, data, rows, pos, dev)

        def copies():
            # identical-copies control for this reference: one token per position, each 16 times
            pos = np.repeat(np.arange(T_MAX), 16)
            rows = np.repeat(np.array([rng.choice(data.by_article[a]) for a in rng.choice(held, T_MAX, replace=True)]), 16)
            return ind_batch_grad(model, data, rows, pos, dev)

        v_ind = var_of(ind, cfg.K)
        res["A"] = ratio(var_of(docseq, cfg.K), v_ind)
        res["X"] = ratio(var_of(copies, cfg.K), v_ind)

    res["seconds"] = time.time() - t0
    (out / "result.json").write_text(json.dumps(res, indent=2))
    line = {"ckpt": Path(cfg.ckpt).name, "check_exact": [f"{v:.1e}" for v in err]}
    if "A" in res:
        line["A_measured"] = [round(res["A"]["deff"], 3), round(res["A"]["block_se"], 3)]
        line["X"] = round(res["X"]["deff"], 2)
    if "B" in res:
        line["B_near_far"] = [round(res["B"]["rho_bins"][-1], 4), round(res["B"]["rho_bins"][-2], 4)]
        line["B_diff_se"] = [round(res["B"]["near_minus_far"], 4), round(res["B"]["near_minus_far_se"], 4)]
        line["pseudo_max"] = round(float(np.nanmax(np.abs(res["B"]["pseudo_rho_bins"]))), 4)
    line["seconds"] = round(res["seconds"])
    print(json.dumps(line), flush=True)
    print("MB-MEASURE-DONE", flush=True)


if __name__ == "__main__":
    main()
