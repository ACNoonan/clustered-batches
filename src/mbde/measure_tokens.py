"""MB-04: within-sequence token gradient correlation ρ(Δ) and the sequence design effect DEFF(T).

    python -m mbde.measure_tokens --ckpt <path> --out <dir> [--smoke]

No training; re-measures saved WikiText checkpoints on held-out articles only.

A sequence is one 128-token chunk; its 127 predicted tokens are positions t = 0..126 (position t
predicts token t+1 from tokens 0..t). Each token's loss has its own gradient g_t.

ρ(Δ). For N held-out sequences, per-token gradients at P random positions (vmap over positions of
one sequence). Per sequence we keep the P×P Gram matrix of those gradients (float64), their
positions, and their sum. The baseline G is the mean inner product of tokens from *different*
sequences (from the running total). Then, for any window T (positions < T) and any lag bin,
  c_T(Δ) = mean ⟨g_t, g_t'⟩ over same-sequence pairs with |t − t'| in the bin, both < T
  σ²_T   = mean ‖g_t‖² over sampled tokens with t < T, minus G
  ρ_T(Δ) = (c_T(Δ) − G) / σ²_T
and the time-series prediction  DEFF_pred(T) = 1 + 2 Σ_{Δ=1}^{T−1} (1 − Δ/T) ρ_T(Δ).
CIs bootstrap over sequences with G held fixed.

Measured DEFF(T): variance of the gradient of
  SEQ_T  8 sequences, loss = mean over their first T predicted tokens          (8T token-gradients)
against
  IND_T  8T sequences, each contributing ONE token, positions 0..T−1 eight times each  (same marginal)
Head logits are computed only at the contributing position, so 8 × 127 sequences fit in memory.

Controls:
  X       8 sequences × 16 copies of one random-position token each, against IND matched to those
          positions: DEFF must be 16. Checks the reference and the variance machinery.
  pseudo  P tokens from P different sequences, treated as one "sequence": every ρ_T(Δ) bin must
          read |ρ| < 0.01. Checks the centring.
  self    the same token's gradient P times: ρ = 1 (trivial unless pairing/centring is broken).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

from .model import GPT, VOCAB
from .run import Data, device

T_MAX = 127
B_SEQ = 8
LAG_BINS = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (7, 8), (9, 12), (13, 16), (17, 24), (25, 32),
            (33, 48), (49, 64), (65, 96), (97, 126)]


def hidden(model, idx):
    t = idx.shape[1]
    x = model.wte(idx) + model.wpe(torch.arange(t, device=idx.device))
    for blk in model.blocks:
        x = blk(x)
    return model.ln_f(x)


def per_token_grads(model, x, positions):
    """Per-token gradients of one sequence x [128] at the given positions -> [P, n_params]."""
    params = {k: v.detach() for k, v in model.named_parameters()}
    f = vmap(grad(lambda p, pos: token_loss_functional(model, p, x, pos)), in_dims=(None, 0))
    out = []
    for chunk in torch.split(positions, 16):   # 16 at a time: all 127 at once ran out of memory on MPS
        g = f(params, chunk)
        out.append(torch.cat([g[k].reshape(g[k].shape[0], -1) for k, _ in model.named_parameters()], dim=1))
    return torch.cat(out)


def token_loss_functional(model, p, x, pos):
    """Loss of the token predicted at position pos, with parameters p: the forward up to ln_f,
    then the tied head at that one position only."""
    t = x.shape[0] - 1
    z = F.embedding(x[:-1], p["wte.weight"]) + F.embedding(torch.arange(t, device=x.device), p["wpe.weight"])
    z = z.unsqueeze(0)
    for i, blk in enumerate(model.blocks):
        bp = {k[len(f"blocks.{i}."):]: v for k, v in p.items() if k.startswith(f"blocks.{i}.")}
        z = functional_call(blk, bp, (z,))
    z = F.layer_norm(z, (z.shape[-1],), p["ln_f.weight"], p["ln_f.bias"])[0]
    pos = pos.reshape(1)                       # vmap-safe indexing: no data-dependent python indexing
    logit = z.index_select(0, pos) @ p["wte.weight"].T
    return F.cross_entropy(logit, x.index_select(0, pos + 1))


def check_exact(model, data, dev, row):
    """Instrument check that can fail: the mean of all 127 per-token gradients must equal the
    ordinary gradient of that sequence's mean loss, and the one-token-per-sequence batch at the
    same positions must too. Returns the two relative errors."""
    x = data.tensor(np.array([row]), dev)[0]
    pt = 0
    for chunk in torch.split(torch.arange(T_MAX, device=dev), 16):   # sum chunk by chunk: memory-flat
        pt = pt + f64(per_token_grads(model, x, chunk)).sum(0)
    pt = pt / T_MAX
    sq = seq_batch_grad(model, data, np.array([row]), T_MAX, dev)
    ind = ind_batch_grad(model, data, np.repeat(row, T_MAX), np.arange(T_MAX), dev)
    return float((pt - sq).norm() / sq.norm()), float((ind - sq).norm() / sq.norm())


def f64(x):
    return x.double() if x.device.type != "mps" else x.float().cpu().double()


class SeqStats:
    def __init__(self):
        self.grams, self.positions, self.sumsq = [], [], []
        self.S = None

    def add(self, g, positions):
        g = f64(g)
        self.grams.append((g @ g.T).cpu().numpy())
        self.positions.append(np.asarray(positions))
        s = g.sum(0)
        self.sumsq.append((s @ s).item())
        self.S = s if self.S is None else self.S + s

    def baseline(self):
        n = [len(p) for p in self.positions]
        N = sum(n)
        return ((self.S @ self.S).item() - sum(self.sumsq)) / (N * N - sum(k * k for k in n))

    def curve(self, T, G, idx=None):
        """ρ_T per lag bin and DEFF_pred(T), over sequences idx (default all)."""
        idx = range(len(self.grams)) if idx is None else idx
        num = np.zeros(len(LAG_BINS))
        cnt = np.zeros(len(LAG_BINS))
        diag_sum = diag_n = 0.0
        lag_sum = np.zeros(T)
        lag_cnt = np.zeros(T)
        for i in idx:
            pos, gram = self.positions[i], self.grams[i]
            keep = pos < T
            p, gm = pos[keep], gram[np.ix_(keep, keep)]
            diag_sum += np.trace(gm)
            diag_n += len(p)
            d = np.abs(p[:, None] - p[None, :])
            iu = np.triu_indices(len(p), 1)
            lags, vals = d[iu], gm[iu]
            np.add.at(lag_sum, lags, vals)
            np.add.at(lag_cnt, lags, 1)
        sigma2 = diag_sum / diag_n - G
        rho_lag = np.where(lag_cnt > 0, (lag_sum / np.maximum(lag_cnt, 1) - G) / sigma2, np.nan)
        for b, (lo, hi) in enumerate(LAG_BINS):
            sel = slice(lo, min(hi, T - 1) + 1)
            if lo <= T - 1 and lag_cnt[sel].sum() > 0:
                num[b] = ((lag_sum[sel] / 1).sum() / lag_cnt[sel].sum() - G) / sigma2
                cnt[b] = lag_cnt[sel].sum()
            else:
                num[b] = np.nan
        # DEFF_pred uses each lag's binned ρ (bins are dense enough; empty lags take their bin's value)
        deff = 1.0
        for b, (lo, hi) in enumerate(LAG_BINS):
            for lag in range(lo, min(hi, T - 1) + 1):
                if not np.isnan(num[b]):
                    deff += 2 * (1 - lag / T) * num[b]
        return {"rho_bins": num.tolist(), "pairs": cnt.tolist(), "deff_pred": deff, "sigma2": sigma2}


def seq_batch_grad(model, data, rows, T, dev):
    model.zero_grad(set_to_none=True)
    x = data.tensor(rows, dev)
    logits = model(x[:, :-1])[:, :T]
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), x[:, 1:T + 1].reshape(-1))
    loss.backward()
    return f64(torch.cat([p.grad.reshape(-1) for p in model.parameters()]))


def ind_batch_grad(model, data, rows, positions, dev):
    """One token per sequence: rows[i] contributes the token predicted at positions[i]."""
    model.zero_grad(set_to_none=True)
    x = data.tensor(rows, dev)
    h = hidden(model, x[:, :-1])
    pos = torch.as_tensor(positions, device=dev)
    ar = torch.arange(len(rows), device=dev)
    logit = h[ar, pos] @ model.wte.weight.T
    loss = F.cross_entropy(logit, x[ar, pos + 1])
    loss.backward()
    return f64(torch.cat([p.grad.reshape(-1) for p in model.parameters()]))


def var_of(gen, K, blocks=10):
    per = K // blocks
    tot_s, tot_q, bv = 0, 0.0, []
    for _ in range(blocks):
        s, q = 0, 0.0
        for _ in range(per):
            b = gen()
            s = s + b
            q += (b @ b).item()
        bv.append((q - (s @ s).item() / per) / (per - 1))
        tot_s, tot_q = tot_s + s, tot_q + q
    return (tot_q - (tot_s @ tot_s).item() / K) / (K - 1), bv


def ratio(a, b):
    r = np.array(a[1]) / np.array(b[1])
    return {"deff": a[0] / b[0], "block_se": float(r.std(ddof=1) / math.sqrt(len(r)))}


def controls_only(cfg, model, data, dev, rng, grads_at, pool, out, t0):
    pseudo = SeqStats()
    for _ in range(max(2, cfg.n_seq // 4)):
        pos = np.sort(rng.choice(T_MAX, cfg.positions, replace=False))
        g = torch.cat([grads_at(rng.choice(data.by_article[b]), [p])
                       for b, p in zip(rng.choice(data.pools["heldout"], cfg.positions, replace=False), pos)])
        pseudo.add(g, pos)
    Gp = pseudo.baseline()
    brng = np.random.default_rng(2)
    res = {"ckpt": cfg.ckpt, "lag_bins": LAG_BINS, "pseudo": {}}
    for T in cfg.windows:
        c = pseudo.curve(T, Gp)
        boots = np.array([pseudo.curve(T, Gp, brng.integers(0, len(pseudo.grams), len(pseudo.grams)))["rho_bins"]
                          for _ in range(cfg.n_boot)])
        res["pseudo"][str(T)] = {"rho_bins": c["rho_bins"], "se_bins": np.nanstd(boots, axis=0, ddof=1).tolist()}

    def x_gen():
        arts_ = rng.choice(data.pools["heldout"], B_SEQ, replace=False)
        rows = np.repeat(np.array([rng.choice(data.by_article[a]) for a in arts_]), 16)
        return ind_batch_grad(model, data, rows, np.repeat(rng.integers(0, T_MAX, B_SEQ), 16), dev)

    def x_ref():
        pos = rng.integers(0, T_MAX, B_SEQ * 16)
        rows = np.array([rng.choice(data.by_article[a]) for a in rng.choice(data.pools["heldout"], len(pos), replace=False)])
        return ind_batch_grad(model, data, rows, pos, dev)

    res["X"] = ratio(var_of(x_gen, cfg.K), var_of(x_ref, cfg.K))
    res["seconds"] = time.time() - t0
    (out / "controls.json").write_text(json.dumps(res, indent=2))
    T = str(cfg.windows[-1])
    print(json.dumps({"pseudo_rho_bins": [round(v, 4) for v in res["pseudo"][T]["rho_bins"]],
                      "pseudo_se_bins": [round(v, 4) for v in res["pseudo"][T]["se_bins"]],
                      "X": [round(res["X"]["deff"], 3), round(res["X"]["block_se"], 3)],
                      "seconds": round(res["seconds"])}), flush=True)
    print("MB-MEASURE-DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-seq", type=int, default=256)
    ap.add_argument("--positions", type=int, default=32)
    ap.add_argument("--windows", type=int, nargs="+", default=[16, 64, 127])
    ap.add_argument("--K", type=int, default=600)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--math-sdpa", action="store_true")
    ap.add_argument("--controls-only", action="store_true",
                    help="pre-lock check: random-groups, self and identical-copies controls only, with their noise; "
                         "no real-sequence correlations and no SEQ/IND arms")
    ap.add_argument("--smoke", action="store_true")
    cfg = ap.parse_args()
    if cfg.smoke:
        cfg.n_seq, cfg.positions, cfg.K, cfg.n_boot, cfg.windows = 6, 8, 20, 50, [16, 127]
    if cfg.math_sdpa:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        sdpa_kernel(SDPBackend.MATH).__enter__()
    dev = device()
    data = Data(0)
    pool = np.flatnonzero(np.isin(data.article, data.pools["heldout"]))
    model = GPT().to(dev)
    model.load_state_dict(torch.load(cfg.ckpt, map_location=dev))
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    t0 = time.time()
    err_pt, err_ind = check_exact(model, data, dev, int(rng.choice(pool)))
    print(json.dumps({"check_exact": {"per_token_vs_seq": err_pt, "ind_vs_seq": err_ind}}), flush=True)

    def grads_at(row, positions):
        x = data.tensor(np.array([row]), dev)[0]
        return per_token_grads(model, x, torch.as_tensor(positions, device=dev))

    if cfg.controls_only:
        return controls_only(cfg, model, data, dev, rng, grads_at, pool, out, t0)

    # ρ(Δ): real sequences (one sequence per article, distinct articles)
    arts = rng.choice(data.pools["heldout"], cfg.n_seq, replace=False)
    real = SeqStats()
    for a in arts:
        pos = np.sort(rng.choice(T_MAX, cfg.positions, replace=False))
        real.add(grads_at(rng.choice(data.by_article[a]), pos), pos)
    # pseudo: each "sequence" is P tokens from P different articles
    pseudo = SeqStats()
    for _ in range(max(2, cfg.n_seq // 4)):
        pos = np.sort(rng.choice(T_MAX, cfg.positions, replace=False))
        g = torch.cat([grads_at(rng.choice(data.by_article[b]), [p])
                       for b, p in zip(rng.choice(data.pools["heldout"], cfg.positions, replace=False), pos)])
        pseudo.add(g, pos)
    # self: the same token P times
    selfc = SeqStats()
    for _ in range(8):
        p = int(rng.integers(T_MAX))
        selfc.add(grads_at(rng.choice(pool), [p] * 4), np.array([p, p, p, p]))

    res = {"ckpt": cfg.ckpt, "config": vars(cfg), "lag_bins": LAG_BINS, "windows": {},
           "check_exact": {"per_token_vs_seq": err_pt, "ind_vs_seq": err_ind}}
    G = real.baseline()
    Gp = pseudo.baseline()
    brng = np.random.default_rng(2)
    for T in cfg.windows:
        c = real.curve(T, G)
        boots = [real.curve(T, G, brng.integers(0, len(real.grams), len(real.grams))) for _ in range(cfg.n_boot)]
        rb = np.array([b["rho_bins"] for b in boots])
        db = np.array([b["deff_pred"] for b in boots])
        c["rho_ci95"] = np.nanpercentile(rb, [2.5, 97.5], axis=0).T.tolist()
        c["deff_pred_ci95"] = np.percentile(db, [2.5, 97.5]).tolist()
        c["tau_over_T"] = c["deff_pred"]
        c["pseudo_rho_bins"] = pseudo.curve(T, Gp)["rho_bins"]
        res["windows"][str(T)] = c
    res["G_over_sigma2"] = G / res["windows"][str(cfg.windows[-1])]["sigma2"]
    res["self_rho"] = (np.mean([g[0, 1:].mean() for g in selfc.grams]) - G) / \
                      (np.mean([np.trace(g) / 4 for g in selfc.grams]) - G)

    # measured DEFF(T) and the X control
    def seq_gen(T):
        return lambda: seq_batch_grad(model, data, np.array([rng.choice(data.by_article[a])
                                      for a in rng.choice(data.pools["heldout"], B_SEQ, replace=False)]), T, dev)

    def ind_gen(T):
        def g():
            pos = np.repeat(np.arange(T), B_SEQ)
            rows = np.array([rng.choice(data.by_article[a]) for a in rng.choice(data.pools["heldout"], len(pos), replace=False)])
            return ind_batch_grad(model, data, rows, pos, dev)
        return g

    for T in cfg.windows:
        vs, vi = var_of(seq_gen(T), cfg.K), var_of(ind_gen(T), cfg.K)
        res["windows"][str(T)]["measured"] = ratio(vs, vi)

    def x_gen():
        arts_ = rng.choice(data.pools["heldout"], B_SEQ, replace=False)
        rows = np.repeat(np.array([rng.choice(data.by_article[a]) for a in arts_]), 16)
        pos = np.repeat(rng.integers(0, T_MAX, B_SEQ), 16)
        return ind_batch_grad(model, data, rows, pos, dev)

    def x_ref():
        pos = rng.integers(0, T_MAX, B_SEQ * 16)
        rows = np.array([rng.choice(data.by_article[a]) for a in rng.choice(data.pools["heldout"], len(pos), replace=False)])
        return ind_batch_grad(model, data, rows, pos, dev)

    res["X"] = ratio(var_of(x_gen, cfg.K), var_of(x_ref, cfg.K))
    res["seconds"] = time.time() - t0
    (out / "result.json").write_text(json.dumps(res, indent=2))
    w = res["windows"]
    print(json.dumps({"ckpt": Path(cfg.ckpt).name,
                      **{f"T{T}_pred_meas": [round(w[str(T)]["deff_pred"], 2), round(w[str(T)]["measured"]["deff"], 2)]
                         for T in cfg.windows},
                      "rho_lag1": round(w[str(cfg.windows[-1])]["rho_bins"][0], 4),
                      "rho_lag97_126": round(w[str(cfg.windows[-1])]["rho_bins"][-1], 4),
                      "X": round(res["X"]["deff"], 2), "self": round(res["self_rho"], 4),
                      "pseudo_max": round(float(np.nanmax(np.abs(w[str(cfg.windows[-1])]["pseudo_rho_bins"]))), 4),
                      "seconds": round(res["seconds"])}), flush=True)
    print("MB-MEASURE-DONE", flush=True)


if __name__ == "__main__":
    main()
