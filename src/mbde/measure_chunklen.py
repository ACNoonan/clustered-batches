"""MB-08: same-article gradient correlation against chunk length, at one frozen checkpoint.

    python -m mbde.measure_chunklen --ckpt data/mb04_ckpts/<name>.pt --out runs/<name>

MB-01's held-out pool and MB-01's arms (8 articles x 8 chunks), with every chunk cut to its first
T + 1 tokens, so T tokens are predicted. Pairs of chunks sit as far apart in the article as they
do at T = 127; only the length changes. For each T in --Ts:

  rho        centred same-article correlation (GramStats), truncated chunks        the gated arm
  pseudo     the same estimator on groups of 8 distinct articles; must read ~0
  measured   var(batch gradient) of arm D and of identical copies X over the reference S
  masked     127-token chunks with the loss on T evenly spaced positions: context held fixed,
             only the number of tokens averaged changes (reported, not gated)
  last       127-token chunks with the loss on the last T positions: the same count as the
             truncated arm, at the most context in place of the least (reported, not gated)

At T = 127 the truncated arm is the ordinary measurement, so it must reproduce the checkpoint's
ρ_doc. DEFF_seq(T), which the prediction T·r'/DEFF_seq(T) needs, comes from mbde.measure_tokens
run on the same checkpoint with --windows equal to --Ts.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

from .grads import GramStats
from .model import GPT, VOCAB
from .run import M, Data, arm_D, arm_S, arm_X, deff, device, measured_var, rho_arm

T_MAX = 127


class Truncated:
    """A Data view whose chunks are cut to their first T + 1 tokens."""

    def __init__(self, data, T):
        self.data, self.T = data, T
        self.by_article = data.by_article

    def tensor(self, rows, dev):
        x = self.data.tensor(rows, dev)[:, :self.T + 1]
        assert x.shape[1] == self.T + 1, (x.shape, self.T)
        return x


def masked_grads(model, idx, pos):
    """Per-example gradients of the mean loss over positions `pos` of full 127-token chunks."""
    params = {k: v.detach() for k, v in model.named_parameters()}

    def loss_one(p, x):
        logits = functional_call(model, p, (x[:-1].unsqueeze(0),))[0]
        return F.cross_entropy(logits[pos].reshape(-1, VOCAB), x[1:][pos])

    g = vmap(grad(loss_one), in_dims=(None, 0))(params, idx)
    out = {"embed": [], "blocks": []}
    for k, v in g.items():
        out["embed" if k.startswith(("wte.", "wpe.")) else "blocks"].append(v.reshape(v.shape[0], -1))
    return {k: torch.cat(v, dim=1) for k, v in out.items()}


def rho_masked(model, data, pool, rng, T, n_clusters, n_boot, dev, last=False):
    pos = np.arange(T_MAX - T, T_MAX) if last else np.linspace(0, T_MAX - 1, T).round()
    pos = torch.from_numpy(pos.astype(np.int64)).to(dev)
    arts = rng.choice(pool, n_clusters, replace=False)
    st = GramStats(n_clusters, M)
    for a in arts:
        rows = rng.choice(data.by_article[a], M, replace=False)
        st.add(masked_grads(model, data.tensor(rows, dev), pos))
    return st.result(n_boot=n_boot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--Ts", type=int, nargs="+", default=[16, 32, 64, 127])
    ap.add_argument("--K", type=int, default=600)
    ap.add_argument("--n-clusters", type=int, default=160)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--meas-seed", type=int, default=1)
    ap.add_argument("--math-sdpa", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    cfg = ap.parse_args()
    if cfg.smoke:
        cfg.K, cfg.n_clusters, cfg.n_boot, cfg.Ts = 20, 8, 50, [16, 127]
    if cfg.math_sdpa:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        math_kernel = sdpa_kernel(SDPBackend.MATH)  # held: a dropped context manager restores the flags at once
        math_kernel.__enter__()

    dev = device()
    data = Data(0)
    pool = data.pools["heldout"]
    model = GPT().to(dev)
    model.load_state_dict(torch.load(cfg.ckpt, map_location=dev))
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"ckpt": cfg.ckpt, "config": vars(cfg), "pool_articles": len(pool), "T": {}}

    for T in cfg.Ts:
        rng = np.random.default_rng([cfg.meas_seed, T])
        view = Truncated(data, T)
        r = rho_arm(model, view, pool, rng, "D", cfg.n_clusters, cfg.n_boot, dev)
        p = rho_arm(model, view, pool, rng, "pseudo", cfg.n_clusters, cfg.n_boot, dev)
        vS, bS = measured_var(model, view, pool, rng, arm_S, cfg.K, dev)
        vD, bD = measured_var(model, view, pool, rng, arm_D, cfg.K, dev)
        vX, bX = measured_var(model, view, pool, rng, arm_X, cfg.K, dev)
        e = {"rho": r["all"], "rho_embed": r["embed"]["rho"], "rho_blocks": r["blocks"]["rho"],
             "pseudo": p["all"], "predicted_deff": 1 + (M - 1) * r["all"]["rho"],
             "measured_D": {"var": vD, **deff(vD, vS, bD, bS)},
             "measured_X": {"var": vX, **deff(vX, vS, bX, bS)}, "var_S": vS}
        if T < T_MAX:
            e["masked"] = rho_masked(model, data, pool, rng, T, cfg.n_clusters, cfg.n_boot, dev)["all"]
            e["last"] = rho_masked(model, data, pool, rng, T, cfg.n_clusters, cfg.n_boot, dev, last=True)["all"]
        res["T"][str(T)] = e
        (out / "result.json").write_text(json.dumps(res, indent=2))  # flushed after every length
        lo, hi = e["rho"]["ci95"]
        print(json.dumps({"T": T, "rho": round(e["rho"]["rho"], 5), "ci95": [round(lo, 5), round(hi, 5)],
                          "pseudo": round(e["pseudo"]["rho"], 5),
                          "pseudo_ci95": [round(x, 5) for x in e["pseudo"]["ci95"]],
                          "measured_D": round(e["measured_D"]["deff"], 3),
                          "predicted_D": round(e["predicted_deff"], 3),
                          "copies_X": round(e["measured_X"]["deff"], 3),
                          "masked": round(e["masked"]["rho"], 5) if "masked" in e else None,
                          "last": round(e["last"]["rho"], 5) if "last" in e else None}), flush=True)
    print("MB-CHUNKLEN-DONE", flush=True)


if __name__ == "__main__":
    main()
