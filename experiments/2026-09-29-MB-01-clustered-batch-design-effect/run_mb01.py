"""MB-01: train the tiny GPT once, and at each snapshot measure ρ and the design effect (CARD §2-§3).

Writes out/rho_by_snapshot.json (the file every §3 commitment points at), out/log.jsonl and
out/ckpt_<step>.pt. Measurement batches are drawn with a fresh default_rng(1) at every snapshot,
so each snapshot measures the same clusters and batches and the trend is not sampling noise.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from grads import GROUPS, group_of, per_example_grads
from model import GPT, lm_loss

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "mb01"
OUT = HERE / "out"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"

B, M = 64, 8
STEPS = 5000
SNAPSHOTS = (0, 100, 500, 1500, 5000)
LR = 3e-4
N_CLUSTERS = 64
K = 1000
BLOCKS = 10          # K batches split into 10 blocks of 100, for the DEFF standard error
N_BOOT = 2000

chunks = np.load(DATA / "chunks.npy")
article = np.load(DATA / "article.npy")
split = np.load(DATA / "split.npy")
train_idx = np.flatnonzero(split[article] == 0)
pool_idx = np.flatnonzero(split[article] == 1)
pool_articles = np.unique(article[pool_idx])
by_article = {a: pool_idx[article[pool_idx] == a] for a in pool_articles}


def to_dev(rows):
    return torch.from_numpy(chunks[rows].astype(np.int64)).to(DEV)


# ---------- batch arms, all drawn from the held-out measurement pool ----------

def arm_S(rng, n=B):
    """n chunks from n different articles."""
    arts = rng.choice(pool_articles, n, replace=False)
    return np.array([rng.choice(by_article[a]) for a in arts])


def cluster_D(rng, a):
    return rng.choice(by_article[a], M, replace=False)


def arm_D(rng):
    """8 articles × 8 different chunks each."""
    return np.concatenate([cluster_D(rng, a) for a in rng.choice(pool_articles, B // M, replace=False)])


def arm_X(rng):
    """8 chunks × 8 identical copies."""
    return np.repeat(arm_S(rng, B // M), M)


# ---------- ρ with a cluster bootstrap ----------

def rho_arm(model, rng, kind):
    """Per-example gradients for N_CLUSTERS clusters -> ρ per group with a bootstrap 95% CI."""
    arts = rng.choice(pool_articles, N_CLUSTERS * (M if kind == "pseudo" else 1), replace=False)
    sums = {g: [] for g in GROUPS}
    g2 = {g: np.zeros(N_CLUSTERS) for g in GROUPS}
    for k in range(N_CLUSTERS):
        if kind == "D":
            rows = cluster_D(rng, arts[k])
        elif kind == "X":
            rows = np.repeat(rng.choice(by_article[arts[k]]), M)
        else:  # pseudo: 8 chunks from 8 different articles
            rows = np.array([rng.choice(by_article[a]) for a in arts[k * M:(k + 1) * M]])
        pe = per_example_grads(model, to_dev(rows))
        for g in ("embed", "blocks"):
            x = pe[g]
            sums[g].append(x.sum(0).float().cpu())
            g2[g][k] = (x.double() if x.device.type == "cpu" else x.float().cpu().double()).pow(2).sum().item()
        del pe
    gram = {}
    for g in ("embed", "blocks"):
        s = torch.stack(sums[g]).double()
        gram[g] = (s @ s.T).numpy()
        del s
    gram["all"] = gram["embed"] + gram["blocks"]
    g2["all"] = g2["embed"] + g2["blocks"]

    def estimate(g, w):
        G_, d = gram[g], np.diag(gram[g])
        n = w.sum() * M
        M2 = (w * g2[g]).sum() / n
        c = (w * (d - g2[g])).sum() / (w.sum() * M * (M - 1))
        cross = w @ G_ @ w - (w * w * d).sum()
        G = cross / (n * n - (w * w).sum() * M * M)
        return (c - G) / (M2 - G), M2, c, G

    out = {}
    brng = np.random.default_rng(2)
    for g in GROUPS:
        rho, M2, c, G = estimate(g, np.ones(N_CLUSTERS))
        boots = [estimate(g, np.bincount(brng.integers(0, N_CLUSTERS, N_CLUSTERS), minlength=N_CLUSTERS))[0]
                 for _ in range(N_BOOT)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[g] = {"rho": rho, "ci95": [lo, hi], "M2": M2, "c": c, "G": G, "sigma2": M2 - G}
    return out


# ---------- measured DEFF from K batch-mean gradients per arm ----------

def batch_grad(model, rows):
    model.zero_grad(set_to_none=True)
    lm_loss(model, to_dev(rows)).backward()
    return torch.cat([p.grad.reshape(-1) for p in model.parameters()]).double().cpu() \
        if DEV == "cpu" else torch.cat([p.grad.reshape(-1).float().cpu() for p in model.parameters()]).double()


def measured_var(model, rng, arm):
    """Trace variance of the batch-mean gradient: overall, and per block of K/BLOCKS batches."""
    per = K // BLOCKS
    tot_s, tot_q, block_vars = 0, 0.0, []
    for _ in range(BLOCKS):
        s, q = 0, 0.0
        for _ in range(per):
            b = batch_grad(model, arm(rng))
            s = s + b
            q += (b * b).sum().item()
        block_vars.append((q - (s * s).sum().item() / per) / (per - 1))
        tot_s, tot_q = tot_s + s, tot_q + q
    return (tot_q - (tot_s * tot_s).sum().item() / K) / (K - 1), block_vars


def deff(var_arm, var_S, blocks_arm, blocks_S):
    r = np.array(blocks_arm) / np.array(blocks_S)
    return {"deff": var_arm / var_S, "block_se": float(r.std(ddof=1) / math.sqrt(len(r)))}


# ---------- training loop with snapshots ----------

def val_loss(model, rng):
    model.eval()
    with torch.no_grad():
        l = np.mean([lm_loss(model, to_dev(rng.choice(pool_idx, B))).item() for _ in range(8)])
    model.train()
    return float(l)


def measure(model, step, train_loss, results):
    t0 = time.time()
    rng = np.random.default_rng(1)
    snap = {"step": step, "train_loss": train_loss, "val_loss": val_loss(model, np.random.default_rng(3))}
    for kind, key in (("D", "arm_D"), ("X", "arm_X"), ("pseudo", "pseudo")):
        snap[key] = {"rho": rho_arm(model, rng, kind)}
    vS, bS = measured_var(model, rng, arm_S)
    vD, bD = measured_var(model, rng, arm_D)
    vX, bX = measured_var(model, rng, arm_X)
    snap["arm_S"] = {"var": vS}
    snap["arm_D"]["measured"] = {"var": vD, **deff(vD, vS, bD, bS)}
    snap["arm_X"]["measured"] = {"var": vX, **deff(vX, vS, bX, bS)}
    for key in ("arm_D", "arm_X", "pseudo"):
        snap[key]["predicted_deff"] = 1 + (M - 1) * snap[key]["rho"]["all"]["rho"]
    snap["rho_embed"] = snap["arm_D"]["rho"]["embed"]["rho"]
    snap["rho_blocks"] = snap["arm_D"]["rho"]["blocks"]["rho"]
    snap["seconds"] = time.time() - t0
    results.append(snap)
    (OUT / "rho_by_snapshot.json").write_text(json.dumps(results, indent=2))
    torch.save(model.state_dict(), OUT / f"ckpt_{step}.pt")
    print(json.dumps({k: snap[k] for k in ("step", "train_loss", "val_loss", "rho_embed", "rho_blocks", "seconds")}),
          "rho_D", round(snap["arm_D"]["rho"]["all"]["rho"], 4), snap["arm_D"]["rho"]["all"]["ci95"],
          "DEFF_D pred/meas", round(snap["arm_D"]["predicted_deff"], 3), round(snap["arm_D"]["measured"]["deff"], 3),
          "DEFF_X meas", round(snap["arm_X"]["measured"]["deff"], 3), flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = GPT().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))
    results, recent = [], []
    log = open(OUT / "log.jsonl", "w")
    for step in range(STEPS + 1):
        if step in SNAPSHOTS:
            measure(model, step, float(np.mean(recent[-50:])) if recent else None, results)
        if step == STEPS:
            break
        loss = lm_loss(model, to_dev(rng.choice(train_idx, B)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        recent.append(loss.item())
        if step % 100 == 0:
            log.write(json.dumps({"step": step, "loss": recent[-1], "lr": sched.get_last_lr()[0]}) + "\n")
            log.flush()


if __name__ == "__main__":
    main()
