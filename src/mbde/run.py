"""Train the MB tiny GPT once and measure ρ and the design effect at snapshots, per pool.

    python -m mbde.run --seed 1 --out experiments/<dir>/out/seed1                 # MB-01b
    python -m mbde.run --seed 0 --familiar-n 200 --familiar-per-batch 8 \\
                       --pools heldout familiar --out experiments/<dir>/out/seed0  # MB-02
    add --smoke for a seconds-long end-to-end pass (tiny counts, 2 snapshots)

With --familiar-n 0 and --pools heldout, training and measurement reproduce MB-01's run_mb01.py
exactly except for the seed. Results are flushed to <out>/rho_by_snapshot.json after every
snapshot, so a crash at snapshot N keeps snapshots 1..N−1.

Pools:
  heldout   MB-01's 1,352 held-out articles (split == 1), never trained on
  familiar  --familiar-n eligible training articles, drawn with default_rng(4); every training
            batch takes --familiar-per-batch of its 64 chunks from them, the rest from the
            ordinary training pool (which excludes them)
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .grads import GramStats, average_sets, per_example_grads
from .model import GPT, lm_loss

ROOT = Path(__file__).resolve().parents[2]
B, M, LR = 64, 8, 3e-4


def device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Data:
    def __init__(self, familiar_n, dose_sets=()):
        """dose_sets: [(name, n_articles, per_batch)], drawn with default_rng(5), disjoint from the
        `familiar` set (default_rng(4), MB-02) and from each other. Each becomes a pool."""
        d = ROOT / "data" / "mb01"
        self.chunks = np.load(d / "chunks.npy")
        self.article = np.load(d / "article.npy")
        split = np.load(d / "split.npy")
        n_per = np.bincount(self.article, minlength=len(split))
        heldout = np.flatnonzero(split == 1)
        eligible_train = np.flatnonzero((split == 0) & (n_per >= M))
        familiar = (np.random.default_rng(4).choice(eligible_train, familiar_n, replace=False)
                    if familiar_n else np.array([], dtype=int))
        is_fam = np.zeros(len(split), bool)
        is_fam[familiar] = True
        self.pools = {"heldout": heldout, "familiar": familiar}
        self.dose = {}
        if dose_sets:
            total = sum(n for _, n, _ in dose_sets)
            draw = np.random.default_rng(5).choice(np.setdiff1d(eligible_train, familiar), total, replace=False)
            k = 0
            for name, n, per_batch in dose_sets:
                arts = np.sort(draw[k:k + n])
                k += n
                is_fam[arts] = True
                self.pools[name] = arts
                self.dose[name] = {"per_batch": per_batch, "idx": np.flatnonzero(np.isin(self.article, arts))}
        self.by_article = {a: np.flatnonzero(self.article == a)
                           for a in np.concatenate([p for p in self.pools.values() if len(p)])}
        train_mask = (split[self.article] == 0) & ~is_fam[self.article]
        self.train_idx = np.flatnonzero(train_mask)
        self.fam_idx = np.flatnonzero(np.isin(self.article, familiar))
        self._pool_chunks = {}

    def tensor(self, rows, dev):
        return torch.from_numpy(self.chunks[rows].astype(np.int64)).to(dev)

    def chunks_of_pool(self, pool):
        key = id(pool)
        if key not in self._pool_chunks:
            self._pool_chunks[key] = np.concatenate([self.by_article[a] for a in pool])
        return self._pool_chunks[key]


# ---------- arms, drawn within one pool of articles ----------

def arm_S(data, pool, rng, n=B):
    """Reference batch. Held-out (1,352 articles): MB-01's 64 distinct articles, where the
    finite-population shrinkage is negligible. A small pool (< 1,000 articles, the 200-article dose
    sets): 64 independent draws from the arms' own marginal (article uniform, with replacement, then
    chunk). MB-02b drew 64 distinct of 200, which shrinks the variance (identical copies read
    8.2-8.4); a simple random sample of chunks instead (briefly, before MB-02c ran) weights long
    articles and changes the marginal (MB-03's diagnosis)."""
    if len(pool) < 1000:
        return np.array([rng.choice(data.by_article[a]) for a in rng.choice(pool, n, replace=True)])
    return np.array([rng.choice(data.by_article[a]) for a in rng.choice(pool, n, replace=False)])


def arm_D(data, pool, rng):
    return np.concatenate([rng.choice(data.by_article[a], M, replace=False)
                           for a in rng.choice(pool, B // M, replace=False)])


def arm_X(data, pool, rng):
    return np.repeat(np.array([rng.choice(data.by_article[a]) for a in rng.choice(pool, B // M, replace=False)]), M)


def rho_arm(model, data, pool, rng, kind, n_clusters, n_boot, dev):
    need = n_clusters * (M if kind == "pseudo" else 1)
    if kind == "pseudo" and need > len(pool):
        return rho_pseudo_sets(model, data, pool, rng, n_clusters, n_boot, dev)
    arts = rng.choice(pool, need, replace=False)          # MB-01's draw, reproduced exactly
    st = GramStats(n_clusters, M)
    for k in range(n_clusters):
        if kind == "D":
            rows = rng.choice(data.by_article[arts[k]], M, replace=False)
        elif kind == "X":
            rows = np.repeat(rng.choice(data.by_article[arts[k]]), M)
        else:
            rows = np.array([rng.choice(data.by_article[a]) for a in arts[k * M:(k + 1) * M]])
        st.add(per_example_grads(model, data.tensor(rows, dev)))
    return st.result(n_boot=n_boot)


def rho_pseudo_sets(model, data, pool, rng, n_clusters, n_boot, dev):
    """Random-groups control for a pool too small for n_clusters × M distinct articles.

    Since MB-02c (2026-10-02). MB-02b let articles repeat across groups, which put same-article
    pairs into the cross-group baseline and biased the control negative. Here each *set* uses
    len(pool) // M groups of all-distinct articles, sets are independent, and enough sets are run
    to cover n_clusters groups in total (25 groups × 3 sets for a 200-article pool).
    """
    per_set = len(pool) // M
    n_sets = -(-n_clusters // per_set)
    results = []
    for _ in range(n_sets):
        arts = rng.choice(pool, per_set * M, replace=False)
        st = GramStats(per_set, M)
        for k in range(per_set):
            rows = np.array([rng.choice(data.by_article[a]) for a in arts[k * M:(k + 1) * M]])
            st.add(per_example_grads(model, data.tensor(rows, dev)))
        results.append(st.result(n_boot=n_boot, keep_boot=True, seed=2 + len(results)))
    return average_sets(results)


def batch_grad(model, data, rows, dev):
    model.zero_grad(set_to_none=True)
    lm_loss(model, data.tensor(rows, dev)).backward()
    g = torch.cat([p.grad.reshape(-1) for p in model.parameters()])
    return g.double() if g.device.type != "mps" else g.float().cpu().double()


def measured_var(model, data, pool, rng, arm, K, dev, blocks=10):
    per = K // blocks
    tot_s, tot_q, block_vars = 0, 0.0, []
    for _ in range(blocks):
        s, q = 0, 0.0
        for _ in range(per):
            b = batch_grad(model, data, arm(data, pool, rng), dev)
            s = s + b
            q += (b @ b).item()
        block_vars.append((q - (s @ s).item() / per) / (per - 1))
        tot_s, tot_q = tot_s + s, tot_q + q
    return (tot_q - (tot_s @ tot_s).item() / K) / (K - 1), block_vars


def deff(v_arm, v_S, b_arm, b_S):
    r = np.array(b_arm) / np.array(b_S)
    return {"deff": v_arm / v_S, "block_se": float(r.std(ddof=1) / math.sqrt(len(r)))}


def measure_pool(model, data, name, cfg, dev):
    pool = data.pools[name]
    rng = np.random.default_rng(1)  # the same clusters and batches at every snapshot
    out = {}
    for kind, key in (("D", "arm_D"), ("X", "arm_X"), ("pseudo", "pseudo")):
        out[key] = {"rho": rho_arm(model, data, pool, rng, kind, cfg.n_clusters, cfg.n_boot, dev)}
    vS, bS = measured_var(model, data, pool, rng, arm_S, cfg.K, dev)
    vD, bD = measured_var(model, data, pool, rng, arm_D, cfg.K, dev)
    vX, bX = measured_var(model, data, pool, rng, arm_X, cfg.K, dev)
    out["arm_S"] = {"var": vS}
    out["arm_D"]["measured"] = {"var": vD, **deff(vD, vS, bD, bS)}
    out["arm_X"]["measured"] = {"var": vX, **deff(vX, vS, bX, bS)}
    for key in ("arm_D", "arm_X", "pseudo"):
        out[key]["predicted_deff"] = 1 + (M - 1) * out[key]["rho"]["all"]["rho"]
    out["rho_embed"] = out["arm_D"]["rho"]["embed"]["rho"]
    out["rho_blocks"] = out["arm_D"]["rho"]["blocks"]["rho"]
    return out


def val_loss(model, data, dev):
    """Mean loss on 8 random batches of held-out chunks, default_rng(3) — as in MB-01."""
    rng = np.random.default_rng(3)
    pool_idx = np.flatnonzero(np.isin(data.article, data.pools["heldout"]))
    model.eval()
    with torch.no_grad():
        l = np.mean([lm_loss(model, data.tensor(rng.choice(pool_idx, B), dev)).item() for _ in range(8)])
    model.train()
    return float(l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--snapshots", type=int, nargs="+", default=[0, 100, 500, 1500, 5000])
    ap.add_argument("--pools", nargs="+", default=["heldout"])
    ap.add_argument("--familiar-n", type=int, default=0)
    ap.add_argument("--familiar-per-batch", type=int, default=0)
    ap.add_argument("--n-clusters", type=int, default=64)
    ap.add_argument("--K", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--dose-sets", nargs="*", default=[],
                    help="name:n_articles:per_batch, e.g. fam1:200:1 fam8:200:8 (MB-02b)")
    ap.add_argument("--math-sdpa", action="store_true",
                    help="force the math attention kernel (2.2x faster per-example grads on athena, rho equal to 1e-8)")
    ap.add_argument("--smoke", action="store_true")
    cfg = ap.parse_args()
    if cfg.smoke:
        cfg.steps, cfg.snapshots, cfg.n_clusters, cfg.K, cfg.n_boot = 20, [0, 20], 4, 20, 50

    dev = device()
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    dose_sets = [(n, int(a), int(r)) for n, a, r in (x.split(":") for x in cfg.dose_sets)]
    data = Data(cfg.familiar_n, dose_sets)
    (out / "config.json").write_text(json.dumps({**vars(cfg), "device": dev,
                                                 "train_chunks": int(len(data.train_idx)),
                                                 "familiar_chunks": int(len(data.fam_idx)),
                                                 "dose_chunks": {k: int(len(v["idx"])) for k, v in data.dose.items()}},
                                                indent=2))
    if cfg.math_sdpa:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        sdpa_kernel(SDPBackend.MATH).__enter__()

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = GPT().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, cfg.steps) / cfg.steps)))
    results, recent = [], []
    fam_seen = np.zeros(len(data.chunks), np.int32)
    log = open(out / "log.jsonl", "w")
    for step in range(cfg.steps + 1):
        if step in cfg.snapshots:
            t0 = time.time()
            snap = {"step": step, "train_loss": float(np.mean(recent[-50:])) if recent else None,
                    "val_loss": val_loss(model, data, dev)}
            if cfg.familiar_n:
                seen = fam_seen[data.fam_idx]
                snap["familiar_exposures_mean"] = float(seen.mean())
            if data.dose:
                snap["exposures"] = {k: float(fam_seen[v["idx"]].mean()) for k, v in data.dose.items()}
            for p in cfg.pools:
                snap[p] = measure_pool(model, data, p, cfg, dev)
            snap["seconds"] = time.time() - t0
            results.append(snap)
            (out / "rho_by_snapshot.json").write_text(json.dumps(results, indent=2))
            torch.save(model.state_dict(), out / f"ckpt_{step}.pt")
            print(json.dumps({"step": step, "val_loss": round(snap["val_loss"], 3), "seconds": round(snap["seconds"]),
                              **{f"rho_D_{p}": round(snap[p]["arm_D"]["rho"]["all"]["rho"], 4) for p in cfg.pools},
                              **{f"deff_X_{p}": round(snap[p]["arm_X"]["measured"]["deff"], 3) for p in cfg.pools}}),
                  flush=True)
        if step == cfg.steps:
            break
        rows = rng.choice(data.train_idx, B)
        if cfg.familiar_per_batch:
            f = rng.choice(data.fam_idx, cfg.familiar_per_batch)
            fam_seen[f] += 1
            rows = np.concatenate([rows[: B - cfg.familiar_per_batch], f])
        if data.dose:
            extra = [rng.choice(v["idx"], v["per_batch"]) for v in data.dose.values()]
            for f in extra:
                fam_seen[f] += 1
            rows = np.concatenate([rows[: B - sum(len(f) for f in extra)], *extra])
        loss = lm_loss(model, data.tensor(rows, dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        recent.append(loss.item())
        if step % 100 == 0:
            log.write(json.dumps({"step": step, "loss": recent[-1], "lr": sched.get_last_lr()[0]}) + "\n")
            log.flush()
    print("MB-RUN-DONE", flush=True)


if __name__ == "__main__":
    main()
