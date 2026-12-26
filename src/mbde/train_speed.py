"""MB-06 trainer: steps to a target validation loss, for one batch composition.

    python -m mbde.train_speed --arm shuf --B 32 --seed 0 --out runs/shuf32_s0
    python -m mbde.train_speed --arm clus --B 64 --m 8 --seed 0 --out runs/clus8_s0
    add --smoke for a seconds-long end-to-end pass

Every arm draws an article uniformly from the training articles with >= MIN_CHUNKS chunks, then a
chunk uniformly within it, so each sequence has the same marginal in every arm (MB-03's lesson: a
reference sampled differently from the arms voids the comparison). The arms differ only in how
sequences are grouped inside one batch:

  shuf    B distinct articles, one chunk each
  clus    B/m distinct articles, m distinct chunks each
  pseudo  B/m groups of m distinct articles, one chunk each (shuf through the grouped path; control)
  copies  B/m distinct chunks, each repeated m times (worth exactly B/m sequences; control)

The model initialisation depends on --seed alone and is shared by every arm of a seed. The data
stream is separate for each (seed, arm, batch size, cluster size).

Constant learning rate after a linear warmup, so progress is not tied to a step budget. Validation
loss is read every --eval-every steps on one fixed set of held-out chunks, drawn with the same
marginal. The run stops once the lowest target has been met at two consecutive evaluations.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .model import GPT, SIZES, lm_loss
from .run import device

ROOT = Path(__file__).resolve().parents[2]
MIN_CHUNKS = 16
ARMS = ("shuf", "clus", "pseudo", "copies")


class Pool:
    """Articles with >= min_chunks chunks: `train` (split 0) and `val` (split 1, never trained on)."""

    def __init__(self, min_chunks=MIN_CHUNKS):
        d = ROOT / "data" / "mb01"
        self.chunks = np.load(d / "chunks.npy")
        article = np.load(d / "article.npy")
        split = np.load(d / "split.npy")
        self._order = np.argsort(article, kind="stable")
        self._start = np.searchsorted(article[self._order], np.arange(len(split) + 1))
        n_per = np.diff(self._start)
        self.train = np.flatnonzero((split == 0) & (n_per >= min_chunks))
        self.val = np.flatnonzero((split == 1) & (n_per >= min_chunks))

    def of(self, a):
        return self._order[self._start[a]:self._start[a + 1]]

    def tensor(self, rows, dev):
        return torch.from_numpy(self.chunks[rows].astype(np.int64)).to(dev)


def one_each(pool, arts, rng):
    return np.array([rng.choice(pool.of(a)) for a in arts])


def draw(pool, arts_from, arm, B, m, rng):
    if arm == "shuf":
        return one_each(pool, rng.choice(arts_from, B, replace=False), rng)
    if arm == "pseudo":
        groups = rng.choice(arts_from, B, replace=False).reshape(B // m, m)
        return np.concatenate([one_each(pool, g, rng) for g in groups])
    arts = rng.choice(arts_from, B // m, replace=False)
    if arm == "clus":
        return np.concatenate([rng.choice(pool.of(a), m, replace=False) for a in arts])
    return np.repeat(one_each(pool, arts, rng), m)  # copies


def val_set(pool, n):
    """n held-out chunks, article uniform (with replacement) then chunk, default_rng(3)."""
    rng = np.random.default_rng(3)
    return one_each(pool, rng.choice(pool.val, n, replace=True), rng)


def val_loss(model, pool, rows, dev, bs=256):
    model.eval()
    with torch.no_grad():
        tot = sum(lm_loss(model, pool.tensor(rows[i:i + bs], dev)).item() * len(rows[i:i + bs])
                  for i in range(0, len(rows), bs))
    model.train()
    return tot / len(rows)


def crossing(evals, target):
    """Step at which validation loss first meets `target`, linearly interpolated between the
    first evaluation at or below it and the one before. None if never met."""
    for i, e in enumerate(evals):
        if e["val_loss"] <= target:
            if i == 0:
                return float(e["step"])
            p = evals[i - 1]
            f = (p["val_loss"] - target) / (p["val_loss"] - e["val_loss"])
            return float(p["step"] + f * (e["step"] - p["step"]))
    return None


def accumulate(model, pool, rows, micro, dev):
    """Backward over `rows` in slices of `micro`, each slice's mean loss weighted by its share, so
    the summed gradient is the gradient of the full batch's mean loss (MB-17: a batch of 512 has
    13 GB of fp32 logits). Returns the full-batch loss as a tensor."""
    tot = 0.0
    for i in range(0, len(rows), micro):
        part = rows[i:i + micro]
        l = lm_loss(model, pool.tensor(part, dev)) * (len(part) / len(rows))
        l.backward()
        tot += l.item()
    return torch.tensor(tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--m", type=int, default=8, help="cluster size; ignored by shuf")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--targets", type=float, nargs="+", default=[5.2, 4.7])
    ap.add_argument("--max-steps", type=int, default=30000)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--val-n", type=int, default=1024)
    ap.add_argument("--save-steps", type=int, nargs="*", default=[])
    ap.add_argument("--micro", type=int, default=0, help="accumulate gradients over slices of this many sequences; 0 = one pass")
    ap.add_argument("--size", default="16m", choices=sorted(SIZES), help="model shape (MB-29); 16m is the MB-01 model, as before")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast on CUDA for the training step (MB-29); off is fp32 as before")
    ap.add_argument("--smoke", action="store_true")
    cfg = ap.parse_args()
    if cfg.smoke:
        cfg.max_steps, cfg.eval_every, cfg.val_n, cfg.warmup, cfg.targets = 40, 10, 64, 5, [10.6]
    if cfg.arm != "shuf" and cfg.B % cfg.m:
        ap.error("--B must be a multiple of --m")
    if cfg.amp and cfg.micro:
        ap.error("--amp is not wired through --micro")

    dev = device()
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    pool = Pool()
    vrows = val_set(pool, cfg.val_n)
    (out / "config.json").write_text(json.dumps({**vars(cfg), "device": dev, "train_articles": len(pool.train),
                                                 "val_articles": len(pool.val)}, indent=2))

    torch.manual_seed(cfg.seed)
    # One data stream per (seed, arm, batch size, cluster size). A stream keyed on the seed alone made
    # pseudo draw shuf's exact batches and copies draw shuf's batch doubled, so neither control could fail.
    rng = np.random.default_rng([cfg.seed, ARMS.index(cfg.arm), cfg.B, 0 if cfg.arm == "shuf" else cfg.m])
    model = (GPT() if cfg.size == "16m" else GPT(**SIZES[cfg.size])).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg.warmup))
    low = min(cfg.targets)
    evals, recent, train_s, met = [], [], 0.0, 0
    log = open(out / "log.jsonl", "w")
    for step in range(cfg.max_steps + 1):
        if step % cfg.eval_every == 0:
            e = {"step": step, "val_loss": val_loss(model, pool, vrows, dev),
                 "train_loss": float(np.mean(recent[-cfg.eval_every:])) if recent else None,
                 "train_seconds": round(train_s, 2)}
            evals.append(e)
            log.write(json.dumps(e) + "\n")
            log.flush()
            if step % (cfg.eval_every * 10) == 0:
                print(json.dumps(e), flush=True)
            met = met + 1 if e["val_loss"] <= low else 0
            if met == 2:
                break
        if step in cfg.save_steps:
            torch.save(model.state_dict(), out / f"ckpt_{step}.pt")
        if step == cfg.max_steps:
            break
        t0 = time.time()
        if cfg.micro:
            rows = draw(pool, pool.train, cfg.arm, cfg.B, cfg.m, rng)
            opt.zero_grad(set_to_none=True)
            loss = accumulate(model, pool, rows, cfg.micro, dev)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.amp and dev == "cuda"):
                loss = lm_loss(model, pool.tensor(draw(pool, pool.train, cfg.arm, cfg.B, cfg.m, rng), dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
        opt.step()
        sched.step()
        recent.append(loss.item())
        train_s += time.time() - t0
    res = {"arm": cfg.arm, "B": cfg.B, "m": cfg.m, "seed": cfg.seed, "steps_run": evals[-1]["step"],
           "train_seconds": round(train_s, 1),
           "steps_to_target": {str(t): crossing(evals, t) for t in cfg.targets}}
    (out / "result.json").write_text(json.dumps(res, indent=2))
    print("MB-SPEED-DONE", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
