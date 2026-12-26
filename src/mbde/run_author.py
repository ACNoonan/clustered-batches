"""MB-03 runner: train the MB tiny GPT on PG-19 and measure document- and author-level ρ.

    python -m mbde.run_author --seed 0 --out experiments/<dir>/out/seed0 [--smoke]

Data (data/pg19/, from MB-03's prepare_pg19.py): chunks of whole works, each work one author;
120 held-out authors × 8 works are never trained on and are the only measurement pool.

Arms, all B = 64, all from held-out authors:
  S     64 chunks from 64 different authors (one random work each)        reference for DEFF
  DOC   8 authors × 1 work × 8 chunks                                      ρ_doc
  AUTH  8 authors × 8 works × 1 chunk                                      ρ_author
  NEST  4 authors × 4 works × 4 chunks                                     the formula's test
  X     8 chunks × 8 identical copies                                      instrument, DEFF = 8
  pseudo  8 chunks from 8 different authors per group                      instrument, ρ ≈ 0
ρ_doc and ρ_author come from 64 clusters each (DOC: one work per cluster, 64 distinct authors;
AUTH: one author per cluster, 64 distinct authors). Predicted NEST DEFF = 1 + 3ρ_doc + 12ρ_author.
Measurement batches use default_rng(1) at every snapshot.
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
from .run import B, LR, M, batch_grad, deff, device

ROOT = Path(__file__).resolve().parents[2]


class PG19:
    def __init__(self):
        d = ROOT / "data" / "pg19"
        self.chunks = np.load(d / "chunks.npy")
        self.work = np.load(d / "book.npy")
        split = np.load(d / "split.npy")
        self.author_of_work = np.load(d / "author.npy")
        self.train_idx = np.flatnonzero(split[self.work] == 0)
        self.held_idx = np.flatnonzero(split[self.work] == 1)
        held_works = np.flatnonzero(split == 1)
        self.chunks_of_work = {w: np.flatnonzero(self.work == w) for w in held_works}
        self.works_of_author = {}
        for w in held_works:
            self.works_of_author.setdefault(int(self.author_of_work[w]), []).append(w)
        self.authors = np.array(sorted(self.works_of_author))

    def tensor(self, rows, dev):
        return torch.from_numpy(self.chunks[rows].astype(np.int64)).to(dev)

    # ---- arms ----
    def chunk_of(self, rng, w):
        return rng.choice(self.chunks_of_work[w])

    def arm_S(self, rng, n=B):
        """Reference batch: n independent draws from the arms' own marginal (author uniform, with
        replacement; then work; then chunk). Since MB-03b. MB-03 used a simple random sample of
        chunks, which weights prolific authors' long books: var(SRS)/var(matched) = 1.72 at its
        step-5,000 checkpoint, and every measured DEFF was off by that factor. Distinct authors
        without replacement (the first draft) shrink the variance instead. With replacement does
        neither."""
        return np.array([self.chunk_of(rng, rng.choice(self.works_of_author[a]))
                         for a in rng.choice(self.authors, n, replace=True)])

    def distinct_authors(self, rng, n):
        """n chunks from n distinct authors (arm X's chunk sources)."""
        return np.array([self.chunk_of(rng, rng.choice(self.works_of_author[a]))
                         for a in rng.choice(self.authors, n, replace=False)])

    def nested(self, rng, A, d, c):
        rows = []
        for a in rng.choice(self.authors, A, replace=False):
            for w in rng.choice(self.works_of_author[a], d, replace=False):
                rows.extend(rng.choice(self.chunks_of_work[w], c, replace=False))
        return np.array(rows)

    def arm_DOC(self, rng):
        return self.nested(rng, 8, 1, 8)

    def arm_AUTH(self, rng):
        return self.nested(rng, 8, 8, 1)

    def arm_NEST(self, rng):
        return self.nested(rng, 4, 4, 4)

    def arm_X(self, rng):
        return np.repeat(self.distinct_authors(rng, B // M), M)


def rho_clusters(model, data, rng, kind, n_clusters, n_boot, dev):
    if kind == "pseudo":
        return rho_pseudo_sets(model, data, rng, n_clusters, n_boot, dev)
    authors = rng.choice(data.authors, n_clusters, replace=False)
    st = GramStats(n_clusters, M)
    for a in authors:
        if kind == "DOC":
            rows = rng.choice(data.chunks_of_work[rng.choice(data.works_of_author[a])], M, replace=False)
        elif kind == "AUTH":
            rows = np.array([data.chunk_of(rng, w) for w in rng.choice(data.works_of_author[a], M, replace=False)])
        else:  # X
            rows = np.repeat(data.chunk_of(rng, rng.choice(data.works_of_author[a])), M)
        st.add(per_example_grads(model, data.tensor(rows, dev)))
    return st.result(n_boot=n_boot)


def rho_pseudo_sets(model, data, rng, n_clusters, n_boot, dev):
    """Random-groups control: each set is len(authors) // 8 groups of 8 all-distinct authors (15 for
    120 held-out authors), sets independent, enough sets to cover n_clusters groups (5 × 15 = 75).
    No author appears twice within a set, so no same-author pair enters a set's baseline."""
    per_set = len(data.authors) // M
    n_sets = -(-n_clusters // per_set)
    results = []
    for _ in range(n_sets):
        authors = rng.choice(data.authors, per_set * M, replace=False)
        st = GramStats(per_set, M)
        for k in range(per_set):
            rows = np.array([data.chunk_of(rng, rng.choice(data.works_of_author[b]))
                             for b in authors[k * M:(k + 1) * M]])
            st.add(per_example_grads(model, data.tensor(rows, dev)))
        results.append(st.result(n_boot=n_boot, keep_boot=True, seed=2 + len(results)))
    return average_sets(results)


def measured_var(model, data, rng, arm, K, dev, blocks=10):
    per = K // blocks
    tot_s, tot_q, block_vars = 0, 0.0, []
    for _ in range(blocks):
        s, q = 0, 0.0
        for _ in range(per):
            b = batch_grad(model, data, arm(rng), dev)
            s = s + b
            q += (b @ b).item()
        block_vars.append((q - (s @ s).item() / per) / (per - 1))
        tot_s, tot_q = tot_s + s, tot_q + q
    return (tot_q - (tot_s @ tot_s).item() / K) / (K - 1), block_vars


def measure(model, data, cfg, dev):
    rng = np.random.default_rng(1)
    out = {k: {"rho": rho_clusters(model, data, rng, k,
                                   cfg.pseudo_groups if k == "pseudo" else cfg.n_clusters, cfg.n_boot, dev)}
           for k in ("DOC", "AUTH", "X", "pseudo")}
    rd, ra = out["DOC"]["rho"]["all"]["rho"], out["AUTH"]["rho"]["all"]["rho"]
    v = {}
    for name, arm in (("S", data.arm_S), ("DOC", data.arm_DOC), ("AUTH", data.arm_AUTH),
                      ("NEST", data.arm_NEST), ("X", data.arm_X)):
        k = cfg.K if name in ("S", "NEST", "X") else cfg.K_minor   # the gate reads S, NEST and X
        v[name] = measured_var(model, data, rng, arm, k, dev)
    out["S"] = {"var": v["S"][0]}
    out.setdefault("NEST", {})
    for name in ("DOC", "AUTH", "NEST", "X"):
        out[name]["measured"] = {"var": v[name][0], **deff(v[name][0], v["S"][0], v[name][1], v["S"][1])}
    out["DOC"]["predicted_deff"] = 1 + (M - 1) * rd
    out["AUTH"]["predicted_deff"] = 1 + (M - 1) * ra
    out["NEST"]["predicted_deff"] = 1 + 3 * rd + 12 * ra
    out["NEST"]["predicted_deff_without_author"] = 1 + 3 * rd
    out["X"]["predicted_deff"] = 1 + (M - 1) * out["X"]["rho"]["all"]["rho"]
    out["rho_doc_embed"] = out["DOC"]["rho"]["embed"]["rho"]
    out["rho_doc_blocks"] = out["DOC"]["rho"]["blocks"]["rho"]
    out["rho_author_embed"] = out["AUTH"]["rho"]["embed"]["rho"]
    out["rho_author_blocks"] = out["AUTH"]["rho"]["blocks"]["rho"]
    return out


def val_loss(model, data, dev):
    rng = np.random.default_rng(3)
    model.eval()
    with torch.no_grad():
        l = np.mean([lm_loss(model, data.tensor(rng.choice(data.held_idx, B), dev)).item() for _ in range(8)])
    model.train()
    return float(l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--snapshots", type=int, nargs="+", default=[0, 1500, 5000])
    ap.add_argument("--n-clusters", type=int, default=64)
    ap.add_argument("--K", type=int, default=1000, help="batches for S, NEST and X")
    ap.add_argument("--K-minor", type=int, default=None, help="batches for DOC and AUTH (default: --K)")
    ap.add_argument("--pseudo-groups", type=int, default=150,
                    help="random-groups control size: sets of 15 distinct-author groups, 150 -> 10 sets")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--math-sdpa", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    cfg = ap.parse_args()
    if cfg.smoke:
        cfg.steps, cfg.snapshots, cfg.n_clusters, cfg.K, cfg.K_minor, cfg.n_boot, cfg.pseudo_groups = \
            20, [0, 20], 4, 20, 20, 50, 15
    if cfg.K_minor is None:
        cfg.K_minor = cfg.K
    if cfg.math_sdpa:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        sdpa_kernel(SDPBackend.MATH).__enter__()

    dev = device()
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    data = PG19()
    (out / "config.json").write_text(json.dumps({**vars(cfg), "device": dev, "train_chunks": int(len(data.train_idx)),
                                                 "held_chunks": int(len(data.held_idx)),
                                                 "held_authors": int(len(data.authors))}, indent=2))
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = GPT().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, cfg.steps) / cfg.steps)))
    results, recent = [], []
    log = open(out / "log.jsonl", "w")
    for step in range(cfg.steps + 1):
        if step in cfg.snapshots:
            t0 = time.time()
            snap = {"step": step, "train_loss": float(np.mean(recent[-50:])) if recent else None,
                    "val_loss": val_loss(model, data, dev), **measure(model, data, cfg, dev)}
            snap["seconds"] = time.time() - t0
            results.append(snap)
            (out / "rho_by_snapshot.json").write_text(json.dumps(results, indent=2))
            torch.save(model.state_dict(), out / f"ckpt_{step}.pt")
            print(json.dumps({"step": step, "val_loss": round(snap["val_loss"], 3), "seconds": round(snap["seconds"]),
                              "rho_doc": round(snap["DOC"]["rho"]["all"]["rho"], 4),
                              "rho_author": round(snap["AUTH"]["rho"]["all"]["rho"], 4),
                              "nest_pred": round(snap["NEST"]["predicted_deff"], 3),
                              "nest_meas": round(snap["NEST"]["measured"]["deff"], 3),
                              "deff_X": round(snap["X"]["measured"]["deff"], 3)}), flush=True)
        if step == cfg.steps:
            break
        loss = lm_loss(model, data.tensor(rng.choice(data.train_idx, B), dev))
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
