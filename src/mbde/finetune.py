"""MB-11 runner: one training arm on PG-19, measured at snapshots with the lane's ρ estimator.

    python -m mbde.finetune --arm scratch --seed 1 --out ../runs/mb11-scratch-seed1
    python -m mbde.finetune --arm full --seed 1 --init ../data/mb04_ckpts/mb01b_seed1_5000.pt --lr 1e-4 --out ...
    python -m mbde.finetune --arm lora --seed 1 --init ../data/mb04_ckpts/mb01b_seed1_5000.pt --lr 1e-3 --out ...
    add --smoke for a seconds-long end-to-end pass; --no-measure for a loss-only run (learning-rate grid)

Arms: scratch (fresh initialisation, all parameters), full (from --init, all parameters), lora
(from --init, base frozen, adapters of lora.py). Every arm trains on the same rows in the same
order within a seed: 56 chunks from the ordinary training works and 8 from the familiar pool.

Familiar pools. Two pools, a and b, are drawn with default_rng(11): 150 training works each, one
per author, the two pools sharing no author, 41 fixed chunks per work (6,150 chunks; the 304
training authors allow two pools of 150). --familiar picks the pool
that training sees (about 6.5 times per chunk over 5,000 steps); the other pool is left out of
training altogether, so it is a never-seen pool drawn the same way. Both are measured in every
run. Seed 1 with pool a and seed 2 with pool b gives each pool a familiar and a never-seen reading
on the same clusters.

Measurement. The cluster rows are drawn once per snapshot from default_rng(--meas-seed) before any
gradient is taken, so every arm with the same --meas-seed reads the same clusters. Each cluster
kind's Gram matrix is saved (gram_<step>.npz) so ratios between arms can be bootstrapped over the
shared clusters afterwards. In the lora arm every ρ is taken twice: from the adapter gradients
(what the optimizer averages) and from all 16M parameters at the merged weights.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .grads import per_example_grads
from .groups import GroupGram, rho_of_subset
from .lora import GROUPS as LORA_GROUPS
from .lora import LoraGPT, per_example_adapter_grads
from .measure_author_full import CORRUPT_BOOK_ID, drop_author_of_book
from .model import GPT, lm_loss
from .run import B, M, deff, device
from .run_author import PG19

FULL_GROUPS = ("embed", "blocks")
FAM_WORKS, FAM_CHUNKS, FAM_PER_BATCH = 150, 41, 8


class Data(PG19):
    def __init__(self, familiar):
        super().__init__()
        drop_author_of_book(self, CORRUPT_BOOK_ID)
        split = np.load(Path(__file__).resolve().parents[2] / "data" / "pg19" / "split.npy")
        train_works = np.flatnonzero(split == 0)
        by_author = {}
        for w in train_works:
            by_author.setdefault(int(self.author_of_work[w]), []).append(w)
        n_chunks = np.bincount(self.work, minlength=len(split))
        cand = {a: [w for w in ws if n_chunks[w] >= FAM_CHUNKS] for a, ws in by_author.items()}
        rng = np.random.default_rng(11)
        authors = rng.choice(sorted(a for a in cand if cand[a]), 2 * FAM_WORKS, replace=False)
        self.fam = {}
        for name, auth in (("a", authors[:FAM_WORKS]), ("b", authors[FAM_WORKS:])):
            pool = {}
            for a in auth:
                w = int(rng.choice(cand[int(a)]))
                pool[w] = np.sort(rng.choice(np.flatnonzero(self.work == w), FAM_CHUNKS, replace=False))
            self.fam[name] = pool
        self.familiar = familiar
        self.fam_idx = np.concatenate(list(self.fam[familiar].values()))
        pool_works = np.array([w for p in self.fam.values() for w in p])
        self.train_idx = self.train_idx[~np.isin(self.work[self.train_idx], pool_works)]

    def fam_clusters(self, rng, pool, n):
        works = rng.choice(sorted(self.fam[pool]), n, replace=False)
        return [rng.choice(self.fam[pool][int(w)], M, replace=False) for w in works]


def draw_clusters(data, cfg):
    """Every cluster kind's rows for one snapshot, a function of --meas-seed alone."""
    rng = np.random.default_rng(cfg.meas_seed)
    out = {}
    authors = rng.choice(data.authors, cfg.n_clusters, replace=False)
    out["DOC"] = [rng.choice(data.chunks_of_work[rng.choice(data.works_of_author[a])], M, replace=False)
                  for a in authors]
    authors = rng.choice(data.authors, cfg.n_clusters, replace=False)
    out["AUTH"] = [np.array([data.chunk_of(rng, w) for w in rng.choice(data.works_of_author[a], M, replace=False)])
                   for a in authors]
    authors = rng.choice(data.authors, cfg.n_clusters, replace=False)
    out["X"] = [np.repeat(data.chunk_of(rng, rng.choice(data.works_of_author[a])), M) for a in authors]
    for pool in ("a", "b"):
        out[f"FAM_{pool}"] = data.fam_clusters(rng, pool, cfg.n_clusters)
    per_set = len(data.authors) // M     # random groups: sets of all-distinct authors, as run_author
    for s in range(cfg.pseudo_sets):
        authors = rng.choice(data.authors, per_set * M, replace=False)
        out[f"pseudo{s}"] = [np.array([data.chunk_of(rng, rng.choice(data.works_of_author[b]))
                                       for b in authors[k * M:(k + 1) * M]]) for k in range(per_set)]
    return out


def gram_of(grad_fn, groups, data, clusters, dev):
    gg = GroupGram(list(groups), len(clusters), M)
    for rows in clusters:
        gg.add(grad_fn(data.tensor(rows, dev)))
    return gg


def summarize(gg, n_boot, seed=2):
    """ρ over all of gg's groups, with a percentile bootstrap over clusters."""
    gram, g2 = sum(gg.gram.values()), sum(gg.g2.values())
    rho, M2, c, G = rho_of_subset(gram, g2, gg.m)
    rng = np.random.default_rng(seed)
    boots = np.array([rho_of_subset(gram, g2, gg.m, np.bincount(rng.integers(0, gg.K, gg.K), minlength=gg.K))[0]
                      for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"rho": float(rho), "ci95": [float(lo), float(hi)], "se_boot": float(boots.std(ddof=1)),
            "M2": float(M2), "c": float(c), "G": float(G), "sigma2": float(M2 - G)}, boots


def rho_table(grad_fn, groups, data, clusters, cfg, dev, tag, grams):
    out = {}
    for kind in ("DOC", "AUTH", "X", "FAM_a", "FAM_b"):
        gg = gram_of(grad_fn, groups, data, clusters[kind], dev)
        out[kind], _ = summarize(gg, cfg.n_boot)
        for g in groups:
            grams[f"{tag}::{kind}::gram::{g}"], grams[f"{tag}::{kind}::g2::{g}"] = gg.gram[g], gg.g2[g]
    sets = [summarize(gram_of(grad_fn, groups, data, clusters[f"pseudo{s}"], dev), cfg.n_boot, seed=2 + s)
            for s in range(cfg.pseudo_sets)]
    boots = np.mean([b for _, b in sets], axis=0)
    out["pseudo"] = {"rho": float(np.mean([r["rho"] for r, _ in sets])), "se_boot": float(boots.std(ddof=1)),
                     "ci95": [float(x) for x in np.percentile(boots, [2.5, 97.5])],
                     "rho_per_set": [r["rho"] for r, _ in sets]}
    return out


def batch_grad(model, data, rows, dev):
    """Batch-mean gradient of the trained parameters only (the adapters, in the lora arm)."""
    model.zero_grad(set_to_none=True)
    lm_loss(model, data.tensor(rows, dev)).backward()
    g = torch.cat([p.grad.reshape(-1) for p in model.parameters() if p.requires_grad])
    return g.double() if g.device.type != "mps" else g.float().cpu().double()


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


def measure(model, data, cfg, dev, step, out_dir):
    clusters = draw_clusters(data, cfg)
    grams, out = {}, {}
    # A record of which rows were read, so "the same clusters in every arm" can be checked on disk.
    out["cluster_rows_sha"] = hashlib.sha256(
        b"".join(np.ascontiguousarray(np.concatenate(clusters[k]), dtype=np.int64).tobytes()
                 for k in sorted(clusters))).hexdigest()[:16]
    if cfg.arm == "lora":
        out["trained"] = rho_table(lambda x: per_example_adapter_grads(model, x), LORA_GROUPS, data, clusters,
                                   cfg, dev, "trained", grams)
        merged = model.merged_gpt()
        out["all_merged"] = rho_table(lambda x: per_example_grads(merged, x), FULL_GROUPS, data, clusters,
                                      cfg, dev, "all_merged", grams)
        del merged
    else:
        out["trained"] = rho_table(lambda x: per_example_grads(model, x), FULL_GROUPS, data, clusters,
                                   cfg, dev, "trained", grams)
    np.savez_compressed(out_dir / f"gram_{step}.npz", **grams)
    t = out["trained"]
    out["NEST"] = {"predicted_deff": 1 + 3 * t["DOC"]["rho"] + 12 * t["AUTH"]["rho"]}
    out["X_predicted_deff"] = 1 + (M - 1) * t["X"]["rho"]
    if cfg.K and step >= cfg.deff_from:
        rng = np.random.default_rng(cfg.meas_seed + 1000)
        v = {name: measured_var(model, data, rng, arm, cfg.K, dev)
             for name, arm in (("S", data.arm_S), ("NEST", data.arm_NEST), ("X", data.arm_X))}
        out["S"] = {"var": v["S"][0]}
        out["NEST"]["measured"] = {"var": v["NEST"][0], **deff(v["NEST"][0], v["S"][0], v["NEST"][1], v["S"][1])}
        out["X_measured"] = {"var": v["X"][0], **deff(v["X"][0], v["S"][0], v["X"][1], v["S"][1])}
    return out


def val_loss(model, data, dev):
    rng = np.random.default_rng(3)
    model.eval()
    with torch.no_grad():
        l = np.mean([lm_loss(model, data.tensor(rng.choice(data.held_idx, B), dev)).item() for _ in range(8)])
    model.train()
    return float(l)


def build(cfg, dev):
    torch.manual_seed(cfg.seed)
    model = GPT().to(dev)
    if cfg.arm == "scratch":
        return model
    model.load_state_dict(torch.load(cfg.init, map_location=dev))
    return LoraGPT(model, r=cfg.rank).to(dev) if cfg.arm == "lora" else model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("scratch", "full", "lora"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", help="starting checkpoint (full and lora)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--familiar", choices=("a", "b"), default="a")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--sched-steps", type=int, default=5000, help="length of the cosine schedule")
    ap.add_argument("--snapshots", type=int, nargs="+", default=[0, 100, 500, 1500, 5000])
    ap.add_argument("--meas-seed", type=int, default=1)
    ap.add_argument("--n-clusters", type=int, default=64)
    ap.add_argument("--pseudo-sets", type=int, default=10)
    ap.add_argument("--K", type=int, default=1000, help="batches per arm for measured DEFF (0: skip)")
    ap.add_argument("--deff-from", type=int, default=500, help="first snapshot step with measured DEFF")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--no-measure", action="store_true", help="loss only at snapshots")
    ap.add_argument("--math-sdpa", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    cfg = ap.parse_args()
    if cfg.smoke:
        cfg.steps, cfg.snapshots, cfg.n_clusters, cfg.K, cfg.n_boot, cfg.pseudo_sets, cfg.deff_from = \
            20, [0, 20], 4, 20, 50, 1, 20
    if cfg.arm != "scratch" and not cfg.init:
        ap.error("--init is required for full and lora")
    if cfg.math_sdpa:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        sdpa_kernel(SDPBackend.MATH).__enter__()

    dev = device()
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Data(cfg.familiar)
    model = build(cfg, dev)
    trained = [p for p in model.parameters() if p.requires_grad]
    (out / "config.json").write_text(json.dumps({
        **vars(cfg), "device": dev, "train_chunks": int(len(data.train_idx)),
        "familiar_chunks": int(len(data.fam_idx)), "held_authors": int(len(data.authors)),
        "trained_parameters": int(sum(p.numel() for p in trained))}, indent=2))
    rng = np.random.default_rng(cfg.seed)
    opt = torch.optim.AdamW(trained, lr=cfg.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, cfg.sched_steps) / cfg.sched_steps)))
    results, recent = [], []
    fam_seen = np.zeros(len(data.chunks), np.int32)
    log = open(out / "log.jsonl", "w")
    for step in range(cfg.steps + 1):
        if step in cfg.snapshots:
            t0 = time.time()
            snap = {"step": step, "arm": cfg.arm, "train_loss": float(np.mean(recent[-50:])) if recent else None,
                    "val_loss": val_loss(model, data, dev), "exposures_familiar": float(fam_seen[data.fam_idx].mean())}
            if not cfg.no_measure:
                snap.update(measure(model, data, cfg, dev, step, out))
            snap["seconds"] = time.time() - t0
            results.append(snap)
            (out / "rho_by_snapshot.json").write_text(json.dumps(results, indent=2))
            line = {"step": step, "arm": cfg.arm, "val_loss": round(snap["val_loss"], 3), "seconds": round(snap["seconds"])}
            if not cfg.no_measure:
                t = snap["trained"]
                line.update(rho_doc=round(t["DOC"]["rho"], 4), rho_author=round(t["AUTH"]["rho"], 4),
                            rho_fam=round(t[f"FAM_{cfg.familiar}"]["rho"], 4), rho_X=round(t["X"]["rho"], 4),
                            rho_pseudo=round(t["pseudo"]["rho"], 4))
                if "all_merged" in snap:
                    line["rho_doc_all"] = round(snap["all_merged"]["DOC"]["rho"], 4)
                if "measured" in snap["NEST"]:
                    line.update(nest_pred=round(snap["NEST"]["predicted_deff"], 3),
                                nest_meas=round(snap["NEST"]["measured"]["deff"], 3),
                                deff_X=round(snap["X_measured"]["deff"], 3))
            print(json.dumps(line), flush=True)
        if step == cfg.steps:
            break
        f = rng.choice(data.fam_idx, FAM_PER_BATCH)
        fam_seen[f] += 1
        rows = np.concatenate([rng.choice(data.train_idx, B - FAM_PER_BATCH), f])
        loss = lm_loss(model, data.tensor(rows, dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        recent.append(loss.item())
        if step % 100 == 0:
            log.write(json.dumps({"step": step, "loss": recent[-1], "lr": sched.get_last_lr()[0]}) + "\n")
            log.flush()
    if not cfg.no_measure:
        torch.save(model.state_dict(), out / f"ckpt_{cfg.steps}.pt")
    if not cfg.no_measure:
        worst = max(abs(r["trained"]["X"]["rho"] - 1) for r in results)
        if worst > 0.01:
            raise SystemExit(f"identical copies read rho off 1 by {worst:.3g}: the instrument is broken")
    print("MB-RUN-DONE", flush=True)


if __name__ == "__main__":
    main()
