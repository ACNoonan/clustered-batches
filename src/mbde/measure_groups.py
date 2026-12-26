"""MB-10: per-group Gram matrices for cheap stand-ins of ρ, on saved checkpoints. No training.

    python -m mbde.measure_groups --ckpt <path> --corpus wiki|dose|pg19 --out <dir> [--smoke]

For each condition (a pool and an arm) it draws n clusters of 8 chunks and stores, per parameter
group, the Gram matrix of cluster sums and each cluster's Σ‖g‖² (`<condition>.npz`). Every subset's
ρ — the full model, the output head alone, the normalization layers alone, each block — is then
computed offline on exactly the same clusters.

Conditions
  wiki   held-out articles, 8 chunks per article                              -> wiki_D
  dose   MB-02c's pools (held-out and the four dose sets), 8 chunks per article -> dose_<pool>
  pg19   held-out authors minus the corrupted book's author:
         DOC  = 8 chunks of one book;  AUTH = 8 books of one author, one chunk each -> pg19_DOC, pg19_AUTH

Text-only stand-ins ride along as two extra "groups": each chunk's token-count vector (lex_tf) and
the same weighted by inverse document frequency over that corpus's chunks (lex_tfidf). The same
estimator applied to them gives a ρ that needs no model at all.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .groups import GroupGram, group_names, per_example_group_grads
from .model import GPT, VOCAB
from .run import Data, M, device

DOSE_SETS = [("fam1", 200, 1), ("fam2", 200, 2), ("fam4", 200, 4), ("fam8", 200, 8)]


def lex_vectors(chunks_rows, idf, dev):
    """[m, 128] token ids -> (tf [m, V], tf·idf [m, V]) as float32 on dev."""
    x = torch.as_tensor(chunks_rows.astype(np.int64), device=dev)
    tf = torch.zeros(x.shape[0], VOCAB, device=dev)
    tf.scatter_add_(1, x, torch.ones_like(x, dtype=torch.float32))
    tf = tf / x.shape[1]
    return tf, tf * idf


def idf_of(chunks, dev, sample=200_000, seed=0):
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(chunks), min(sample, len(chunks)), replace=False)
    df = np.zeros(VOCAB)
    for i in range(0, len(rows), 20_000):
        part = chunks[np.sort(rows[i:i + 20_000])]
        for r in part:
            df[np.unique(r)] += 1
    return torch.as_tensor(np.log((len(rows) + 1) / (df + 1)), dtype=torch.float32, device=dev)


def run_condition(model, tensor_fn, raw_fn, clusters, names, idf, dev, out_path):
    gg = GroupGram(names + ["lex_tf", "lex_tfidf"], len(clusters), M)
    for rows in clusters:
        g = per_example_group_grads(model, tensor_fn(rows))
        g["lex_tf"], g["lex_tfidf"] = lex_vectors(raw_fn(rows), idf, dev)
        gg.add(g)
    gg.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--corpus", required=True, choices=["wiki", "dose", "pg19"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-clusters", type=int, default=64)
    ap.add_argument("--meas-seed", type=int, default=1)
    ap.add_argument("--math-sdpa", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    cfg = ap.parse_args()
    if cfg.smoke:
        cfg.n_clusters = 4
    if cfg.math_sdpa:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        sdpa_kernel(SDPBackend.MATH).__enter__()
    dev = device()
    model = GPT().to(dev)
    model.load_state_dict(torch.load(cfg.ckpt, map_location=dev))
    names = group_names(model)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.meas_seed)
    t0 = time.time()
    done = []

    if cfg.corpus in ("wiki", "dose"):
        data = Data(0, DOSE_SETS if cfg.corpus == "dose" else ())
        idf = idf_of(data.chunks, dev)
        pools = ["heldout"] if cfg.corpus == "wiki" else ["heldout"] + [d[0] for d in DOSE_SETS]
        for p in pools:
            arts = rng.choice(data.pools[p], cfg.n_clusters, replace=False)
            clusters = [rng.choice(data.by_article[a], M, replace=False) for a in arts]
            name = "wiki_D" if cfg.corpus == "wiki" else f"dose_{p}"
            run_condition(model, lambda r: data.tensor(r, dev), lambda r: data.chunks[r], clusters, names, idf, dev,
                          out / f"{name}.npz")
            done.append(name)
    else:
        from .measure_author_full import CORRUPT_BOOK_ID, drop_author_of_book
        from .run_author import PG19
        data = PG19()
        drop_author_of_book(data, CORRUPT_BOOK_ID)
        idf = idf_of(data.chunks, dev)
        # PG-19 has 119 held-out authors once the corrupted book's author is dropped, so a request
        # above that uses every author once (a census of the pool) rather than failing.
        authors = rng.choice(data.authors, min(cfg.n_clusters, len(data.authors)), replace=False)
        doc = [rng.choice(data.chunks_of_work[rng.choice(data.works_of_author[a])], M, replace=False) for a in authors]
        auth = [np.array([data.chunk_of(rng, w) for w in rng.choice(data.works_of_author[a], M, replace=False)])
                for a in authors]
        for name, clusters in (("pg19_DOC", doc), ("pg19_AUTH", auth)):
            run_condition(model, lambda r: data.tensor(r, dev), lambda r: data.chunks[r], clusters, names, idf, dev,
                          out / f"{name}.npz")
            done.append(name)

    (out / "meta.json").write_text(json.dumps({"ckpt": cfg.ckpt, "corpus": cfg.corpus, "conditions": done,
                                               "config": vars(cfg), "seconds": time.time() - t0}, indent=2))
    print(json.dumps({"ckpt": Path(cfg.ckpt).name, "corpus": cfg.corpus, "conditions": done,
                      "seconds": round(time.time() - t0)}), flush=True)
    print("MB-MEASURE-DONE", flush=True)


if __name__ == "__main__":
    main()
