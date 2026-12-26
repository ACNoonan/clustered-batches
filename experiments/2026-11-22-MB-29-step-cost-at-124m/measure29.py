"""MB-29 pre-lock measurement: same-article gradient correlation in the pilot's 124M checkpoints.

    python measure29.py --ckpt <ckpt.pt> --size 124m --out <dir> [--n-clusters 128] [--smoke]
    python measure29.py --selftest

For each cluster size m in --ms (8 and 16: the card's 8 x 8 and 4 x 16 arms) and each article split (held-out
articles, and articles the run trained on), at one frozen checkpoint in fp32:

    rho       centred same-article gradient correlation over --n-clusters articles, m distinct chunks each
    pseudo    the same estimator on groups of m chunks from m different articles; must read about 0
    copies    the same estimator on m copies of one chunk; must read 1

The estimator is MB-13's streaming form (mbde.measure_pythia.stream_pass): one backward pass a chunk, nothing
stored, exact. A 124M model's per-example gradients do not fit in memory, which is why MB-06's GramStats is not used.
The predicted design effect of a batch of 64 / m articles x m chunks is 1 + (m - 1) rho, and the band's batch size
is 64 / that.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))
from mbde.measure_pythia import GROUPS, stream_pass, summarise  # noqa: E402
from mbde.model import GPT, SIZES  # noqa: E402


def measure(model, clusters_of, ms, n_boot, rng, dev):
    """clusters_of(kind, m) -> list of clusters, each a list of m int64 arrays (one chunk each)."""
    names, params = zip(*[(n, p) for n, p in model.named_parameters() if p.requires_grad])
    group_of = ["embed" if n.startswith(("wte", "wpe")) else "blocks" for n in names]
    assert sum(g == "embed" for g in group_of) == 2, [n for n, g in zip(names, group_of) if g == "embed"]

    def loss_of(chunk):
        x = torch.as_tensor(chunk, device=dev)[None]
        return torch.nn.functional.cross_entropy(model(x)[0, :-1], x[0, 1:])

    out = {}
    for m in ms:
        row = {}
        for kind in ("heldout", "trained", "pseudo", "copies"):
            cl = clusters_of(kind, m)
            w, g2, G, loss = stream_pass(params, loss_of, cl, group_of)
            s, _ = summarise(w, g2, G, rng, n_boot, m=m)
            row[kind] = {"n_clusters": len(cl), "loss": loss, **{k: s[k] for k in ("all", *GROUPS)}}
        row["predicted_deff"] = {k: 1 + (m - 1) * row[k]["all"]["rho"] for k in ("heldout", "trained")}
        out[str(m)] = row
        print("MB29M", json.dumps({"m": m, **{k: round(row[k]["all"]["rho"], 4) for k in ("heldout", "trained", "pseudo", "copies")},
                                   "ci_heldout": [round(x, 4) for x in row["heldout"]["all"]["ci95"]],
                                   "loss_heldout": round(row["heldout"]["loss"], 3), "loss_trained": round(row["trained"]["loss"], 3)}), flush=True)
    return out


def pool_clusters(pool, n_clusters, n_pseudo, rng):
    from mbde.train_speed import one_each

    def chunks(rows):
        return list(pool.chunks[rows].astype(np.int64))

    def of(kind, m):
        if kind in ("heldout", "trained"):
            arts = pool.val if kind == "heldout" else pool.train
            pick = rng.choice(arts, min(n_clusters, len(arts)), replace=False)
            return [chunks(rng.choice(pool.of(a), m, replace=False)) for a in pick]
        if kind == "pseudo":      # m chunks from m different held-out articles, no article used twice
            k = min(n_pseudo, len(pool.val) // m)
            return [chunks(one_each(pool, g, rng)) for g in rng.choice(pool.val, k * m, replace=False).reshape(k, m)]
        return [chunks(np.repeat(one_each(pool, [a], rng), m)) for a in rng.choice(pool.val, 8, replace=False)]   # copies
    return of


def selftest():
    """Can fail: copies must read 1 and random groups must read near 0 on a tiny random model; a planted shared
    component must read above the random groups."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = GPT(d=32, layers=1, heads=2)
    from mbde.model import VOCAB
    base = [rng.integers(0, VOCAB, 128) for _ in range(40)]

    def of(kind, m):
        if kind == "copies":
            return [[base[i]] * m for i in range(4)]
        if kind == "pseudo":
            return [[rng.integers(0, VOCAB, 128) for _ in range(m)] for _ in range(12)]
        out = []                       # "articles": chunks that share 3 in 4 of their tokens
        for i in range(12):
            cl = []
            for _ in range(m):
                c = base[i].copy()
                j = rng.choice(128, 32, replace=False)
                c[j] = rng.integers(0, VOCAB, 32)
                cl.append(c)
            out.append(cl)
        return out
    r = measure(model, of, [4], 50, rng, "cpu")["4"]
    assert abs(r["copies"]["all"]["rho"] - 1) < 1e-6, r["copies"]["all"]["rho"]
    assert abs(r["pseudo"]["all"]["rho"]) < 0.1, r["pseudo"]["all"]["rho"]
    assert r["heldout"]["all"]["rho"] > r["pseudo"]["all"]["rho"] + 0.2, (r["heldout"]["all"]["rho"], r["pseudo"]["all"]["rho"])
    print("MEASURE29-SELFTEST-OK copies read 1, random groups near 0, shared-token clusters above them")


def main():
    if "--selftest" in sys.argv:
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--size", choices=sorted(SIZES), default="124m")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ms", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--n-clusters", type=int, default=128)
    ap.add_argument("--n-pseudo", type=int, default=64)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--meas-seed", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    cfg = ap.parse_args()
    if cfg.smoke:
        cfg.n_clusters, cfg.n_pseudo, cfg.n_boot = 6, 4, 50
    from mbde.train_speed import Pool

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = (GPT() if cfg.size == "16m" else GPT(**SIZES[cfg.size])).to(dev)
    if cfg.ckpt != "random":
        model.load_state_dict(torch.load(cfg.ckpt, map_location=dev))
    model.eval()
    pool, rng, t0 = Pool(), np.random.default_rng(cfg.meas_seed), time.time()
    res = {"ckpt": cfg.ckpt, "size": cfg.size, "config": vars(cfg), "val_articles": len(pool.val),
           "train_articles": len(pool.train), "m": measure(model, pool_clusters(pool, cfg.n_clusters, cfg.n_pseudo, rng), cfg.ms, cfg.n_boot, rng, dev)}
    res["seconds"] = time.time() - t0
    ok = all(abs(r["copies"]["all"]["rho"] - 1) < 1e-3 for r in res["m"].values())
    res["copies_read_one"] = ok
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, indent=2))
    print("MB29M-DONE" if ok else "MB29M-FAIL copies did not read 1", round(res["seconds"]), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
