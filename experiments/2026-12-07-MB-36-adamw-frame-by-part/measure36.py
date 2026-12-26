"""MB-36: same-article gradient correlation by part (transformer blocks, embedding table), raw and after AdamW's
scaling, with the second moment as saved and advanced by one update, on several disjoint draws of held-out articles.

    python measure36.py --ckpt <ckpt_S.pt> --opt <opt_S.pt> --size 16m|124m --out <dir> [--smoke]
    python measure36.py --selftest

Estimator and frames raw, ones, adam, guha are measure33.py's (imported, unchanged). Two frames are new:

    adamp   P = 1 / (sqrt(v1 / (1 - b2^(t+1))) + eps), v1 = b2 v + (1 - b2) g^2, g the mean-loss gradient of one
            shuffled batch of 64 training chunks at this checkpoint (default_rng(3600)): AdamW's denominator after
            its next update, from a batch that holds none of the measured chunks
    adampB  the same from another batch (default_rng(3601)); the two must agree (precondition 3)

Sets, each written as <out>/<set>.json and <set>.npz the moment it is done:
    old     the held-out clusters MB-33 measured (128 articles, m = 8 and 16), found by replaying its random stream
    s0..s3  four disjoint draws of 180 held-out articles that are in neither of MB-33's held-out sets, m = 8 and 16
    ctrl    random groups (8 chunks from 8 articles; about 0) and copies (1), m = 8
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
sys.path.insert(0, str(HERE.parent / "2026-12-03-MB-33-design-effect-in-the-adamw-frame"))
sys.path.insert(0, str(HERE.parent / "2026-11-22-MB-29-step-cost-at-124m"))
from measure33 import KINDS, frames_from, stream_frames  # noqa: E402
from mbde.measure_pythia import GROUPS, summarise  # noqa: E402
from mbde.model import GPT, SIZES, VOCAB  # noqa: E402

N_NEW, N_SEEDS, MS = 180, 4, (8, 16)


def mb33_heldout(pool, n_clusters=128, n_pseudo=64, n_boot=2000, ms=(8, 16), seed=1):
    """The held-out clusters measure33.py drew: its random stream replayed call for call (pool_clusters, then the
    bootstrap draws of summarise for four frames and of ratio_boot for three). Returns {m: (articles, rows)}."""
    rng = np.random.default_rng(seed)
    out = {}
    for m in ms:
        for kind in KINDS:
            if kind in ("heldout", "trained"):
                arts = pool.val if kind == "heldout" else pool.train
                pick = rng.choice(arts, min(n_clusters, len(arts)), replace=False)
                rows = [rng.choice(pool.of(a), m, replace=False) for a in pick]
                n, boots = len(pick), 7
                if kind == "heldout":
                    out[m] = (pick, rows)
            elif kind == "pseudo":
                n = min(n_pseudo, len(pool.val) // m)
                for g in rng.choice(pool.val, n * m, replace=False).reshape(n, m):
                    [rng.choice(pool.of(a)) for a in g]
                boots = 4
            else:
                for a in rng.choice(pool.val, 8, replace=False):
                    rng.choice(pool.of(a))
                n, boots = 8, 4
            for _ in range(boots):
                rng.integers(0, n, (n_boot, n))
    return out


def new_sets(pool, used, n_new=N_NEW, n_seeds=N_SEEDS, ms=MS):
    """n_seeds disjoint draws of n_new held-out articles outside `used`; chunks drawn per (draw, m)."""
    rest = np.setdiff1d(pool.val, used)
    assert len(rest) >= n_new * n_seeds, f"only {len(rest)} held-out articles outside MB-33's, need {n_new * n_seeds}"
    perm = np.random.default_rng(36).permutation(rest)
    sets = {}
    for j in range(n_seeds):
        arts, rng = perm[j * n_new:(j + 1) * n_new], np.random.default_rng(3610 + j)
        sets[f"s{j}"] = {m: (arts, [rng.choice(pool.of(a), m, replace=False) for a in arts]) for m in ms}
    return sets


def advanced(state, grads, dev):
    b2, t, eps = state["betas"][1], state["step"], state["eps"]
    return [1 / (((b2 * v.to(dev).float() + (1 - b2) * g.float() ** 2) / (1 - b2 ** (t + 1))).sqrt() + eps)
            for v, g in zip(state["exp_avg_sq"], grads)]


def batch_grad(model, params, chunks, dev):
    x = torch.as_tensor(np.stack(chunks), device=dev)
    loss = torch.nn.functional.cross_entropy(model(x)[:, :-1].reshape(-1, VOCAB), x[:, 1:].reshape(-1))
    return [g.detach() for g in torch.autograd.grad(loss, params)]


def measure_set(model, clusters_by_m, frames, low, rng, n_boot, dev, shares=True):
    names, params = zip(*[(n, p) for n, p in model.named_parameters() if p.requires_grad])
    group_of = ["embed" if n.startswith(("wte", "wpe")) else "blocks" for n in names]
    assert sum(g == "embed" for g in group_of) == 2

    def loss_of(chunk):
        x = torch.as_tensor(chunk, device=dev)[None]
        return torch.nn.functional.cross_entropy(model(x)[0, :-1], x[0, 1:])
    out, arrays = {}, {}
    for m, clusters in clusters_by_m.items():
        fr, loss, q = stream_frames(params, loss_of, clusters, group_of, frames)
        row = {"n_clusters": len(clusters), "loss": loss, "frames": {}}
        for f, (w, g2, G) in fr.items():
            s, _ = summarise(w, g2, G, rng, n_boot, m=m)
            row["frames"][f] = {k: {x: s[k][x] for x in ("rho", "ci95", "se", "variance_share")} for k in ("all", *GROUPS)}
            for g in GROUPS:
                arrays[f"{m}/{f}/{g}/within"], arrays[f"{m}/{f}/{g}/g2"], arrays[f"{m}/{f}/{g}/G"] = w[g], g2[g], np.array(G[g])
        if shares:
            row["low_v_share_of_M2"] = {
                f: float(sum((P.double() ** 2 * a)[lo].sum() for P, a, lo in zip(frames[f], q, low)) /
                         sum((P.double() ** 2 * a).sum() for P, a in zip(frames[f], q))) for f in frames}
        out[str(m)] = row
    return out, arrays


def selftest():
    """Can fail: the replay must give measure33's own first held-out clusters (pool_clusters with the same seed) and a
    different stream must not; the new draws must be disjoint from each other and from the used articles; adamp must
    equal the AdamW denominator torch builds after one real step on the same batch, and must differ from adam."""
    from measure29 import pool_clusters

    class Toy:
        def __init__(self):
            r = np.random.default_rng(5)
            self.chunks = r.integers(0, VOCAB, (3000 * 20, 16)).astype(np.int32)
            self.train, self.val = np.arange(0, 2000), np.arange(2000, 3000)

        def of(self, a):
            return np.arange(a * 20, a * 20 + 20)
    pool = Toy()
    rep = mb33_heldout(pool, n_boot=20)
    of = pool_clusters(pool, 128, 64, np.random.default_rng(1))
    first = of("heldout", 8)
    assert all((pool.chunks[r] == c).all() for r, c in zip(rep[8][1], first)), "the replay's first clusters are not measure33's"
    wrong = mb33_heldout(pool, n_boot=20, seed=2)
    assert not np.array_equal(wrong[8][0], rep[8][0])
    # the m = 16 clusters depend on every draw in between: replay measure33's loop with the real sampler and bootstraps
    rng = np.random.default_rng(1)
    of = pool_clusters(pool, 128, 64, rng)
    for m in (8, 16):
        for kind in KINDS:
            cl = of(kind, m)
            if (m, kind) == (16, "heldout"):
                assert all((pool.chunks[r] == c).all() for r, c in zip(rep[16][1], cl)), "the replay drifts before m = 16"
            for _ in range(7 if kind in ("heldout", "trained") else 4):
                rng.integers(0, len(cl), (20, len(cl)))
    used = np.union1d(rep[8][0], rep[16][0])
    sets = new_sets(pool, used)
    arts = [sets[k][8][0] for k in sets]
    assert len(np.unique(np.concatenate(arts))) == N_NEW * N_SEEDS and not np.intersect1d(np.concatenate(arts), used).size
    assert all(np.array_equal(sets[k][8][0], sets[k][16][0]) for k in sets)
    torch.manual_seed(0)
    model = GPT(d=32, layers=1, heads=2)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    r = np.random.default_rng(0)
    base = [r.integers(0, VOCAB, 128) for _ in range(40)]

    def step(batch):
        opt.zero_grad()
        x = torch.as_tensor(np.stack(batch))
        torch.nn.functional.cross_entropy(model(x)[:, :-1].reshape(-1, VOCAB), x[:, 1:].reshape(-1)).backward()
        opt.step()
    for _ in range(5):
        step([base[i] for i in r.integers(0, 40, 8)])
    params = list(model.parameters())
    st = [opt.state[p] for p in params]
    state = {"betas": (0.9, 0.999), "step": 5, "eps": 1e-8, "exp_avg_sq": [x["exp_avg_sq"].detach().clone() for x in st]}
    batch = [base[i] for i in range(8)]
    before = [p.detach().clone() for p in params]
    P = advanced(state, batch_grad(model, params, batch, "cpu"), "cpu")
    step(batch)
    for p, p0 in zip(params, before):
        p.data.copy_(p0)
    want = [1 / ((opt.state[p]["exp_avg_sq"] / (1 - 0.999 ** 6)).sqrt() + 1e-8) for p in params]
    worst = max(((a - b).abs() / b).max().item() for a, b in zip(P, want))
    assert worst < 1e-4, worst
    frames, low, _ = frames_from({**state, "names": None}, "cpu")
    assert max(((a - b).abs() / b).max().item() for a, b in zip(P, frames["adam"])) > 1e-3, "adamp is the same as adam"
    frames["adamp"] = P
    model.eval()
    cl = {4: [[base[i]] * 4 for i in range(4)]}
    res, _ = measure_set(model, cl, frames, low, r, 20, "cpu")
    assert all(abs(res["4"]["frames"][f]["blocks"]["rho"] - 1) < 1e-5 for f in ("raw", "adamp")), res["4"]["frames"]
    print("MEASURE36-SELFTEST-OK the replay gives measure33's held-out clusters at m = 8 and m = 16; the new draws are "
          "disjoint and unused; adamp equals torch's denominator after one step to", f"{worst:.1e}", "and differs from adam")


def main():
    if "--selftest" in sys.argv:
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--opt", required=True)
    ap.add_argument("--size", choices=sorted(SIZES), default="16m")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--ref", help="MB-33's clusters.npz for this checkpoint: the replayed clusters must give its per-cluster sums")
    ap.add_argument("--smoke", action="store_true")
    cfg = ap.parse_args()
    from mbde.train_speed import Pool, draw, one_each

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = (GPT() if cfg.size == "16m" else GPT(**SIZES[cfg.size])).to(dev)
    model.load_state_dict(torch.load(cfg.ckpt, map_location=dev))
    model.eval()
    state = torch.load(cfg.opt, map_location=dev)
    names, params = zip(*model.named_parameters())
    assert state["names"] == list(names), "optimizer state is in a different parameter order"
    pool, t0 = Pool(), time.time()
    frames, low, info = frames_from(state, dev)
    batches = {}
    for f, seed in (("adamp", 3600), ("adampB", 3601)):
        rows = draw(pool, pool.train, "shuf", 64, 8, np.random.default_rng(seed))
        batches[f] = [int(r) for r in rows]
        frames[f] = advanced(state, batch_grad(model, params, list(pool.chunks[rows].astype(np.int64)), dev), dev)
    chunks = lambda rows: [list(pool.chunks[r].astype(np.int64)) for r in rows]
    old = mb33_heldout(pool)
    used = np.union1d(old[8][0], old[16][0])
    sets = {"old": old, **new_sets(pool, used)}
    rc = np.random.default_rng(3699)
    ctrl = {"pseudo": [list(pool.chunks[one_each(pool, g, rc)].astype(np.int64)) for g in rc.choice(pool.val, 64 * 8, replace=False).reshape(64, 8)],
            "copies": [list(pool.chunks[np.repeat(one_each(pool, [a], rc), 8)].astype(np.int64)) for a in rc.choice(pool.val, 8, replace=False)]}
    if cfg.smoke:
        sets = {k: {m: (a[:6], r[:6]) for m, (a, r) in v.items()} for k, v in sets.items() if k in ("old", "s0", "s1")}
        ctrl = {k: v[:4] for k, v in ctrl.items()}
        cfg.n_boot = 50
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3636)
    for name, by_m in sets.items():
        if (out / f"{name}.json").exists():
            continue
        res, arrays = measure_set(model, {m: chunks(rows) for m, (_, rows) in by_m.items()}, frames, low, rng, cfg.n_boot, dev)
        if name == "old" and cfg.ref:        # stop now, not after hours, if the replay or the checkpoint is not MB-33's
            ref = np.load(cfg.ref)
            for m in by_m:
                for f in ("raw", "adam"):
                    a, b = arrays[f"{m}/{f}/blocks/g2"], ref[f"{m}/heldout/{f}/blocks/g2"][:len(arrays[f"{m}/{f}/blocks/g2"])]
                    worst = float(np.abs(a / b - 1).max())
                    print("MB36M replay check m", m, f, "largest relative difference from MB-33's per-cluster sums", f"{worst:.2e}", flush=True)
                    if worst > 1e-3:
                        print("MB36M-FAIL the replayed clusters are not MB-33's", flush=True)
                        sys.exit(1)
        np.savez_compressed(out / f"{name}.npz", **arrays)
        (out / f"{name}.json").write_text(json.dumps({"set": name, "articles": {str(m): [int(a) for a in arts] for m, (arts, _) in by_m.items()}, "m": res}))
        b = res["8"]["frames"]
        print("MB36M", name, json.dumps({f: round(b[f]["blocks"]["rho"], 5) for f in b}), "embed", json.dumps({f: round(b[f]["embed"]["rho"], 4) for f in ("raw", "adam", "adamp")}), round(time.time() - t0), flush=True)
    cres = {}
    for kind, cl in ctrl.items():
        r, _ = measure_set(model, {8: cl}, frames, low, rng, cfg.n_boot, dev, shares=False)
        cres[kind] = r["8"]
    (out / "ctrl.json").write_text(json.dumps(cres))
    ok = all(abs(cres["copies"]["frames"][f][p]["rho"] - 1) < 1e-3 for f in cres["copies"]["frames"] for p in ("all", "blocks"))
    (out / "result.json").write_text(json.dumps({"ckpt": cfg.ckpt, "opt": cfg.opt, "size": cfg.size, "config": vars(cfg), "frame_info": info,
                                                 "adamp_batches": batches, "sets": list(sets), "copies_read_one": ok, "seconds": time.time() - t0}, indent=2))
    print("MB36M-DONE" if ok else "MB36M-FAIL copies did not read 1", round(time.time() - t0), flush=True)
    sys.exit(not ok)


if __name__ == "__main__":
    main()
