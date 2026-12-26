"""MB-33: same-article gradient correlation on raw gradients and after AdamW's per-coordinate scaling.

    python measure33.py --ckpt <ckpt_S.pt> --opt <opt_S.pt> --size 16m|124m --out <dir> [--ms 8 16] [--smoke]
    python measure33.py --selftest

At one frozen checkpoint in fp32, on the same clusters, the estimator of MB-13 / MB-29 (one backward pass a chunk,
nothing stored) is run in four frames at once. A frame multiplies every chunk's gradient coordinate-wise by P:

    raw     no scaling (the code path of measure29.py)
    ones    P = 1 through the scaling path; must equal raw (precondition 2)
    adam    P = 1 / (sqrt(v / (1 - b2^t)) + eps): the denominator of the AdamW step taken from this checkpoint
    guha    P = 1 / (sqrt(max(v, 5th percentile of v over all coordinates)) + eps), no bias correction (2612.03183's
            variant as its READ describes it; the percentile over the whole model is our reading)

Kinds, as in measure29.py: held-out articles, trained articles, pseudo (m chunks from m articles; about 0), copies (1).
Also written: the share of each frame's mean squared gradient carried by the 1% of coordinates with the smallest v,
and clusters.npz with every per-cluster sum, so score33.py can pool seeds and bootstrap the ratio on paired clusters.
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
sys.path.insert(0, str(HERE.parent / "2026-11-22-MB-29-step-cost-at-124m"))
from mbde.measure_pythia import GROUPS, dot64, rho_from, summarise  # noqa: E402
from mbde.model import GPT, SIZES  # noqa: E402

KINDS = ("heldout", "trained", "pseudo", "copies")


def frames_from(state, dev):
    b2, t, eps = state["betas"][1], state["step"], state["eps"]
    v = [x.to(dev).float() for x in state["exp_avg_sq"]]
    flat = np.concatenate([x.flatten().cpu().numpy() for x in v])
    k5, k1 = int(0.05 * flat.size), max(int(0.01 * flat.size), 1)
    part = np.partition(flat, [k1, k5])
    p1, p5 = float(part[k1]), float(part[k5])
    frames = {"ones": [torch.ones_like(x) for x in v],
              "adam": [1 / ((x / (1 - b2 ** t)).sqrt() + eps) for x in v],
              "guha": [1 / (x.clamp_min(p5).sqrt() + eps) for x in v]}
    low = [x <= p1 for x in v]
    info = {"step": t, "b2": b2, "eps": eps, "bias_correction": 1 - b2 ** t, "v_p1": p1, "v_p5": p5,
            "v_min": float(flat.min()), "v_median": float(np.median(flat)), "v_max": float(flat.max()),
            "coords": int(flat.size), "coords_v_zero": int((flat == 0).sum())}
    return frames, low, info


def stream_frames(params, loss_of, clusters, group_of, frames):
    """measure_pythia.stream_pass in every frame at once. Returns {frame: (within, g2s, G)}, the mean loss, and
    q = the per-coordinate sum of squared raw gradients over all chunks."""
    names = ["raw", *frames]
    idx = {g: [i for i, n in enumerate(group_of) if n == g] for g in GROUPS}
    S = {f: [torch.zeros_like(p, dtype=torch.float64) for p in params] for f in names}
    q = [torch.zeros_like(p, dtype=torch.float64) for p in params]
    within, g2s, sk2s = ({f: {g: [] for g in GROUPS} for f in names} for _ in range(3))
    losses = []
    for cluster in clusters:
        s = {f: [torch.zeros_like(p) for p in params] for f in names}
        g2 = {f: dict.fromkeys(GROUPS, 0.0) for f in names}
        for ex in cluster:
            loss = loss_of(ex)
            grads = torch.autograd.grad(loss, params)
            losses.append(loss.item())
            for a, b in zip(q, grads):
                a.addcmul_(b.double(), b.double())
            for f in names:
                sc = grads if f == "raw" else [x * P for x, P in zip(grads, frames[f])]
                for g in GROUPS:
                    gg = [sc[i] for i in idx[g]]
                    g2[f][g] += dot64(gg, gg)
                for a, b in zip(s[f], sc):
                    a += b
        for f in names:
            for g in GROUPS:
                sg = [s[f][i] for i in idx[g]]
                sk2 = dot64(sg, sg)
                within[f][g].append(sk2 - g2[f][g])
                g2s[f][g].append(g2[f][g])
                sk2s[f][g].append(sk2)
            for a, b in zip(S[f], s[f]):
                a += b
    K, m = len(clusters), len(clusters[0])
    out = {}
    for f in names:
        G = {}
        for g in GROUPS:
            Sg = [S[f][i] for i in idx[g]]
            G[g] = (dot64(Sg, Sg) - sum(sk2s[f][g])) / ((K * m) ** 2 - K * m * m)
        out[f] = ({g: np.array(within[f][g]) for g in GROUPS}, {g: np.array(g2s[f][g]) for g in GROUPS}, G)
    return out, float(np.mean(losses)), q


def ratio_boot(num, den, m, rng, n_boot):
    """rho(num frame) / rho(den frame) with a bootstrap over clusters, the same clusters drawn in both frames."""
    tot = lambda t: (sum(t[0].values()), sum(t[1].values()), sum(t[2].values()))
    (wn, gn, Gn), (wd, gd, Gd) = tot(num), tot(den)
    n = len(wn)
    point = rho_from(wn, gn, Gn, np.arange(n), m) / rho_from(wd, gd, Gd, np.arange(n), m)
    b = np.array([rho_from(wn, gn, Gn, d, m) / rho_from(wd, gd, Gd, d, m) for d in rng.integers(0, n, (n_boot, n))])
    return {"ratio": float(point), "ci95": [float(x) for x in np.percentile(b, [2.5, 97.5])], "se": float(b.std())}


def measure(model, clusters_of, ms, n_boot, rng, dev, frames, low):
    names, params = zip(*[(n, p) for n, p in model.named_parameters() if p.requires_grad])
    group_of = ["embed" if n.startswith(("wte", "wpe")) else "blocks" for n in names]
    assert sum(g == "embed" for g in group_of) == 2, [n for n, g in zip(names, group_of) if g == "embed"]
    for f in frames.values():
        assert [tuple(x.shape) for x in f] == [tuple(p.shape) for p in params], "optimizer state does not line up with the parameters"

    def loss_of(chunk):
        x = torch.as_tensor(chunk, device=dev)[None]
        return torch.nn.functional.cross_entropy(model(x)[0, :-1], x[0, 1:])

    out, arrays = {}, {}
    for m in ms:
        row = {}
        for kind in KINDS:
            cl = clusters_of(kind, m)
            fr, loss, q = stream_frames(params, loss_of, cl, group_of, frames)
            row[kind] = {"n_clusters": len(cl), "loss": loss, "frames": {}}
            for f, (w, g2, G) in fr.items():
                s, _ = summarise(w, g2, G, rng, n_boot, m=m)
                row[kind]["frames"][f] = {k: s[k] for k in ("all", *GROUPS)}
                for g in GROUPS:
                    arrays[f"{m}/{kind}/{f}/{g}/within"], arrays[f"{m}/{kind}/{f}/{g}/g2"] = w[g], g2[g]
                    arrays[f"{m}/{kind}/{f}/{g}/G"] = np.array(G[g])
            if kind in ("heldout", "trained"):
                row[kind]["ratio_to_raw"] = {f: ratio_boot(fr[f], fr["raw"], m, rng, n_boot) for f in frames}
                row[kind]["low_v_share_of_M2"] = {
                    f: float(sum((P.double() ** 2 * a)[lo].sum() for P, a, lo in zip(frames[f], q, low)) /
                             sum((P.double() ** 2 * a).sum() for P, a in zip(frames[f], q))) for f in frames}
        out[str(m)] = row
        print("MB33M", json.dumps({"m": m, **{f"{k}_{f}": round(row[k]["frames"][f]["all"]["rho"], 4) for k in KINDS for f in ("raw", "adam", "guha")},
                                   "R_adam": round(row["heldout"]["ratio_to_raw"]["adam"]["ratio"], 3),
                                   "R_ci": [round(x, 3) for x in row["heldout"]["ratio_to_raw"]["adam"]["ci95"]]}), flush=True)
    return out, arrays


def selftest():
    """Each assertion can fail: ones must equal raw exactly; copies read 1 and random groups near 0 in every frame;
    a frame that silences the embedding table must change rho (the scaling path is not a no-op); the hand-computed
    AdamW step must match torch's with the saved moments and miss with a wrong second moment."""
    from mbde.model import VOCAB
    from mbde.train_speed import adam_step_check, save_opt_state
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = GPT(d=32, layers=1, heads=2)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    base = [rng.integers(0, VOCAB, 128) for _ in range(40)]

    def step():
        x = torch.as_tensor(np.stack([base[i] for i in rng.integers(0, 40, 8)]))
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model(x)[:, :-1].reshape(-1, VOCAB), x[:, 1:].reshape(-1)).backward()
        opt.step()
    for _ in range(5):
        step()
    import tempfile
    path = Path(tempfile.mkdtemp()) / "opt.pt"
    pending = save_opt_state(model, opt, path)
    step()
    good = adam_step_check(model, pending)
    assert good["max_abs_error"] < 2e-6 < 1e-5 < good["max_abs_update"], good
    wrong = {"state": {**pending["state"], "exp_avg_sq": [x * 4 for x in pending["state"]["exp_avg_sq"]]}, "before": pending["before"]}
    assert adam_step_check(model, wrong)["max_abs_error"] > 2e-5, "a wrong second moment went unnoticed"
    state = torch.load(path)
    frames, low, info = frames_from(state, "cpu")
    assert info["step"] == 5
    names = [n for n, _ in model.named_parameters()]
    assert names == state["names"]
    frames["noembed"] = [torch.zeros_like(P) if n.startswith(("wte", "wpe")) else torch.ones_like(P) for n, P in zip(names, frames["ones"])]

    def of(kind, m):
        if kind == "copies":
            return [[base[i]] * m for i in range(4)]
        if kind == "pseudo":
            return [[rng.integers(0, VOCAB, 128) for _ in range(m)] for _ in range(12)]
        out = []
        for i in range(12):
            cl = []
            for _ in range(m):
                c = base[i].copy()
                c[rng.choice(128, 32, replace=False)] = rng.integers(0, VOCAB, 32)
                cl.append(c)
            out.append(cl)
        return out
    model.eval()
    r, _ = measure(model, of, [4], 50, rng, "cpu", frames, low)
    r = r["4"]
    rho = lambda kind, f: r[kind]["frames"][f]["all"]["rho"]
    assert rho("heldout", "ones") == rho("heldout", "raw"), (rho("heldout", "ones"), rho("heldout", "raw"))
    for f in ("raw", "adam", "guha", "noembed"):
        assert abs(rho("copies", f) - 1) < 1e-5, (f, rho("copies", f))
        assert abs(rho("pseudo", f)) < 0.15, (f, rho("pseudo", f))
    assert abs(rho("heldout", "noembed") - rho("heldout", "raw")) > 1e-3, "zeroing the embedding table changed nothing"
    assert rho("heldout", "raw") > rho("pseudo", "raw") + 0.2
    assert 0 <= r["heldout"]["low_v_share_of_M2"]["adam"] <= 1
    print("MEASURE33-SELFTEST-OK ones equals raw; copies 1 and random groups near 0 in every frame; the scaling path "
          "changes rho; the hand-computed AdamW step matches and a wrong second moment is caught",
          {f: round(rho("heldout", f), 4) for f in ("raw", "adam", "guha")})


def main():
    if "--selftest" in sys.argv:
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--opt", required=True)
    ap.add_argument("--size", choices=sorted(SIZES), default="16m")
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
    from measure29 import pool_clusters
    from mbde.train_speed import Pool

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = (GPT() if cfg.size == "16m" else GPT(**SIZES[cfg.size])).to(dev)
    model.load_state_dict(torch.load(cfg.ckpt, map_location=dev))
    model.eval()
    state = torch.load(cfg.opt, map_location=dev)
    assert state["names"] == [n for n, _ in model.named_parameters()], "optimizer state is in a different parameter order"
    frames, low, info = frames_from(state, dev)
    pool, rng, t0 = Pool(), np.random.default_rng(cfg.meas_seed), time.time()
    m, arrays = measure(model, pool_clusters(pool, cfg.n_clusters, cfg.n_pseudo, rng), cfg.ms, cfg.n_boot, rng, dev, frames, low)
    res = {"ckpt": cfg.ckpt, "opt": cfg.opt, "size": cfg.size, "config": vars(cfg), "frame_info": info, "m": m,
           "seconds": time.time() - t0}
    ok = all(abs(r["copies"]["frames"][f]["all"]["rho"] - 1) < 1e-3 for r in m.values() for f in r["copies"]["frames"])
    res["copies_read_one"] = ok
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "clusters.npz", **arrays)
    (out / "result.json").write_text(json.dumps(res, indent=2))      # written last: its presence marks the unit done
    print("MB33M-DONE" if ok else "MB33M-FAIL copies did not read 1", round(res["seconds"]), flush=True)
    sys.exit(not ok)


if __name__ == "__main__":
    main()
