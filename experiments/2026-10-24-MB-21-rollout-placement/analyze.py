"""MB-21 stage 1: the design effect of a GRPO group, read off sketched per-rollout gradients.

    python analyze.py --run OUT            reads OUT/meta.json and OUT/sketch_*.npy from probe.py
    python analyze.py --selftest           planted correlations on synthetic gradients, no model

For P groups of G rollouts with vectors x_pi (a rollout's gradient g, or its advantage-weighted
gradient u = A·g), S_p = Σ_i x_pi and Q_p = Σ_i ‖x_pi‖²:

  c   = Σ_p (‖S_p‖² − Q_p) / (P·G·(G − 1))     mean inner product of two rollouts of one prompt
  M²  = Σ_p Q_p / (P·G)                        mean squared norm
  Gx  = mean ⟨S_p, S_q⟩ / G² over p, q in different bootstrap blocks   the squared mean, uncentred
  rho = (c − Gx) / (M² − Gx)                   MB-15's centred same-prompt correlation
  DEFF = 1 + (G − 1)·rho

DEFF is the variance of an optimizer step made of whole groups over a same-sized step of rollouts
from different groups. Above 1, scattering a group across steps makes quieter steps; below 1,
keeping it whole does. The interval is a bootstrap over blocks of prompts.

Weightings read, each on the same mixed-reward groups:
  g           the rollout's gradient of its mean token log-probability, no advantage
  u_std       GRPO's advantage, (r − group mean) / (group sd + 1e-4), sd with Bessel's correction as in TRL
  u_mean      Dr. GRPO's advantage, r − group mean
  u_std_tok   u_std times the rollout's length L: DAPO's token-level loss, which sums token gradients over the
              batch, so a rollout's gradient is L·g where g is its mean-token gradient (added 2026-10-26, before
              any result)
  u_mean_tok  u_mean times L: Dr. GRPO's loss, a token sum over a constant, also L·g (added 2026-10-26)
The token-level weightings break the exact cancellation: Σ A_i·L_i = Σ A_i·(L_i − mean L) = G·cov(A, L), so a
direction shared by a whole group survives in proportion to how much length tracks reward.

A batch shuffled into k optimizer steps puts two siblings in the same step with probability (n − 1)/(N − 1)
→ 1/k, with n = N/k rollouts per step. A step's variance is then n·M²·(1 + (G − 1)·rho/k), so
  DEFF_k = 1 + (G − 1)·rho/k        shuffled into k steps, read relative to a fully scattered step
k = 1 is the whole-group DEFF. This is the N → ∞ limit; frontier rollout batches run to thousands
(added 2026-10-26).

Controls, each of which can come out wrong:
  shuffled  groups rebuilt from G rollouts of G different prompts, each keeping its own advantage: rho must read 0
  copies    a group of G copies of one rollout: rho must read 1
  sketch    probe.py's exact inner products of a few full gradients against their sketches
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def advantages(r, kind):
    r = np.asarray(r, float)
    a = r - r.mean(-1, keepdims=True)
    if kind == "u_std":
        a = a / (r.std(-1, ddof=1, keepdims=True) + 1e-4)
    return a


def block_stats(parts, rows, w, block):
    """Streamed over blocks of groups, so only one block is in memory at a time.

    parts: arrays [P·G, d] (a sketch per parameter part; inner products add across parts).
    rows, w: [n_groups, G] row indices into parts and each member's weight. Returns per-block sums of
    the within-pair term and of Q, block counts, and the Gram of block sums."""
    n_groups, G = rows.shape
    nb = n_groups // block
    W, Q, K = np.zeros(nb), np.zeros(nb), np.zeros((nb, nb))
    for part in parts:
        B = []
        for b in range(nb):
            idx = rows[b * block:(b + 1) * block]
            X = np.asarray(part[idx.ravel()], np.float64).reshape(block, G, -1) * w[b * block:(b + 1) * block, :, None]
            S = X.sum(1)
            q = (X ** 2).sum()
            Q[b] += q
            W[b] += (S ** 2).sum() - q
            B.append(S.sum(0))
        B = np.stack(B)
        K += B @ B.T
    return {"G": G, "n": np.full(nb, block), "W": W, "Q": Q, "K": K}


def rho_of(st, pick=None):
    nb = len(st["n"])
    pick = np.arange(nb) if pick is None else pick
    G = st["G"]
    n = st["n"][pick]
    P = n.sum()
    c = st["W"][pick].sum() / (P * G * (G - 1))
    M2 = st["Q"][pick].sum() / (P * G)
    K = st["K"][np.ix_(pick, pick)]
    diff = pick[:, None] != pick[None, :]                   # a block drawn twice is not paired with itself
    pairs = (n[:, None] * n[None, :] * diff).sum()
    Gx = (K * diff).sum() / (pairs * G * G)
    rho = (c - Gx) / (M2 - Gx)
    return {"rho": float(rho), "deff": float(1 + (G - 1) * rho), "c": float(c), "M2": float(M2), "Gx": float(Gx)}


def with_ci(st, n_boot, seed):
    r = rho_of(st)
    rng = np.random.default_rng(seed)
    nb = len(st["n"])
    boot = np.array([rho_of(st, rng.integers(0, nb, nb))["rho"] for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    G = st["G"]
    r.update(rho_ci95=[float(lo), float(hi)], deff_ci95=[float(1 + (G - 1) * lo), float(1 + (G - 1) * hi)],
             rho_se=float(boot.std(ddof=1)))
    r["deff_k"] = {k: [float(1 + (G - 1) * x / k) for x in (r["rho"], lo, hi)] for k in SPLITS}
    return r


SPLITS = (2, 4, 16)                                          # minibatches per rollout batch: GSPO uses 4, MiniMax-M1 16


def weights(rewards, kind, lengths=None):
    if kind == "g":
        return np.ones_like(rewards, float)
    if kind.endswith("_tok"):
        return advantages(rewards, kind[:-4]) * lengths
    return advantages(rewards, kind)


def shuffled_rows(P, G, rng):
    """Prompts in random sets of G; within a set, rebuilt group j takes rollout i from the set's prompt
    (i + j) mod G (a Latin square). No two members of a group share a prompt, and rebuilt groups share
    prompts only inside their set, which read() keeps inside one bootstrap block."""
    perm = rng.permutation(P)[: (P // G) * G].reshape(-1, G)
    return np.array([[s[(i + j) % G] * G + i for i in range(G)] for s in perm for j in range(G)])


def read(parts, rewards, block, n_boot, seed, lengths=None):
    """parts: arrays [P·G, d], rows in prompt-major order; rewards and lengths [P, G]. Every weighting, its controls."""
    rng = np.random.default_rng(seed)
    P, G = rewards.shape
    rows = np.arange(P * G).reshape(P, G)
    sh_rows = shuffled_rows(P, G, rng)
    sh_block = G * max(1, round(block / G))
    cp_rows = np.repeat(rows[:, :1], G, 1)
    out = {}
    for kind in ("g", "u_std", "u_mean") + (("u_std_tok", "u_mean_tok") if lengths is not None else ()):
        w = weights(rewards, kind, lengths)
        flat = w.reshape(-1)
        out[kind] = with_ci(block_stats(parts, rows, w, block), n_boot, seed)
        sh = with_ci(block_stats(parts, sh_rows, flat[sh_rows], sh_block), n_boot, seed)
        out[kind]["shuffled"], out[kind]["shuffled_se"] = sh["rho"], sh["rho_se"]
        out[kind]["copies"] = rho_of(block_stats(parts, cp_rows, flat[cp_rows], block))["rho"]
    return out


def selftest():
    """Synthetic groups with a planted shared direction per prompt, read under each weighting.

    With g = m + t_p + e (t_p shared by a prompt's rollouts, variance share rho), rho_g must read
    the planted value. The advantages sum to zero within a group, so A·t_p cancels in a whole
    group and u must read DEFF below 1; with no shared t_p, u must read about 1.
    """
    rng = np.random.default_rng(0)
    P, G, d, rho = 600, 8, 3000, 0.3
    m = rng.normal(0, 0.1, d)
    t = rng.normal(0, np.sqrt(rho), (P, 1, d))
    e = rng.normal(0, np.sqrt(1 - rho), (P, G, d))
    r = rng.integers(0, 2, (P, G)).astype(float)
    r[:, 0], r[:, 1] = 0, 1                                  # every group mixed
    out = read([(m + t + e).reshape(P * G, d)], r, block=20, n_boot=200, seed=1)
    g, u = out["g"], out["u_std"]
    assert abs(g["rho"] - rho) < 0.01 and g["rho_ci95"][0] < rho < g["rho_ci95"][1], g
    for k, v in out.items():
        assert abs(v["shuffled"]) < 0.01, (k, v["shuffled"])
        assert abs(v["copies"] - 1) < 1e-9, (k, v["copies"])
    assert u["deff_ci95"][1] < 1, u                          # the shared direction cancels inside a whole group
    flat = read([(m + rng.normal(0, 1, (P, G, d))).reshape(P * G, d)], r, block=20, n_boot=200, seed=1)
    assert abs(flat["g"]["rho"]) < 0.01, flat["g"]
    assert flat["u_std"]["deff_ci95"][0] < 1.0 < flat["u_std"]["deff_ci95"][1] or abs(flat["u_std"]["deff"] - 1) < 0.1, flat["u_std"]
    print(f"MB21-ANALYZE-SELFTEST-OK planted rho {rho}: g reads {g['rho']:.4f}, u_std DEFF {u['deff']:.3f} "
          f"{[round(x, 3) for x in u['deff_ci95']]}; no shared direction: g {flat['g']['rho']:.4f}, "
          f"u_std DEFF {flat['u_std']['deff']:.3f}")

    # Token-level weightings. Equal lengths must reproduce the per-sequence reading exactly (a constant scales
    # every vector alike); lengths tied to reward must leak the shared direction, so DEFF rises toward 1.
    X = (m + t + e).reshape(P * G, d)
    same = read([X], r, block=20, n_boot=50, seed=1, lengths=np.full((P, G), 200.0))
    assert abs(same["u_std_tok"]["rho"] - out["u_std"]["rho"]) < 1e-9, (same["u_std_tok"]["rho"], out["u_std"]["rho"])
    assert abs(same["u_mean_tok"]["rho"] - out["u_mean"]["rho"]) < 1e-9
    tied = read([X], r, block=20, n_boot=200, seed=1, lengths=np.where(r > 0, 150.0, 250.0))
    for k in ("u_std_tok", "u_mean_tok"):
        assert abs(tied[k]["shuffled"]) < 3 * tied[k]["shuffled_se"] + 0.01 and abs(tied[k]["copies"] - 1) < 1e-9, tied[k]
    assert tied["u_std_tok"]["deff_ci95"][0] > out["u_std"]["deff_ci95"][1], (tied["u_std_tok"], out["u_std"])

    # DEFF_k against a simulation: fresh batches of Pb groups shuffled into k steps; one step's squared norm over
    # replicates, relative to n independent rollouts. The alternative spread, G/k siblings in every step, would
    # read 1 + (G/k − 1)·rho, which is 0.03 away at these values; the replicate noise is about 0.003.
    rng, Pb, db, k, R = np.random.default_rng(2), 64, 500, 4, 400
    small = rng.normal(0, 0.1, db)
    n, N, ss, uu = Pb * G // k, Pb * G, 0.0, 0.0
    for _ in range(R):
        rb = rng.integers(0, 2, (Pb, G)).astype(float)
        rb[:, 0], rb[:, 1] = 0, 1
        xb = small + rng.normal(0, np.sqrt(rho), (Pb, 1, db)) + rng.normal(0, np.sqrt(1 - rho), (Pb, G, db))
        ub = (advantages(rb, "u_std")[..., None] * xb).reshape(N, db)
        step = ub[rng.permutation(N)[:n]].sum(0)
        ss += step @ step
        uu += (ub ** 2).sum() / N
    sim = ss / (n * uu)
    want = 1 + (G - 1) * out["u_std"]["rho"] * (n - 1) / (N - 1)
    even = 1 + (G / k - 1) * out["u_std"]["rho"]
    assert abs(sim - want) < 0.01 and abs(sim - even) > 0.02, (sim, want, even)
    print(f"MB21-ANALYZE-TOK-SPLIT-OK equal lengths reproduce u_std; wrong answers 250 vs right 150 tokens: "
          f"u_std_tok DEFF {tied['u_std_tok']['deff']:.3f} vs u_std {out['u_std']['deff']:.3f}; shuffled into k={k}: "
          f"simulated {sim:.3f}, formula {want:.3f}, even-spread alternative {even:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run")
    ap.add_argument("--block", type=int, default=16, help="prompts per bootstrap block")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    cfg = ap.parse_args()
    if cfg.selftest:
        return selftest()
    run = Path(cfg.run)
    meta = json.loads((run / "meta.json").read_text())
    rewards = np.array(meta["mixed_rewards"], float)        # [P, G], mixed groups only, in sketch order
    P, G = rewards.shape if len(rewards) else (0, 0)
    res = {"model": meta["model"], "groups_mixed": P, "groups_total": meta["groups_total"], "G": G,
           "accuracy": meta["accuracy"], "truncated": meta["truncated"], "sketch_check": meta["sketch_check"]}
    nc = {}
    for part, v in meta.get("norm_check", {}).items():
        ratio = np.array(v["sketch"]) / np.maximum(np.array(v["exact"]), 1e-300)
        nc[part] = {"median_abs_err": float(np.median(np.abs(ratio - 1))), "max_abs_err": float(np.max(np.abs(ratio - 1)))}
    res["norm_check"] = nc
    res["mean_logprob"] = float(np.mean(meta["mean_logprob"])) if meta.get("mean_logprob") else None
    if P < 3 * cfg.block:
        res["error"] = f"{P} mixed groups, too few for blocks of {cfg.block}"
        (run / "result.json").write_text(json.dumps(res, indent=2))
        print("MB21-TOO-FEW", res["error"], flush=True)
        return
    with gzip.open(run / "rollouts.jsonl.gz", "rt") as f:      # lengths in tokens, in sketch order
        by_i = {g["i"]: g["rollouts"] for g in map(json.loads, f)}
    groups = [by_i[i] for i in meta["mixed_index"]]
    assert [[x["r"] for x in g] for g in groups] == meta["mixed_rewards"], "rollouts.jsonl.gz out of step with meta"
    lengths = np.array([[len(x["ids"]) for x in g] for g in groups], float)
    right, wrong = lengths[rewards > 0], lengths[rewards == 0]
    res["lengths"] = {"right_mean": float(right.mean()), "wrong_mean": float(wrong.mean()),
                      "corr_A_L": float(np.mean([np.corrcoef(a, l)[0, 1] for a, l in zip(rewards, lengths) if l.std() > 0]))}
    parts = {p: np.load(run / f"sketch_{p}.npy", mmap_mode="r") for p in meta["parts"]}
    for part, arr in parts.items():
        assert arr.shape[0] == P * G, (part, arr.shape, P, G)
        res[part] = read([arr], rewards, cfg.block, cfg.n_boot, cfg.seed, lengths)
    res["all"] = read(list(parts.values()), rewards, cfg.block, cfg.n_boot, cfg.seed, lengths)
    (run / "result.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({"MB21": "lengths", **{k: round(v, 3) for k, v in res["lengths"].items()}}), flush=True)
    for part in list(meta["parts"]) + ["all"]:
        for kind, v in res[part].items():
            print(json.dumps({"MB21": part, "w": kind, "rho": round(v["rho"], 4), "deff": round(v["deff"], 3),
                              "deff_ci95": [round(x, 3) for x in v["deff_ci95"]], "shuffled": round(v["shuffled"], 4),
                              "copies": round(v["copies"], 4),
                              "deff_k": {k: round(x[0], 3) for k, x in v["deff_k"].items()}}), flush=True)
    print("MB21-ANALYZE-DONE", flush=True)


if __name__ == "__main__":
    main()
