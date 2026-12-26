"""MB-07 part A: gradient correlation between texts of one generating model, prompts × sources crossed.

    python -m mbde.measure_generators --ckpt <path> --gen runs/gen --sources qwen25_05b llama31_8b \\
                                      --human human --out runs/meas

Every source continued the same openings (mbde.generate), so each pair of chunks falls in one cell:

  same source, different prompt       X[s, s]     the generator's shared component
  different source, same prompt       prompt      the topic's shared component
  same source, same prompt, 2 samples both
  different source, different prompt  X[s, t]

With G_mix the mean of X over all (s, t), which is the squared norm of the mean gradient of a batch
whose sources are drawn independently, and σ² = M² − G_mix:

  rho_gen[s]   (X[s, s] − G_mix) / σ²      mean over s is rho_gen, the between-source share of
                                           variance; a batch of n chunks from one source on n prompts
                                           then has DEFF = 1 + (n − 1)·rho_gen against the mixed batch
  rho_excess   (mean X[s, s] − G_x) / (M² − G_x), G_x the mean of X[s, t] over s ≠ t
  rho_prompt   (mean prompt[s, t] over s ≠ t − G_x) / (M² − G_x)

Different-prompt cells use pairs from different blocks of prompts only, so a bootstrap over blocks
never pairs a prompt with itself (GramStats' rule). Memory is one float64 sum per source per block.

Controls, each of which can come out wrong:
  shuffled   source labels permuted within every prompt: rho_gen must read 0
  split      one source's two samples labelled as two sources at random: between-label X must
             equal within-label X
  copies     one chunk repeated n times: measured DEFF must read n
  anchor     the human source's chunk against later chunks of its own article, beside those chunks
             against each other. Both must be positive. The lead reads about 0.014 higher on the
             pilot prompts (local run, 2026-10-05), so equality is not the test
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .generate import CHUNK, PROMPT_TOKENS, ROOT, Openings, screen
from .grads import per_example_grads
from .model import GPT, lm_loss
from .run import deff, device


MIN_BLOCKS = 4


def f64(x):
    return x.double() if x.device.type != "mps" else x.float().cpu().double()


def flat_grads(model, idx):
    g = per_example_grads(model, idx)
    return f64(torch.cat([g["embed"], g["blocks"]], 1))


class CrossedStats:
    """Sums for a prompts × sources design. Feed prompts block by block, then call finish().

    A source may give any number of chunks for a prompt, including none (a continuation the screen
    rejected), so every mean is a sum of inner products over a count of pairs."""

    def __init__(self, n_sources, n_blocks):
        self.S, self.nb = n_sources, n_blocks
        self.H = np.zeros((n_blocks, n_sources, n_sources))   # Σ_p <A_sp, A_tp>, A = sum over samples
        self.C = np.zeros((n_blocks, n_sources, n_sources))   # Σ_p r_sp·r_tp, the pairs behind H
        self.Q = np.zeros((n_blocks, n_sources))              # Σ ‖g‖²
        self.n = np.zeros((n_blocks, n_sources))              # chunks
        self.store = None                                     # [nb·S, d] block sums of A
        self.gram = None

    def add_prompt(self, b, grads):
        """grads: one [r_s, d] float64 tensor per source (r_s may be 0), all for the same prompt."""
        A = torch.stack([g.sum(0) for g in grads])
        r = np.array([len(g) for g in grads], float)
        if self.store is None:
            self.store = torch.zeros(self.nb * self.S, A.shape[1], dtype=torch.float64, device=A.device)
        self.H[b] += (A @ A.T).cpu().numpy()
        self.C[b] += np.outer(r, r)
        self.Q[b] += [g.pow(2).sum().item() for g in grads]
        self.n[b] += r
        self.store[b * self.S:(b + 1) * self.S] += A

    def finish(self):
        g = (self.store @ self.store.T).cpu().numpy()
        self.gram = g.reshape(self.nb, self.S, self.nb, self.S)
        self.store = None

    def estimate(self, src=None, w=None):
        """src: the sources in this view. w: block weights (bootstrap counts)."""
        src = np.arange(self.S) if src is None else np.asarray(src)
        w = np.ones(self.nb) if w is None else w
        n = self.n[:, src]
        Q = (w[:, None] * self.Q[:, src]).sum(0)
        H = (w[:, None, None] * self.H[:, src][:, :, src]).sum(0)
        C = (w[:, None, None] * self.C[:, src][:, :, src]).sum(0)
        W = np.outer(w, w)
        np.fill_diagonal(W, 0.0)
        X = (np.einsum("ab,asbt->st", W, self.gram[:, src][:, :, :, src])
             / np.einsum("ab,as,bt->st", W, n, n))
        off = ~np.eye(len(src), dtype=bool)
        M2 = (Q / (w[:, None] * n).sum(0)).mean()
        G_mix = X.mean()
        s2 = M2 - G_mix
        out = {"rho_gen": float((np.diag(X).mean() - G_mix) / s2),
               "rho_gen_by_source": [float(v) for v in (np.diag(X) - G_mix) / s2],
               "X_within": float(np.diag(X).mean()), "M2": float(M2), "G_mix": float(G_mix), "sigma2": float(s2)}
        if len(src) > 1:
            G_x = X[off].mean()
            out.update(rho_excess=float((np.diag(X).mean() - G_x) / (M2 - G_x)),
                       rho_prompt=float(((H / np.where(C > 0, C, np.nan))[off].mean() - G_x) / (M2 - G_x)),
                       X_between=float(G_x))
        pairs = np.diag(C) - (w[:, None] * n).sum(0)           # Σ r(r − 1): two samples of one prompt
        two = pairs > 0
        if two.any():
            both = (np.diag(H)[two] - Q[two]) / pairs[two]
            out["rho_both"] = float((both.mean() - G_mix) / s2)
        return out

    def result(self, src=None, n_boot=2000, seed=2):
        rng = np.random.default_rng(seed)
        est = self.estimate(src)
        boots = [self.estimate(src, np.bincount(rng.integers(0, self.nb, self.nb), minlength=self.nb).astype(float))
                 for _ in range(n_boot)]
        for k in ("rho_gen", "rho_excess", "rho_prompt", "rho_both"):
            if k in est:
                v = np.array([b[k] for b in boots])
                est[k + "_ci95"] = [float(x) for x in np.percentile(v, [2.5, 97.5])]
                est[k + "_se"] = float(v.std(ddof=1))
        by = np.array([b["rho_gen_by_source"] for b in boots])
        est["rho_gen_by_source_se"] = [float(x) for x in by.std(0, ddof=1)]
        d = np.array([b["X_within"] - b.get("X_between", np.nan) for b in boots]) / est["sigma2"]
        est["within_minus_between_over_sigma2"] = [float(est["X_within"] - est.get("X_between", np.nan)) / est["sigma2"],
                                                   *[float(x) for x in np.percentile(d, [2.5, 97.5])]]
        return est


class Sources:
    """The continuations of every source and which of them pass the screen.

    screen_rule "all": a prompt is used only if every continuation of every source passes (the
    pilot's rule). "chunk": each continuation stands alone, so a source's failures cost only its own
    chunks. Either way the estimate describes accepted text, and `screened` says how much was not."""

    def __init__(self, gen_dir, keys, human, enc, screen_rule="all"):
        self.keys = list(keys) + ([human] if human else [])
        self.n_gen = len(keys)
        z = [np.load(Path(gen_dir) / f"{k}.npz") for k in self.keys]
        self.articles = z[0]["article"]
        assert all(np.array_equal(x["article"], self.articles) for x in z), "sources were generated on different prompts"
        self.chunks = [x["chunks"] for x in z]                 # [P, R_s, 128] each
        self.R = [c.shape[1] for c in self.chunks]
        keep = np.ones(len(self.articles), bool)
        self.screened, self.ok = {}, []
        for k, c, x in zip(self.keys, self.chunks, z):
            ok = np.ones(c.shape[:2], bool)
            counts = {"short": 0, "loop": 0, "markup": 0}
            for i in range(c.shape[0]):
                for r in range(c.shape[1]):
                    f = screen(enc.decode(c[i, r][: x["n_tok"][i, r]].tolist()), c[i, r], x["n_tok"][i, r])
                    for name in counts:
                        counts[name] += f[name]
                    ok[i, r] = not (f["short"] or f["loop"] or f["markup"])
            self.screened[k] = {**counts, "chunks": int(ok.size), "chunks_passed": int(ok.sum()),
                                "prompts_failed": int((~ok.all(1)).sum())}
            keep &= ok.all(1)
            self.ok.append(ok)
        if screen_rule == "all":
            self.ok = [o & keep[:, None] for o in self.ok]
        self.kept = np.flatnonzero(np.any([o.any(1) for o in self.ok[:self.n_gen]], axis=0))

    def passing(self, s, p):
        return np.flatnonzero(self.ok[s][p])

    def tensor(self, s, p, dev):
        return torch.from_numpy(self.chunks[s][p, self.passing(s, p)].astype(np.int64)).to(dev)


def training_twins(op):
    """Articles of the prompt set whose opening is also a training article's opening. The measuring
    checkpoints trained on those, so they did see these openings (WikiText repeats some articles)."""
    split = np.load(ROOT / "data" / "mb01" / "split.npy")
    n_per = np.diff(op._start)
    train = {op.tokens(a, PROMPT_TOKENS).tobytes() for a in np.flatnonzero((split == 0) & (n_per >= 1))}
    return np.array([a for a in op.articles if op.tokens(a, PROMPT_TOKENS).tobytes() in train], dtype=int)


def crossed(model, src, rng, block, split_source, n_boot, dev, controls=True):
    prompts = rng.permutation(src.kept)
    nb = len(prompts) // block
    prompts = prompts[: nb * block]
    S, G = len(src.keys), src.n_gen
    main, shuf, split = CrossedStats(S, nb), CrossedStats(G, nb), CrossedStats(2, nb)
    t0 = time.time()
    for i, p in enumerate(prompts):
        b = i // block
        counts = [len(src.passing(s, p)) for s in range(S)]
        g = flat_grads(model, torch.cat([src.tensor(s, p, dev) for s in range(S)]))
        per = list(torch.split(g, counts))
        main.add_prompt(b, per)
        if not controls:
            continue
        perm = rng.permutation(G)
        shuf.add_prompt(b, [per[j] for j in perm])
        if counts[split_source] >= 2:
            pair = per[split_source][rng.permutation(counts[split_source])[:2]]
            split.add_prompt(b, [pair[[0]], pair[[1]]])
        if (i + 1) % 100 == 0:
            print(json.dumps({"stage": "crossed", "prompts": i + 1, "of": len(prompts), "seconds": round(time.time() - t0)}), flush=True)
    for st in (main, shuf, split) if controls else (main,):
        st.finish()
    gens = np.arange(G)
    out = {"blocks": nb, "block": block, "prompts": int(nb * block),
           "chunks_by_source": [int(x) for x in main.n.sum(0)],
           "generators": main.result(gens, n_boot),
           "all_sources": main.result(None, n_boot) if S > G else None,
           "shuffled": shuf.result(None, n_boot) if controls else None,
           "split": split.result(None, n_boot) if controls else None}
    if S > G:   # the human source's own value, the same statistic as a generator's
        a = out["all_sources"]
        out["human"] = {"rho": a["rho_gen_by_source"][-1], "se": a["rho_gen_by_source_se"][-1]}
    return out


def anchor(model, op, src, rng, others, n_boot, dev):
    """Human continuation h against `others` later chunks o of its own article, and o against o.

    h is read from the human source's file, the chunk the crossed design measures, so a fault in the
    decode/encode round trip, the screen or the prompt order shows up here. The bootstrap resamples
    articles with the baseline G held fixed, as in MB-03c."""
    S, ho, oo, g2 = None, [], [], []
    kept = np.flatnonzero(src.ok[-1][:, 0] & np.isin(np.arange(len(src.articles)), src.kept))
    articles = src.articles[kept]
    for p, a in zip(kept, articles):
        rows = rng.choice(op.rows(a)[2:], others, replace=False)   # the continuation ends inside chunk 1
        h = src.chunks[-1][p, 0]
        x = torch.from_numpy(np.concatenate([h[None], op.chunks[rows]]).astype(np.int64)).to(dev)
        g = flat_grads(model, x)
        s = g.sum(0)
        so = g[1:].sum(0)
        ho.append((g[0] @ so).item() / others)
        oo.append(((so @ so).item() - g[1:].pow(2).sum().item()) / (others * (others - 1)))
        g2.append(g.pow(2).sum().item() / (others + 1))
        S = s if S is None else S + s
    ho, oo, g2 = map(np.array, (ho, oo, g2))
    n, m = len(articles), others + 1
    total = (S @ S).item()
    # baseline from cross-article pairs only: Σ_a ‖s_a‖² = m·g2 + within-article pair sums
    within = m * g2 + 2 * others * ho + others * (others - 1) * oo
    G = (total - within.sum()) / ((n * m) ** 2 - n * m * m)
    M2 = g2.mean()

    def rho(c, idx):
        return (c[idx].mean() - G) / (g2[idx].mean() - G)

    full = np.arange(n)
    boots = np.array([[rho(ho, i), rho(oo, i)] for i in (rng.integers(0, n, n) for _ in range(n_boot))])
    diff = boots[:, 0] - boots[:, 1]
    return {"articles": n, "others": others, "rho_h_o": float(rho(ho, full)), "rho_o_o": float(rho(oo, full)),
            "rho_h_o_ci95": [float(x) for x in np.percentile(boots[:, 0], [2.5, 97.5])],
            "rho_o_o_ci95": [float(x) for x in np.percentile(boots[:, 1], [2.5, 97.5])],
            "diff": float(rho(ho, full) - rho(oo, full)), "diff_ci95": [float(x) for x in np.percentile(diff, [2.5, 97.5])],
            "G_over_sigma2": float(G / (M2 - G))}


def batch_var(model, draw, K, dev, blocks=10):
    """Variance of the batch-mean gradient over K draws, and its value in each of `blocks` blocks."""
    per = K // blocks
    tot_s, tot_q, block_vars = 0, 0.0, []
    for _ in range(blocks):
        s, q = 0, 0.0
        for _ in range(per):
            model.zero_grad(set_to_none=True)
            lm_loss(model, draw()).backward()
            g = f64(torch.cat([p.grad.reshape(-1) for p in model.parameters()]))
            s = s + g
            q += (g @ g).item()
        block_vars.append((q - (s @ s).item() / per) / (per - 1))
        tot_s, tot_q = tot_s + s, tot_q + q
    return (tot_q - (tot_s @ tot_s).item() / (per * blocks)) / (per * blocks - 1), block_vars


def variance_arms(model, src, rng, n, K, dev):
    """ONE: n chunks from one generator on n prompts. MIX: generators drawn independently. X: n copies.

    Prompts are distinct within a batch. Drawing n of a small kept pool shrinks the prompt's share of
    the mixed batch's variance (MB-02c), so copies read a little above n at 128 prompts."""
    G = src.n_gen
    pool = [np.array([p for p in src.kept if src.ok[s][p].any()]) for s in range(G)]

    def batch(kind):
        gens = np.full(n, rng.integers(G)) if kind == "one" else rng.integers(0, G, n)
        used, rows = set(), []
        for s in gens:                                   # distinct prompts within a batch
            p = int(rng.choice(pool[s]))
            while p in used:
                p = int(rng.choice(pool[s]))
            used.add(p)
            rows.append(src.chunks[s][p, rng.choice(src.passing(s, p))])
        rows = np.stack(rows)
        if kind == "copies":
            rows = np.repeat(rows[:1], n, 0)
        return torch.from_numpy(rows.astype(np.int64)).to(dev)

    v = {k: batch_var(model, lambda k=k: batch(k), K, dev) for k in ("mix", "one", "copies")}
    return {"n": n, "K": K, "mix": {"var": v["mix"][0]},
            "one": {"var": v["one"][0], **deff(v["one"][0], v["mix"][0], v["one"][1], v["mix"][1])},
            "copies": {"var": v["copies"][0], **deff(v["copies"][0], v["mix"][0], v["copies"][1], v["mix"][1])}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--gen", required=True, help="directory of mbde.generate outputs")
    ap.add_argument("--sources", nargs="+", required=True, help="generator keys")
    ap.add_argument("--human", default="human", help="key of the human source, or '' for none")
    ap.add_argument("--set", default="pilot", choices=("pilot", "heldout"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--screen", default="all", choices=("all", "chunk"), help="see Sources")
    ap.add_argument("--only-crossed", action="store_true", help="the crossed estimate alone: no controls, anchor or variance arms")
    ap.add_argument("--drop-twins", action="store_true", help="leave out prompts whose opening a training article shares")
    ap.add_argument("--block", type=int, default=4, help="prompts per bootstrap block")
    ap.add_argument("--batch-n", type=int, default=32, help="chunks per batch in the variance arms")
    ap.add_argument("--K", type=int, default=600)
    ap.add_argument("--others", type=int, default=6)
    ap.add_argument("--split-source", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--meas-seed", type=int, default=1)
    ap.add_argument("--math-sdpa", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    cfg = ap.parse_args()
    if cfg.smoke:
        cfg.block, cfg.batch_n, cfg.K, cfg.others, cfg.n_boot = 1, 2, 20, 2, 50
    if cfg.math_sdpa:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        math_kernel = sdpa_kernel(SDPBackend.MATH)  # held: a dropped context manager restores the flags at once
        math_kernel.__enter__()

    import tiktoken
    dev = device()
    src = Sources(cfg.gen, cfg.sources, cfg.human, tiktoken.get_encoding("gpt2"), cfg.screen)
    op = Openings(cfg.set)
    assert np.array_equal(np.sort(src.articles), np.sort(op.articles[: len(src.articles)])), "prompt set mismatch"
    twins = training_twins(op)
    if cfg.drop_twins:
        src.kept = src.kept[~np.isin(src.articles[src.kept], twins)]
    model = GPT().to(dev)
    model.load_state_dict(torch.load(cfg.ckpt, map_location=dev))
    rng = np.random.default_rng(cfg.meas_seed)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"ckpt": cfg.ckpt, "config": vars(cfg), "sources": src.keys, "samples": src.R, "screen_rule": cfg.screen,
           "prompts_generated": int(len(src.articles)), "prompts_kept": int(len(src.kept)), "screen": src.screened,
           "training_twins": int(len(twins)), "twins_dropped": bool(cfg.drop_twins)}

    def flush(stage):   # one write per finished stage, so a crash keeps the earlier ones
        res["seconds"] = time.time() - t0
        (out / "result.json").write_text(json.dumps(res, indent=2))
        print(json.dumps({"stage": stage, "seconds": round(res["seconds"])}), flush=True)

    flush("screen")
    n = min(cfg.batch_n, min(int(o.any(1).sum()) for o in src.ok[:src.n_gen]) // 2)
    if len(src.kept) // cfg.block < MIN_BLOCKS or n < 2:
        # the screen rate is itself what a pilot measures: record it and finish, do not crash
        res["stopped"] = f"{len(src.kept)} prompts pass the screen for every source; need {MIN_BLOCKS} blocks of {cfg.block}"
        flush("stopped")
        print(json.dumps({"ckpt": Path(cfg.ckpt).name, "stopped": res["stopped"], "screen": src.screened}), flush=True)
        print("MB-MEASURE-DONE", flush=True)
        return
    res["crossed"] = c = crossed(model, src, rng, cfg.block, cfg.split_source, cfg.n_boot, dev, not cfg.only_crossed)
    flush("crossed")
    if cfg.only_crossed:
        g = c["generators"]
        print(json.dumps({"ckpt": Path(cfg.ckpt).name, "screen": cfg.screen, "prompts": c["prompts"],
                          "chunks_by_source": c["chunks_by_source"], "rho_gen": round(g["rho_gen"], 4),
                          "rho_gen_ci95": [round(x, 4) for x in g["rho_gen_ci95"]],
                          "rho_prompt": round(g["rho_prompt"], 4), "human": c.get("human")}), flush=True)
        print("MB-MEASURE-DONE", flush=True)
        return
    if cfg.human:
        res["anchor"] = anchor(model, op, src, rng, cfg.others, cfg.n_boot, dev)
        flush("anchor")
    res["variance"] = v = variance_arms(model, src, rng, n, cfg.K, dev)
    v["predicted_deff"] = 1 + (n - 1) * c["generators"]["rho_gen"]
    flush("variance")
    g = c["generators"]
    print(json.dumps({"ckpt": Path(cfg.ckpt).name, "prompts_kept": res["prompts_kept"],
                      "rho_gen": round(g["rho_gen"], 4), "rho_gen_se": round(g["rho_gen_se"], 4),
                      "rho_prompt": round(g.get("rho_prompt", float("nan")), 4),
                      "shuffled": round(c["shuffled"]["rho_gen"], 4),
                      "split_within_minus_between": [round(x, 4) for x in c["split"]["within_minus_between_over_sigma2"]],
                      "human": round(c["human"]["rho"], 4) if "human" in c else None,
                      "anchor_h_o_minus_o_o": [round(res["anchor"]["diff"], 4), *[round(x, 4) for x in res["anchor"]["diff_ci95"]]]
                      if "anchor" in res else None,
                      "variance_n": n,
                      "one_meas_pred": [round(v["one"]["deff"], 3), round(v["predicted_deff"], 3)],
                      "copies": round(v["copies"]["deff"], 3)}), flush=True)
    print("MB-MEASURE-DONE", flush=True)


if __name__ == "__main__":
    main()
