"""MB-15: gradient correlation between two samples of one prompt from one generator.

    python -m mbde.measure_same_prompt --ckpt <learner checkpoint> --gen <mbde.generate dir> --key qwen25_3b --out runs/rho/s100
    python -m mbde.measure_same_prompt --selftest      # planted correlation on synthetic gradients, no model

For each prompt with two accepted samples, the first two are a pair. With c the mean inner product
of a pair, G the mean inner product of two chunks on different prompts and M² the mean squared norm:

  rho = (c − G) / (M² − G)

G uses pairs from different blocks of prompts only (CrossedStats' rule), and the interval is a
bootstrap over blocks. A pool of k samples per prompt then has, if this correlation is what makes
samples redundant, an effective size of N / (1 + (k − 1)·rho).

Controls, each of which can come out wrong:
  shuffled   a prompt's first sample paired with another prompt's second: must read 0
  copies     a chunk paired with itself: must read 1 (the pair count and the centring)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .measure_generators import CrossedStats, flat_grads


def pairs_of(gen_dir, key):
    """[P', 2, 128] chunks: the first two accepted samples of every prompt that has two."""
    z = np.load(Path(gen_dir) / f"{key}.npz")
    chunks, ok = z["chunks"], z["ok"]
    rows = [chunks[p, np.flatnonzero(ok[p])[:2]] for p in range(len(chunks)) if ok[p].sum() >= 2]
    return np.stack(rows), int(len(chunks))


def measure(grads_of, n_prompts, block, n_boot, seed, progress=None):
    """grads_of(i) -> [2, d] float64 gradients of prompt i's pair. Returns rho and the two controls."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_prompts)
    nb = len(order) // block
    order = order[: nb * block]
    main, shuf, dup = CrossedStats(1, nb), CrossedStats(1, nb), CrossedStats(1, nb)
    prev = None
    for i, p in enumerate(order):
        b = i // block
        g = grads_of(int(p))
        main.add_prompt(b, [g])
        dup.add_prompt(b, [torch.stack([g[0], g[0]])])
        if prev is not None:                       # this prompt's first sample with the previous prompt's second
            shuf.add_prompt(b, [torch.stack([g[0], prev])])
        prev = g[1].clone()
        if progress and (i + 1) % 100 == 0:
            progress(i + 1, len(order))
    out = {}
    for name, st in (("pairs", main), ("shuffled", shuf), ("copies", dup)):
        st.finish()
        r = st.result(None, n_boot, seed + 1)
        out[name] = {"rho": r["rho_both"], "ci95": r["rho_both_ci95"], "se": r["rho_both_se"], "M2": r["M2"], "G": r["G_mix"]}
    return {"blocks": nb, "block": block, "prompts": int(nb * block), **out}


def selftest():
    """Synthetic gradients with a planted same-prompt correlation and a shared mean."""
    d, P, rho = 4000, 480, 0.08
    rng = np.random.default_rng(0)
    mean = rng.normal(0, 0.15, d)                                   # G > 0, so the centring is exercised
    topic = rng.normal(0, np.sqrt(rho), (P, d))
    noise = rng.normal(0, np.sqrt(1 - rho), (P, 2, d))
    g = torch.from_numpy(mean + topic[:, None] + noise)
    r = measure(lambda i: g[i], P, block=20, n_boot=300, seed=1)
    assert abs(r["pairs"]["rho"] - rho) < 0.004, r["pairs"]
    assert r["pairs"]["ci95"][0] < rho < r["pairs"]["ci95"][1], r["pairs"]
    assert abs(r["shuffled"]["rho"]) < 0.004, r["shuffled"]
    assert abs(r["copies"]["rho"] - 1) < 1e-9, r["copies"]
    flat = torch.from_numpy(mean + rng.normal(0, 1, (P, 2, d)))    # no shared topic: must read 0
    r0 = measure(lambda i: flat[i], P, block=20, n_boot=300, seed=1)
    assert abs(r0["pairs"]["rho"]) < 0.004, r0["pairs"]
    print(f"SAMEPROMPT-PASS planted {rho} read {r['pairs']['rho']:.4f}; no topic read {r0['pairs']['rho']:.4f}; "
          f"shuffled {r['shuffled']['rho']:.4f}; copies {r['copies']['rho']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--ckpt")
    ap.add_argument("--gen", help="directory of mbde.generate outputs")
    ap.add_argument("--key", default="qwen25_3b")
    ap.add_argument("--out")
    ap.add_argument("--block", type=int, default=40, help="prompts per bootstrap block")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--meas-seed", type=int, default=1)
    ap.add_argument("--math-sdpa", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", help="override the device (MB-16: athena's GPU path ran about 22 times slower than a CPU)")
    cfg = ap.parse_args()
    if cfg.selftest:
        return selftest()
    if cfg.math_sdpa:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        math_kernel = sdpa_kernel(SDPBackend.MATH)  # held: a dropped context manager restores the flags at once
        math_kernel.__enter__()
    from .model import GPT, lm_loss
    from .run import device

    dev = cfg.device or device()
    pairs, generated = pairs_of(cfg.gen, cfg.key)
    if cfg.smoke:
        pairs, cfg.block, cfg.n_boot = pairs[:16], 2, 50
    model = GPT().to(dev)
    model.load_state_dict(torch.load(cfg.ckpt, map_location=dev))
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    losses = []

    def grads_of(i):
        x = torch.from_numpy(pairs[i].astype(np.int64)).to(dev)
        with torch.no_grad():
            losses.append(lm_loss(model, x).item())
        return flat_grads(model, x)

    res = measure(grads_of, len(pairs), cfg.block, cfg.n_boot, cfg.meas_seed,
                  lambda i, n: print(json.dumps({"stage": "pairs", "prompts": i, "of": n, "seconds": round(time.time() - t0)}), flush=True))
    res = {"ckpt": cfg.ckpt, "config": vars(cfg), "key": cfg.key, "prompts_generated": generated,
           "prompts_with_two": int(len(pairs)), "loss": float(np.mean(losses)), "seconds": time.time() - t0, **res}
    (out / "result.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({"ckpt": Path(cfg.ckpt).name, "rho": round(res["pairs"]["rho"], 4),
                      "ci": [round(x, 4) for x in res["pairs"]["ci95"]], "shuffled": round(res["shuffled"]["rho"], 4),
                      "copies": round(res["copies"]["rho"], 4), "loss": round(res["loss"], 3)}), flush=True)
    print("MB-RHO-DONE", flush=True)


if __name__ == "__main__":
    main()
