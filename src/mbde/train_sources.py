"""MB-07 part B trainer: one pass over a fixed budget of accepted chunks, scored on unseen sources.

    python -m mbde.train_sources --gen runs/gen --arm p24k_s1 --sources qwen25_3b --n-prompts 24000 \\
        --eval runs/eval --eval-sources human qwen25_3b llama31_8b gemma3_4b --seed 0 --out runs/b/p24k_s1_s0

Every arm trains the MB-01 model from scratch on exactly n-prompts × samples × copies chunks, each
used once, shuffled, in batches of 64. Arms differ only in where the chunks come from:

  --sources A --n-prompts 24000                       24,000 prompts, one sample each
  --sources A --n-prompts 6000 --samples 4            6,000 prompts, four samples each
  --sources A --n-prompts 6000 --copies 4             6,000 prompts, one sample, each used 4 times
  ... --copies 4 --min-samples 4                      the same, on the prompts the 4-sample arm uses
  --sources A B --n-prompts 24000                     prompts alternate between A and B
  --sources A A --n-prompts 24000                     the same text as A alone, through the mixing
                                                      path (control: must match A alone)

Prompts are taken in mbde.generate's fixed order: the first n-prompts for which every source in
--sources and --require has at least --samples accepted continuations (--min-samples, when it is
larger). Naming the same --require set for every arm gives every arm the same prompts. A source
generated with spare samples per prompt gives its first --samples accepted ones.

Validation loss is read every --eval-every steps on one accepted continuation per held-out prompt
for each evaluation source (984 prompts, fewer where a source has none accepted). The data order
depends on the seed alone, so two arms of one seed that use the same prompts see them in the same
order; compare arms as per-seed differences. Results are flushed at every evaluation.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .model import GPT, SIZES, lm_loss
from .run import device

B = 64


def load(gen_dir, key):
    z = np.load(Path(gen_dir) / f"{key}.npz")
    return z["article"], z["chunks"], z["ok"]


def training_chunks(gen_dir, sources, require, n_prompts, samples, copies, min_samples=0, repeat_first=0, skip_prompts=0):
    """[n_prompts × samples × copies, 128] chunks, and the prompts (articles) they came from.
    repeat_first appends one more copy of the first repeat_first chunks (MB-15's uneven pools).
    skip_prompts passes over that many eligible prompts first (MB-15's control on other prompts)."""
    data = {k: load(gen_dir, k) for k in dict.fromkeys(sources + require)}
    arts = next(iter(data.values()))[0]
    assert all(np.array_equal(a, arts) for a, _, _ in data.values()), "sources were generated on different prompts"
    need = max(samples, min_samples)
    eligible = np.all([ok.sum(1) >= min(need, ok.shape[1]) for _, _, ok in data.values()], axis=0)
    for k, (_, _, ok) in data.items():
        if k in sources and ok.shape[1] < need:
            raise SystemExit(f"{k} has {ok.shape[1]} samples per prompt, the arm needs {need}")
    prompts = np.flatnonzero(eligible)[skip_prompts:skip_prompts + n_prompts]
    if len(prompts) < n_prompts:
        raise SystemExit(f"only {len(prompts)} prompts have {need} accepted samples from every source; need {n_prompts}")
    rows = []
    for j, p in enumerate(prompts):
        _, chunks, ok = data[sources[j % len(sources)]]
        rows.append(chunks[p, np.flatnonzero(ok[p])[:samples]])
    distinct = np.concatenate(rows)
    rows = np.repeat(distinct, copies, axis=0)
    if repeat_first:
        # one more use of each of the first repeat_first distinct chunks; with copies 1 this is rows[:repeat_first],
        # as before. copies > 1 is MB-16's c4500 and c10k (e.g. 4,500 x5 and the first 1,500 once more)
        assert samples == 1 and repeat_first <= len(distinct), "repeat-first needs one sample"
        rows = np.concatenate([rows, distinct[:repeat_first]])
    return rows, arts[prompts]


def cobatched_order(n_rows, group, seed, repeat_first=0):
    """Row order for --cobatch. training_chunks lays a prompt's samples x copies out as `group`
    adjacent rows, so shuffling whole groups keeps each one inside a single batch of B."""
    if repeat_first or group < 2 or B % group or n_rows % group:
        raise SystemExit(f"--cobatch needs groups of 2 or more that divide the batch of {B}, and no --repeat-first; got {group}")
    groups = np.random.default_rng(seed).permutation(n_rows // group)
    return (groups[:, None] * group + np.arange(group)).ravel()


def eval_chunks(eval_dir, key, n):
    """One accepted continuation per held-out prompt (the first), so every source is scored on the
    same openings wherever it has an accepted continuation."""
    _, chunks, ok = load(eval_dir, key)
    has = np.flatnonzero(ok.any(1))[:n]
    return chunks[has, ok[has].argmax(1)]


def loss_on(model, rows, dev, bs=256):
    model.eval()
    with torch.no_grad():
        tot = sum(lm_loss(model, torch.from_numpy(rows[i:i + bs].astype(np.int64)).to(dev)).item() * len(rows[i:i + bs])
                  for i in range(0, len(rows), bs))
    model.train()
    return tot / len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, help="directory of mbde.generate outputs on the train set")
    ap.add_argument("--arm", required=True, help="a name for the output")
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--require", nargs="*", default=[], help="further sources a prompt must be accepted by")
    ap.add_argument("--n-prompts", type=int, required=True)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--copies", type=int, default=1)
    ap.add_argument("--min-samples", type=int, default=0, help="a prompt needs this many accepted samples to be used")
    ap.add_argument("--repeat-first", type=int, default=0, help="use the first this-many chunks one more time")
    ap.add_argument("--skip-prompts", type=int, default=0, help="pass over this many eligible prompts first")
    ap.add_argument("--cobatch", action="store_true",
                    help="keep a prompt's samples (or a chunk's copies) in one batch; prompts are still shuffled (MB-16)")
    ap.add_argument("--save-steps", type=int, nargs="*", default=[], help="save the model's weights before these steps")
    ap.add_argument("--eval", required=True, help="directory of mbde.generate outputs on the heldout set")
    ap.add_argument("--eval-sources", nargs="+", required=True)
    ap.add_argument("--val-n", type=int, default=1024)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (timing only)")
    ap.add_argument("--size", default="16m", choices=sorted(SIZES), help="model shape (MB-20); 16m is the MB-01 model")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast on CUDA (MB-20's larger models); off is fp32 as before")
    ap.add_argument("--init", default="", help="start from this saved state dict (MB-24's warm start); off is a fresh model as before")
    ap.add_argument("--tokens", type=int, default=0, help="train and score on each chunk's first this-many tokens (MB-24 stage B); off is the whole chunk as before")
    ap.add_argument("--tok-start", type=int, default=0, help="with --tokens: the window starts at this token (MB-28); 0 is the chunk's start as before")
    ap.add_argument("--out", required=True)
    cfg = ap.parse_args()

    dev = device()
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, prompts = training_chunks(cfg.gen, cfg.sources, cfg.require, cfg.n_prompts, cfg.samples, cfg.copies, cfg.min_samples, cfg.repeat_first, cfg.skip_prompts)
    val = {k: eval_chunks(cfg.eval, k, cfg.val_n) for k in cfg.eval_sources}
    if cfg.tokens:                         # MB-24 stage B: web rows cut to the maths rows' length; distinct_chunks below counts the cut rows
        a, b = cfg.tok_start, cfg.tok_start + cfg.tokens
        assert b <= rows.shape[1], f"the window {a}:{b} runs past the stored {rows.shape[1]} tokens"
        rows, val = rows[:, a:b], {k: v[:, a:b] for k, v in val.items()}
    steps = len(rows) // B
    empty = [k for k, v in val.items() if not len(v)]
    if empty:
        raise SystemExit(f"no accepted evaluation chunks for {empty}")
    (out / "config.json").write_text(json.dumps({
        **vars(cfg), "device": dev, "chunks": int(len(rows)), "steps": steps,
        "distinct_chunks": int(len(np.unique(rows, axis=0))), "prompts": int(len(prompts)),
        "first_prompts": [int(a) for a in prompts[:5]], "val_chunks": {k: int(len(v)) for k, v in val.items()}}, indent=2))

    torch.manual_seed(cfg.seed)            # the same initialisation for every arm of a seed
    model = (GPT() if cfg.size == "16m" else GPT(**SIZES[cfg.size])).to(dev)
    if cfg.init:                           # MB-24: every seed starts from the same pretrained weights
        model.load_state_dict(torch.load(cfg.init, map_location=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg.warmup))
    order = np.random.default_rng(cfg.seed).permutation(len(rows))
    if cfg.cobatch:
        order = cobatched_order(len(rows), cfg.samples * cfg.copies, cfg.seed, cfg.repeat_first)
    if not cfg.repeat_first:               # MB-16: how many prompts each batch draws from, under either order
        per = [len(np.unique(order[s * B:(s + 1) * B] // (cfg.samples * cfg.copies))) for s in range(steps)]
        (out / "order.json").write_text(json.dumps({"group": cfg.samples * cfg.copies, "cobatch": bool(cfg.cobatch),
                                                    "prompts_per_batch_min": min(per), "prompts_per_batch_max": max(per),
                                                    "prompts_per_batch_mean": float(np.mean(per))}))
    evals, recent, train_s = [], [], 0.0
    log = open(out / "log.jsonl", "w")
    for step in range(steps + 1):
        if step % cfg.eval_every == 0 or step == steps:
            e = {"step": step, "chunks_seen": step * B, "val": {k: loss_on(model, v, dev) for k, v in val.items()},
                 "train_loss": float(np.mean(recent[-cfg.eval_every:])) if recent else None}
            evals.append(e)
            log.write(json.dumps(e) + "\n")
            log.flush()
            (out / "result.json").write_text(json.dumps({"arm": cfg.arm, "seed": cfg.seed, "steps": steps,
                                                         "steps_run": step, "evals": evals,
                                                         "train_seconds": round(train_s, 1)}, indent=2))
        if step in cfg.save_steps:
            torch.save(model.state_dict(), out / f"ckpt_{step}.pt")
        if step == steps:
            break
        t0 = time.time()
        x = torch.from_numpy(rows[order[step * B:(step + 1) * B]].astype(np.int64)).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.amp and dev == "cuda"):
            loss = lm_loss(model, x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        recent.append(loss.item())
        train_s += time.time() - t0
        if cfg.max_steps and step + 1 >= cfg.max_steps:     # MB-20 pilot: timing only, never a result
            if dev == "cuda":
                torch.cuda.synchronize()
            print(json.dumps({"timing": cfg.size, "amp": cfg.amp, "steps": step + 1, "train_seconds": round(train_s, 2),
                              "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else None}), flush=True)
            print("MB-TRAIN-TIMING", cfg.size, flush=True)
            return
    print(json.dumps({"arm": cfg.arm, "seed": cfg.seed, "steps": steps,
                      "final": {k: round(v, 4) for k, v in evals[-1]["val"].items()}}), flush=True)
    print("MB-TRAIN-DONE", cfg.arm, cfg.seed, flush=True)


if __name__ == "__main__":
    main()
