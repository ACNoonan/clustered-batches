"""MB-21 stage 1: sample G rollouts per GSM8K prompt, grade them, and sketch each rollout's gradient.

    python probe.py --src SRC --model Qwen/Qwen2.5-0.5B-Instruct --prompts 512 --G 8 --out OUT
    python probe.py --sketch-selftest      the count-sketch's inner products on random vectors, CPU, seconds

Nothing is trained. The model is the policy at the start of GRPO, so the importance ratio is 1, the
clip is inactive and the KL term has zero gradient: a rollout's GRPO gradient is A·g, with g the
gradient of its mean token log-probability (GRPO's per-sequence mean). This writes g only;
analyze.py applies the advantages.

Sampling is the policy itself: temperature 1, top_p 1, top_k off. The prompt is Qwen's chat
template with the instruction Qwen uses for math ("Please reason step by step, and put your final
answer within \\boxed{}."). Rewards are 1 for a correct final answer (MB-19's grade.py), else 0.

Gradients are count-sketched to --dsketch coordinates per part: each parameter coordinate goes to
one bucket with a random sign, so a sketch's inner products are unbiased for the full ones. Parts:
`embed` (the token embedding, tied to the output head in Qwen2.5 up to 3B) and `blocks`
(everything else). Only groups with mixed rewards are sketched; the rest have zero advantage in
GRPO and contribute to neither arm. The first --exact rollouts are also kept in full, and their
exact Gram is written beside the sketch's (precondition: the sketch must agree).

Outputs: OUT/rollouts.jsonl.gz, OUT/sketch_<part>.npy [n_mixed·G, dsketch] float32, OUT/meta.json.
"""
import argparse
import gzip
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-10-22-MB-19-exchange-rate-fine-tuning"))
from grade import equal, extract, gsm8k_gold  # noqa: E402

INSTR = "Please reason step by step, and put your final answer within \\boxed{}."
# The policy itself. Qwen2.5-Instruct ships temperature 0.7, top_p 0.8, top_k 20 and repetition_penalty 1.1 in its
# generation_config, and generate() would apply any of them that is not overridden here (top_k 0 disables top-k).
SAMPLING = {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0}


def part_of(name):
    return "embed" if ("embed_tokens" in name or "lm_head" in name) else "blocks"


class Sketch:
    """Count-sketch of a model's gradient into one buffer per part. Hashes are regenerated from a
    per-parameter seed on every call rather than stored, so memory is one buffer per part."""

    def __init__(self, named, d, seed, dev):
        self.d, self.dev = d, dev
        self.params = [(n, p, zlib.crc32(n.encode()) ^ seed) for n, p in named if p.requires_grad]
        self.parts = sorted({part_of(n) for n, _, _ in self.params})

    def _hash(self, numel, s):
        gen = torch.Generator(device=self.dev).manual_seed(s)
        idx = torch.randint(0, self.d, (numel,), generator=gen, device=self.dev)
        sign = torch.randint(0, 2, (numel,), generator=gen, device=self.dev, dtype=torch.int8)
        return idx, sign.float().mul_(2).sub_(1)

    def __call__(self, grads):
        out = {k: torch.zeros(self.d, device=self.dev) for k in self.parts}
        for (n, _, s), g in zip(self.params, grads):
            if g is None:
                continue
            g = g.reshape(-1).float()
            idx, sign = self._hash(g.numel(), s)
            out[part_of(n)].index_add_(0, idx, g * sign)
        return out


def sketch_selftest():
    torch.manual_seed(0)
    a = torch.nn.Parameter(torch.randn(200_000))
    b = torch.nn.Parameter(torch.randn(50_000))
    sk = Sketch([("embed_tokens.weight", a), ("layers.0.w", b)], 2 ** 14, 7, "cpu")
    xs = [[torch.randn(200_000), torch.randn(50_000)] for _ in range(6)]
    xs[1] = [xs[0][0] * 0.6 + xs[1][0] * 0.8, xs[0][1] * 0.6 + xs[1][1] * 0.8]   # a planted cosine of 0.6
    S = [sk(x) for x in xs]
    for part, j in (("embed", 0), ("blocks", 1)):
        ex = torch.tensor([[float(xs[i][j] @ xs[k][j]) for k in range(6)] for i in range(6)])
        es = torch.tensor([[float(S[i][part] @ S[k][part]) for k in range(6)] for i in range(6)])
        nrm = ex.diag().sqrt()
        err = ((es - ex) / (nrm[:, None] * nrm[None, :])).abs().max().item()
        assert err < 0.05, (part, err)                       # about 1/sqrt(2^14) = 0.008 per entry
        assert abs(ex[0, 1] / (nrm[0] * nrm[1]) - 0.6) < 0.01
    again = sk(xs[0])
    assert all(torch.equal(again[p], S[0][p]) for p in again), "hashes must regenerate identically"
    print(f"MB21-SKETCH-SELFTEST-OK max cosine error {err:.4f} at d=2^14")


def load_prompts(src, n, seed):
    import pandas as pd
    df = pd.read_parquet(Path(src) / "gsm8k_train.parquet")
    pick = np.random.default_rng(seed).permutation(len(df))[:n]
    return [{"i": int(i), "q": df.question.iloc[i], "gold": gsm8k_gold(df.answer.iloc[i])} for i in pick]


def chat(tok, q):
    return tok.apply_chat_template([{"role": "user", "content": f"{q}\n{INSTR}"}], tokenize=False,
                                   add_generation_prompt=True)


@torch.no_grad()
def rollouts(model, tok, prompts, G, max_new, per_batch, dev, seed):
    tok.padding_side = "left"
    out = []
    torch.manual_seed(seed)
    t0 = time.time()
    for s in range(0, len(prompts), per_batch):
        chunk = prompts[s:s + per_batch]
        enc = tok([chat(tok, p["q"]) for p in chunk], return_tensors="pt", padding=True).to(dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            gen = model.generate(**enc, **SAMPLING, max_new_tokens=max_new, num_return_sequences=G,
                                 pad_token_id=tok.pad_token_id)
        L = enc["input_ids"].shape[1]
        for j, p in enumerate(chunk):
            prompt_ids = enc["input_ids"][j][enc["attention_mask"][j].bool()].tolist()
            group = []
            for k in range(G):
                ids = gen[j * G + k, L:].tolist()
                eos = [t for t, x in enumerate(ids) if x in (tok.eos_token_id, tok.pad_token_id)]
                ended = bool(eos)
                ids = ids[: eos[0] + 1] if ended else ids
                text = tok.decode(ids, skip_special_tokens=True)
                group.append({"ids": ids, "text": text, "ended": ended, "r": float(equal(extract(text), p["gold"]))})
            out.append({**p, "prompt_ids": prompt_ids, "rollouts": group})
        print(json.dumps({"stage": "generate", "prompts": len(out), "of": len(prompts), "seconds": round(time.time() - t0)}), flush=True)
    return out


def seq_grad(model, prompt_ids, ids, dev):
    """Gradient of the mean log-probability of the rollout's tokens given the prompt."""
    x = torch.tensor([prompt_ids + ids], device=dev)
    model.zero_grad(set_to_none=True)
    with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
        h = model.model(input_ids=x).last_hidden_state[0, len(prompt_ids) - 1:-1]
        logits = model.lm_head(h).float()
    lp = torch.log_softmax(logits, -1).gather(1, torch.tensor(ids, device=dev)[:, None]).mean()
    lp.backward()
    return [p.grad for p in model.parameters() if p.requires_grad], float(lp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sketch-selftest", action="store_true")
    ap.add_argument("--src")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompts", type=int, default=512)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--per-batch", type=int, default=16, help="prompts per generate call")
    ap.add_argument("--dsketch", type=int, default=2 ** 18)
    ap.add_argument("--exact", type=int, default=4, help="rollouts also kept in full for the sketch check")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    cfg = ap.parse_args()
    if cfg.sketch_selftest:
        return sketch_selftest()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(cfg.model)
    model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=torch.float32, device_map=dev)  # straight to the GPU: 31 GB host
    model.eval()                                             # Qwen2.5 has no dropout; eval only fixes that

    roll_path = out / "rollouts.jsonl.gz"
    if roll_path.exists():
        with gzip.open(roll_path, "rt") as f:
            groups = [json.loads(line) for line in f]
    else:
        groups = rollouts(model, tok, load_prompts(cfg.src, cfg.prompts, cfg.seed), cfg.G, cfg.max_new,
                          cfg.per_batch, dev, cfg.seed)
        tmp = roll_path.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as f:
            for g in groups:
                f.write(json.dumps(g) + "\n")
        tmp.rename(roll_path)                                # a kill mid-write leaves no truncated file to resume from
    rs = np.array([[r["r"] for r in g["rollouts"]] for g in groups])
    mixed = [g for g, r in zip(groups, rs) if 0 < r.sum() < len(r)]
    print(json.dumps({"stage": "graded", "accuracy": round(float(rs.mean()), 4), "mixed": len(mixed), "of": len(groups),
                      "truncated": round(float(np.mean([not r["ended"] for g in groups for r in g["rollouts"]])), 4)}), flush=True)

    sk = Sketch(model.named_parameters(), cfg.dsketch, cfg.seed + 1, dev)
    n = len(mixed) * cfg.G
    mm = {p: np.lib.format.open_memmap(out / f"sketch_{p}.npy", mode="w+", dtype=np.float32, shape=(n, cfg.dsketch))
          for p in sk.parts}
    exact, exact_sk = [], []
    norms, lps = [], []                                      # per rollout: exact and sketched ‖g‖² per part; mean log-prob
    t0 = time.time()
    row = 0
    for gi, g in enumerate(mixed):
        for r in g["rollouts"]:
            grads, lp = seq_grad(model, g["prompt_ids"], r["ids"], dev)
            s = sk(grads)
            ex2 = {p: 0.0 for p in sk.parts}
            for (nm, _, _), x in zip(sk.params, grads):
                if x is not None:
                    ex2[part_of(nm)] += float(x.float().pow(2).sum())
            norms.append({p: [ex2[p], float(s[p].pow(2).sum())] for p in sk.parts})
            lps.append(lp)
            for p in sk.parts:
                mm[p][row] = s[p].cpu().numpy()
            if len(exact) < cfg.exact:
                exact.append({p: torch.cat([x.reshape(-1).float() for (nm, _, _), x in zip(sk.params, grads)
                                            if x is not None and part_of(nm) == p]).cpu() for p in sk.parts})
                exact_sk.append({p: s[p].cpu() for p in sk.parts})
            row += 1
        if (gi + 1) % 10 == 0:
            print(json.dumps({"stage": "grads", "groups": gi + 1, "of": len(mixed), "seconds": round(time.time() - t0)}), flush=True)
    for p in mm.values():
        p.flush()

    check = {}
    for p in sk.parts if len(exact) > 1 else []:
        ex = np.array([[float(a[p].double() @ b[p].double()) for b in exact] for a in exact])
        es = np.array([[float(a[p].double() @ b[p].double()) for b in exact_sk] for a in exact_sk])
        nrm = np.sqrt(np.diag(ex))
        cos_ex, cos_es = ex / np.outer(nrm, nrm), es / np.outer(nrm, nrm)
        check[p] = {"max_cosine_error": float(np.abs(cos_es - cos_ex).max()), "cos_exact": cos_ex.tolist(),
                    "cos_sketch": cos_es.tolist()}
    meta = {"model": cfg.model, "config": vars(cfg), "sampling": SAMPLING, "parts": sk.parts, "groups_total": len(groups),
            "accuracy": float(rs.mean()), "truncated": float(np.mean([not r["ended"] for g in groups for r in g["rollouts"]])),
            "mixed_rewards": [[r["r"] for r in g["rollouts"]] for g in mixed], "mixed_index": [g["i"] for g in mixed],
            "mean_len": float(np.mean([len(r["ids"]) for g in mixed for r in g["rollouts"]])),
            "sketch_check": check, "grad_seconds": time.time() - t0, "mean_logprob": lps,
            "norm_check": {p: {"exact": [n[p][0] for n in norms], "sketch": [n[p][1] for n in norms]} for p in sk.parts}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({"stage": "sketch_check", **{p: round(v["max_cosine_error"], 4) for p, v in check.items()}}), flush=True)
    print("MB21-PROBE-DONE", flush=True)


if __name__ == "__main__":
    main()
