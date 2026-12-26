"""MB-20 generation under vLLM: mbde.generate's sampling, screen and output format, at H100 speed.

    python -m mbde.vgen --prompts data/mb20/wikitext_train.npz --model Qwen/Qwen2.5-3B --key qwen25_3b \\
        --samples 1 --max-attempts 4 --normalise --out runs/vgen_wt
    python -m mbde.vgen --selftest            # the bookkeeping on a fake engine, no GPU

What matches mbde.generate: the prompt strings (mbde.promptset decodes the same 64 GPT-2 tokens),
plain ancestral sampling at --temperature with top-k and top-p off and no repetition penalty,
--max-new new tokens, the continuation cut from the decoded prompt-plus-output, the screen
(short, loop, markup), up to --max-attempts attempts with a new seed each, the first attempt kept
when none passes, the optional WikiText normalisation, and the files (<key>.npz with article,
chunks, n_tok, ok, attempts, first_sample; <key>.meta.json; the per-attempt log, gzipped).

What differs, by necessity: the engine (vLLM's kernels, bf16), and the seeding. Each request has
its own seed, crc32(seed|key|slot|article|attempt), instead of one seed per batch, so slot ranges
generated in separate calls never share a seed and can be merged. vLLM's bf16 kernels are not
batch-invariant, so a seed does not reproduce a sample bit for bit in a different batch. The model's own generation_config is ignored (generation_config="vllm"), so nothing but
the parameters above reaches the sampler; the meta file records them.

Slots: --first-sample K numbers the sample slots K, K+1, ... (as in mbde.generate), and --start S
takes the prompt set's openings from S, so the nested MB-20 tiers are separate calls.
"""
import argparse
import gzip
import json
import time
import zlib
from pathlib import Path

import numpy as np

from .generate import CHUNK, PPL_CEILING, encoder, screen, to_chunk
from .promptset import load, prompts_of


def req_seed(seed, key, slot, article, attempt):
    return zlib.crc32(f"{seed}|{key}|{slot}|{article}|{attempt}".encode()) & 0x7FFFFFFF


class Engine:
    """vLLM, loaded once. sample(prompts, seeds) -> [(text, new tokens)], the text cut as mbde.generate cuts it."""

    def __init__(self, cfg, meta):
        from vllm import LLM, SamplingParams
        self.SP = SamplingParams
        kw = dict(model=cfg.model, dtype="bfloat16", seed=cfg.seed, gpu_memory_utilization=cfg.gpu_mem,
                  max_model_len=cfg.max_model_len, enable_prefix_caching=True, max_num_seqs=cfg.max_num_seqs)
        try:
            self.llm = LLM(**kw, generation_config="vllm")
        except TypeError:                                   # older vLLM: no generation_config switch
            self.llm = LLM(**kw)
            meta["generation_config_ignored"] = False
        self.tok = self.llm.get_tokenizer()
        probe = self.tok(" The quick brown fox", add_special_tokens=False).input_ids
        if len(self.tok) < 1000 or len(probe) < 3:
            raise RuntimeError(f"tokenizer has {len(self.tok)} tokens and encodes a 4-word probe to {len(probe)}")
        self.stop_ids = {i for i in (self.tok.eos_token_id, self.tok.pad_token_id) if i is not None}
        self.params = dict(temperature=cfg.temperature, top_p=1.0, top_k=-1, min_p=0.0, repetition_penalty=1.0,
                           presence_penalty=0.0, frequency_penalty=0.0, max_tokens=cfg.max_new, skip_special_tokens=True)
        import vllm
        meta.update(engine="vllm", vllm=vllm.__version__, sampling=self.params, eos_token_id=self.tok.eos_token_id,
                    pad_token_id=self.tok.pad_token_id, prefix_mismatch=0)
        self.meta = meta

    def prompt_ppl(self, prompts):
        outs = self.llm.generate(prompts, self.SP(max_tokens=1, prompt_logprobs=0, temperature=1.0), use_tqdm=False)
        nll, n = 0.0, 0
        for o in outs:
            for tid, lp in zip(o.prompt_token_ids[1:], o.prompt_logprobs[1:]):
                nll -= lp[tid].logprob
                n += 1
        return float(np.exp(nll / n))

    def sample(self, prompts, seeds):
        outs = self.llm.generate(prompts, [self.SP(**self.params, seed=s) for s in seeds], use_tqdm=False)
        res = []
        for p, o in zip(prompts, outs):
            ids = list(o.outputs[0].token_ids)
            stop = [j for j, t in enumerate(ids) if t in self.stop_ids]
            n_new = stop[0] if stop else len(ids)
            full = self.tok.decode(list(o.prompt_token_ids) + ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            bare = p.lstrip(" ")
            if full.startswith(p):
                text = full[len(p):]
            elif full.startswith(bare):
                text = full[len(bare):]
            else:
                self.meta["prefix_mismatch"] += 1
                text = self.tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            res.append((text, n_new))
        return res


class FakeEngine:
    """For --selftest: a planted world. A prompt whose number is a multiple of 5 loops on every
    attempt; one that is a multiple of 3 replies short on its first attempt and long after; the rest
    are long, unique and pass."""

    def __init__(self, cfg, meta):
        meta.update(engine="fake", prefix_mismatch=0)
        self.calls, self.seen, self.samples = [], {}, cfg.samples

    def prompt_ppl(self, prompts):
        return 10.0

    def sample(self, prompts, seeds):
        self.calls.append(list(seeds))
        out = []
        for p, s in zip(prompts, seeds):
            k = int(p.split("#")[1])
            self.seen[p] = self.seen.get(p, 0) + 1
            if k % 5 == 0:
                out.append((" la" * 300, 192))
            elif k % 3 == 0 and self.seen[p] <= self.samples:     # first attempt of each slot
                out.append((" short.", 2))
            else:
                out.append(("".join(f" w{(s * 7 + j) % 100003}" for j in range(160)), 192))
        return out


def run(cfg, Eng):
    enc = encoder()
    ps = load(cfg.prompts)
    stop = len(ps["article"]) if not cfg.n_prompts else cfg.start + cfg.n_prompts
    sl = slice(cfg.start, min(stop, len(ps["article"])))
    arts = ps["article"][sl]
    prompts = prompts_of({"opening": ps["opening"][sl]}, enc) if not cfg.selftest else [f"p#{a}" for a in arts]
    if cfg.n_prompts and len(arts) < cfg.n_prompts:
        raise SystemExit(f"prompt set has {len(arts)} openings from {cfg.start}, need {cfg.n_prompts}")
    R, K = cfg.samples, cfg.first_sample
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    chunks = np.zeros((len(arts), R, CHUNK), np.uint16)
    n_tok = np.zeros((len(arts), R), np.int32)
    ok = np.zeros((len(arts), R), bool)
    attempts = np.zeros((len(arts), R), np.int16)
    first = {k: 0 for k in ("short", "loop", "markup")}
    meta, spaced, new_tokens, gen_s = {}, [], 0, 0.0
    if cfg.normalise:
        from .wikitext_format import normalise
    log = gzip.open(out / f"{cfg.key}.jsonl.gz", "wt")

    def save():
        np.savez(out / f"{cfg.key}.npz", article=arts, chunks=chunks, n_tok=n_tok, ok=ok, attempts=attempts, first_sample=K)

    eng = Eng(cfg, meta)
    meta["prompt_ppl"] = eng.prompt_ppl(prompts[:128])     # mbde.generate scores its first batch, 128 prompts
    if not meta["prompt_ppl"] < cfg.ppl_ceiling:
        raise RuntimeError(f"prompt perplexity {meta['prompt_ppl']:.0f}; the backend is not trustworthy")
    rounds = []
    for attempt in range(cfg.max_attempts):
        todo = [(i, r) for i in range(len(arts)) for r in range(R) if not ok[i, r]]
        if not todo:
            break
        t_round, n_round = time.time(), 0
        for b in range(0, len(todo), cfg.block):
            part = todo[b:b + cfg.block]
            seeds = [req_seed(cfg.seed, cfg.key, K + r, int(arts[i]), attempt) for i, r in part]
            t0 = time.time()
            res = eng.sample([prompts[i] for i, _ in part], seeds)
            gen_s += time.time() - t0
            for (i, r), s, (text, n_new) in zip(part, seeds, res):
                shown = normalise(text) if cfg.normalise else text
                chunk, n = to_chunk(shown, enc)
                f = screen(shown, chunk, n)
                passed = not (f["short"] or f["loop"] or f["markup"])
                attempts[i, r] += 1
                if attempts[i, r] == 1:
                    for k in first:
                        first[k] += f[k]
                    if f["spaced_commas"] is not None:
                        spaced.append(f["spaced_commas"])
                if passed or attempts[i, r] == 1:
                    chunks[i, r], n_tok[i, r], ok[i, r] = chunk, n, passed
                log.write(json.dumps({"article": int(arts[i]), "sample": K + r, "attempt": int(attempts[i, r]), "seed": s,
                                      "n_tok": int(n), "accepted": passed, **f, "text": text}) + "\n")
                new_tokens += n_new
                n_round += n_new
            save()
            print(json.dumps({"key": cfg.key, "attempt": attempt + 1, "done": b + len(part), "of": len(todo),
                              "accepted": int(ok.sum()), "tok_per_s": round(new_tokens / max(gen_s, 1e-9), 1)}), flush=True)
        rounds.append({"attempt": attempt + 1, "requests": len(todo), "seconds": time.time() - t_round, "new_tokens": n_round})
    log.close()
    save()
    n = len(arts) * R
    summary = {"key": cfg.key, "model": cfg.model, "prompts_file": str(cfg.prompts), "start": cfg.start, "prompts": len(arts),
               "samples": R, "first_sample": K, "temperature": cfg.temperature, "max_new": cfg.max_new, "seed": cfg.seed,
               "max_attempts": cfg.max_attempts, "normalise": bool(cfg.normalise),
               **{f"n_{k}": v for k, v in first.items()}, "n": n, "n_accepted": int(ok.sum()),
               "n_accepted_first_attempt": int((ok & (attempts == 1)).sum()), "attempts_total": int(attempts.sum()),
               "spaced_commas_mean": float(np.mean(spaced)) if spaced else None, "new_tokens": new_tokens,
               "seconds": gen_s, "tok_per_s": new_tokens / gen_s if gen_s else None,
               "accepted_per_s": int(ok.sum()) / gen_s if gen_s else None, "rounds": rounds, **meta}
    (out / f"{cfg.key}.meta.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary.items()
                      if k in ("key", "prompts", "samples", "n_short", "n_loop", "n_markup", "n_accepted", "attempts_total",
                               "tok_per_s", "accepted_per_s", "prompt_ppl", "prefix_mismatch", "vllm")}), flush=True)
    print("MB-VGEN-DONE", cfg.key, flush=True)
    return summary


def selftest():
    """Can fail: the retry rule, the slot and start bookkeeping, and per-request seeds, on planted outputs."""
    import tempfile
    from .promptset import save as ps_save
    with tempfile.TemporaryDirectory() as d:
        N = 30
        ps_save(f"{d}/ps.npz", np.arange(100, 100 + N), [f"x{i}" for i in range(N)], np.zeros((N, 64)), np.zeros((N, 128)), {})
        args = ["--prompts", f"{d}/ps.npz", "--model", "fake", "--key", "q", "--samples", "3", "--first-sample", "5",
                "--start", "10", "--n-prompts", "15", "--max-attempts", "3", "--block", "7", "--out", f"{d}/o", "--selftest"]
        cfg = parser().parse_args(args)
        s = run(cfg, FakeEngine)
        z = np.load(f"{d}/o/q.npz")
        assert z["article"].tolist() == list(range(110, 125)), z["article"]
        assert int(z["first_sample"]) == 5
        loops = np.array([a % 5 == 0 for a in z["article"]])
        assert not z["ok"][loops].any() and (z["attempts"][loops] == 3).all(), "a looping prompt must use every attempt and fail"
        assert z["ok"][~loops].all(), "a seed-dependent short reply must pass on a later attempt"
        # a short reply is zero-padded to 128 tokens, so mbde.generate's screen also flags it as a loop
        assert s["n_short"] == 3 * (~loops & (z["article"] % 3 == 0)).sum() and s["n_loop"] == 3 * loops.sum() + s["n_short"]
        lines = [json.loads(l) for l in gzip.open(f"{d}/o/q.jsonl.gz", "rt")]
        assert len(lines) == s["attempts_total"] and len({l["seed"] for l in lines}) == len(lines), "seeds must be per request"
        assert {l["sample"] for l in lines} == {5, 6, 7}
        # the same request, generated alone, gets the same seed: slot ranges can be merged
        assert req_seed(0, "q", 6, 111, 0) == next(l["seed"] for l in lines if (l["sample"], l["article"], l["attempt"]) == (6, 111, 1))
    print("VGEN-SELFTEST-OK", flush=True)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", help="an mbde.promptset file")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--key", default="qwen25_3b")
    ap.add_argument("--out")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n-prompts", type=int, default=0)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--first-sample", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--max-attempts", type=int, default=4)
    ap.add_argument("--normalise", action="store_true", help="WikiText house spacing (WikiText prompt sets only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ppl-ceiling", type=float, default=PPL_CEILING)
    ap.add_argument("--block", type=int, default=20000, help="requests per engine call; the npz is saved after each")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--max-model-len", type=int, default=512)
    ap.add_argument("--max-num-seqs", type=int, default=512)
    ap.add_argument("--selftest", action="store_true")
    return ap


def main():
    cfg = parser().parse_args()
    if cfg.selftest and not cfg.prompts:
        return selftest()
    if not (cfg.prompts and cfg.out):
        raise SystemExit("--prompts and --out are required")
    run(cfg, Engine)


if __name__ == "__main__":
    main()
