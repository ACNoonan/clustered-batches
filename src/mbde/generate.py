"""MB-07 generation: one source continues the same article openings as every other source.

    python -m mbde.generate --model Qwen/Qwen2.5-0.5B --key qwen25_05b --set pilot --out runs/gen
    python -m mbde.generate --model human --key human --set pilot --out runs/gen
    add --smoke for 8 prompts

The prompt is the text of an article's first PROMPT_TOKENS tokens in the measuring model's
tokenizer (GPT-2 BPE), passed to every generator as the same string, with no chat template. The
measured chunk is the first 128 GPT-2 tokens of the continuation; the prompt is not in it. The
human source is the article's own next 128 tokens, sent through the same decode/encode round trip.

Sampling is plain ancestral sampling at --temperature: top-k and top-p off, no repetition
penalty, the same for every generator (2502.12150's rule). Each batch is seeded from
(seed, key, sample, first prompt index), and the seed is written beside the text.

Prompt sets:
  pilot    128 of the 368 held-out articles with 8 to 15 chunks, default_rng(7). Outside MB-07's set
  heldout  the 984 held-out articles with >= 16 chunks. MB-07 part A's set, and part B's evaluation
  train    training articles with >= 2 chunks in a fixed order (default_rng(11)), one opening per
           article; --n-prompts takes the first n. MB-07 part B's training text. An article is
           dropped if its opening is also a held-out article's, or an earlier training article's
           (WikiText repeats some articles: 22 and 217 of 27,116, leaving 26,877)

Accepted text (part B). With --max-attempts above 1, a continuation that fails the screen (short,
loop, markup) is generated again with a new seed, up to that many attempts. Every attempt is
written to the jsonl with its outcome and counted in the timing, so a source has a cost per
accepted token. With --normalise the screen and the chunk use the text rewritten into WikiText
spacing (mbde.wikitext_format); the raw text is what the jsonl keeps.

MB-16 options, all off by default:
  --first-sample K  number the sample slots K, K+1, ... in the seeds and the jsonl, so new slots for
                    openings already generated never reuse an earlier slot's seed. A rerun cannot
                    reproduce earlier slots on a different number of openings (the batches fall
                    differently), so new slots are generated alone and merged.
  --stem S          for each opening, one generated stem of up to S chunk tokens, then --samples
                    endings continued from opening + stem. The stem is cut before a token that
                    starts a word, at the most raw tokens whose screened text is at most S tokens.
                    A chunk is the stem's tokens followed by the ending's, so every chunk of an
                    opening starts with the same tokens by construction; the stem length is saved.
  --prompt-tokens N the opening's length in GPT-2 tokens (default PROMPT_TOKENS).

Writes <out>/<key>.jsonl (one line per attempt, flushed per batch), <key>.npz (chunks, n_tok, ok,
attempts; rewritten every 20 batches, so a crash keeps what was done) and <key>.meta.json.
"""
import argparse
import json
import re
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROMPT_TOKENS = 64
CHUNK = 128
MARKUP = re.compile(r"(^|\n)\s*(#{1,6} |[*+-] |\||```)|\n\s*\d+ ?\. |\*\*")
PPL_CEILING = 1000.0


def encoder():
    import tiktoken
    return tiktoken.get_encoding("gpt2")


class Openings:
    """Article openings for one prompt set, and each article's chunk rows."""

    def __init__(self, which):
        d = ROOT / "data" / "mb01"
        self.chunks = np.load(d / "chunks.npy")
        article = np.load(d / "article.npy")
        split = np.load(d / "split.npy")
        self._start = np.searchsorted(article, np.arange(len(split) + 1))  # article.npy is sorted
        n_per = np.diff(self._start)
        if which == "pilot":
            pool = np.flatnonzero((split == 1) & (n_per >= 8) & (n_per < 16))
            self.articles = np.sort(np.random.default_rng(7).choice(pool, 128, replace=False))
        elif which == "heldout":
            self.articles = np.flatnonzero((split == 1) & (n_per >= 16))
        elif which == "train":
            order = np.random.default_rng(11).permutation(np.flatnonzero((split == 0) & (n_per >= 2)))
            seen = {self.tokens(a, PROMPT_TOKENS).tobytes() for a in np.flatnonzero((split == 1) & (n_per >= 1))}
            keep = []
            for a in order:
                k = self.tokens(a, PROMPT_TOKENS).tobytes()
                if k not in seen:
                    seen.add(k)
                    keep.append(a)
            self.articles = np.array(keep)
        else:
            raise ValueError(which)

    def rows(self, a):
        return np.arange(self._start[a], self._start[a + 1])

    def tokens(self, a, n):
        """The article's first n tokens (chunks are consecutive and in article order)."""
        return self.chunks[self.rows(a)[: -(-n // CHUNK)]].reshape(-1)[:n]

    def prompt(self, a, enc, n=PROMPT_TOKENS):
        return enc.decode(self.tokens(a, n).tolist())

    def human(self, a, enc, n=PROMPT_TOKENS):
        return enc.decode(self.tokens(a, n + CHUNK)[n:].tolist())


def to_chunk(text, enc):
    """Continuation text -> (128 GPT-2 tokens, zero-padded when short; token count before the cut)."""
    t = enc.encode_ordinary(text)
    out = np.zeros(CHUNK, np.uint16)
    out[: min(len(t), CHUNK)] = t[:CHUNK]
    return out, len(t)


def screen(text, chunk, n_tok):
    """Per-continuation flags. `spaced_commas` is WikiText's house format (" , "), reported, not screened."""
    grams = {tuple(chunk[i:i + 4]) for i in range(CHUNK - 3)}
    commas = text.count(",")
    return {"short": bool(n_tok < CHUNK),
            "loop": bool(len(grams) / (CHUNK - 3) < 0.5),
            "markup": bool(MARKUP.search(text)),
            "spaced_commas": float(text.count(" ,") / commas) if commas else None}


def cut_stem(text, S, enc, shown_of):
    """Generated text -> (raw stem, its screened chunk tokens), or None. The cut sits before a
    token that starts with whitespace, at the most raw tokens whose screened form fits in S."""
    t = enc.encode_ordinary(text)
    best = None
    for j in range(1, min(len(t), 2 * S)):
        if not enc.decode([t[j]])[:1].isspace():
            continue
        raw = enc.decode(t[:j])
        tok = enc.encode_ordinary(shown_of(raw))
        if len(tok) > S:
            break
        if text.startswith(raw):
            best = (raw, np.array(tok, np.uint16))
    return best


def batch_seed(seed, key, sample, start, attempt=0):
    return zlib.crc32(f"{seed}|{key}|{sample}|{start}|{attempt}".encode())


def prompt_ppl(model, enc):
    """Perplexity of the prompts under the generator, on the device and dtype it will sample with."""
    import torch
    with torch.no_grad():
        logits = model(**enc).logits[:, :-1].float()
    mask = (enc.attention_mask[:, 1:] * enc.attention_mask[:, :-1]).bool()
    nll = torch.nn.functional.cross_entropy(logits[mask], enc.input_ids[:, 1:][mask])
    return float(nll.exp())


class Generator:
    """One loaded model. sample(prompts, seed) returns (text, new tokens) per prompt.

    The continuation is the decoded prompt-plus-output with the prompt string cut off the front, so
    a tokenizer that drops a leading space on a bare decode (SentencePiece) cannot shift the text.
    """

    def __init__(self, cfg, meta):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.cfg, self.meta = torch, cfg, meta
        self.tok = tok = AutoTokenizer.from_pretrained(cfg.model)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        # A cache holding the weights but not the tokenizer files loads an empty tokenizer without
        # an error (gpt2 on athena, 2026-10-07: one token in the vocabulary, every prompt encoded to nothing).
        probe = tok(" The quick brown fox", add_special_tokens=False).input_ids
        if len(tok) < 1000 or len(probe) < 3:
            raise RuntimeError(f"{cfg.key}: tokenizer has {len(tok)} tokens and encodes a 4-word probe to {len(probe)}; its files are missing")
        self.dev = dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.model, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32, low_cpu_mem_usage=True).to(dev).eval()
        self.kwargs = dict(do_sample=True, temperature=cfg.temperature, top_k=0, top_p=1.0, repetition_penalty=1.0,
                           max_new_tokens=cfg.max_new, pad_token_id=tok.pad_token_id)
        meta.update(commit=getattr(self.model.config, "_commit_hash", None), dtype=str(self.model.dtype), device=dev,
                    params=sum(p.numel() for p in self.model.parameters()),
                    model_generation_config=self.model.generation_config.to_diff_dict(), generate_kwargs=self.kwargs,
                    batch_seconds=[], batch_new_tokens=[], prefix_mismatch=0)

    def sample(self, prompts, seed):
        torch, tok, meta = self.torch, self.tok, self.meta
        enc = tok(prompts, return_tensors="pt", padding=True).to(self.dev)
        if "prompt_ppl" not in meta:
            # D19: a backend that returns wrong logits still writes text. Wikipedia openings under a
            # working language model are far below this ceiling; llama.cpp's broken build read 2,312.
            meta["bos_added"] = bool(tok.bos_token_id is not None and tok(prompts[0]).input_ids[0] == tok.bos_token_id)
            meta["prompt_ppl"] = prompt_ppl(self.model, enc)
            if not meta["prompt_ppl"] < self.cfg.ppl_ceiling:
                raise RuntimeError(f"{self.cfg.key}: prompt perplexity {meta['prompt_ppl']:.0f} on {self.dev}; the backend is not trustworthy")
        torch.manual_seed(seed)
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(**enc, **self.kwargs)
        meta["batch_seconds"].append(time.time() - t0)
        res = []
        for i, row in enumerate(out):
            new = row[enc.input_ids.shape[1]:]
            stop = ((new == tok.eos_token_id) | (new == tok.pad_token_id)).nonzero()
            n_new = int(stop[0]) if len(stop) else len(new)
            full = tok.decode(row, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            bare = prompts[i].lstrip(" ")   # Mistral's tokenizer drops the prompt's leading space on decode
            if full.startswith(prompts[i]):
                text = full[len(prompts[i]):]
            elif full.startswith(bare):
                text = full[len(bare):]
            else:
                meta["prefix_mismatch"] += 1
                text = tok.decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            res.append((text, n_new))
        meta["batch_new_tokens"].append(sum(n for _, n in res))
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="a Hugging Face id, or 'human'")
    ap.add_argument("--key", required=True)
    ap.add_argument("--set", default="pilot", choices=("pilot", "heldout", "train"))
    ap.add_argument("--n-prompts", type=int, default=0, help="take the first n prompts of the set (0 = all)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-attempts", type=int, default=1)
    ap.add_argument("--normalise", action="store_true")
    ap.add_argument("--ppl-ceiling", type=float, default=PPL_CEILING)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--first-sample", type=int, default=0, help="number of the first sample slot (MB-16)")
    ap.add_argument("--stem", type=int, default=0, help="shared generated stem of up to this many chunk tokens (MB-16; 0 = off)")
    ap.add_argument("--stem-min", type=int, default=0, help="reject a stem shorter than this (default: stem - 8)")
    ap.add_argument("--prompt-tokens", type=int, default=PROMPT_TOKENS, help="opening length in GPT-2 tokens (MB-16)")
    cfg = ap.parse_args()

    enc = encoder()
    op = Openings(cfg.set)
    arts = op.articles[:8] if cfg.smoke else op.articles[:cfg.n_prompts or None]
    prompts = [op.prompt(a, enc, cfg.prompt_tokens) for a in arts]
    human = cfg.model == "human"
    if human and (cfg.stem or cfg.first_sample):
        raise SystemExit("--stem and --first-sample are for generators, not the human source")
    S, K = cfg.stem, cfg.first_sample
    R = 1 if human else cfg.samples
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    chunks = np.zeros((len(arts), R, CHUNK), np.uint16)
    n_tok = np.zeros((len(arts), R), np.int32)
    ok = np.zeros((len(arts), R), bool)
    attempts = np.zeros((len(arts), R), np.int16)
    first = {k: 0 for k in ("short", "loop", "markup")}      # first attempts only: the source's raw rates
    stem_raw, stem_tok = [None] * len(arts), [None] * len(arts)
    stem_len, stem_attempts = np.zeros(len(arts), np.int16), np.zeros(len(arts), np.int16)
    spaced, new_tokens, meta, t0 = [], 0, {}, time.time()
    log = open(out / f"{cfg.key}.jsonl", "w")
    if cfg.normalise:
        from .wikitext_format import normalise

    def shown_of(text):
        return normalise(text) if cfg.normalise and not human else text

    def record(i, r, text, seed):
        shown = shown_of(text)
        if S:                                                # the stem's tokens, then the ending's
            tail, n_end = to_chunk(shown, enc)
            n, chunk = int(stem_len[i]) + n_end, np.concatenate([stem_tok[i], tail])[:CHUNK]
            shown = enc.decode(stem_tok[i].tolist()) + shown
        else:
            chunk, n = to_chunk(shown, enc)
        f = screen(shown, chunk, n)
        passed = not (f["short"] or f["loop"] or f["markup"])
        attempts[i, r] += 1
        if attempts[i, r] == 1:
            for k in first:
                first[k] += f[k]
            if f["spaced_commas"] is not None:
                spaced.append(f["spaced_commas"])
        if passed or attempts[i, r] == 1:                    # keep the first attempt when none passes
            chunks[i, r], n_tok[i, r], ok[i, r] = chunk, n, passed
        log.write(json.dumps({"article": int(arts[i]), "sample": K + r, "attempt": int(attempts[i, r]), "seed": seed,
                              "n_tok": int(n), "accepted": passed, **f, "text": text}) + "\n")
        log.flush()

    def save():
        extra = dict(stem_len=stem_len, stem_attempts=stem_attempts) if S else {}
        np.savez(out / f"{cfg.key}.npz", article=arts, chunks=chunks, n_tok=n_tok, ok=ok, attempts=attempts,
                 first_sample=K, **extra)

    if human:
        exact = 0
        for i, a in enumerate(arts):
            record(i, 0, op.human(a, enc, cfg.prompt_tokens), None)
            exact += int(np.array_equal(chunks[i, 0], op.tokens(a, cfg.prompt_tokens + CHUNK)[cfg.prompt_tokens:]))
        meta = {"round_trip_exact": exact}   # decode then encode must give the article's own tokens back
    else:
        gen = Generator(cfg, meta)
        batches = 0
        if S:
            low = cfg.stem_min or S - 8
            for attempt in range(cfg.max_attempts):
                todo = [i for i in range(len(arts)) if stem_raw[i] is None]
                for start in range(0, len(todo), cfg.batch):
                    part = todo[start:start + cfg.batch]
                    seed = batch_seed(cfg.seed, cfg.key, "stem", part[0], attempt)
                    for i, (text, n_new) in zip(part, gen.sample([prompts[i] for i in part], seed)):
                        new_tokens += n_new
                        stem_attempts[i] += 1
                        cut = cut_stem(text, S, enc, shown_of)
                        good = cut is not None and len(cut[1]) >= low and not MARKUP.search(shown_of(cut[0]))
                        if good:
                            stem_raw[i], stem_tok[i], stem_len[i] = cut[0], cut[1], len(cut[1])
                        log.write(json.dumps({"article": int(arts[i]), "stem": True, "attempt": int(stem_attempts[i]), "seed": seed,
                                              "stem_len": len(cut[1]) if cut else 0, "accepted": good, "text": text}) + "\n")
                        log.flush()
            print(json.dumps({"key": cfg.key, "stems_accepted": sum(x is not None for x in stem_raw), "of": len(arts)}), flush=True)
            prompts = [p + s if s is not None else None for p, s in zip(prompts, stem_raw)]
        for attempt in range(cfg.max_attempts):
            todo = [(i, r) for r in range(R) for i in range(len(arts)) if not ok[i, r] and prompts[i] is not None]
            for start in range(0, len(todo), cfg.batch):
                part = todo[start:start + cfg.batch]
                seed = batch_seed(cfg.seed, cfg.key, K + part[0][1], part[0][0], attempt)
                for (i, r), (text, n_new) in zip(part, gen.sample([prompts[i] for i, _ in part], seed)):
                    record(i, r, text, seed)
                    new_tokens += n_new
                batches += 1
                if batches % 20 == 0:
                    save()
                    done = int(ok.sum())
                    print(json.dumps({"key": cfg.key, "attempt": attempt + 1, "batches": batches, "accepted": done,
                                      "tok_per_s": round(new_tokens / sum(meta["batch_seconds"]), 1)}), flush=True)
    save()
    seconds = sum(meta.get("batch_seconds", [])) or time.time() - t0
    rest_s, rest_n = sum(meta.get("batch_seconds", [])[1:]), sum(meta.get("batch_new_tokens", [])[1:])
    n = len(arts) * R
    summary = {"key": cfg.key, "model": cfg.model, "set": cfg.set, "prompts": len(arts), "samples": R,
               "temperature": cfg.temperature, "max_new": cfg.max_new, "batch": cfg.batch, "seed": cfg.seed,
               "max_attempts": cfg.max_attempts, "normalise": bool(cfg.normalise and not human),
               "prompt_tokens": cfg.prompt_tokens, "first_sample": K, "stem": S,
               **({"stems_accepted": int((stem_len > 0).sum()), "stem_len_mean": float(stem_len[stem_len > 0].mean()) if (stem_len > 0).any() else None,
                   "stem_attempts_total": int(stem_attempts.sum())} if S else {}),
               **{f"n_{k}": v for k, v in first.items()}, "n": n, "n_accepted": int(ok.sum()),
               "n_accepted_first_attempt": int((ok & (attempts == 1)).sum()), "attempts_total": int(attempts.sum()),
               "spaced_commas_mean": float(np.mean(spaced)) if spaced else None,
               "new_tokens": new_tokens, "seconds": seconds,
               "tok_per_s": new_tokens / seconds if new_tokens else None,
               "tok_per_s_after_first_batch": rest_n / rest_s if rest_s else None,
               "accepted_tok_per_s": int(ok.sum()) * CHUNK / seconds if new_tokens else None, **meta}
    (out / f"{cfg.key}.meta.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary.items()
                      if k in ("key", "prompts", "samples", "n_short", "n_loop", "n_markup", "n_accepted", "attempts_total",
                               "spaced_commas_mean", "tok_per_s", "accepted_tok_per_s", "round_trip_exact", "params",
                               "prompt_ppl", "prefix_mismatch")}), flush=True)
    print("MB-GEN-DONE", cfg.key, flush=True)


if __name__ == "__main__":
    main()
