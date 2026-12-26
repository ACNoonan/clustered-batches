"""MB-01 data prep: WikiText-103 train -> articles -> GPT-2 tokens -> 128-token chunks.

Writes to ../../data/mb01/ (gitignored):
  chunks.npy      uint16 [n_chunks, 128]   every full chunk of every article, in article order
  article.npy     int32  [n_chunks]        which article each chunk came from
  split.npy       int8   [n_articles]      0 = train, 1 = measurement pool (held out, never trained on)
  stats.json      counts behind the numbers quoted in CARD.md

Chunks never cross an article boundary, and an article's leftover tail (< 128 tokens) is dropped.
The measurement pool is a random 5% of *eligible* articles (>= 8 chunks), seed 1.
"""
import json
import re
from pathlib import Path

import numpy as np
import tiktoken
from datasets import load_dataset

CHUNK = 128
M = 8
HOLDOUT = 0.05
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "mb01"
TITLE = re.compile(r" = [^=].* = \n")


def articles(lines):
    # A title needs blank lines on both sides. Without that, stat-table legends such as
    # " = Goals ; A = " also match, giving 29,444 "articles" against the paper's 28,475.
    starts = [i for i, l in enumerate(lines)
              if TITLE.fullmatch(l) and lines[i - 1] == "" and i + 1 < len(lines) and lines[i + 1] == ""]
    for a, b in zip(starts, starts[1:] + [len(lines)]):
        # drop the title line itself; keep section headings, they are part of the article's text
        yield "".join(lines[a + 1 : b])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train",
                         cache_dir=str(ROOT / "data" / "hf"))["text"]
    texts = list(articles(lines))
    enc = tiktoken.get_encoding("gpt2")
    toks = enc.encode_ordinary_batch(texts, num_threads=8)

    n_chunks = [len(t) // CHUNK for t in toks]
    chunks = np.concatenate([np.asarray(t[: n * CHUNK], dtype=np.uint16).reshape(n, CHUNK)
                             for t, n in zip(toks, n_chunks) if n > 0])
    article = np.repeat(np.arange(len(toks), dtype=np.int32), n_chunks)
    assert len(article) == len(chunks)

    eligible = np.flatnonzero(np.asarray(n_chunks) >= M)
    rng = np.random.default_rng(1)
    pool = rng.choice(eligible, size=int(round(HOLDOUT * len(eligible))), replace=False)
    split = np.zeros(len(toks), dtype=np.int8)
    split[pool] = 1

    np.save(OUT / "chunks.npy", chunks)
    np.save(OUT / "article.npy", article)
    np.save(OUT / "split.npy", split)

    in_pool = split[article] == 1
    stats = {
        "lines": len(lines),
        "articles": len(toks),
        "tokens_total": int(sum(len(t) for t in toks)),
        "tokens_in_full_chunks": int(chunks.size),
        "chunks": int(len(chunks)),
        "articles_with_>=1_chunk": int(sum(n > 0 for n in n_chunks)),
        "eligible_articles_>=8_chunks": int(len(eligible)),
        "median_chunks_per_eligible_article": float(np.median(np.asarray(n_chunks)[eligible])),
        "measurement_pool_articles": int(len(pool)),
        "measurement_pool_chunks": int(in_pool.sum()),
        "train_chunks": int((~in_pool).sum()),
    }
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
