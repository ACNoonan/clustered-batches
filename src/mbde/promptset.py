"""MB-20 prompt sets: one file of openings that any generator (mbde.vgen) or the human source reads.

    python -m mbde.promptset wikitext --set train --out data/mb20/wikitext_train.npz
    python -m mbde.promptset fineweb --train data/mb20/src/000_00000.parquet data/mb20/src/001_00000.parquet \\
        --heldout data/mb20/src/013_00000.parquet --out data/mb20
    python -m mbde.promptset human --prompts data/mb20/fineweb_train.npz --out runs/gen/c1     # human.npz
    python -m mbde.promptset selftest

A prompt set is an npz with, per opening, in its fixed order:
  article   int    the opening's index in its source (WikiText: mbde.generate's article id)
  doc       str    a stable document id (WikiText: "wt103:<article>"; FineWeb-Edu: its `id` field)
  opening   uint16 [N, 64]   the document's first 64 GPT-2 tokens; the prompt is their decode
  human     uint16 [N, 128]  the next 128 tokens, the human continuation

WikiText sets are built through mbde.generate.Openings, so the prompts are the same strings
mbde.generate sends. FineWeb-Edu (HuggingFaceFW/fineweb-edu, sample/10BT, ODC-By): a document is
kept when it has at least 64 + 128 GPT-2 tokens. Openings that repeat one already kept are
dropped, held-out openings first, so no training opening equals a held-out one. The training
order is a fixed permutation (default_rng(20)) of the kept documents of the train shards in file
order, so a prefix of it is the same however long the set is cut. No text is normalised:
FineWeb-Edu is raw web text and the human target is too.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .generate import CHUNK, PROMPT_TOKENS, encoder, screen, to_chunk

NEED = PROMPT_TOKENS + CHUNK


def save(path, article, doc, opening, human, meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, article=np.asarray(article, np.int64), doc=np.asarray(doc), opening=np.asarray(opening, np.uint16),
             human=np.asarray(human, np.uint16))
    path.with_suffix(".json").write_text(json.dumps({**meta, "n": int(len(article))}, indent=2))
    print("PROMPTSET", path.name, len(article), flush=True)


def load(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def prompts_of(ps, enc):
    return [enc.decode(o.tolist()) for o in ps["opening"]]


def wikitext(cfg):
    from .generate import Openings
    op = Openings(cfg.set)
    arts = op.articles
    toks = [op.tokens(a, NEED) for a in arts]
    assert all(len(t) == NEED for t in toks), "a WikiText opening is shorter than 64 + 128 tokens"
    opening = np.zeros((len(arts), PROMPT_TOKENS), np.uint16)
    human = np.zeros((len(arts), CHUNK), np.uint16)
    for i, t in enumerate(toks):          # a training article has >= 2 chunks, so it always has NEED tokens
        opening[i], human[i] = t[:PROMPT_TOKENS], t[PROMPT_TOKENS:]
    save(cfg.out, arts, [f"wt103:{a}" for a in arts], opening, human, {"source": "wikitext-103", "set": cfg.set})


def fineweb_docs(paths, enc, limit=0):
    """(id, first NEED tokens) of every document with at least NEED tokens, in file order."""
    import pyarrow.parquet as pq
    for p in paths:
        f = pq.ParquetFile(p)
        for b in f.iter_batches(batch_size=4096, columns=["id", "text"]):
            ids, texts = b.column("id").to_pylist(), b.column("text").to_pylist()
            # 3,000 characters hold NEED tokens for almost every document; a longer text is
            # encoded in full only when its head is short
            heads = enc.encode_ordinary_batch([t[:3000] for t in texts])
            for d, t, h in zip(ids, texts, heads):
                if len(h) < NEED and len(t) > 3000:
                    h = enc.encode_ordinary(t)
                if len(h) >= NEED:
                    yield d, np.array(h[:NEED], np.uint16)
                    limit -= 1
                    if limit == 0:
                        return


def fineweb(cfg):
    enc = encoder()
    out = Path(cfg.out)
    seen, dropped = set(), {"heldout": 0, "train": 0}

    def take(paths, limit=0, name="train"):
        doc, tok = [], []
        for d, t in fineweb_docs(paths, enc, limit):
            k = t[:PROMPT_TOKENS].tobytes()
            if k in seen:
                dropped[name] += 1
                continue
            seen.add(k)
            doc.append(d)
            tok.append(t)
        return doc, np.stack(tok)

    hdoc, htok = take(cfg.heldout, cfg.heldout_n, "heldout")          # held-out first, so training can never repeat one
    save(out / "fineweb_heldout.npz", np.arange(len(hdoc)), hdoc, htok[:, :PROMPT_TOKENS], htok[:, PROMPT_TOKENS:],
         {"source": "fineweb-edu sample/10BT", "files": [Path(p).name for p in cfg.heldout], "set": "heldout"})
    tdoc, ttok = take(cfg.train, cfg.train_limit)
    order = np.random.default_rng(20).permutation(len(tdoc))
    import hashlib
    sha = {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in list(cfg.train) + list(cfg.heldout)}
    save(out / "fineweb_train.npz", order, [tdoc[i] for i in order], ttok[order, :PROMPT_TOKENS], ttok[order, PROMPT_TOKENS:],
         {"source": "fineweb-edu sample/10BT", "files": [Path(p).name for p in cfg.train], "set": "train",
          "order": "default_rng(20).permutation of kept documents in file order", "dropped_repeats": dropped,
          "train_limit": cfg.train_limit, "sha256": sha})


def human(cfg):
    """The human source in mbde.generate's output format: one sample per opening, screened."""
    enc = encoder()
    ps = load(cfg.prompts)
    n = len(ps["article"]) if not cfg.n_prompts else min(cfg.n_prompts, len(ps["article"]))
    chunks = np.zeros((n, 1, CHUNK), np.uint16)
    n_tok = np.zeros((n, 1), np.int32)
    ok = np.zeros((n, 1), bool)
    exact = 0
    for i in range(n):
        text = enc.decode(ps["human"][i].tolist())
        chunk, k = to_chunk(text, enc)
        f = screen(text, chunk, k)
        chunks[i, 0], n_tok[i, 0], ok[i, 0] = chunk, k, not (f["short"] or f["loop"] or f["markup"])
        exact += int(np.array_equal(chunk, ps["human"][i]))
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "human.npz", article=ps["article"][:n], chunks=chunks, n_tok=n_tok, ok=ok,
             attempts=np.ones((n, 1), np.int16), first_sample=0)
    (out / "human.meta.json").write_text(json.dumps({"key": "human", "prompts": n, "n_accepted": int(ok.sum()),
                                                     "round_trip_exact": exact, "prompt_set": str(cfg.prompts)}, indent=2))
    print("PROMPTSET human", n, "accepted", int(ok.sum()), "round_trip_exact", exact, flush=True)


def selftest():
    """The FineWeb filter and dedup on a planted parquet: a short document, a repeat, a held-out repeat."""
    import tempfile
    import pyarrow as pa
    import pyarrow.parquet as pq
    enc = encoder()
    long = lambda w: " ".join([w] * 400)
    with tempfile.TemporaryDirectory() as d:
        pq.write_table(pa.table({"id": ["h1", "h2"], "text": [long("held"), long("other")]}), f"{d}/h.parquet")
        pq.write_table(pa.table({"id": ["a", "b", "c", "d", "e"],
                                 "text": [long("alpha"), "too short", long("alpha"), long("held"), long("beta")]}), f"{d}/t.parquet")
        cfg = argparse.Namespace(train=[f"{d}/t.parquet"], heldout=[f"{d}/h.parquet"], heldout_n=0, train_limit=0, out=d)
        fineweb(cfg)
        tr, ho = load(f"{d}/fineweb_train.npz"), load(f"{d}/fineweb_heldout.npz")
        assert sorted(tr["doc"].tolist()) == ["a", "e"], tr["doc"]          # b short, c repeats a, d repeats h1
        assert ho["doc"].tolist() == ["h1", "h2"]
        assert enc.decode(tr["opening"][0].tolist()).split()[0] in ("alpha", "beta")
        assert tr["opening"].shape == (2, PROMPT_TOKENS) and tr["human"].shape == (2, CHUNK)
    print("PROMPTSET-SELFTEST-OK", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("wikitext")
    w.add_argument("--set", default="train", choices=("train", "heldout"))
    w.add_argument("--out", required=True)
    f = sub.add_parser("fineweb")
    f.add_argument("--train", nargs="+", required=True)
    f.add_argument("--heldout", nargs="+", required=True)
    f.add_argument("--heldout-n", type=int, default=4096)
    f.add_argument("--train-limit", type=int, default=0, help="smoke only: stop after this many training documents")
    f.add_argument("--out", required=True)
    h = sub.add_parser("human")
    h.add_argument("--prompts", required=True)
    h.add_argument("--n-prompts", type=int, default=0)
    h.add_argument("--out", required=True)
    sub.add_parser("selftest")
    cfg = ap.parse_args()
    {"wikitext": wikitext, "fineweb": fineweb, "human": human, "selftest": lambda c: selftest()}[cfg.cmd](cfg)


if __name__ == "__main__":
    main()
