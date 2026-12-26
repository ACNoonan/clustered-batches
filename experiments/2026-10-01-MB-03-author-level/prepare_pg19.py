"""MB-03 data prep: PG-19 -> single-author works -> chosen books -> GPT-2 tokens -> 128-token chunks.

Steps, each logged to data/pg19/stats.json:
  1. parse the author from "Title by Author" (last " by "); drop Various/Anonymous/Unknown and
     anything that names more than one person or an editor/translator
  2. merge volumes, parts and editions into one *work*: the title with volume/part/edition
     markers stripped and punctuation normalised; keep one book per (author, work), lowest id
  3. eligible authors have >= 8 works. 120 of them (default_rng(7)) are held out: 8 works each,
     never trained on. Every other eligible author contributes up to 6 works to training
  4. download only those books from the public GCS bucket (train/, then validation/, then test/)
  5. tokenize; drop the first and last 5% of each book's tokens (front matter, the trailing
     "End of the Project Gutenberg EBook" line); cut non-overlapping 128-token chunks

Writes to data/pg19/ (gitignored): works.csv, books/<id>.txt, chunks.npy (uint16 [n,128]),
book.npy (int32 per chunk, index into works.csv), split.npy (int8 per work: 0 train, 1 held out),
author.npy (int32 per work), stats.json.
"""
import csv
import json
import re
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tiktoken

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "pg19"
BUCKET = "https://storage.googleapis.com/deepmind-gutenberg"
CHUNK, MIN_WORKS, N_HELD, PER_TRAIN_AUTHOR, TRIM = 128, 8, 120, 6, 0.05

BAD_AUTHOR = re.compile(r"\b(various|anonymous|unknown|editor|edited|translated|translator|et al)\b|"
                        r"\band\b|&|;", re.I)
VOLUME = re.compile(r"[\s,;:.\-–—(]*\b(vol(ume)?s?\.?|part|book|tome|series|no\.?)\s*"
                    r"([0-9]+|[ivxlc]+|one|two|three|four|five|six|seven|eight|nine|ten|first|second|third)\b.*$", re.I)
EDITION = re.compile(r"\b(complete|unabridged|illustrated|the works of)\b", re.I)


def work_key(title):
    t = VOLUME.sub("", title)
    t = EDITION.sub("", t)
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def author_key(a):
    return re.sub(r"\s+", " ", a).strip()


def _name_tokens(a):
    return [t for t in re.sub(r"[^a-z ]+", " ", a.lower()).split() if t]


def _compatible(a, b):
    """Same surname, at least one given name on each side, and given names agree token by token
    where both have one, an initial matching any name with that first letter:
    "Louisa M. Alcott" ~ "Louisa May Alcott", "H. G. Wells" ~ "Herbert George Wells";
    "John Smith" !~ "James Smith"; a bare "Wilson" matches nobody."""
    ta, tb = _name_tokens(a), _name_tokens(b)
    if len(ta) < 2 or len(tb) < 2 or ta[-1] != tb[-1] or len(ta[-1]) < 2:
        return False
    for x, y in zip(ta[:-1], tb[:-1]):
        if not (x == y or (len(x) == 1 and y.startswith(x)) or (len(y) == 1 and x.startswith(y))):
            return False
    return True


def canonical_authors(names):
    """Complete-linkage merge of name variants: a name joins a cluster only if it is compatible
    with every member (no chaining A~B~C into A~C). Canonical name = longest variant."""
    by_surname = defaultdict(list)
    for n in sorted(names, key=lambda n: (-len(n), n)):
        t = _name_tokens(n)
        by_surname[t[-1] if t else ""].append(n)
    canon = {}
    for group in by_surname.values():
        clusters = []
        for n in group:
            for c in clusters:
                if all(_compatible(n, m) for m in c):
                    c.append(n)
                    break
            else:
                clusters.append([n])
        for c in clusters:
            clean = [n for n in c if not BAD_AUTHOR.search(n)]   # never canonicalise to a co-author string
            for n in c:
                canon[n] = n if BAD_AUTHOR.search(n) else clean[0]
    return canon


def fetch(book_id):
    dst = OUT / "books" / f"{book_id}.txt"
    if dst.exists() and dst.stat().st_size > 0:
        return book_id, True
    for split in ("train", "validation", "test"):
        r = subprocess.run(["curl", "-sf", "-o", str(dst), f"{BUCKET}/{split}/{book_id}.txt"])
        if r.returncode == 0 and dst.stat().st_size > 0:
            return book_id, True
    dst.unlink(missing_ok=True)
    return book_id, False


def main():
    (OUT / "books").mkdir(parents=True, exist_ok=True)
    rows = list(csv.reader(open(OUT / "metadata.csv", encoding="utf-8")))
    stats = {"metadata_rows": len(rows)}

    names = {author_key(ft.rsplit(" by ", 1)[1]) for _, ft, _, _ in rows if " by " in ft}
    canon = canonical_authors(names)
    stats["name_variants_merged"] = sum(1 for n, c in canon.items() if n != c)
    works = defaultdict(dict)   # author -> work_key -> (id, title)
    dropped = defaultdict(int)
    for book_id, full_title, year, _ in rows:
        if " by " not in full_title:
            dropped["no_by"] += 1
            continue
        title, author = full_title.rsplit(" by ", 1)
        author = canon[author_key(author)]
        if BAD_AUTHOR.search(author):
            dropped["bad_author"] += 1
            continue
        k = work_key(title)
        prev = works[author].get(k)
        if prev is None or int(book_id) < int(prev[0]):
            if prev is not None:
                dropped["merged_volume_or_edition"] += 1
            works[author][k] = (book_id, title)
        else:
            dropped["merged_volume_or_edition"] += 1
    stats["dropped"] = dict(dropped)

    eligible = sorted(a for a, w in works.items() if len(w) >= MIN_WORKS)
    rng = np.random.default_rng(7)
    held = set(rng.choice(eligible, N_HELD, replace=False))
    stats["eligible_authors"] = len(eligible)

    chosen = []   # (author, work_key, book_id, title, split)
    for a in eligible:
        ws = sorted(works[a].items(), key=lambda kv: int(kv[1][0]))
        n = MIN_WORKS if a in held else min(PER_TRAIN_AUTHOR, len(ws))
        pick = rng.choice(len(ws), n, replace=False)
        for i in sorted(pick):
            k, (bid, title) = ws[i]
            chosen.append((a, k, bid, title, int(a in held)))

    with ThreadPoolExecutor(16) as ex:
        ok = dict(ex.map(fetch, [c[2] for c in chosen]))
    stats["download_failed"] = [b for b, good in ok.items() if not good]
    chosen = [c for c in chosen if ok[c[2]]]

    enc = tiktoken.get_encoding("gpt2")
    texts = [(OUT / "books" / f"{c[2]}.txt").read_text(encoding="utf-8", errors="replace") for c in chosen]
    toks = enc.encode_ordinary_batch(texts, num_threads=8)
    authors = sorted({c[0] for c in chosen})
    a_index = {a: i for i, a in enumerate(authors)}

    chunk_list, book_of_chunk = [], []
    n_chunks = []
    for w, t in enumerate(toks):
        lo, hi = int(len(t) * TRIM), int(len(t) * (1 - TRIM))
        body = t[lo:hi]
        n = len(body) // CHUNK
        n_chunks.append(n)
        if n:
            chunk_list.append(np.asarray(body[: n * CHUNK], dtype=np.uint16).reshape(n, CHUNK))
            book_of_chunk.append(np.full(n, w, dtype=np.int32))
    np.save(OUT / "chunks.npy", np.concatenate(chunk_list))
    np.save(OUT / "book.npy", np.concatenate(book_of_chunk))
    np.save(OUT / "split.npy", np.array([c[4] for c in chosen], dtype=np.int8))
    np.save(OUT / "author.npy", np.array([a_index[c[0]] for c in chosen], dtype=np.int32))
    with open(OUT / "works.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["index", "author", "author_index", "work_key", "book_id", "title", "held_out", "chunks"])
        for i, (c, n) in enumerate(zip(chosen, n_chunks)):
            wr.writerow([i, c[0], a_index[c[0]], c[1], c[2], c[3], c[4], n])

    nc = np.array(n_chunks)
    held_mask = np.array([c[4] for c in chosen]) == 1
    stats.update({
        "works_chosen": len(chosen), "authors": len(authors),
        "held_out_authors": len({c[0] for c in chosen if c[4]}),
        "held_out_works": int(held_mask.sum()), "train_works": int((~held_mask).sum()),
        "tokens_total": int(sum(len(t) for t in toks)),
        "chunks_total": int(nc.sum()), "chunks_held_out": int(nc[held_mask].sum()),
        "chunks_train": int(nc[~held_mask].sum()),
        "min_chunks_per_held_out_work": int(nc[held_mask].min()),
        "median_chunks_per_work": float(np.median(nc)),
    })
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
