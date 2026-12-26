"""MB-13 text prep: raw text for the two measurement arms, written to ../../data/mb13/ (gitignored).

  wikitext_heldout.jsonl   MB-01's 1,352 held-out WikiText-103 articles, as raw text. The Pythia
                           tokenizer differs from GPT-2's, so the runner re-chunks them itself.
  wiki_new.jsonl           English Wikipedia articles from the 2023-11-01 dump whose page id is
                           above NEW_ID, i.e. pages created after the Pile was released (2020-12-31).

Page ids are assigned in creation order. A scan of every shard's id column (2026-10-06) found that
shard 35 of 41 holds ids 71,273,793 to 73,886,119 and nothing else; shards 37 to 40 hold old pages.
A new page can hold text split out of an older article; that leak is not removed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/2026-09-29-MB-01-clustered-batch-design-effect"))
from prepare_data import articles  # noqa: E402

OUT = ROOT / "data" / "mb13"
NEW_ID = 70_000_000      # checked below against titles that name 2022 or later
MIN_CHARS = 8_000        # about 1,800 tokens, so 8 chunks of 128 with room to spare
N_NEW = 1_400


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train",
                         cache_dir=str(ROOT / "data" / "hf"))["text"]
    texts = list(articles(lines))
    split = np.load(ROOT / "data/mb01/split.npy")
    assert len(texts) == len(split) == 28472
    held = np.flatnonzero(split == 1)
    with open(OUT / "wikitext_heldout.jsonl", "w") as f:
        for a in held:
            f.write(json.dumps({"id": int(a), "text": texts[a]}) + "\n")

    p = hf_hub_download("wikimedia/wikipedia", "20231101.en/train-00035-of-00041.parquet", repo_type="dataset",
                        cache_dir=str(ROOT / "data" / "hf"))
    t = pq.read_table(p).to_pylist()
    ids = np.array([int(r["id"]) for r in t])
    rows = [r for r in t if int(r["id"]) > NEW_ID and len(r["text"]) >= MIN_CHARS]
    rng = np.random.default_rng(13)
    pick = sorted(rng.choice(len(rows), min(N_NEW, len(rows)), replace=False))
    with open(OUT / "wiki_new.jsonl", "w") as f:
        for i in pick:
            f.write(json.dumps({"id": int(rows[i]["id"]), "title": rows[i]["title"], "text": rows[i]["text"]}) + "\n")
    import re
    yr = [bool(re.search(r"\b20(2[2-9])\b", rows[i]["title"])) for i in pick]
    old = [bool(re.search(r"\b(19\d\d|20[01]\d)\b", rows[i]["title"])) for i in pick]
    stats = {"wikitext_heldout": int(len(held)), "shard_rows": len(t), "shard_id_min": int(ids.min()),
             "shard_id_max": int(ids.max()), "eligible_new": len(rows), "wiki_new": len(pick),
             "titles_naming_2022_or_later": int(sum(yr)), "titles_naming_a_year_before_2020": int(sum(old)),
             "first_titles": [rows[i]["title"] for i in pick[:15]]}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
