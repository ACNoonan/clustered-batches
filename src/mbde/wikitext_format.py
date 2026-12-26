"""Rewrite text into WikiText-103's house spacing, and rebuild a source's chunks from its saved text.

    python -m mbde.wikitext_format --gen runs/gen --out runs/gen_norm --keys qwen25_05b llama31_8b human

WikiText-103 is tokenised prose: " , " and " . " stand apart, "well-known" is "well @-@ known",
"1,000" is "1 @,@ 000", "3.5" is "3 @.@ 5", "Crohn's" is "Crohn 's". The measuring model has only
seen that form. A generator that writes ordinary spacing then differs from the human source in
format, which MB-07's pilot found (spaced-comma share 0.98 human, 0.79 and 0.59 for the two
generators). normalise() removes that difference; it is meant to leave WikiText text unchanged.

The rewrite is a sensitivity test, not a replacement: MB-07 reports rho_gen on the raw chunks and
on the normalised ones.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from .generate import CHUNK, encoder, screen, to_chunk

ABBREV = re.compile(r"(?:Mr|Mrs|Ms|Dr|St|Jr|Sr|vs|No|Inc|Ltd|Co|Gen|Col|Lt|Capt|Sgt|Rev|Prof|Gov|Sen|Rep|Mt|Ft|etc|[A-Za-z](?:\.[A-Za-z])*)")
STOP = re.compile(r"([^\s.]*(?:\.[^\s.]+)*)\.(?=\s|$|[\"')\]])")   # a word, then a full stop that ends it
SPACED = r",;:()\[\]\"!?–—/%$£€"


def normalise(text):
    t = text
    for mark in "-,.":                                         # keep marks already in house form
        t = t.replace(f"@{mark}@", f"\x00{ord(mark)}\x00")
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", " \x0044\x00 ", t)  # 1,000
    t = re.sub(r"(?<=\d)\.(?=\d)", " \x0046\x00 ", t)          # 3.5
    t = re.sub(r"(?<=\w)-(?=\w)", " \x0045\x00 ", t)           # well-known
    t = re.sub(r"(?<=\w)['’](?=\w)", " \x01", t)               # Crohn's -> Crohn 's
    t = re.sub(r"(?<=\s)['’](?=(?:s|t|re|ve|ll|d|m)\b)", "\x01", t)   # already "Crohn 's"
    t = re.sub(r"['’]", " ' ", t)
    t = t.replace("\x01", "'")
    t = re.sub(f"([{SPACED}])", r" \1 ", t)
    t = re.sub(r"\.\.\.", " \x02 ", t)
    t = STOP.sub(lambda m: m.group(0) if ABBREV.fullmatch(m.group(1)) else f"{m.group(1)} . ", t)
    t = t.replace("\x02", "...")
    t = re.sub(r"\x00(\d+)\x00", lambda m: f"@{chr(int(m.group(1)))}@", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" ?\n ?", " \n ", t)
    lead = " " if text[:1] in " \n" or not text else ""
    return lead + t.strip(" ") + (" " if text.endswith(" ") else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys", nargs="+", required=True)
    cfg = ap.parse_args()
    enc = encoder()
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    for key in cfg.keys:
        z = np.load(Path(cfg.gen) / f"{key}.npz")
        rows = [json.loads(l) for l in open(Path(cfg.gen) / f"{key}.jsonl")]
        chunks, n_tok = np.zeros_like(z["chunks"]), np.zeros_like(z["n_tok"])
        index = {a: i for i, a in enumerate(z["article"].tolist())}
        changed, spaced, flags = 0, [], {"short": 0, "loop": 0, "markup": 0}
        with open(out / f"{key}.jsonl", "w") as log:
            for r in rows:
                text = normalise(r["text"])
                i = index[r["article"]]
                chunks[i, r["sample"]], n_tok[i, r["sample"]] = to_chunk(text, enc)
                f = screen(text, chunks[i, r["sample"]], n_tok[i, r["sample"]])
                changed += text != r["text"]
                for k in flags:
                    flags[k] += f[k]
                if f["spaced_commas"] is not None:
                    spaced.append(f["spaced_commas"])
                log.write(json.dumps({**r, **f, "n_tok": int(n_tok[i, r["sample"]]), "text": text}) + "\n")
        np.savez(out / f"{key}.npz", article=z["article"], chunks=chunks, n_tok=n_tok)
        same = int((chunks == z["chunks"]).all(-1).sum())
        print(json.dumps({"key": key, "n": len(rows), "text_changed": int(changed), "chunks_identical": same,
                          **{f"n_{k}": v for k, v in flags.items()},
                          "spaced_commas_mean": round(float(np.mean(spaced)), 3) if spaced else None}), flush=True)


if __name__ == "__main__":
    main()
