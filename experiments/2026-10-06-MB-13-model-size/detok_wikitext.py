"""MB-13 text prep, second file: WikiText's house spacing undone, so the bridge arm reads as ordinary prose.

  wikitext_detok.jsonl   wikitext_heldout.jsonl with " , " -> ", ", " @-@ " -> "-", "( x )" -> "(x)" and so on.

The first pilot (mb-athena-sizepilot, 2026-10-07) found pythia-70m-deduped's loss at 4.73 on the
spaced text against 3.99 on pages it cannot have seen, and a shared gradient thirty times larger
(G/σ² 0.09 against 0.003). The model was reading the spacing, not the articles. The rules are the
usual WikiText detokeniser; the number mask it also undoes does not occur in the raw release.

    python detok_wikitext.py        # prints the before/after spacing counts it asserts on
"""
import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data" / "mb13"


def detok(t):
    t = t.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    t = re.sub(r" ([,.;:!?])(?=\s|$)", r"\1", t)
    t = re.sub(r"\( +([^()\n]*?) +\)", r"(\1)", t)
    t = re.sub(r"\[ +([^\[\]\n]*?) +\]", r"[\1]", t)
    t = re.sub(r'" +([^"\n]*?) +"', r'"\1"', t)                 # quotes pair within a line only
    t = t.replace(" n 't", "n't")
    t = re.sub(r" ('s|'re|'ve|'m|'ll|'d)\b", r"\1", t)
    t = t.replace("s ' ", "s' ")
    for k in (4, 3, 2):                                         # " = = Heading = = " -> "== Heading =="
        t = t.replace(" ".join("=" * k), "=" * k)
    return re.sub(r"(?m)^ +| +$", "", t)


def spacing(texts):
    n = sum(len(t) for t in texts)
    return {"spaced_comma_per_1k_chars": round(1000 * sum(t.count(" , ") for t in texts) / n, 3),
            "at_marks": sum(len(re.findall(r" @[-,.]@ ", t)) for t in texts), "chars": n}


def main():
    rows = [json.loads(line) for line in open(DATA / "wikitext_heldout.jsonl", encoding="utf-8")]
    out = [{"id": r["id"], "text": detok(r["text"])} for r in rows]
    before, after = spacing([r["text"] for r in rows]), spacing([r["text"] for r in out])
    print(json.dumps({"articles": len(out), "before": before, "after": after, "sample": out[0]["text"][:400]}, indent=1))
    # Could fail: a rule that never matched leaves the counts where they were.
    assert before["spaced_comma_per_1k_chars"] > 5 and after["spaced_comma_per_1k_chars"] < 0.05, (before, after)
    assert before["at_marks"] > 1000 and after["at_marks"] == 0, (before, after)
    assert 0.93 < after["chars"] / before["chars"] < 0.99, (before, after)
    # No text dropped: the non-space characters are the same once the three @ marks are undone.
    squash = lambda t: re.sub(r"\s", "", re.sub(r" @([-,.])@ ", r"\1", t))
    assert all(squash(a["text"]) == squash(b["text"]) for a, b in zip(rows, out))
    assert sum(r["text"].count("\n") for r in rows) == sum(r["text"].count("\n") for r in out)
    assert sum(r["text"].count(" n 't") for r in out) == 0
    with open(DATA / "wikitext_detok.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
