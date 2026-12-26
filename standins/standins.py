"""Section 4.9 of the note and Summary item 11: a cheap slice of the model as a stand-in (negative).

    python standins/standins.py      (needs numpy)

MB-10 saved, for each of 27 conditions, one table per parameter group: the Gram matrix of the 128
cluster-sum gradients and each cluster's sum of squared per-chunk norms (8 chunks a cluster). The
correlation of any union of groups follows from the sums of those tables. This script reads the 27
tables and recomputes every correlation, conversion factor, error and rank agreement from them.
Those rows are RAW. The gradients themselves and the saved models are not in this repository.

Three numbers in the section come from a later audit whose own computation is not committed. Two are
recomputed here under the definition written beside the row. The third is marked NOT-HERE.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from check import ROOT, Table, exp_dir, load, main  # noqa: E402

W = "§4.9"
SM = "Summary 11"
TAU = 15.0  # the pre-set bound on the error, percent

# Values as the note prints them. Each entry: key -> (section, printed value).
PRINTED = {
    "groups": (W, "25"), "models": (W, "15"), "conditions": (W, "27"), "cal": (W, "5"), "unseen": (W, "22"),
    "n.seeds": (W, "4"), "n.fam": (W, "10"), "n.pg": (W, "8"),
    "out.k": (W, "1.34"), "out.seeds": (W, "4"), "out.fam": (W, "5"), "out.fam.lo": (W, "+2"), "out.fam.hi": (W, "+30"),
    "out.pg": (W, "0"), "out.pg.lo": (W, "−48"), "out.pg.hi": (W, "−67"),
    "norm.params": (W, "4,608"), "norm.k": (W, "2.02"), "norm.seeds": (W, "4"), "norm.fam": (W, "10"), "norm.fam.max": (W, "5.5"),
    "norm.pg": (W, "3"), "norm.pg.lo": (W, "+9"), "norm.pg.hi": (W, "+22"),
    "last.k": (W, "1.32"), "last.seeds": (W, "4"), "last.fam": (W, "9"), "last.pg": (W, "0"), "last.pg.lo": (W, "−21"), "last.pg.hi": (W, "−54"),
    "norm.wiki.max": (W, "8"), "norm.share": (W, "0.03"),
    "norm.r0": (W, "1.60"), "norm.r100": (W, "1.45"), "norm.r.lo": (W, "2.0"), "norm.r.hi": (W, "2.2"),
    "norm.refit.k": (W, "2.10"), "norm.refit.pass": (W, "21"),
    "mlp.params": (W, "2.1"), "mlp.pass": (W, "22"), "mlp.k": (W, "0.926"), "mlp.pg.lo": (W, "−3"), "mlp.pg.hi": (W, "+11"), "mlp.share": (W, "13"),
    "emb.share.lo": (W, "11"), "emb.share.hi": (W, "26"),
    "emb.wiki.lo": (W, "0.80"), "emb.wiki.hi": (W, "0.88"), "emb.pg.lo": (W, "0.35"), "emb.pg.hi": (W, "0.48"),
    "blocks.left": (W, "13"),
    "sp.lo": (W, "0.73"), "sp.hi": (W, "0.99"), "tfidf": (W, "0.52"), "tfidf.pg": (W, "0.29"),
    "s.three": (SM, "3"),
}

CAL = [f"wiki_mb01_seed0_{t}/wiki_D" for t in (0, 100, 500, 1500, 5000)]
FAMILIES = {
    "other_seeds": [f"wiki_mb01b_seed{s}_{t}/wiki_D" for s in (1, 2) for t in (1500, 5000)],
    "familiarity": [f"dose_mb02c_seed{s}_5000/dose_{p}" for s in (2, 3) for p in ("heldout", "fam1", "fam2", "fam4", "fam8")],
    "pg19": [f"pg19_seed{s}_ckpt_{t}/pg19_{a}" for s in (2, 3) for t in (1500, 5000) for a in ("DOC", "AUTH")],
}
TEST = [c for f in FAMILIES.values() for c in f]
EVERY = CAL + TEST
LEX = ("lex_tf", "lex_tfidf")
REGISTERED = ("out_head", "norm_layers", "last_block", "blocks", "embed")  # the model-based slices the scorer reports


def step(cond):
    return int(re.search(r"_(\d+)/", cond).group(1))


def subset(names, which):
    """Parameter groups in a slice (ported from src/mbde/groups.py)."""
    b = [n for n in names if n.startswith("b")]
    return {
        "all": ["wte_tied", "wpe", "ln_f"] + b,
        "blocks": ["ln_f"] + b,
        "embed": ["wte_tied", "wpe"],
        "token_table": ["wte_tied"],
        "out_head": ["wte_out"],
        "norm_layers": ["ln_f"] + [n for n in b if ".ln" in n],
        "last_block": [n for n in b if n.startswith("b3.")],
        "mlp": [n for n in b if n.endswith(".mlp")],
    }[which]


def rho_of(gram, g2, m):
    """rho = (c - Gx) / (M2 - Gx) from a Gram matrix of cluster sums and per-cluster sums of squared norms."""
    K, d = len(g2), np.diag(gram)
    n = K * m
    M2 = g2.sum() / n
    c = (d - g2).sum() / (K * m * (m - 1))
    Gx = (gram.sum() - d.sum()) / (n * n - K * m * m)
    per_doc = ((d - g2) / (m * (m - 1)) - Gx) / (M2 - Gx)
    return {"rho": float((c - Gx) / (M2 - Gx)), "weight": float(M2 - Gx), "per_doc": per_doc}


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def read_tables(out):
    T, n_groups = {}, set()
    for cond in EVERY:
        z = np.load(out / f"{cond}.npz")
        names = [str(g) for g in z["groups"]]
        model = [n for n in names if n not in LEX]
        n_groups.add(len(model))
        m = int(z["m"])
        t = {}
        for s in ("all", "blocks", "embed", "token_table", "out_head", "norm_layers", "last_block", "mlp") + LEX:
            gs = [s] if s in LEX else subset(model, s)
            t[s] = rho_of(sum(z[f"gram::{g}"] for g in gs), sum(z[f"g2::{g}"] for g in gs), m)
        T[cond] = t
    assert len(n_groups) == 1
    return T, n_groups.pop()


def model_shape():
    src = (ROOT / "src" / "mbde" / "model.py").read_text()
    v = {k: int(re.search(rf"^{k}\s*=\s*(\d+)", src, re.M).group(1)) for k in ("VOCAB", "CTX", "D", "LAYERS")}
    d, L = v["D"], v["LAYERS"]
    norm = (2 * L + 1) * 2 * d                       # two layer norms a block and the final one, weight and bias
    mlp = L * (d * 4 * d + 4 * d + 4 * d * d + d)    # two linear layers a block, with biases
    attn = L * (d * 3 * d + 3 * d + d * d + d)
    total = v["VOCAB"] * d + v["CTX"] * d + norm + mlp + attn   # the output layer shares the embedding table
    return norm, mlp, total


KNOWN = {'emb.share.lo': "the note's range is not reproduced by any one definition tried; the audit's computation is not committed", 'emb.share.hi': "the note's range is not reproduced by any one definition tried; the audit's computation is not committed", 'emb.wiki.hi': 'over the 16 Wikipedia conditions after step 500 the high end is 0.91; the 8 on articles not seen in training read 0.804 to 0.875'}


def P(t, key, what, value, source, level="RAW", note="", known=""):
    where, printed = PRINTED[key]
    t.row(where, what, printed, value, source, level, note, KNOWN.get(key, known))


def build():
    t = Table("Section 4.9 and Summary item 11: a cheap slice of the model as a stand-in")
    out = exp_dir("MB-10") / "out"
    src = out / "<run>/<condition>.npz"
    T, n_groups = read_tables(out)

    ratio = {s: {c: T[c][s]["rho"] / T[c]["all"]["rho"] for c in EVERY} for s in ("blocks", "embed", "out_head", "norm_layers", "last_block", "mlp")}
    k = {s: float(np.median([ratio[s][c] for c in CAL])) for s in ratio}
    err = {s: {c: 100 * (ratio[s][c] / k[s] - 1) for c in TEST} for s in ratio}
    fam = lambda s, f: [err[s][c] for c in FAMILIES[f]]                       # noqa: E731
    npass = lambda e: sum(abs(x) < TAU for x in e)                             # noqa: E731
    far = lambda e: max(e, key=abs)                                            # noqa: E731
    near = lambda e: min(e, key=abs)                                           # noqa: E731

    # the scorer's summary must agree with what the tables give
    S = load(out / "summary.json")
    d_rho = max(abs(T[c]["all"]["rho"] - S["rho_all"][c]) for c in EVERY)
    d_k = max(abs(k[s] - S["stand_ins"][s]["k"]) for s in REGISTERED)
    t.info(W, "recomputed against the scorer's summary", f"largest difference: rho_all {d_rho:.0e} over 27 conditions, k {d_k:.0e} over 5 slices", out / "summary.json")

    P(t, "groups", "parameter groups", n_groups, src)
    P(t, "models", "saved models (run folders with tables)", len({c.split("/")[0] for c in EVERY}), src)
    P(t, "conditions", "conditions", len(EVERY), src)
    P(t, "cal", "Wikipedia checkpoints that fit k", len(CAL), src)
    P(t, "unseen", "conditions not used to fit k", len(TEST), src)
    P(t, "n.seeds", "unseen: other seeds", len(FAMILIES["other_seeds"]), src)
    P(t, "n.fam", "unseen: familiarity", len(FAMILIES["familiarity"]), src)
    P(t, "n.pg", "unseen: PG-19", len(FAMILIES["pg19"]), src)
    t.info(W, "k as defined in the text: 'the median of rho_all / rho_slice'",
           "the printed k values are the median of rho_slice / rho_all, as the scorer computes it. The median of rho_all / rho_slice is "
           + ", ".join(f"{np.median([1 / ratio[s][c] for c in CAL]):.3f} ({n})" for s, n in (("out_head", "output layer"), ("norm_layers", "normalization layers"), ("last_block", "last block"))), src)

    for s, tag, name in (("out_head", "out", "output layer"), ("norm_layers", "norm", "normalization layers"), ("last_block", "last", "last block")):
        P(t, f"{tag}.k", f"{name}: k (median of rho_slice / rho_all)", k[s], src)
        P(t, f"{tag}.seeds", f"{name}: other seeds within 15%, of 4", npass(fam(s, "other_seeds")), src)
        P(t, f"{tag}.fam", f"{name}: familiarity within 15%, of 10", npass(fam(s, "familiarity")), src)
        P(t, f"{tag}.pg", f"{name}: PG-19 within 15%, of 8", npass(fam(s, "pg19")), src)
        P(t, f"{tag}.pg.lo", f"{name}: PG-19 error nearest zero, %", near(fam(s, "pg19")), src)
        P(t, f"{tag}.pg.hi", f"{name}: PG-19 error farthest from zero, %", far(fam(s, "pg19")), src)
    P(t, "out.fam.lo", "output layer: familiarity error, low end, %", min(fam("out_head", "familiarity")), src)
    P(t, "out.fam.hi", "output layer: familiarity error, high end, %", max(fam("out_head", "familiarity")), src)
    P(t, "norm.fam.max", "normalization layers: familiarity, largest |error|, %", abs(far(fam("norm_layers", "familiarity"))), src)
    pg_out = [1 + e / 100 for e in fam("out_head", "pg19")]
    t.info(W, "output layer 'reads a half to a third of the expected value on PG-19'", f"{max(pg_out):.2f} to {min(pg_out):.2f} of the expected value", src)
    fam_out = {c.split("_")[-1]: err["out_head"][c] for c in FAMILIES["familiarity"]}
    t.info(W, "output layer 'falls less with familiarity than the full model does'",
           "its error rises with exposure in both seeds: " + "; ".join(
               " ".join(f"{err['out_head'][f'dose_mb02c_seed{s}_5000/dose_{p}']:+.0f}%" for p in ("heldout", "fam1", "fam2", "fam4", "fam8")) for s in (2, 3)), src)
    del fam_out
    P(t, "norm.wiki.max", "normalization layers: seeds and familiarity, largest |error|, %",
      abs(far(fam("norm_layers", "other_seeds") + fam("norm_layers", "familiarity"))), src)

    n_norm, n_mlp, n_total = model_shape()
    shape = "src/mbde/model.py"
    P(t, "norm.params", "normalization layers: parameters", n_norm, shape, note="from the model's shapes, not from run output")
    P(t, "norm.share", "normalization layers: share of the model's parameters, %", 100 * n_norm / n_total, shape, note=f"of {n_total:,} parameters")
    P(t, "mlp.params", "four MLPs: parameters, millions", n_mlp / 1e6, shape)
    P(t, "mlp.share", "four MLPs: share of the model's parameters, %", 100 * n_mlp / n_total, shape)

    # audit, first point: the calibration set
    rn = ratio["norm_layers"]
    P(t, "norm.r0", "normalization layers: ratio to the full model at step 0", rn[CAL[0]], src)
    P(t, "norm.r100", "normalization layers: ratio at step 100", rn[CAL[1]], src)
    later = [rn[c] for c in CAL[2:]]
    P(t, "norm.r.lo", "normalization layers: ratio at steps 500 to 5,000, low end", min(later), src)
    P(t, "norm.r.hi", "normalization layers: ratio at steps 500 to 5,000, high end", max(later), src)
    k2 = float(np.median(later))
    P(t, "norm.refit.k", "normalization layers: k fitted on steps 500 to 5,000", k2, src)
    P(t, "norm.refit.pass", "normalization layers: within 15% under the refit, of 22", npass([100 * (rn[c] / k2 - 1) for c in TEST]), src)

    # audit, second point: the MLPs
    P(t, "mlp.pass", "four MLPs: within 15%, of 22", npass(list(err["mlp"].values())), src)
    P(t, "mlp.k", "four MLPs: k", k["mlp"], src)
    P(t, "mlp.pg.lo", "four MLPs: PG-19 error, low end, %", min(fam("mlp", "pg19")), src)
    P(t, "mlp.pg.hi", "four MLPs: PG-19 error, high end, %", max(fam("mlp", "pg19")), src)

    # audit, third point: where the corpus offset sits
    gap = max(abs((T[c]["embed"]["weight"] * T[c]["embed"]["rho"] + T[c]["blocks"]["weight"] * T[c]["blocks"]["rho"])
                  / (T[c]["embed"]["weight"] + T[c]["blocks"]["weight"]) - T[c]["all"]["rho"]) for c in EVERY)
    t.info(W, "'rho_all is exactly the variance-weighted sum of the groups' rho'",
           f"embeddings and blocks, weights M2 - Gx: largest gap over 27 conditions {gap:.0e}", src)
    after = [c for c in EVERY if step(c) > 500]
    share = {c: 100 * T[c]["embed"]["weight"] / T[c]["all"]["weight"] for c in after}
    defn = "token and position embeddings, their weight in the identity above; conditions after step 500. The audit's own computation is not committed"
    tok = [100 * T[c]["token_table"]["weight"] / T[c]["all"]["weight"] for c in after]
    P(t, "emb.share.lo", "embeddings: share of gradient variance, low end, %", min(share.values()), src,
      note=defn + f". The token table alone reads {min(tok):.1f} to {max(tok):.1f}")
    P(t, "emb.share.hi", "embeddings: share of gradient variance, high end, %", max(share.values()), src,
      note=f"PG-19 conditions alone read {min(v for c, v in share.items() if c.startswith('pg19')):.1f} to {max(v for c, v in share.items() if c.startswith('pg19')):.1f}")
    rel = {c: T[c]["embed"]["rho"] / T[c]["blocks"]["rho"] for c in after}
    wiki = [v for c, v in rel.items() if not c.startswith("pg19")]
    pg = [v for c, v in rel.items() if c.startswith("pg19")]
    plain = [v for c, v in rel.items() if c.endswith(("wiki_D", "dose_heldout"))]
    P(t, "emb.wiki.lo", f"embeddings: rho relative to the blocks', Wikipedia, low end ({len(wiki)} conditions)", min(wiki), src,
      note="every Wikipedia condition after step 500, familiarity included")
    P(t, "emb.wiki.hi", "embeddings: rho relative to the blocks', Wikipedia, high end", max(wiki), src,
      note=f"articles not seen in training alone ({len(plain)} conditions) read {min(plain):.3f} to {max(plain):.3f}")
    P(t, "emb.pg.lo", f"embeddings: rho relative to the blocks', PG-19, low end ({len(pg)} conditions)", min(pg), src)
    P(t, "emb.pg.hi", "embeddings: rho relative to the blocks', PG-19, high end", max(pg), src)
    P(t, "blocks.left", "'at step 5,000 about 13% remains inside the blocks'", None, src, "NOT-HERE",
      note="the audit's decomposition is not committed and the text does not define the quantity")
    nb = {c: T[c]["norm_layers"]["rho"] / T[c]["blocks"]["rho"] for c in EVERY if step(c) == 5000}
    pg5 = np.mean([v for c, v in nb.items() if c.startswith("pg19")])
    w5 = np.mean([v for c, v in nb.items() if c.endswith("wiki_D")])
    t.info(W, "one reading of it: normalization layers' rho over the blocks' rho at step 5,000",
           f"PG-19 mean {pg5:.3f} against Wikipedia mean {w5:.3f} (three seeds): {100 * (pg5 / w5 - 1):+.1f}%", src)

    # rank agreement per document
    med = {s: float(np.median([spearman(T[c][s]["per_doc"], T[c]["all"]["per_doc"]) for c in EVERY])) for s in REGISTERED + ("lex_tfidf",)}
    d_sp = max(abs(med[s] - S["stand_ins"][s]["doc_spearman_median"]) for s in med)
    t.info(W, "rank agreement recomputed against the scorer's summary", f"largest difference over 6 slices {d_sp:.0e}", out / "summary.json")
    sp_note = "median over the 27 conditions for each of the five model-based slices the scorer reports; the range is over slices"
    P(t, "sp.lo", "model-based slices: rank agreement with the full model, lowest (output layer)", min(med[s] for s in REGISTERED), src, note=sp_note)
    P(t, "sp.hi", "model-based slices: rank agreement, highest (all blocks)", max(med[s] for s in REGISTERED), src)
    per = [spearman(T[c][s]["per_doc"], T[c]["all"]["per_doc"]) for c in EVERY for s in REGISTERED]
    t.info(W, "the same rank agreement condition by condition", f"{min(per):.2f} to {max(per):.2f} over {len(per)} slice-condition pairs", src)
    P(t, "tfidf", "TF-IDF overlap: median rank agreement, 27 conditions", med["lex_tfidf"], src)
    P(t, "tfidf.pg", "TF-IDF overlap: median rank agreement, PG-19",
      float(np.median([spearman(T[c]["lex_tfidf"]["per_doc"], T[c]["all"]["per_doc"]) for c in FAMILIES["pg19"]])), src)

    # Summary item 11
    three = ("out_head", "norm_layers", "last_block")
    P(t, "s.three", "cheap slices tested as stand-ins", len(three), src)
    t.info(SM, "'None carried over to Project Gutenberg within 15%'",
           "PG-19 conditions within 15%: " + ", ".join(f"{npass(fam(s, 'pg19'))} of 8" for s in three) + " (output layer, normalization layers, last block)", src)

    used = {(r[0], r[2]) for r in t.rows}
    assert all((w, p) in used for w, p in PRINTED.values()), "a printed value has no row"
    return t


if __name__ == "__main__":
    main(build)
