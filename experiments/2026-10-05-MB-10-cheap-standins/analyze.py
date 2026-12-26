"""MB-10 offline analysis: ρ of every parameter subset, on the same clusters as the full model.

    python analyze.py <dir of npz files> [...]      # prints a table; importable as load()/table()

For a condition's npz (per-group Gram of cluster sums, per-cluster Σ‖g‖²) and a subset S of groups:
ρ_S comes from the summed Gram and g2. The stand-in's quality is the RATIO ρ_S / ρ_all, with a
cluster-bootstrap SE (the same resampled clusters for both, so their shared noise cancels), and the
per-document Spearman correlation between the subset's and the full model's excess covariance.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mbde.groups import SUBSETS, rho_of_subset, subset  # noqa: E402

LEX = ("lex_tf", "lex_tfidf")


def load(path):
    z = np.load(path, allow_pickle=False)
    names = [str(g) for g in z["groups"]]
    return {"names": names, "m": int(z["m"]), "gram": {g: z[f"gram::{g}"] for g in names},
            "g2": {g: z[f"g2::{g}"] for g in names}}


def parts(d, which):
    groups = [which] if which in LEX else subset([n for n in d["names"] if n not in LEX], which)
    return sum(d["gram"][g] for g in groups), sum(d["g2"][g] for g in groups)


def per_doc_excess(gram, g2, m):
    """Each cluster's within-cluster covariance minus the baseline, over σ²."""
    rho, M2, c, G = rho_of_subset(gram, g2, m)
    ck = (np.diag(gram) - g2) / (m * (m - 1))
    return (ck - G) / (M2 - G)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def table(d, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    K, m = len(next(iter(d["g2"].values()))), d["m"]
    ws = [np.bincount(rng.integers(0, K, K), minlength=K).astype(float) for _ in range(n_boot)]
    Ga, ga = parts(d, "all")
    rho_all = rho_of_subset(Ga, ga, m)[0]
    boot_all = np.array([rho_of_subset(Ga, ga, m, w)[0] for w in ws])
    ex_all = per_doc_excess(Ga, ga, m)
    out = {"all": {"rho": rho_all, "se": boot_all.std(ddof=1)}}
    for s in [x for x in SUBSETS if x != "all"] + list(LEX):
        G, g = parts(d, s)
        rho = rho_of_subset(G, g, m)[0]
        boot = np.array([rho_of_subset(G, g, m, w)[0] for w in ws])
        r = boot / boot_all
        out[s] = {"rho": rho, "se": boot.std(ddof=1), "ratio": rho / rho_all, "ratio_se": r.std(ddof=1),
                  "doc_spearman": spearman(per_doc_excess(G, g, m), ex_all)}
    return out


if __name__ == "__main__":
    for dirn in sys.argv[1:]:
        for f in sorted(Path(dirn).glob("*.npz")):
            t = table(load(f))
            print(f"== {dirn}/{f.name}  rho_all {t['all']['rho']:.4f} ± {t['all']['se']:.4f}")
            for s, v in t.items():
                if s != "all":
                    print(f"   {s:12s} rho {v['rho']:.4f}  ratio {v['ratio']:.3f} ± {v['ratio_se']:.3f}  doc-spearman {v['doc_spearman']:.2f}")
