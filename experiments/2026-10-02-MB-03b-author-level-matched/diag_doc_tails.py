"""MB-03b post-run diagnosis: why does measured DOC/NEST DEFF exceed 1 + 7ρ_doc?

Hypothesis: within-book covariance is heavy-tailed across books. A few books (tables of contents,
indented letters) carry large, aligned gradients. The 64-book cluster sample that estimates ρ_doc
rarely contains them; the 1,000-3,000 measurement batches (8-16 books each) almost always do.

Streaming over all 960 held-out books (8 chunks each, one cluster per book) at seed 2's step-5,000
checkpoint, with no Gram matrix, so memory stays flat:
  c_k = (‖s_k‖² − Σ‖g_i‖²) / 56, M² = mean ‖g‖², G from cross-book pairs via the running total S.
Reports ρ over all 960 books, the per-book excess covariance distribution, ρ with the top 1% / 5%
of books removed, and ρ over random 64-book subsets (the estimator MB-03b used).

Prediction if the hypothesis holds: ρ over 960 books > the 64-book median, and well above it once
the heaviest books are counted; 1 + 7ρ(960) moves toward the measured DOC DEFF (2.46).
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mbde.grads import per_example_grads
from mbde.model import GPT
from mbde.run import device
from mbde.run_author import PG19

M = 8
dev = device()
data = PG19()
model = GPT().to(dev)
model.load_state_dict(torch.load(Path(__file__).parent / "out/seed2/ckpt_5000.pt", map_location=dev))
rng = np.random.default_rng(41)

books = sorted(data.chunks_of_work)
S, within, g2s, sk2s, titles = None, [], [], [], []
for w in books:
    rows = rng.choice(data.chunks_of_work[w], M, replace=False)
    g = per_example_grads(model, data.tensor(rows, dev))
    g = torch.cat([g["embed"], g["blocks"]], 1).float().cpu().double()
    s = g.sum(0)
    g2 = (g * g).sum().item()
    sk2 = (s @ s).item()
    S = s if S is None else S + s
    within.append(sk2 - g2)
    g2s.append(g2)
    sk2s.append(sk2)
K = len(books)
within, g2s, sk2s = map(np.array, (within, g2s, sk2s))
N = K * M
M2 = g2s.sum() / N
G = ((S @ S).item() - sk2s.sum()) / (N * N - K * M * M)
c_k = within / (M * (M - 1))
excess = c_k - G
sigma2 = M2 - G


def rho_of(idx):
    return (c_k[idx].mean() - G) / (g2s[idx].sum() / (len(idx) * M) - G)


rho_all = rho_of(np.arange(K))
order = np.argsort(excess)
print(f"books {K}  M2 {M2:.4g}  G {G:.4g}  sigma2 {sigma2:.4g}")
print(f"rho_doc over all {K} books: {rho_all:.4f}   ->  1 + 7 rho = {1 + 7 * rho_all:.3f}   (MB-03b measured DOC DEFF 2.463)")
for frac in (0.01, 0.05):
    keep = order[: int(K * (1 - frac))]
    print(f"  without the top {frac:.0%} of books by excess covariance: rho {rho_of(keep):.4f}")
sub = [rho_of(rng.choice(K, 64, replace=False)) for _ in range(2000)]
print(f"64-book subsets: median {np.median(sub):.4f}  mean {np.mean(sub):.4f}  5-95% [{np.percentile(sub, 5):.4f}, {np.percentile(sub, 95):.4f}]")
share = np.sort(np.clip(excess, 0, None))[::-1]
print(f"share of total positive excess covariance in the top 1% / 5% / 10% of books: "
      f"{share[:K // 100].sum() / share.sum():.2f} / {share[:K // 20].sum() / share.sum():.2f} / {share[:K // 10].sum() / share.sum():.2f}")
import csv
meta = {int(r["index"]): r for r in csv.DictReader(open(Path(__file__).resolve().parents[2] / "data/pg19/works.csv", encoding="utf-8"))}
print("top 8 books by excess covariance (excess / sigma2):")
for i in order[::-1][:8]:
    m = meta[int(books[i])]
    print(f"  {excess[i] / sigma2:7.3f}  {m['author'][:28]:28s}  {m['title'][:60]}")
