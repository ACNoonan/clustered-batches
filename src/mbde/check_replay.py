"""MB-10 blind-reader check (D1): the grouped code must reproduce a number an EARLIER run stored.

MB-01b's seed-1 step-5,000 arm-D ρ was measured by run.py with default_rng(1) and 64 clusters. The
grouped runner draws clusters in the same order (articles, then 8 chunks each), so with the same
seed and count on the same checkpoint its rebuilt full-model ρ must equal that stored value. It
would differ if the grouping dropped or double-counted a parameter, if the tied embedding were
rebuilt wrongly, or if data/mb04_ckpts/mb01b_seed1_5000.pt were not that run's weights.
"""
from pathlib import Path

import numpy as np
import torch

from .groups import GroupGram, group_names, per_example_group_grads, rho_of_subset, subset
from .model import GPT
from .run import Data, M, device

# Pinned from MB-01b out/seed1/rho_by_snapshot.json, step 5000, heldout.arm_D.rho.all.rho (athena, 2026-09-30).
REF = 0.05580263430488649

dev = device()
data = Data(0)
model = GPT().to(dev)
model.load_state_dict(torch.load(Path(__file__).resolve().parents[2] / "data/mb04_ckpts/mb01b_seed1_5000.pt", map_location=dev))
names = group_names(model)
rng = np.random.default_rng(1)
arts = rng.choice(data.pools["heldout"], 64, replace=False)
gg = GroupGram(names, 64, M)
for a in arts:
    gg.add(per_example_group_grads(model, data.tensor(rng.choice(data.by_article[a], M, replace=False), dev)))
groups = subset(names, "all")
got = rho_of_subset(sum(gg.gram[g] for g in groups), sum(gg.g2[g] for g in groups), M)[0]
print(f"replay MB-01b seed1 step5000: stored {REF:.6f}  grouped code {got:.6f}  diff {abs(got - REF):.1e}",
      "REPLAY-PASS" if abs(got - REF) < 1e-4 else "REPLAY-FAIL")
