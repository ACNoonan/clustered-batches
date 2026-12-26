"""MB-13 blind-reader check (D1): the streaming estimator must reproduce a number an EARLIER run stored.

MB-01b's seed-1 step-5,000 arm-D ρ was measured by run.py from a stored Gram matrix of vmap
per-example gradients, with default_rng(1) and 64 clusters. Here the same draw goes through
measure_pythia.stream_pass, which holds no per-example gradient and backpropagates one chunk at a
time. It would differ if the running sums dropped a parameter, if G's pair count were wrong, or if
the two-group split did not add back to the whole.
"""
from pathlib import Path

import numpy as np
import torch

from .measure_pythia import stream_pass, summarise
from .model import GPT, lm_loss
from .run import Data, M, device

# Pinned from MB-01b out/seed1/rho_by_snapshot.json, step 5000, heldout.arm_D.rho.all.rho (athena, 2026-09-30).
REF = 0.05580263430488649

dev = torch.device(device())
if dev.type == "mps":   # no float64 on MPS, and this check is 512 small backward passes
    dev = torch.device("cpu")
data = Data(0)
model = GPT().to(dev)
model.load_state_dict(torch.load(Path(__file__).resolve().parents[2] / "data/mb04_ckpts/mb01b_seed1_5000.pt", map_location=dev))
names, params = zip(*model.named_parameters())
group_of = ["embed" if n.startswith(("wte", "wpe")) else "blocks" for n in names]
assert "embed" in group_of and "blocks" in group_of, names
rng = np.random.default_rng(1)
arts = rng.choice(data.pools["heldout"], 64, replace=False)
clusters = [list(rng.choice(data.by_article[a], M, replace=False)) for a in arts]
w, g2, G, _ = stream_pass(params, lambda row: lm_loss(model, data.tensor(np.array([row]), dev)), clusters, group_of)
got = summarise(w, g2, G, np.random.default_rng(0), 10)[0]["all"]["rho"]
print(f"replay MB-01b seed1 step5000: stored {REF:.6f}  streaming code {got:.6f}  diff {abs(got - REF):.1e}",
      "STREAM-PASS" if abs(got - REF) < 1e-5 else "STREAM-FAIL")
