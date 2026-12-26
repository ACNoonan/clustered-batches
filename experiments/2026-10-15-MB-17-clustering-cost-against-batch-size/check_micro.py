"""MB-17 precondition: the gradient accumulated with --micro equals the full-batch gradient.

    cd src && python ../experiments/2026-10-15-MB-17-clustering-cost-against-batch-size/check_micro.py --B 64 --micro 16

Same initial weights (seed 0), same rows (a clustered batch). The sliced float32 gradient is compared
with the whole-batch gradient in float64; prints the largest difference relative to the largest
gradient entry, and the loss difference, and exits 1 if either exceeds its bound. The reference is
float64 since 2026-10-21 (CARD §5a): on athena the whole-batch float32 gradient at B = 256 is itself
1.03e-4 off float64, while the sliced one is 2.2e-6 off (floor_athena.txt). A slicing bug (wrong weights, a slice dropped or counted twice) gives a relative error of
order 1/k for k slices. Parameters after an AdamW step are not compared: the first step moves each
weight by about lr x sign(gradient), so float rounding on near-zero gradients flips whole steps.
"""
import argparse
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from mbde.model import GPT, lm_loss
from mbde.run import device
from mbde.train_speed import Pool, accumulate, draw

ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=64)
ap.add_argument("--micro", type=int, default=16)
ap.add_argument("--tol", type=float, default=1e-4)
a = ap.parse_args()
dev = device()
pool = Pool()
rows = draw(pool, pool.train, "clus", a.B, 8, np.random.default_rng(0))
out = {}
for mode in ("full", "micro"):
    torch.manual_seed(0)
    d = ("cpu" if dev == "mps" else dev) if mode == "full" else dev  # MPS has no float64
    model = GPT().to(torch.float64 if mode == "full" else torch.float32).to(d)
    if mode == "full":
        loss = lm_loss(model, pool.tensor(rows, d))
        loss.backward()
    else:
        loss = accumulate(model, pool, rows, a.micro, dev)
    out[mode] = (float(loss.detach()), [p.grad.detach().cpu().double() for p in model.parameters()])
scale = max(g.abs().max().item() for g in out["full"][1])
dp = max((x - y).abs().max().item() for x, y in zip(out["full"][1], out["micro"][1])) / scale
dl = abs(out["full"][0] - out["micro"][0])
ok = dp < a.tol and dl < 1e-4
print(f"MICRO-CHECK B {a.B} micro {a.micro}: max difference from float64 / max gradient {dp:.2e}, loss difference {dl:.2e} -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
