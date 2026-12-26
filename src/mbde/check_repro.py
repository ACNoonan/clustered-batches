"""Reproduction check: the shared code must give MB-01's step-0 arm-D ρ exactly (seed 0).

MB-01 step 0: ρ_D (all) = 0.076839 (MB-01 out/rho_by_snapshot.json, pinned below). A mismatch means the refactor
changed data order, arm construction or the estimator, and MB-01b would not be a replicate.
"""
import numpy as np
import torch

from .model import GPT
from .run import Data, device, rho_arm

# Pinned from MB-01's out/rho_by_snapshot.json [0]["arm_D"]["rho"]["all"]["rho"] (Mac MPS, 2026-09-29).
# out/ is gitignored and not synced to athena, so the value travels in the code.
ref = 0.07683936210993528
import os
if os.environ.get("MB_MATH_SDPA") == "1":  # check the math attention kernel reproduces MB-01 too
    from torch.nn.attention import SDPBackend, sdpa_kernel
    sdpa_kernel(SDPBackend.MATH).__enter__()
    print("math attention kernel on")
dev = device()
torch.manual_seed(0)
model = GPT().to(dev)
data = Data(0)
got = rho_arm(model, data, data.pools["heldout"], np.random.default_rng(1), "D", 64, 200, dev)["all"]["rho"]
print(f"MB-01 step-0 rho_D {ref:.6f}   shared code {got:.6f}   diff {abs(got-ref):.2e}",
      "PASS" if abs(got - ref) < 1e-4 else "FAIL")
