"""MB-03 post-run diagnosis: is the identical-copies DEFF of ~5.5 caused by the reference batch?

At seed 0's step-5,000 checkpoint, measure arm X against two references:
  SRS      simple random sample of held-out chunks (what MB-03 ran, amendment 1)
  matched  64 independent draws of (author uniform with replacement -> work uniform -> chunk
           uniform), the same marginal every other arm uses, with no finite-population shrinkage
If matched gives X ~ 8 and SRS gives ~5.5, the reference's marginal, not the estimator, is the cause.
"""
import sys
import numpy as np
import torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "src"))
from mbde.model import GPT
from mbde.run import device, deff
from mbde.run_author import PG19, measured_var

dev = device()
data = PG19()
model = GPT().to(dev)
model.load_state_dict(torch.load(__import__("pathlib").Path(__file__).parent / "out/seed0/ckpt_5000.pt", map_location=dev))
K = int(sys.argv[1]) if len(sys.argv) > 1 else 300


def matched(rng, n=64):
    return np.array([data.chunk_of(rng, rng.choice(data.works_of_author[a]))
                     for a in rng.choice(data.authors, n, replace=True)])


rng = np.random.default_rng(21)
vX = measured_var(model, data, rng, data.arm_X, K, dev)
vSRS = measured_var(model, data, rng, data.arm_S, K, dev)
vM = measured_var(model, data, rng, matched, K, dev)
print("X vs SRS reference     %.3f ± %.3f" % tuple(deff(vX[0], vSRS[0], vX[1], vSRS[1]).values()))
print("X vs matched reference %.3f ± %.3f" % tuple(deff(vX[0], vM[0], vX[1], vM[1]).values()))
print("var(SRS)/var(matched)  %.3f" % (vSRS[0] / vM[0]))
