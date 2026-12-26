"""Pre-run check for MB-02c's matched reference, on MB-02b seed 0's step-5,000 checkpoint (an
already-reported model, so no MB-02c outcome is seen). In the 200-article fam8 pool, identical copies
against the matched reference (article uniform with replacement) should read ~8; MB-02b's reference
(64 distinct of 200) read 8.20 there."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mbde.model import GPT
from mbde.run import Data, arm_S, arm_X, deff, device, measured_var

dev = device()
data = Data(0, [("fam1", 200, 1), ("fam2", 200, 2), ("fam4", 200, 4), ("fam8", 200, 8)])
model = GPT().to(dev)
ck = Path(__file__).resolve().parents[1] / "2026-10-01-MB-02b-familiarity-dose-sweep/out/seed0/ckpt_5000.pt"
model.load_state_dict(torch.load(ck, map_location=dev))
rng = np.random.default_rng(31)
pool = data.pools["fam8"]
vS = measured_var(model, data, pool, rng, arm_S, 300, dev)
vX = measured_var(model, data, pool, rng, arm_X, 300, dev)
d = deff(vX[0], vS[0], vX[1], vS[1])
print("fam8 identical copies vs matched reference: %.3f ± %.3f (MB-02b, 64 distinct of 200: 8.195)" % (d["deff"], d["block_se"]))
