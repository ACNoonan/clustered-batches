"""Instrument checks on an untrained model, before any training (CARD §5).

1. Summed per-example gradients equal the batch gradient from loss.backward(), to 1e-5 relative.
2. Arm X (8 chunks × 8 identical copies): ρ within 0.01 of 1 in every parameter group.
3. Arm S pseudo-clusters (random 8s of distinct articles): ρ near 0 — printed, judged at the
   real snapshots with a bootstrap CI.
"""
import numpy as np
import torch

from grads import ClusterStats, per_example_grads
from model import GPT, lm_loss

ROOT = "../../data/mb01"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"

chunks = np.load(f"{ROOT}/chunks.npy")
article = np.load(f"{ROOT}/article.npy")
split = np.load(f"{ROOT}/split.npy")
pool = np.flatnonzero(split[article] == 1)
rng = np.random.default_rng(1)

torch.manual_seed(0)
model = GPT().to(DEV)
print("device", DEV, "params", sum(p.numel() for p in model.parameters()))

# 1 — per-example gradients add up to the batch gradient
idx = torch.from_numpy(chunks[rng.choice(pool, 8, replace=False)].astype(np.int64)).to(DEV)
pe = per_example_grads(model, idx)["all"].cpu().double().mean(0)
model.zero_grad()
lm_loss(model, idx).backward()
bg = torch.cat([p.grad.reshape(-1) for p in model.parameters()]).cpu().double()
rel = ((pe - bg).norm() / bg.norm()).item()
print(f"check 1: relative error {rel:.2e}  ->  {'PASS' if rel < 1e-5 else 'FAIL'}")

# 2 — identical copies must give ρ = 1
st = ClusterStats()
for _ in range(16):
    one = chunks[rng.choice(pool)].astype(np.int64)
    st.add(per_example_grads(model, torch.from_numpy(np.tile(one, (8, 1))).to(DEV)))
res = st.result()
ok = all(abs(res[k]["rho"] - 1) < 0.01 for k in res)
print("check 2: arm X rho", {k: round(v["rho"], 4) for k, v in res.items()}, "->", "PASS" if ok else "FAIL")

# 3 — random groups of distinct chunks: ρ should sit near 0
st = ClusterStats()
for _ in range(16):
    st.add(per_example_grads(model, torch.from_numpy(chunks[rng.choice(pool, 8, replace=False)].astype(np.int64)).to(DEV)))
print("check 3: pseudo-cluster rho", {k: round(v["rho"], 4) for k, v in st.result().items()})
