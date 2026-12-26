"""MB-17 amendment diagnostic: is check_micro's 1.06e-4 on athena float rounding or a slicing fault?

    cd src && python ../experiments/2026-10-15-MB-17-clustering-cost-against-batch-size/check_floor.py --B 256 --micro 64

Same initial weights and rows as check_micro.py. Computes the gradient of one clustered batch five ways:
whole in float32 twice, sliced in float32, whole and sliced in float64, and sliced in float32 with the
last slice dropped (the negative control). Every difference is relative to the largest entry of the
float64 whole-batch gradient. Rounding vanishes in float64, so sliced64 against whole64 isolates the
accumulation arithmetic: a slicing fault shows there at the size of the dropped-slice control, and
rounding shows below 1e-9. Prints FLOOR-OK when sliced64 matches whole64 below 1e-9 and the float32
sliced error is no more than 3x the whole-batch float32 error (both against float64).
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
ap.add_argument("--B", type=int, default=256)
ap.add_argument("--micro", type=int, default=64)
ap.add_argument("--device", default=None)
a = ap.parse_args()
dev = a.device or device()
pool = Pool()
rows = draw(pool, pool.train, "clus", a.B, 8, np.random.default_rng(0))


def grads(dtype, micro, drop_last=False):
    torch.manual_seed(0)
    model = GPT().to(dtype).to(dev)
    use = rows[:-micro] if drop_last else rows
    if micro:
        tot = 0.0
        for i in range(0, len(use), micro):
            l = lm_loss(model, pool.tensor(use[i:i + micro], dev)) * (micro / len(rows))
            l.backward()
            tot += l.item()
    else:
        tot = lm_loss(model, pool.tensor(use, dev))
        tot.backward()
        tot = tot.item()
    g = [p.grad.detach().cpu().double() for p in model.parameters()]
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()
    return tot, g


# sliced runs go through train_speed.accumulate itself, so the instrument under test is the real one
def acc(dtype):
    torch.manual_seed(0)
    model = GPT().to(dtype).to(dev)
    tot = accumulate(model, pool, rows, a.micro, dev).item()
    g = [p.grad.detach().cpu().double() for p in model.parameters()]
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()
    return tot, g


res = {"whole32a": grads(torch.float32, 0), "whole32b": grads(torch.float32, 0), "sliced32": acc(torch.float32),
       "whole64": grads(torch.float64, 0), "sliced64": acc(torch.float64),
       "dropped32": grads(torch.float32, a.micro, drop_last=True)}
ref = res["whole64"][1]
scale = max(g.abs().max().item() for g in ref)


def rel(x, y):
    return max((u - v).abs().max().item() for u, v in zip(res[x][1], res[y][1])) / scale


rows_out = [("whole32a", "whole32b", "GPU run against itself"), ("whole32a", "whole64", "whole fp32 vs fp64"),
            ("sliced32", "whole64", "sliced fp32 vs fp64"), ("sliced32", "whole32a", "check_micro's reading"),
            ("sliced64", "whole64", "sliced fp64 vs whole fp64"), ("dropped32", "whole64", "dropped slice (control)")]
print(f"FLOOR {dev} B {a.B} micro {a.micro} scale {scale:.4e}")
for x, y, what in rows_out:
    print(f"FLOOR {x:>9} vs {y:<9} {rel(x, y):.3e}  {what}")
print(f"FLOOR losses " + " ".join(f"{k} {v[0]:.10f}" for k, v in res.items()))
ok = rel("sliced64", "whole64") < 1e-9 and rel("sliced32", "whole64") <= 3 * rel("whole32a", "whole64")
print("FLOOR-OK" if ok else "FLOOR-FAIL")
sys.exit(0 if ok else 1)
