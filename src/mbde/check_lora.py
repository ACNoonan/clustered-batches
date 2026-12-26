"""MB-11 exactness checks for the adapters (run locally and in the athena smoke). Each can fail:
1 the adapter model at initialisation gives the base model's loss; 2 the A gradient is exactly zero
while B is zero; 3 after B is perturbed, per-example adapter gradients equal autograd's, one chunk
at a time (3a in float64, the code's exactness; 3b in the device's float32, its rounding); 4 the
merged plain GPT gives the adapter model's loss; 5 the ρ built from GroupGram on full gradients
equals the original GramStats estimator on the same clusters; 6 only q and v rows of qkv differ
between merged and base weights; 7 the starting checkpoint's WikiText-103 validation loss equals the
value its own run recorded (--wiki-val), so the fine-tune starts from the model it says it does.

    python -m mbde.check_lora [--ckpt ../data/mb04_ckpts/mb01_seed0_5000.pt]
"""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from .finetune import FULL_GROUPS, Data, gram_of, summarize
from .grads import GramStats, per_example_grads
from .lora import LoraGPT, per_example_adapter_grads
from .model import D, GPT, lm_loss
from .run import M, device

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=str(Path(__file__).resolve().parents[2] / "data/mb04_ckpts/mb01_seed0_5000.pt"))
ap.add_argument("--wiki-val", type=float, default=4.723522,
                help="the checkpoint's recorded WikiText-103 validation loss (default: MB-01 seed 0, step 5,000)")
cfg = ap.parse_args()
if os.environ.get("MB_MATH_SDPA") == "1":   # the kernel the athena runs use
    from torch.nn.attention import SDPBackend, sdpa_kernel
    sdpa_kernel(SDPBackend.MATH).__enter__()
    print("math attention kernel on")
dev = device()
torch.manual_seed(0)
data = Data("a")
base = GPT().to(dev)
base.load_state_dict(torch.load(cfg.ckpt, map_location=dev))
rng = np.random.default_rng(9)
clusters = [rng.choice(data.chunks_of_work[rng.choice(data.works_of_author[a])], M, replace=False)
            for a in rng.choice(data.authors, 6, replace=False)]
x = data.tensor(clusters[0], dev)
ok = True


def report(n, text, err, tol):
    global ok
    good = err <= tol
    ok &= good
    print(f"{n} {text}: {err:.1e} (tol {tol:.0e})", "PASS" if good else "FAIL")


with torch.no_grad():
    l_base = lm_loss(base, x).item()
lora = LoraGPT(base, r=8).to(dev)
with torch.no_grad():
    report(1, "adapter model at init vs base loss, abs diff", abs(lm_loss(lora, x).item() - l_base), 0.0)
g = per_example_adapter_grads(lora, x)
report(2, "max |A gradient| while B = 0", g["lora_A"].abs().max().item(), 0.0)
if g["lora_B"].abs().max().item() == 0:
    ok = False
    print("2b B gradient is all zero at init: FAIL")

with torch.no_grad():
    for b in lora.B:
        b.normal_(std=0.02)


def adapter_err(lora, x):
    g = per_example_adapter_grads(lora, x)
    err = 0.0
    for i in range(2):
        lora.zero_grad(set_to_none=True)
        lm_loss(lora, x[i:i + 1]).backward()
        for key, P in (("lora_A", lora.A), ("lora_B", lora.B)):
            ref = torch.cat([p.grad.reshape(-1) for p in P])
            err = max(err, ((g[key][i] - ref).norm() / ref.norm()).item())
    return err


# 3a is the code's exactness, in float64 on the CPU. 3b is the rounding of the device's float32
# (2026-10-05: CPU float32 1.2e-6, Mac GPU 3.9e-5, float64 2.1e-15 on the same chunks).
import copy
lora64 = copy.deepcopy(lora).to("cpu").double()
report("3a", "per-example adapter gradient vs autograd, float64 CPU, rel err", adapter_err(lora64, x.cpu()), 1e-10)
del lora64
report("3b", f"the same in float32 on {dev}, rel err", adapter_err(lora, x), 1e-4)

merged = lora.merged_gpt()
with torch.no_grad():
    report(4, "merged GPT vs adapter model loss, abs diff", abs(lm_loss(merged, x).item() - lm_loss(lora, x).item()), 1e-5)

gs = GramStats(len(clusters), M)
for rows in clusters:
    gs.add(per_example_grads(merged, data.tensor(rows, dev)))
r_old = gs.estimate("all", np.ones(len(clusters)))[0]
r_new = summarize(gram_of(lambda z: per_example_grads(merged, z), FULL_GROUPS, data, clusters, dev), 10)[0]["rho"]
report(5, f"rho from GroupGram {r_new:.8f} vs GramStats {r_old:.8f}, abs diff", abs(r_new - r_old), 1e-6)

d = (dict(merged.named_parameters())["blocks.0.qkv.weight"] - dict(base.named_parameters())["blocks.0.qkv.weight"]).detach()
k_rows = d[D:2 * D].abs().max().item()
report(6, "max |merged − base| on the frozen k rows", k_rows, 0.0)
if d[:D].abs().max().item() == 0 or d[2 * D:].abs().max().item() == 0:
    ok = False
    print("6b q or v rows unchanged after perturbing B: FAIL")
from .run import Data as WikiData
from .run import val_loss as wiki_val_loss
report(7, f"WikiText-103 validation loss vs recorded {cfg.wiki_val}, abs diff",
       abs(wiki_val_loss(base, WikiData(0), dev) - cfg.wiki_val), 2e-3)
print("CHECK-LORA", "PASS" if ok else "FAIL")
