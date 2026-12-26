"""Low-rank adapters on the MB tiny GPT — MB-11.

Hu et al. 2021 (arXiv 2106.09685) §4.1: a frozen
weight W0 plus (α/r)·B·A, B zero at the start. The paper's usual placement is the query and value
projections (§5.1), so the adapters here sit on the q and v rows of each block's merged `qkv`
matrix; the k rows, the output projection, the MLP, LayerNorms, biases and embeddings stay frozen.
The paper says A is "random Gaussian" and gives no scale; its released code uses
kaiming_uniform_(A, a=√5), which is what is used here. α = r, so the scale is 1 (§4.1: "we simply
set α to the first r we try").
"""
import math

import torch
import torch.nn as nn
from torch.func import functional_call, grad, vmap

from .model import D, GPT, lm_loss

GROUPS = ("lora_A", "lora_B")


class LoraGPT(nn.Module):
    def __init__(self, base, r=8, alpha=None):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.r, self.scale = r, (r if alpha is None else alpha) / r
        self.targets = [f"blocks.{i}.qkv.weight" for i in range(len(base.blocks))]
        self.A = nn.ParameterList()      # per block: [2, r, D], q then v
        self.B = nn.ParameterList()      # per block: [2, D, r]
        for _ in self.targets:
            a = torch.empty(2, r, D)
            for k in range(2):
                nn.init.kaiming_uniform_(a[k], a=math.sqrt(5))
            self.A.append(nn.Parameter(a))
            self.B.append(nn.Parameter(torch.zeros(2, D, r)))

    def merged(self, A=None, B=None):
        """Base parameters with each qkv weight replaced by W0 + scale·[B_q A_q; 0; B_v A_v]."""
        A = self.A if A is None else A
        B = self.B if B is None else B
        p = dict(self.base.named_parameters())
        for name, a, b in zip(self.targets, A, B):
            dq, dv = b[0] @ a[0], b[1] @ a[1]
            p[name] = p[name] + self.scale * torch.cat([dq, torch.zeros_like(dq), dv], 0)
        return p

    def forward(self, idx):
        return functional_call(self.base, self.merged(), (idx,))

    def merged_gpt(self):
        """A plain GPT carrying the merged weights, for full-gradient measurement at this state."""
        g = GPT().to(self.A[0].device)
        g.load_state_dict({k: v.detach().clone() for k, v in self.merged().items()})
        return g


def per_example_adapter_grads(lora, idx):
    """[m, T] token ids -> {"lora_A": [m, P_A], "lora_B": [m, P_B]} per-example adapter gradients."""
    A = tuple(a.detach() for a in lora.A)
    B = tuple(b.detach() for b in lora.B)

    def loss_one(A, B, x):
        return lm_loss(lambda z: functional_call(lora.base, lora.merged(A, B), (z,)), x.unsqueeze(0))

    gA, gB = vmap(grad(loss_one, argnums=(0, 1)), in_dims=(None, None, 0))(A, B, idx)
    m = idx.shape[0]
    return {"lora_A": torch.cat([g.reshape(m, -1) for g in gA], 1),
            "lora_B": torch.cat([g.reshape(m, -1) for g in gB], 1)}
