"""Fine-grained parameter groups for per-example (per-chunk) gradients — MB-10.

The model ties the input embedding and the output head (one matrix, wte). To isolate the output
head's gradient, which can be written from forward-pass quantities alone, the functional forward
here takes the head weight as a SEPARATE argument with the same values. Its gradient is then the
output-head part and wte's is the input-embedding part; their sum is the tied gradient.

Groups (25): wte_tied (= wte_in + wte_out, the real tied gradient), wte_in, wte_out, wpe, ln_f, and for each block b: b{b}.ln1, b{b}.qkv, b{b}.proj,
b{b}.ln2, b{b}.mlp. Any subset's Gram matrix is the sum of its groups' Gram matrices, so one pass
gives ρ for every subset: all, norm layers only, output head only, each block, and so on.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

from .model import VOCAB


def group_names(model):
    names = ["wte_tied", "wte_in", "wte_out", "wpe", "ln_f"]
    for b in range(len(model.blocks)):
        names += [f"b{b}.ln1", f"b{b}.qkv", f"b{b}.proj", f"b{b}.ln2", f"b{b}.mlp"]
    return names


def _group_of(param_name):
    if param_name == "wte.weight":
        return "wte_in"
    if param_name == "head":
        return "wte_out"
    if param_name.startswith("wpe."):
        return "wpe"
    if param_name.startswith("ln_f."):
        return "ln_f"
    _, b, sub = param_name.split(".")[:3]          # blocks.<b>.<sub>...
    return f"b{b}.{sub}"


def chunk_loss_untied(model, p, head, x):
    """Mean next-token loss of one chunk x [128], with the output head as its own argument."""
    t = x.shape[0] - 1
    z = F.embedding(x[:-1], p["wte.weight"]) + F.embedding(torch.arange(t, device=x.device), p["wpe.weight"])
    z = z.unsqueeze(0)
    for i, blk in enumerate(model.blocks):
        bp = {k[len(f"blocks.{i}."):]: v for k, v in p.items() if k.startswith(f"blocks.{i}.")}
        z = functional_call(blk, bp, (z,))
    z = F.layer_norm(z, (z.shape[-1],), p["ln_f.weight"], p["ln_f.bias"])[0]
    return F.cross_entropy(z @ head.T, x[1:])


def per_example_group_grads(model, idx):
    """idx [m, 128] -> {group: [m, P_group]} per-chunk gradients, head untied."""
    params = {k: v.detach() for k, v in model.named_parameters()}
    head = params["wte.weight"].clone()
    g_p, g_h = vmap(grad(lambda p, h, x: chunk_loss_untied(model, p, h, x), argnums=(0, 1)),
                    in_dims=(None, None, 0))(params, head, idx)
    out = {}
    for k, v in g_p.items():
        out.setdefault(_group_of(k), []).append(v.reshape(v.shape[0], -1))
    out["wte_out"] = [g_h.reshape(g_h.shape[0], -1)]
    out = {k: torch.cat(v, dim=1) for k, v in out.items()}
    # The real model ties the two: its wte gradient is the SUM of the parts (cross terms included).
    # "all" must use wte_tied; wte_in and wte_out are for subsets, never added to wte_tied.
    out["wte_tied"] = out["wte_in"] + out["wte_out"]
    return out


def analytic_head_grad(model, x):
    """Forward-only output-head gradient of one chunk: (1/T) Σ_t (p_t − onehot(y_t)) h_tᵀ, [V, D]."""
    with torch.no_grad():
        t = x.shape[0] - 1
        z = model.wte(x[:-1]) + model.wpe(torch.arange(t, device=x.device))
        z = z.unsqueeze(0)
        for blk in model.blocks:
            z = blk(z)
        h = model.ln_f(z)[0]                              # [T, D]
        d = torch.softmax(h @ model.wte.weight.T, dim=-1)  # [T, V]
        d[torch.arange(t, device=x.device), x[1:]] -= 1.0
        return d.T @ h / t


class GroupGram:
    """Per group: Gram matrix of cluster sums and each cluster's Σ‖g_i‖². Float64, on device."""

    def __init__(self, groups, n_clusters, m):
        self.groups, self.K, self.m = groups, n_clusters, m
        self.sums = {g: [] for g in groups}
        self.gram = {g: np.zeros((n_clusters, n_clusters)) for g in groups}
        self.g2 = {g: np.zeros(n_clusters) for g in groups}

    def add(self, grads):
        k = len(self.sums[self.groups[0]])
        for g in self.groups:
            x = grads[g].double() if grads[g].device.type != "mps" else grads[g].float().cpu().double()
            s = x.sum(0)
            self.g2[g][k] = x.pow(2).sum().item()
            if self.sums[g]:
                ip = torch.stack(self.sums[g]) @ s
                self.gram[g][k, :k] = self.gram[g][:k, k] = ip.cpu().numpy()
            self.gram[g][k, k] = (s @ s).item()
            self.sums[g].append(s)

    def save(self, path):
        np.savez_compressed(path, groups=np.array(self.groups), m=self.m,
                            **{f"gram::{g}": self.gram[g] for g in self.groups},
                            **{f"g2::{g}": self.g2[g] for g in self.groups})


def rho_of_subset(gram, g2, m, w=None):
    """ρ, M², c, G for a summed Gram / g2 (any union of groups) under cluster weights w."""
    K = len(g2)
    w = np.ones(K) if w is None else w
    d = np.diag(gram)
    n = w.sum() * m
    M2 = (w * g2).sum() / n
    c = (w * (d - g2)).sum() / (w.sum() * m * (m - 1))
    G = (w @ gram @ w - (w * w * d).sum()) / (n * n - (w * w).sum() * m * m)
    return (c - G) / (M2 - G), M2, c, G


def subset(names, which):
    """Group lists for the subsets MB-10 compares. `all` uses the tied embedding."""
    blocks = [n for n in names if n.startswith("b")]
    return {
        "all": ["wte_tied", "wpe", "ln_f"] + blocks,
        "blocks": ["ln_f"] + blocks,                       # everything but the embeddings (run.py's "blocks")
        "embed": ["wte_tied", "wpe"],
        "out_head": ["wte_out"],
        "in_embed": ["wte_in"],
        "norm_layers": ["ln_f"] + [n for n in blocks if ".ln" in n],
        "last_block": [n for n in blocks if n.startswith(f"b{max(int(b[1]) for b in blocks)}.")],
        "first_block": [n for n in blocks if n.startswith("b0.")],
        "attn": [n for n in blocks if n.endswith((".qkv", ".proj"))],
        "mlp": [n for n in blocks if n.endswith(".mlp")],
    }[which]


SUBSETS = ("all", "blocks", "embed", "out_head", "in_embed", "norm_layers", "last_block", "first_block", "attn", "mlp")
