"""Per-example gradients and the cluster statistics behind ρ (CARD §2, measurement steps 1-2).

Every statistic is computed for three parameter groups: all, embed (wte + wpe) and blocks
(everything else). Gradients are flattened per group and never all held at once: a cluster of m
examples is processed, reduced to its sum and its per-example squared norms, then dropped.

Estimators, for N examples in K clusters of sizes m_k, per-example gradients g, cluster sums s_k,
and total S = Σ s_k:
  M²  = mean ‖g‖²
  c   = Σ_k (‖s_k‖² − Σ_i∈k ‖g_i‖²) / Σ_k m_k(m_k − 1)      mean inner product, same-cluster pairs
  G   = (‖S‖² − Σ_k ‖s_k‖²) / (N² − Σ_k m_k²)               mean inner product, cross-cluster pairs
  ρ   = (c − G) / (M² − G)
G uses cross-cluster pairs only: those are independent draws, so their inner product is unbiased
for ‖μ‖², the squared norm of the mean gradient. Using ‖mean g‖² instead would carry a +σ²/N
bias, and using all pairs would carry the clustering itself into the centering.
"""
import torch
from torch.func import functional_call, grad, vmap

from model import lm_loss

GROUPS = ("all", "embed", "blocks")


def group_of(name):
    return "embed" if name.startswith(("wte.", "wpe.")) else "blocks"


def per_example_grads(model, idx):
    """[m, 128] token ids -> {group: [m, P_group]} flattened per-example gradients."""
    params = {k: v.detach() for k, v in model.named_parameters()}

    def loss_one(p, x):
        return lm_loss(lambda z: functional_call(model, p, (z,)), x.unsqueeze(0))

    g = vmap(grad(loss_one), in_dims=(None, 0))(params, idx)
    out = {"embed": [], "blocks": []}
    for k, v in g.items():
        out[group_of(k)].append(v.reshape(v.shape[0], -1))
    out = {k: torch.cat(v, dim=1) for k, v in out.items()}
    out["all"] = torch.cat([out["embed"], out["blocks"]], dim=1)
    return out


class ClusterStats:
    """Accumulates M², c and G over clusters, per parameter group, in float64."""

    def __init__(self):
        self.S = {}
        self.sum_sk2 = {k: 0.0 for k in GROUPS}
        self.sum_g2 = {k: 0.0 for k in GROUPS}
        self.within = {k: 0.0 for k in GROUPS}
        self.N = 0
        self.sum_m2 = 0
        self.pairs = 0

    def add(self, grads):
        m = next(iter(grads.values())).shape[0]
        for k, g in grads.items():
            g = g.cpu().double()  # MPS has no float64; ρ is a small difference of large sums
            s = g.sum(0)
            g2 = (g * g).sum().item()
            sk2 = (s * s).sum().item()
            self.S[k] = self.S.get(k, 0) + s
            self.sum_sk2[k] += sk2
            self.sum_g2[k] += g2
            self.within[k] += sk2 - g2
        self.N += m
        self.sum_m2 += m * m
        self.pairs += m * (m - 1)

    def result(self):
        out = {}
        for k in GROUPS:
            S2 = (self.S[k] * self.S[k]).sum().item()
            M2 = self.sum_g2[k] / self.N
            c = self.within[k] / self.pairs
            G = (S2 - self.sum_sk2[k]) / (self.N ** 2 - self.sum_m2)
            out[k] = {"M2": M2, "c": c, "G": G, "sigma2": M2 - G, "rho": (c - G) / (M2 - G)}
        return out
