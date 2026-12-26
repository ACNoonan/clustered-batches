"""Per-example gradients and cluster statistics — shared by MB-01b onward.

Same estimators as MB-01's grads.py/run_mb01.py (see that card §2); two changes for athena:
float64 reductions happen on the device when it supports float64 (CUDA/ROCm), and the Gram
matrix of cluster sums is built incrementally, so the 64 full-length sums are never all held.

For clusters k with sums s_k and per-example squared norms, N examples, m per cluster:
  M²  = mean ‖g‖²
  c   = Σ_k (‖s_k‖² − Σ_i∈k ‖g_i‖²) / Σ_k m(m − 1)         same-cluster pairs
  G   = Σ_{k≠l} ⟨s_k, s_l⟩ / (N² − Σ_k m²)                  cross-cluster pairs only
  ρ   = (c − G) / (M² − G)
"""
import numpy as np
import torch
from torch.func import functional_call, grad, vmap

from .model import lm_loss

GROUPS = ("all", "embed", "blocks")


def _f64(x):
    return x.double() if x.device.type != "mps" else x.float().cpu().double()


def per_example_grads(model, idx):
    """[m, T] token ids -> {"embed": [m, P_e], "blocks": [m, P_b]} flattened per-example grads."""
    params = {k: v.detach() for k, v in model.named_parameters()}

    def loss_one(p, x):
        return lm_loss(lambda z: functional_call(model, p, (z,)), x.unsqueeze(0))

    g = vmap(grad(loss_one), in_dims=(None, 0))(params, idx)
    out = {"embed": [], "blocks": []}
    for k, v in g.items():
        out["embed" if k.startswith(("wte.", "wpe.")) else "blocks"].append(v.reshape(v.shape[0], -1))
    return {k: torch.cat(v, dim=1) for k, v in out.items()}


class GramStats:
    """Keeps, per group, the Gram matrix of cluster sums and each cluster's Σ‖g_i‖².

    Inner products with earlier sums are taken as each cluster arrives, against a running
    list; everything is float64. Memory per group is K cluster sums on the device.
    """

    def __init__(self, n_clusters, m):
        self.K, self.m = n_clusters, m
        self.sums = {g: [] for g in ("embed", "blocks")}
        self.gram = {g: np.zeros((n_clusters, n_clusters)) for g in ("embed", "blocks")}
        self.g2 = {g: np.zeros(n_clusters) for g in ("embed", "blocks")}

    def add(self, grads):
        k = len(self.sums["embed"])
        for g, x in grads.items():
            x = _f64(x)
            s = x.sum(0)
            self.g2[g][k] = x.pow(2).sum().item()
            prev = self.sums[g]
            if prev:
                ip = torch.stack(prev) @ s
                self.gram[g][k, :k] = self.gram[g][:k, k] = ip.cpu().numpy()
            self.gram[g][k, k] = (s @ s).item()
            prev.append(s)

    def estimate(self, g, w):
        """ρ, M², c, G for group g ('all' sums embed + blocks) under cluster weights w."""
        if g == "all":
            gram = self.gram["embed"] + self.gram["blocks"]
            g2 = self.g2["embed"] + self.g2["blocks"]
        else:
            gram, g2 = self.gram[g], self.g2[g]
        m, d = self.m, np.diag(gram)
        n = w.sum() * m
        M2 = (w * g2).sum() / n
        c = (w * (d - g2)).sum() / (w.sum() * m * (m - 1))
        G = (w @ gram @ w - (w * w * d).sum()) / (n * n - (w * w).sum() * m * m)
        return (c - G) / (M2 - G), M2, c, G

    def result(self, n_boot=2000, seed=2, keep_boot=False):
        rng = np.random.default_rng(seed)
        out = {}
        for g in GROUPS:
            rho, M2, c, G = self.estimate(g, np.ones(self.K))
            boots = [self.estimate(g, np.bincount(rng.integers(0, self.K, self.K), minlength=self.K))[0]
                     for _ in range(n_boot)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            out[g] = {"rho": float(rho), "ci95": [float(lo), float(hi)], "M2": float(M2), "c": float(c),
                      "G": float(G), "sigma2": float(M2 - G)}
            if keep_boot:
                out[g]["_boot"] = np.asarray(boots)
        return out


def average_sets(results):
    """Average R independent GramStats results (e.g. random-group sets of distinct units).

    Each set has its own baseline G, so no cross-set pairs enter any estimate. ρ is the mean of the
    sets' ρ; the CI is the percentile interval of the elementwise mean of their bootstrap draws.
    """
    out = {}
    for g in GROUPS:
        boots = np.mean([r[g]["_boot"] for r in results], axis=0)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[g] = {"rho": float(np.mean([r[g]["rho"] for r in results])), "ci95": [float(lo), float(hi)],
                  "se_boot": float(boots.std(ddof=1)), "sets": len(results),
                  "rho_per_set": [float(r[g]["rho"]) for r in results],
                  **{k: float(np.mean([r[g][k] for r in results])) for k in ("M2", "c", "G", "sigma2")}}
    return out
