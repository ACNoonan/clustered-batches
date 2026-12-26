"""MB-12: same-article gradient agreement against in-context gain, article by article, at one checkpoint.

    python -m mbde.measure_nats --ckpt data/mb04_ckpts/<name>.pt --out runs/<name>
    python -m mbde.measure_nats --init-seed 99 --out runs/untrained   # the untrained control
    python -m mbde.measure_nats --summarize runs/<name>          # re-read pairs.npz, no model

A piece is the first 64 tokens of a chunk, so 63 tokens are predicted. Each test article with at
least 16 chunks gives 8 pieces. A far pair is two pieces whose chunks sit at least 4 chunks (512
tokens) apart. Reference articles are disjoint from the test articles and give one piece each;
they supply the mean gradient μ and every stranger context. Each test piece gets its own stranger
from a different reference article, so two pieces of one article never share a stranger's article
(the first pilot paired articles as each other's strangers, which put two sibling contexts in
front of two sibling targets and inflated S_ctx). Per article, over its far pairs:

  S_alone   <g_i − μ, g_j − μ>, each piece read alone at positions 0–63
  S_ctx     the same with a stranger piece in front of each, so the loss sits at positions 64–127
  I_far     loss on j behind its stranger minus loss on j behind i, averaged with the same for i
            behind j. Nats per token. base is the loss behind the stranger

per piece, I_adj: the loss on the chunk's second half behind a stranger minus behind its own first
half; and on four designated far pairs (A, B) per article:

  T, T_lin  one SGD step on A alone of size α/‖g_A‖²: the loss drop on B minus the drop on a piece
            of the other article in the group, and its first-order value
  cond      <g_A alone, g(B behind A)> against <g_A alone, g(B behind its stranger)>, split into
            embedding and block parameters: what reading A in context does to the gradient B
            shares with it (reported, statement 3)

‖μ‖² is the inner product of the means of two disjoint reference halves, so it carries no noise
term. Everything is float64, on CUDA when there is one and on the CPU otherwise; on the CPU it holds
about 7 GB, so run one at a time.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

from .model import GPT
from .run import Data

H = 64          # tokens per piece
PIECES = 8      # pieces per article; designated pairs are (0,1), (2,3), (4,5), (6,7)
MIN_CHUNKS = 16
MIN_GAP = 4     # chunks between the two pieces of a far pair
ALPHAS = (0.01, 0.1)
BS = {"cpu": 4, "cuda": 16}   # per-example gradients per vmap call


def _logits(model, p, x):
    return functional_call(model, p, (x.unsqueeze(0),))[0]


def loss_alone(model, p, x):
    return F.cross_entropy(_logits(model, p, x[:-1]), x[1:])


def loss_ctx(model, p, ctx, x):
    """Mean loss on x[1:] with ctx in front. x[0] is predicted from ctx and not scored."""
    return F.cross_entropy(_logits(model, p, torch.cat([ctx, x])[:-1])[H:], x[1:])


def _flat(g):
    return torch.cat([v.reshape(v.shape[0], -1) for v in g.values()], dim=1)


def _fill(f, n, args, bs):
    """Per-example gradients in batches of bs, written into one [n, P] tensor so no second copy is made."""
    out = None
    for i in range(0, n, bs):
        g = _flat(f(*(a[i:i + bs] for a in args)))
        if out is None:
            out = torch.empty(n, g.shape[1], dtype=g.dtype, device=g.device)
        out[i:i + bs] = g
    return out


def grads_alone(model, p, x, bs=None):
    f = vmap(grad(lambda q, a: loss_alone(model, q, a)), in_dims=(None, 0))
    return _fill(lambda a: f(p, a), len(x), (x,), bs or BS[x.device.type])


def grads_ctx(model, p, ctx, x, bs=None):
    f = vmap(grad(lambda q, c, a: loss_ctx(model, q, c, a)), in_dims=(None, 0, 0))
    return _fill(lambda c, a: f(p, c, a), len(x), (ctx, x), bs or BS[x.device.type])


def stepped(p, vec, eta):
    """The parameters after one SGD step of size eta along the flat gradient vec."""
    q, off = {}, 0
    for k, v in p.items():
        q[k] = v - eta * vec[off:off + v.numel()].view_as(v)
        off += v.numel()
    return q


def far(rows):
    return np.abs(rows[:, None] - rows[None, :]) >= MIN_GAP


def draw_pieces(n_chunks, rng):
    """8 chunk offsets whose designated pairs are far and whose halves each hold 3 or more far pairs."""
    while True:
        r = rng.choice(n_chunks, PIECES, replace=False)
        f = far(r)
        h = PIECES // 2
        if all(f[i, i + 1] for i in range(0, PIECES, 2)) and f[:h, :h].sum() >= 6 and f[h:, h:].sum() >= 6:
            return r


def reference(model, p, data, arts, rng, dev):
    """One piece per reference article; mean gradient alone and behind another reference piece, in two halves."""
    rows = np.array([rng.choice(data.by_article[a]) for a in arts])
    x = data.tensor(rows, dev)[:, :H]
    half = len(rows) // 2
    mu = {"alone": [], "ctx": []}
    for h in range(2):
        j = np.arange(h * half, (h + 1) * half)
        mu["alone"].append(sum(grads_alone(model, p, x[j[i:i + 8]]).sum(0) for i in range(0, half, 8)) / half)
        mu["ctx"].append(sum(grads_ctx(model, p, x[np.roll(j, 1)[i:i + 8]], x[j[i:i + 8]]).sum(0)
                             for i in range(0, half, 8)) / half)
    return x, mu


def centered(Fm, mu):
    """[n, n] centered inner products of the rows of Fm, from the two reference half-means."""
    gram = Fm @ Fm.T
    gm = Fm @ ((mu[0] + mu[1]) / 2)
    return gram - gm[:, None] - gm[None, :] + mu[0] @ mu[1], gram


def measure_group(model, p, data, arts, rng, x_ref, mu, dev, n_embed):
    """Two test articles, 16 pieces. Arrays are [2, ...], one row per article."""
    P = PIECES
    off = np.stack([draw_pieces(len(data.by_article[a]), rng) for a in arts])         # [2, 8]
    rows = np.stack([data.by_article[a][o] for a, o in zip(arts, off)])
    full = data.tensor(rows.reshape(-1), dev)                                          # [16, 128]
    x, x2 = full[:, :H], full[:, H:]
    ctx = x_ref[rng.choice(len(x_ref), 2 * P, replace=False)]                          # 16 different reference articles
    fmask = np.stack([far(o) for o in off])                                            # [2, 8, 8]

    with torch.no_grad():
        l_alone = vmap(lambda a: loss_alone(model, p, a))(x)
        l_str = vmap(lambda c, a: loss_ctx(model, p, c, a))(ctx, x)
        i_adj = vmap(lambda c, a: loss_ctx(model, p, c, a))(ctx, x2) - vmap(lambda c, a: loss_ctx(model, p, c, a))(x, x2)
        ii, jj = np.nonzero(np.ones((P, P)) - np.eye(P))
        gain = torch.zeros(2, P, P, device=dev)
        for d in range(2):                                   # gain[d, i, j]: loss on j behind stranger minus behind i
            l_sib = vmap(lambda c, a: loss_ctx(model, p, c, a))(x[d * P + ii], x[d * P + jj])
            gain[d, ii, jj] = l_str[d * P + jj] - l_sib
    I = ((gain + gain.transpose(1, 2)) / 2).cpu().numpy()
    I[~fmask] = np.nan
    out = {"rows": rows, "off": off, "I": I, "I_adj": i_adj.reshape(2, P).cpu().numpy(),
           "base": l_str.reshape(2, P).cpu().numpy(), "loss_alone": l_alone.reshape(2, P).cpu().numpy()}

    A = np.arange(0, 2 * P, 2)
    B = A + 1
    S_of_B = (B + P) % (2 * P)                                # the same slot in the other article
    Fa = grads_alone(model, p, x)
    C, gram = centered(Fa, mu["alone"])
    out["C_alone"] = torch.stack([C[:P, :P], C[P:, P:]]).cpu().numpy()
    for alpha in ALPHAS:
        T, lin, own = [], [], []
        for a, b, s in zip(A, B, S_of_B):
            eta = alpha / gram[a, a]
            q = stepped(p, Fa[a], eta)
            with torch.no_grad():
                T.append((l_alone[b] - loss_alone(model, q, x[b])) - (l_alone[s] - loss_alone(model, q, x[s])))
                own.append(l_alone[a] - loss_alone(model, q, x[a]))
            lin.append(eta * (gram[a, b] - gram[a, s]))
        for k, v in ((f"T_{alpha}", T), (f"Tlin_{alpha}", lin), (f"self_{alpha}", own)):
            out[k] = torch.stack(v).reshape(2, P // 2).cpu().numpy()
    FaA = Fa[A].clone()
    del Fa, gram, C

    Fc = grads_ctx(model, p, ctx, x)
    C, _ = centered(Fc, mu["ctx"])
    out["C_ctx"] = torch.stack([C[:P, :P], C[P:, P:]]).cpu().numpy()
    FcB = Fc[B].clone()
    del Fc, C
    Fs = grads_ctx(model, p, x[A], x[B])                                               # B behind its sibling A
    for name, sl in (("embed", slice(0, n_embed)), ("blocks", slice(n_embed, None))):
        out[f"cond_sib_{name}"] = (FaA[:, sl] * Fs[:, sl]).sum(1).reshape(2, P // 2).cpu().numpy()
        out[f"cond_str_{name}"] = (FaA[:, sl] * FcB[:, sl]).sum(1).reshape(2, P // 2).cpu().numpy()
    return out


# ---------- summary, from pairs.npz alone ----------

def _rank(v):
    return np.argsort(np.argsort(v)).astype(float)


def spearman(a, b):
    return float(np.corrcoef(_rank(a), _rank(b))[0, 1])


def partial_spearman(a, b, z):
    ra, rb, rz = _rank(a), _rank(b), _rank(z)
    res = lambda y: y - np.polyval(np.polyfit(rz, y, 1), rz)
    return float(np.corrcoef(res(ra), res(rb))[0, 1])


def _boot(fn, n, rng, B=2000):
    v = [fn(rng.integers(0, n, n)) for _ in range(B)]
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


def _pairmean(M, mask):
    """Mean of M[d] over the upper-triangle entries where mask[d] holds; [articles]."""
    up = np.triu(np.ones(M.shape[1:], bool), 1)[None] & mask
    return np.nansum(np.where(up, M, 0.0), axis=(1, 2)) / up.sum(axis=(1, 2))


def article_stats(d):
    """Per-article means over far pairs, whole and by half (pieces 0–3 against 4–7)."""
    fm = ~np.isnan(d["I"])
    h = PIECES // 2
    lo, hi = np.zeros_like(fm), np.zeros_like(fm)
    lo[:, :h, :h], hi[:, h:, h:] = fm[:, :h, :h], fm[:, h:, h:]
    v = {}
    for k, M in (("S_alone", d["C_alone"]), ("S_ctx", d["C_ctx"]), ("I_far", d["I"])):
        v[k] = _pairmean(M, fm)
        v[k + "_halves"] = np.stack([_pairmean(M, lo), _pairmean(M, hi)], 1)
    v["I_adj"] = d["I_adj"].mean(1)
    v["I_adj_halves"] = np.stack([d["I_adj"][:, :h].mean(1), d["I_adj"][:, h:].mean(1)], 1)
    v["base"] = d["base"].mean(1)
    v["var_alone"] = np.einsum("dii->d", d["C_alone"]) / PIECES
    v["var_ctx"] = np.einsum("dii->d", d["C_ctx"]) / PIECES
    return v


def split_half(halves):
    """Spearman of the two halves, and its Spearman–Brown step-up to the whole article."""
    r = spearman(halves[:, 0], halves[:, 1])
    return {"half": r, "full": 2 * r / (1 + r) if r > -1 else float("nan")}


def summarize(d, seed=0):
    rng = np.random.default_rng(seed)
    v = article_stats(d)
    n = len(v["base"])
    S, Sc, I, Iadj, base = v["S_alone"], v["S_ctx"], v["I_far"], v["I_adj"], v["base"]
    se = lambda y: float(y.std(ddof=1) / np.sqrt(len(y)))
    res = {"articles": int(n), "far_pairs_per_article": float((~np.isnan(d["I"])).sum() / 2 / n)}
    res["mean"] = {k: {"mean": float(v[k].mean()), "se": se(v[k])} for k in ("I_far", "I_adj", "base", "S_alone", "S_ctx")}
    res["rho_64"] = {"alone": float(S.mean() / v["var_alone"].mean()), "ctx": float(Sc.mean() / v["var_ctx"].mean())}
    res["frac_I_far_positive"] = float((I > 0).mean())
    res["top1pct_share"] = {k: float(np.sort(y)[-max(1, n // 100):].sum() / y.sum()) for k, y in (("S_alone", S), ("I_far", I))}
    res["reliability"] = {k: split_half(v[k + "_halves"]) for k in ("S_alone", "S_ctx", "I_far", "I_adj")}
    for name, g in (("S_alone", S), ("S_ctx", Sc)):
        for tgt, y in (("I_far", I), ("I_adj", Iadj)):
            null = np.array([spearman(g, rng.permutation(y)) for _ in range(2000)])
            rel = res["reliability"][name]["full"] * res["reliability"][tgt]["full"]
            res[f"{name}~{tgt}"] = {
                "spearman": spearman(g, y), "ci95": _boot(lambda j: spearman(g[j], y[j]), n, rng),
                "partial_on_base": partial_spearman(g, y, base),
                "partial_ci95": _boot(lambda j: partial_spearman(g[j], y[j], base[j]), n, rng),
                "shuffled_null_95": float(np.percentile(np.abs(null), 95)),
                "ceiling_from_reliability": float(np.sqrt(rel)) if rel > 0 else None}
    res["S_alone~S_ctx"] = spearman(S, Sc)
    res["one_step"] = {}
    for a in ALPHAS:
        T, lin = d[f"T_{a}"].ravel(), d[f"Tlin_{a}"].ravel()
        res["one_step"][str(a)] = {"spearman_T_lin": spearman(T, lin), "slope_T_on_lin": float(np.polyfit(lin, T, 1)[0]),
                                   "self_drop_over_alpha": float(d[f"self_{a}"].mean() / a), "T_mean": float(T.mean()),
                                   "spearman_Tart_S": spearman(d[f"T_{a}"].mean(1), S),
                                   "spearman_Tart_I": spearman(d[f"T_{a}"].mean(1), I)}
    res["cond"] = {g: {"behind_stranger": float(d[f"cond_str_{g}"].mean()), "behind_sibling": float(d[f"cond_sib_{g}"].mean()),
                       "se_diff": se((d[f"cond_sib_{g}"] - d[f"cond_str_{g}"]).mean(1))} for g in ("embed", "blocks")}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--out")
    ap.add_argument("--summarize")
    ap.add_argument("--articles", type=int, default=200)
    ap.add_argument("--skip", type=int, default=0, help="test articles to skip after the reference ones")
    ap.add_argument("--ref", type=int, default=256, help="reference articles, split in two halves")
    ap.add_argument("--meas-seed", type=int, default=1, help="orders the article pool")
    ap.add_argument("--init-seed", type=int, help="measure a fresh untrained model with this seed; no checkpoint")
    ap.add_argument("--device", help="cpu or cuda; default cuda when available. float64 either way, so not mps")
    ap.add_argument("--smoke", action="store_true")
    cfg = ap.parse_args()
    if cfg.summarize:
        out = Path(cfg.summarize)
        res = summarize(dict(np.load(out / "pairs.npz")))
        (out / "summary.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
        return
    if cfg.smoke:
        cfg.articles, cfg.ref = 8, 32

    from torch.nn.attention import SDPBackend, sdpa_kernel
    math_kernel = sdpa_kernel(SDPBackend.MATH)  # the flash kernel has no vmap rule and falls back to a loop
    math_kernel.__enter__()
    dev = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(torch.float64)
    data = Data(0)
    pool = np.array([a for a in data.pools["heldout"] if len(data.by_article[a]) >= MIN_CHUNKS])
    arts = np.random.default_rng([cfg.meas_seed, 12]).permutation(pool)
    ref, test = arts[:cfg.ref], arts[cfg.ref + cfg.skip:cfg.ref + cfg.skip + cfg.articles]
    assert len(test) == cfg.articles and cfg.articles % 2 == 0, (len(pool), cfg.ref, cfg.skip, cfg.articles)
    rng = np.random.default_rng([cfg.meas_seed, 12, cfg.skip])
    if cfg.init_seed is not None:
        torch.manual_seed(cfg.init_seed)
    model = GPT().to(dev)
    if cfg.init_seed is None:
        model.load_state_dict(torch.load(cfg.ckpt, map_location=dev))
    model.double().eval()
    p = {k: v.detach() for k, v in model.named_parameters()}
    n_embed = sum(v.numel() for k, v in p.items() if k.startswith(("wte.", "wpe.")))
    assert list(p)[:2] == ["wte.weight", "wpe.weight"], list(p)[:2]
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)

    x_ref, mu = reference(model, p, data, ref, rng, dev)
    acc = {}
    for g in range(0, cfg.articles, 2):
        for k, v in measure_group(model, p, data, test[g:g + 2], rng, x_ref, mu, dev, n_embed).items():
            acc.setdefault(k, []).append(v)
        if g % 20 == 0:
            print(json.dumps({"articles_done": g + 2}), flush=True)
            np.savez(out / "pairs.npz", **{k: np.concatenate(v) for k, v in acc.items()}, articles=test[:g + 2])
    d = {k: np.concatenate(v) for k, v in acc.items()}
    np.savez(out / "pairs.npz", **d, articles=test)
    res = {"ckpt": cfg.ckpt, "config": vars(cfg), "device": dev, "pool_articles": int(len(pool)), **summarize(d)}
    (out / "summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print("MB-NATS-DONE", flush=True)


if __name__ == "__main__":
    main()
