"""MB-14: which token pairs carry the same-article gradient correlation, at one frozen checkpoint.

    python -m mbde.measure_pairs --ckpt data/mb04_ckpts/<name>.pt --out runs/<name> [--meas-seed S] [--smoke]

No training. Held-out articles only, 127 predicted tokens per chunk, MB-01's marginal (article
uniform, then chunks of it without replacement).

A chunk gradient is the mean of its 127 token gradients, so for two chunks a and b
  ⟨ḡ_a, ḡ_b⟩ = (1/127²) Σ_ij ⟨g_a,i , g_b,j⟩
and the runner builds that 127 × 127 table for every pair of chunks in a group of --arts articles ×
--chunks chunks: same-article pairs ("siblings"), different-article pairs ("strangers"), and each
chunk with itself. Each table's entries are summed into cells by
  target class   0 the two positions predict different tokens; 1–4 the same token, by how common it
                 is in the training split (top 100, next 900, next 9,000, the rest)
  input class    whether the two positions read the same current token
  position band  of each position: 0–15, 16–31, 32–63, 64–126
separately for the embedding table (wte + wpe) and the blocks (everything else, as mbde.grads).
tables.npz keeps every table's cell sums, so any cut can be recomputed without the GPU.

How the table is built. With the tied embedding W held as a constant in the head and the input
embeddings z as a variable, one vmap gives every token loss's gradient for the blocks, B [127, P_b],
and for z, Dz [127, 127, D]. The embedding-table gradient of token i is then
  r_i ⊗ h_i   (head: r = softmax − onehot, h = final hidden state)   +   rows x_s ← Dz[i, s]   (input)
plus Dz[i, s] on wpe row s, so its inner products are closed-form and the 12.9M-entry gradient is
never formed. `check_entries` tests this against mbde.measure_tokens.per_token_grads, which does
form it, and `check_chunks` tests the table means against ordinary per-example gradients.

Summary (result.json), from the cell sums:
  D_k   = mean sibling-table sum in cell k  −  mean stranger-table sum in cell k
  ρ_doc = Σ_k D_k / 127² / (M² − G), which must reproduce the checkpoint's ordinary ρ_doc
  V     = Σ_{target class ≥ 1} D_k / Σ_k D_k
Controls: `null` scores strangers from odd groups as if they were siblings of the even groups'
strangers. Its expectation is 0 under any centring, so it is the noise floor per cell and not a
test; `naive` centres the strangers' same-token cells on the all-pairs mean
instead of their own stranger rate (must read far from 0, which shows what the centring removes);
`shuffled` permutes the target classes over each table's entries (V must fall to
`V_shuffled_expected`, the per-table expectation of that shuffle; `V_no_identity` is the cruder
version from pooled means).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

from .grads import per_example_grads
from .measure_tokens import f64, per_token_grads
from .model import CTX, D, GPT, VOCAB
from .run import Data, device

T = 127
POS_EDGES = (16, 32, 64)
FREQ_EDGES = (100, 1000, 10000)
N_T, N_P = len(FREQ_EDGES) + 2, len(POS_EDGES) + 1
N_CELL = N_T * 2 * N_P * N_P
GROUPS = ("embed", "blocks")
SIB, STR = 0, 1


def freq_band(data):
    """[VOCAB] band 0..3 of each token by its rank in the training split's counts."""
    counts = np.bincount(data.chunks[data.train_idx].ravel(), minlength=VOCAB)
    rank = np.empty(VOCAB, dtype=np.int64)
    rank[np.argsort(-counts, kind="stable")] = np.arange(VOCAB)
    return np.searchsorted(FREQ_EDGES, rank, side="right")


def chunk_parts(model, x, vchunk):
    """Everything one chunk x [128] contributes to a table: R [T, V], H [T, D], Dz [T, T, D] in
    float64, B [T, P_blocks] on the device (float64 on cuda, float32 elsewhere and cast per table), and
    the input and target tokens."""
    p = {k: v.detach() for k, v in model.named_parameters() if not k.startswith(("wte.", "wpe."))}
    W = model.wte.weight.detach()
    xin, y = x[:-1], x[1:]
    z = W[xin] + model.wpe.weight.detach()[:T]

    def hidden(p, z):
        h = z.unsqueeze(0)
        for i, blk in enumerate(model.blocks):
            pre = f"blocks.{i}."
            h = functional_call(blk, {k[len(pre):]: v for k, v in p.items() if k.startswith(pre)}, (h,))
        return F.layer_norm(h, (D,), p["ln_f.weight"], p["ln_f.bias"])[0]

    def loss(p, z, pos):
        pos = pos.reshape(1)
        return F.cross_entropy(hidden(p, z).index_select(0, pos) @ W.T, y.index_select(0, pos))

    f = vmap(grad(loss, argnums=(0, 1)), in_dims=(None, None, 0))
    gb, gz = [], []
    for pos in torch.split(torch.arange(T, device=x.device), vchunk):
        gp, g_z = f(p, z, pos)
        gb.append(torch.cat([gp[k].reshape(len(pos), -1) for k in p], dim=1))
        gz.append(g_z)
    with torch.no_grad():
        h = hidden(p, z)
        r = f64(torch.softmax(h @ W.T, dim=-1))
    r[torch.arange(T, device=r.device), y.to(r.device)] -= 1
    B = torch.cat(gb)
    return {"R": r, "H": f64(h), "Dz": f64(torch.cat(gz)), "B": B.double() if B.device.type == "cuda" else B,
            "X": xin.to(r.device), "Y": y.to(r.device)}


def table(a, b):
    """[T, T] inner products ⟨g_a,i , g_b,j⟩ for the embedding table and for the blocks."""
    Da, Db = a["Dz"].reshape(T, -1), b["Dz"].reshape(T, -1)
    head = (a["R"] @ b["R"].T) * (a["H"] @ b["H"].T)
    head_in = (a["R"][:, b["X"]].unsqueeze(2) * a["H"].unsqueeze(1)).reshape(T, -1) @ Db.T
    in_head = Da @ (b["R"][:, a["X"]].unsqueeze(2) * b["H"].unsqueeze(1)).reshape(T, -1).T
    same_in = (a["X"][:, None] == b["X"][None, :]).to(Db.dtype)
    in_in = Da @ torch.einsum("st,jtd->jsd", same_in, b["Dz"]).reshape(T, -1).T
    wpe = Da @ Db.T
    return head + head_in + in_head + in_in + wpe, f64(a["B"]) @ f64(b["B"]).T


def cell_index(a, b, band, pband):
    same_t = a["Y"][:, None] == b["Y"][None, :]
    tcls = torch.where(same_t, band[a["Y"]][:, None] + 1, 0)
    icls = (a["X"][:, None] == b["X"][None, :]).long()
    return tcls, ((tcls * 2 + icls) * N_P + pband[:, None]) * N_P + pband[None, :]


def check_chunks(model, x, parts, self_tabs):
    """Could fail: each chunk's table mean against the ordinary per-example gradient of its mean
    loss. Returns the worst relative error of ‖ḡ‖² and of ⟨ḡ_a, ḡ_b⟩ / (‖ḡ_a‖‖ḡ_b‖), per group."""
    g = {k: f64(v) for k, v in per_example_grads(model, x).items()}
    out = {}
    for gi, name in enumerate(GROUPS):
        n2 = g[name].pow(2).sum(1)
        e_self = max(abs(self_tabs[c][gi].mean().item() - n2[c].item()) / n2[c].item() for c in range(len(parts)))
        cross = table(parts[0], parts[1])[gi].mean().item()
        e_cross = abs(cross - (g[name][0] @ g[name][1]).item()) / (n2[0] * n2[1]).sqrt().item()
        out[name] = {"self": e_self, "cross": e_cross}
    return out


def check_entries(model, x, parts, rng, n=8):
    """Could fail: single table entries against token gradients formed in full (measure_tokens),
    for n positions of chunk 0 against n of chunk 1. Worst |difference| over the largest |entry|."""
    pa, pb = (np.sort(rng.choice(T, n, replace=False)) for _ in range(2))
    ga = f64(per_token_grads(model, x[0], torch.as_tensor(pa, device=x.device)))
    gb = f64(per_token_grads(model, x[1], torch.as_tensor(pb, device=x.device)))
    ne = (VOCAB + CTX) * D                      # wte.weight and wpe.weight lead named_parameters()
    tabs = table(parts[0], parts[1])
    out = {}
    for gi, (name, sl) in enumerate(zip(GROUPS, (slice(0, ne), slice(ne, None)))):
        brute = (ga[:, sl] @ gb[:, sl].T).cpu().numpy()
        mine = tabs[gi].cpu().numpy()[np.ix_(pa, pb)]
        out[name] = float(np.abs(brute - mine).max() / np.abs(brute).max())
    return out


def summarize(z, n_boot=1000, seed=2):
    kind, grp = z["kind"], z["group"]
    n_g = int(grp.max()) + 1
    tcls_of = np.arange(N_CELL) // (2 * N_P * N_P)
    icls_of = np.arange(N_CELL) // (N_P * N_P) % 2
    pa_of, pb_of = np.arange(N_CELL) // N_P % N_P, np.arange(N_CELL) % N_P
    # per-group totals, so a bootstrap over groups is a reweighting
    ntab = np.zeros((n_g, 2))
    C = np.zeros((n_g, 2, N_CELL))
    S = np.zeros((n_g, 2, 2, N_CELL))
    P = np.zeros((n_g, 2, 2, N_T))
    PE = np.zeros((n_g, 2, 2, N_T))        # what a shuffle gives in expectation: class count / T² × table sum
    cnt_t = np.stack([z["cnt"][:, tcls_of == t].sum(1) for t in range(N_T)], axis=1) / T ** 2
    pexp = z["sums"].sum(2)[:, :, None] * cnt_t[:, None, :]
    for k in (SIB, STR):
        m = kind == k
        np.add.at(ntab[:, k], grp[m], 1)
        np.add.at(C[:, k], grp[m], z["cnt"][m])
        np.add.at(S[:, k], grp[m], z["sums"][m])
        np.add.at(P[:, k], grp[m], z["perm"][m])
        np.add.at(PE[:, k], grp[m], pexp[m])
    nself = np.bincount(z["self_group"], minlength=n_g).astype(float)
    SELF = np.zeros((n_g, 2))
    DIAG = np.zeros((n_g, 2))
    np.add.at(SELF, z["self_group"], z["self_tot"])
    np.add.at(DIAG, z["self_group"], z["self_diag"])

    def est(w, full=False):
        n = (w[:, None] * ntab).sum(0)
        cnt = (w[:, None, None] * C).sum(0) / n[:, None]                       # [kind, cell]
        s = (w[:, None, None, None] * S).sum(0) / n[:, None, None]             # [kind, group, cell]
        Dk = s[SIB] - s[STR]                                                   # [group, cell]
        Dall = Dk.sum(0)
        tot = Dall.sum()
        ns = (w * nself).sum()
        M2 = (w[:, None] * SELF).sum() / ns / T ** 2
        G = s[STR].sum() / T ** 2
        same = tcls_of >= 1
        tok_var = (w[:, None] * DIAG).sum() / ns / T - G
        r = {"V": Dall[same].sum() / tot, "rho_doc": tot / T ** 2 / (M2 - G),
             "V_input": Dall[icls_of == 1].sum() / tot,
             "V_embed": Dk[0][same].sum() / Dk[0].sum(), "V_blocks": Dk[1][same].sum() / Dk[1].sum(),
             "embed_share": Dk[0].sum() / tot, "r_prime": tot / T ** 2 / tok_var}
        # K: of the same-token part in the three bands with enough stranger pairs, the share that is
        # "more such pairs" (count term) and not "each such pair agrees more"
        num = den = 0.0
        for t in (1, 2, 3):
            sel = tcls_of == t
            n_str = cnt[STR][sel].sum()
            num += (cnt[SIB][sel].sum() - n_str) * s[STR][:, sel].sum() / max(n_str, 1e-300)
            den += Dall[sel].sum()
        r["K"] = num / den
        if not full:
            return r
        by_t = []
        for t in range(N_T):
            sel = tcls_of == t
            n_sib, n_str = cnt[SIB][sel].sum(), cnt[STR][sel].sum()
            m_sib, m_str = s[SIB][:, sel].sum() / n_sib, s[STR][:, sel].sum() / max(n_str, 1e-300)
            by_t.append({"share": Dall[sel].sum() / tot, "pairs_sib": n_sib, "pairs_str": n_str,
                         "count_term": (n_sib - n_str) * m_str / tot, "agree_term": n_sib * (m_sib - m_str) / tot})
        pos = np.zeros((N_P, N_P))
        np.add.at(pos, (pa_of, pb_of), Dall)
        pos = (pos + pos.T) / 2 / tot
        pshare = np.zeros((N_P, N_P))
        np.add.at(pshare, (pa_of, pb_of), cnt[SIB])
        perm = (w[:, None, None, None] * P).sum(0) / n[:, None, None]          # [kind, group, tcls]
        dperm = (perm[SIB] - perm[STR]).sum(0)
        pe = (w[:, None, None, None] * PE).sum(0) / n[:, None, None]
        dpe = (pe[SIB] - pe[STR]).sum(0)
        f_sib, f_str = cnt[SIB][same].sum() / T ** 2, cnt[STR][same].sum() / T ** 2
        m_all_sib, m_all_str = s[SIB].sum() / T ** 2, s[STR].sum() / T ** 2
        naive = (s[STR].sum(0)[same] - cnt[STR][same] * m_all_str).sum() / tot
        r.update({"by_target_class": by_t, "position_share": pos.tolist(),
                  "position_pair_share": ((pshare + pshare.T) / 2 / T ** 2).tolist(),
                  "same_token_pair_share": {"siblings": f_sib, "strangers": f_str},
                  "V_shuffled": dperm[1:].sum() / dperm.sum(),
                  "V_shuffled_expected": dpe[1:].sum() / dpe.sum(),
                  "V_no_identity": (f_sib * m_all_sib - f_str * m_all_str) / (m_all_sib - m_all_str),
                  "naive_same_token_share_on_strangers": naive,
                  "M2": M2, "G": G, "token_sigma2": tok_var, "D_total": tot})
        return r

    w1 = np.ones(n_g)
    out = est(w1, full=True)
    rng = np.random.default_rng(seed)
    boots = [est(np.bincount(rng.integers(0, n_g, n_g), minlength=n_g).astype(float)) for _ in range(n_boot)]
    out["se_boot"] = {k: float(np.std([b[k] for b in boots], ddof=1)) for k in boots[0]}
    # null: strangers of odd groups scored as siblings against strangers of even groups
    even = (np.arange(n_g) % 2 == 0).astype(float)
    if n_g >= 2 and ntab[:, STR].min() > 0:
        s_e = (even[:, None] * S[:, STR].sum(1)).sum(0) / (even * ntab[:, STR]).sum()
        s_o = ((1 - even)[:, None] * S[:, STR].sum(1)).sum(0) / ((1 - even) * ntab[:, STR]).sum()
        dn = (s_o - s_e) / out["D_total"]
        out["null"] = {"total": float(dn.sum()), "same_token": float(dn[tcls_of >= 1].sum()),
                       "by_target_class": [float(dn[tcls_of == t].sum()) for t in range(N_T)]}
    out["groups"], out["tables"] = n_g, {"siblings": int((kind == SIB).sum()), "strangers": int((kind == STR).sum())}
    return json.loads(json.dumps(out, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", type=int, default=80)
    ap.add_argument("--arts", type=int, default=2, help="articles per group")
    ap.add_argument("--chunks", type=int, default=4, help="chunks per article")
    ap.add_argument("--vmap-chunk", type=int, default=127)
    ap.add_argument("--check-groups", type=int, default=2)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--meas-seed", type=int, default=1)
    ap.add_argument("--math-sdpa", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    cfg = ap.parse_args()
    if cfg.smoke:
        cfg.groups, cfg.chunks, cfg.check_groups, cfg.n_boot = 4, 2, 1, 50
    if cfg.math_sdpa:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        math_kernel = sdpa_kernel(SDPBackend.MATH)  # held: a dropped context manager restores the flags at once
        math_kernel.__enter__()

    dev = device()
    data = Data(0)
    model = GPT().to(dev)
    model.load_state_dict(torch.load(cfg.ckpt, map_location=dev))
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([cfg.meas_seed, 14])
    arts = rng.choice(data.pools["heldout"], cfg.groups * cfg.arts, replace=False)
    ddev = "cpu" if dev == "mps" else dev
    band = torch.from_numpy(freq_band(data)).to(ddev)
    pband = torch.from_numpy(np.searchsorted(POS_EDGES, np.arange(T), side="right")).to(ddev)
    diag = torch.arange(T, device=ddev)

    rec = {k: [] for k in ("kind", "group", "cnt", "sums", "perm", "self_group", "self_tot", "self_diag", "rows")}
    checks, t0 = [], time.time()

    def flush(done):
        z = {k: np.array(v) for k, v in rec.items()}
        np.savez_compressed(out / "tables.npz", **z)
        res = summarize(z, cfg.n_boot)
        res.update({"ckpt": cfg.ckpt, "config": vars(cfg), "device": dev, "checks": checks,
                    "groups_done": done, "seconds": time.time() - t0,
                    "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else None})
        (out / "result.json").write_text(json.dumps(res, indent=2))
        return res

    for gi in range(cfg.groups):
        ga = arts[gi * cfg.arts:(gi + 1) * cfg.arts]
        rows = np.concatenate([rng.choice(data.by_article[a], cfg.chunks, replace=False) for a in ga])
        art = np.repeat(ga, cfg.chunks)
        x = data.tensor(rows, dev)
        parts = [chunk_parts(model, x[c], cfg.vmap_chunk) for c in range(len(rows))]
        self_tabs = []
        for c, p in enumerate(parts):
            tabs = table(p, p)
            self_tabs.append(tabs)
            rec["self_group"].append(gi)
            rec["self_tot"].append([t.sum().item() for t in tabs])
            rec["self_diag"].append([t[diag, diag].sum().item() for t in tabs])
            rec["rows"].append(rows[c])
        if gi < cfg.check_groups:
            checks.append({"group": gi, "chunks": check_chunks(model, x, parts, self_tabs),
                           "entries": check_entries(model, x, parts, rng)})
            print(json.dumps({"check": checks[-1]}), flush=True)
            worst = max(list(checks[-1]["entries"].values())
                        + [v for g in checks[-1]["chunks"].values() for v in g.values()])
            assert worst < 1e-4, f"exactness check failed: {worst}"   # gated in the run, not only in the smoke
        del self_tabs
        for a in range(len(rows)):
            for b in range(a + 1, len(rows)):
                tabs = table(parts[a], parts[b])
                tcls, cell = cell_index(parts[a], parts[b], band, pband)
                cell, tcls = cell.reshape(-1).cpu().numpy(), tcls.reshape(-1).cpu().numpy()
                flat = [t.reshape(-1).cpu().numpy() for t in tabs]
                shuf = tcls[rng.permutation(T * T)]
                rec["kind"].append(SIB if art[a] == art[b] else STR)
                rec["group"].append(gi)
                rec["cnt"].append(np.bincount(cell, minlength=N_CELL))
                rec["sums"].append([np.bincount(cell, weights=f, minlength=N_CELL) for f in flat])
                rec["perm"].append([np.bincount(shuf, weights=f, minlength=N_T) for f in flat])
        del parts
        if (gi + 1) % 10 == 0 or gi + 1 == cfg.groups:
            r = flush(gi + 1)
            print(json.dumps({"groups_done": gi + 1, "V": round(r["V"], 4), "rho_doc": round(r["rho_doc"], 4),
                              "seconds": round(r["seconds"])}), flush=True)
    r = flush(cfg.groups)
    print(json.dumps({"ckpt": Path(cfg.ckpt).name, "device": dev, "V": round(r["V"], 4),
                      "se_V": round(r["se_boot"]["V"], 4), "rho_doc": round(r["rho_doc"], 4),
                      "V_shuffled": round(r["V_shuffled"], 4), "V_no_identity": round(r["V_no_identity"], 4),
                      "null_same": round(r.get("null", {}).get("same_token", float("nan")), 4),
                      "seconds": round(r["seconds"])}), flush=True)
    print("MB-PAIRS-DONE", flush=True)


if __name__ == "__main__":
    main()
