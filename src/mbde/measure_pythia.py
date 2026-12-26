"""MB-13: same-document gradient correlation on released Pythia checkpoints. No training.

    python -m mbde.measure_pythia --model EleutherAI/pythia-70m --revision step143000 \
        --text ../data/mb13/wiki_new.jsonl --out <dir> --n-docs 512 --meas-seed 301 [--smoke]

Per-example gradients are too large to hold at 1B parameters, so nothing is stored. Each chunk gets
one ordinary backward pass, and three running quantities give ρ exactly (the streaming form of
measure_author_full.stream_pass): Σ‖g‖², ‖Σ_cluster g‖² per cluster, and the grand sum Σg.

    within-cluster pairs   c  = (‖s_k‖² − Σ‖g‖²) / (M(M−1)), averaged over clusters
    cross-cluster pairs    G  = (‖S‖² − Σ_k ‖s_k‖²) / ((KM)² − K·M²)
    ρ = (c − G) / (M² − G),   M² the mean squared gradient norm

Every inner product is kept for two parameter groups, the embedding matrices (input and output,
untied in Pythia) and everything else. Covariances add over disjoint groups, so "all" is their sum.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

M = 8
CHUNK = 128
GROUPS = ("embed", "blocks")


def dot64(a, b):
    """Σ a·b over two lists of float tensors, accumulated in float64."""
    return sum((x.flatten().double() @ y.flatten().double()).item() for x, y in zip(a, b))


def stream_pass(params, loss_of, clusters, group_of):
    """clusters: list of M-lists of examples. loss_of(example) -> scalar loss with a graph.

    Returns per-cluster arrays within[g][k], g2[g][k] and the pass's G[g], for g in GROUPS, plus
    the mean loss. group_of[i] names the group of params[i].
    """
    idx = {g: [i for i, n in enumerate(group_of) if n == g] for g in GROUPS}
    S = [torch.zeros_like(p, dtype=torch.float64) for p in params]
    within, g2s, sk2s = ({g: [] for g in GROUPS} for _ in range(3))
    losses = []
    for cluster in clusters:
        s = [torch.zeros_like(p) for p in params]
        g2 = dict.fromkeys(GROUPS, 0.0)
        for ex in cluster:
            loss = loss_of(ex)
            grads = torch.autograd.grad(loss, params)
            losses.append(loss.item())
            for g in GROUPS:
                gg = [grads[i] for i in idx[g]]
                g2[g] += dot64(gg, gg)
            for a, b in zip(s, grads):
                a += b
        for g in GROUPS:
            sg = [s[i] for i in idx[g]]
            sk2 = dot64(sg, sg)
            within[g].append(sk2 - g2[g])
            g2s[g].append(g2[g])
            sk2s[g].append(sk2)
        for a, b in zip(S, s):
            a += b
    K, m = len(clusters), len(clusters[0])
    G = {}
    for g in GROUPS:
        Sg = [S[i] for i in idx[g]]
        G[g] = (dot64(Sg, Sg) - sum(sk2s[g])) / ((K * m) ** 2 - K * m * m)
    return ({g: np.array(within[g]) for g in GROUPS}, {g: np.array(g2s[g]) for g in GROUPS}, G,
            float(np.mean(losses)))


def rho_from(within, g2s, G, idx, m=M):
    c = within[idx].mean() / (m * (m - 1))
    M2 = g2s[idx].sum() / (len(idx) * m)
    return (c - G) / (M2 - G)


def summarise(within, g2s, G, rng, n_boot, m=M):
    """ρ, bootstrap draws over clusters (G held fixed) and G/σ² for each of embed, blocks, all."""
    parts = {g: (within[g], g2s[g], G[g]) for g in GROUPS}
    parts["all"] = (sum(within.values()), sum(g2s.values()), sum(G.values()))
    n = len(parts["all"][0])
    draws = rng.integers(0, n, (n_boot, n))
    out, boots = {}, {}
    for name, (w, g2, g) in parts.items():
        b = np.array([rho_from(w, g2, g, d, m) for d in draws])
        boots[name] = b
        out[name] = {"rho": float(rho_from(w, g2, g, np.arange(n), m)),
                     "ci95": [float(x) for x in np.percentile(b, [2.5, 97.5])],
                     "se": float(b.std()), "G_over_sigma2": float(g / (g2.sum() / (n * m) - g)),
                     "variance_share": float((g2.sum() / (n * m) - g) /
                                             (parts["all"][1].sum() / (n * m) - parts["all"][2]))}
    return out, boots


def load_docs(path, tok, min_chunks=M):
    """Tokenise each document and cut it into full CHUNK-token pieces. Keep documents with >= min_chunks."""
    docs = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        ids = tok(r["text"], add_special_tokens=False)["input_ids"]
        n = len(ids) // CHUNK
        if n >= min_chunks:
            docs.append(np.asarray(ids[: n * CHUNK], dtype=np.int64).reshape(n, CHUNK))
    return docs


def checksum(model):
    h = hashlib.sha256()
    for p in list(model.parameters())[:8]:
        h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-docs", type=int, default=512)
    ap.add_argument("--n-pseudo", type=int, default=64)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--meas-seed", type=int, required=True)
    # Two runs with the same --pool-seed and different --part use disjoint documents.
    ap.add_argument("--pool-seed", type=int, default=None)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    cfg = ap.parse_args()
    if cfg.smoke:
        cfg.n_docs, cfg.n_pseudo, cfg.n_boot = 6, 2, 50
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(cfg.model, revision=cfg.revision)
    model = AutoModelForCausalLM.from_pretrained(cfg.model, revision=cfg.revision, dtype=torch.float32,
                                                 attn_implementation="eager").to(dev).eval()
    names, params = zip(*[(n, p) for n, p in model.named_parameters() if p.requires_grad])
    # The output matrix is `embed_out` in the weights file and `lm_head` in transformers >= 5.
    group_of = ["embed" if ("embed" in n or n.startswith("lm_head")) else "blocks" for n in names]
    assert model.get_output_embeddings().weight is not model.get_input_embeddings().weight
    assert sum(g == "embed" for g in group_of) == 2, [n for n, g in zip(names, group_of) if g == "embed"]
    n_params = {g: int(sum(p.numel() for p, gg in zip(params, group_of) if gg == g)) for g in GROUPS}

    docs = load_docs(cfg.text, tok)
    rng = np.random.default_rng(cfg.meas_seed)
    assert len(docs) >= cfg.n_docs and len(docs) >= cfg.n_pseudo * M, (len(docs), cfg.n_docs, cfg.n_pseudo)

    def loss_of(chunk):
        x = torch.as_tensor(chunk, device=dev)[None]
        logits = model(input_ids=x).logits[0, :-1]
        return torch.nn.functional.cross_entropy(logits, x[0, 1:])

    t0 = time.time()
    # DOC: n_docs distinct documents, M distinct chunks of each.
    if cfg.pool_seed is None:
        pick = rng.choice(len(docs), cfg.n_docs, replace=False)
    else:
        pick = np.random.default_rng(cfg.pool_seed).permutation(len(docs))[cfg.part * cfg.n_docs:(cfg.part + 1) * cfg.n_docs]
        assert len(pick) == cfg.n_docs, (len(docs), cfg.part, cfg.n_docs)
    doc_clusters = [list(docs[d][rng.choice(len(docs[d]), M, replace=False)]) for d in pick]
    w, g2, G, loss = stream_pass(params, loss_of, doc_clusters, group_of)
    doc, boots = summarise(w, g2, G, rng, cfg.n_boot)
    raw = {"pick": pick, **{f"doc_within_{g}": w[g] for g in GROUPS}, **{f"doc_g2_{g}": g2[g] for g in GROUPS},
           **{f"doc_G_{g}": G[g] for g in GROUPS}}
    t_doc = time.time() - t0
    # Control: groups of M chunks from M different documents, no document used twice in the pass.
    order = rng.permutation(len(docs))[: cfg.n_pseudo * M].reshape(cfg.n_pseudo, M)
    pseudo_clusters = [[docs[d][rng.integers(len(docs[d]))] for d in row] for row in order]
    w, g2, G, _ = stream_pass(params, loss_of, pseudo_clusters, group_of)
    pseudo, _ = summarise(w, g2, G, rng, cfg.n_boot)
    raw.update({"pseudo_docs": order, **{f"pseudo_within_{g}": w[g] for g in GROUPS},
                **{f"pseudo_g2_{g}": g2[g] for g in GROUPS}, **{f"pseudo_G_{g}": G[g] for g in GROUPS}})

    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"model": cfg.model, "revision": cfg.revision, "text": Path(cfg.text).name, "config": vars(cfg),
           "n_params": n_params, "checksum": checksum(model), "eligible_docs": len(docs),
           "chunks_per_doc_median": float(np.median([len(d) for d in docs])), "loss": loss,
           "DOC": doc, "pseudo": pseudo, "seconds_doc": t_doc, "seconds": time.time() - t0}
    (out / "result.json").write_text(json.dumps(res, indent=2))
    np.savez(out / "boot.npz", **boots)
    np.savez(out / "raw.npz", **raw)   # per-document sums, so ρ, G and the SE at other sizes can be recomputed
    print(json.dumps({"ckpt": f"{cfg.model.split('/')[-1]}@{cfg.revision}", "text": Path(cfg.text).stem,
                      "rho_doc": round(doc["all"]["rho"], 4), "ci": [round(x, 4) for x in doc["all"]["ci95"]],
                      "embed": round(doc["embed"]["rho"], 4), "blocks": round(doc["blocks"]["rho"], 4),
                      "pseudo": round(pseudo["all"]["rho"], 4), "loss": round(loss, 3),
                      "checksum": res["checksum"], "seconds": round(res["seconds"])}), flush=True)
    print("MB-MEASURE-DONE", flush=True)


if __name__ == "__main__":
    main()
