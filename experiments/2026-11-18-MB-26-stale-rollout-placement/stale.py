"""MB-26: the design effect of a GRPO group once its rollouts are stale.

    python stale.py --rollouts ROLL.jsonl.gz --mb21 MB21_RUN --out OUT     the job (athena)
    python stale.py --selftest                                             synthetic and tiny-model checks, CPU, seconds

MB-21's rollouts (sampled from the policy at θ0) are held fixed. The model is moved under them by a GRPO inner
loop on the train half of the prompts (TRL's default loss: token-level clipped surrogate, group-standardised
advantage, no KL term, AdamW from a fresh state), and at chosen steps t the per-rollout gradients of the held
half (never trained on: `stale`) and, at the last step, of the train half (trained on once: `reused`) are
count-sketched with MB-21's sketch.

Three gradients per rollout, each the gradient of mean_t w_t·log π_θt(y_t), with the weights w_t held constant:
  raw    w_t = 1                                   the score at θt; A·g is the update of a trainer that drops the ratio
  clip   w_t = r_t·[the clip leaves the token in]  the gradient of TRL's and verl's min(r·A, clamp(r, 1−ε, 1+ε)·A):
         for A > 0 a token is in while r_t ≤ 1+ε, for A < 0 while r_t ≥ 1−ε
  is     w_t = min(r_t, CAP)                       CISPO's form, a capped stop-gradient ratio on the log-probability
r_t = π_θt(y_t)/π_θ0(y_t) per token, from two float32 forward passes of this job (never from stored values).
The advantage and the token-sum factor (× length) are applied afterwards, as in MB-21's analyze.py.

Nothing here prints ρ or DEFF for real groups at t > 0: predictions are recorded before score26.py runs on the
laptop. What is written per reading: block statistics (W, Q, K of analyze.block_stats) for every gradient,
weighting and row set (real groups, shuffled groups, copies), per-rollout drift, and the Gram matrices (kept on
athena, not pulled). At t = 0 the reading is checked against MB-21's stored sketches and its DEFF is printed.
"""
import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-10-24-MB-21-rollout-placement"))
import analyze as an  # noqa: E402

KINDS = ("raw", "clip", "is")
WEIGHTS = ("g", "u_std", "u_mean", "u_std_tok", "u_mean_tok")
EPS, CAP = 0.2, 5.0            # TRL's default clip range (epsilon 0.2 both sides); the cap on CISPO's ratio
BLOCK = 8                      # mixed groups per bootstrap block


# ---------------------------------------------------------------- statistics from a Gram matrix
def factor(K):
    """X with X·Xᵀ = K, so analyze.block_stats can be reused unchanged on inner products alone."""
    lam, V = np.linalg.eigh((K + K.T) / 2)
    return V * np.sqrt(np.clip(lam, 0, None))


def stats_from_gram(K, rewards, lengths, seed=1):
    """Block statistics for every weighting and row set. K: [P·G, P·G] in prompt-major order."""
    P, G = rewards.shape
    X = factor(K)
    rows = np.arange(P * G).reshape(P, G)
    sh_rows = an.shuffled_rows(P, G, np.random.default_rng(seed))
    cp_rows = np.repeat(rows[:, :1], G, 1)
    out = {}
    for w in WEIGHTS:
        wt = an.weights(rewards, w, lengths)
        flat = wt.reshape(-1)
        for name, r, ww in (("real", rows, wt), ("shuf", sh_rows, flat[sh_rows]), ("copy", cp_rows, flat[cp_rows])):
            st = an.block_stats([X], r, ww, BLOCK)
            for k in ("W", "Q", "K"):
                out[f"{w}.{name}.{k}"] = st[k]
    return out


def st_of(z, key, G):
    W = z[f"{key}.W"]
    return {"G": G, "n": np.full(len(W), BLOCK), "W": W, "Q": z[f"{key}.Q"], "K": z[f"{key}.K"]}


def boot_se(st, n_boot, seed):
    """Bootstrap se of rho over blocks; a draw of one block repeated has no cross-block pair and is redrawn."""
    rng, nb, out = np.random.default_rng(seed), len(st["n"]), []
    while len(out) < n_boot:
        pick = rng.integers(0, nb, nb)
        if len(set(pick.tolist())) > 1:
            out.append(an.rho_of(st, pick)["rho"])
    return float(np.std(out, ddof=1))


def controls(z, G, n_boot=300, sigmas=3):
    """Shuffled groups must read 0 for every advantage weighting, copies must read 1. Returns (ok, detail)."""
    det, ok = {}, True
    for w in WEIGHTS:
        cp = an.rho_of(st_of(z, f"{w}.copy", G))["rho"]
        ok &= abs(cp - 1) < 1e-6
        if w != "g":                                         # raw gradients of drifted rollouts share the pull-back
            st = st_of(z, f"{w}.shuf", G)
            rho, se = an.rho_of(st)["rho"], boot_se(st, n_boot, 1)
            det[w] = [round(rho, 5), round(se, 5)]
            ok &= abs(rho) < sigmas * se
    return bool(ok), det


# ---------------------------------------------------------------- model passes
def tok_weights(lr_tok, a_sign):
    """Per-token weights of the three gradients from the per-token log-ratio (a tensor) and the advantage's sign."""
    r = torch.exp(lr_tok)
    inside = (r <= 1 + EPS) if a_sign > 0 else (r >= 1 - EPS)
    return {"raw": torch.ones_like(r), "clip": r * inside, "is": torch.clamp(r, max=CAP)}, float((~inside).float().mean())


def hidden(model, prompt_ids, ids, dev, amp):
    x = torch.tensor([prompt_ids + ids], device=dev)
    with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp and dev == "cuda"):
        h = model.model(input_ids=x).last_hidden_state[0, len(prompt_ids) - 1:-1]
        logits = model.lm_head(h).float()
    return torch.log_softmax(logits, -1).gather(1, torch.tensor(ids, device=dev)[:, None])[:, 0]


@torch.no_grad()
def logp32(model, prompt_ids, ids, dev):
    """Per-token log-probabilities in float32, no autocast: the ratio's two sides come from this one function."""
    return hidden(model, prompt_ids, ids, dev, amp=False).double().cpu()


def grads_of(model, prompt_ids, ids, dev, ws, amp):
    """One forward pass, then one backward per weight vector. Yields (kind, grads, mean log-prob).
    amp=True is MB-21's bf16 pass, used only for the step-0 check against its sketches. Every other gradient is
    float32: bf16 rounds weights to about 3 digits, so it cannot see a parameter change of 1e-6 and would evaluate
    the gradient at a rounded model that is not the one whose drift is measured (hostile review, 2026-11-19)."""
    lp = hidden(model, prompt_ids, ids, dev, amp=amp)
    names = list(ws)
    for i, k in enumerate(names):
        model.zero_grad(set_to_none=True)
        (ws[k].to(lp) * lp).mean().backward(retain_graph=i < len(names) - 1)
        yield k, [p.grad for p in model.parameters() if p.requires_grad], float(lp.mean())


def gram(mm, dev, chunk=16384):
    n, d = mm.shape
    K = torch.zeros(n, n, dtype=torch.float64, device=dev)
    for s in range(0, d, chunk):
        x = torch.from_numpy(np.ascontiguousarray(mm[:, s:s + chunk])).to(dev, torch.float64)
        K += x @ x.T
    return K.cpu().numpy()


def reading(model, sk, groups, lp0, kinds, dev, scratch, tag, amp=False):
    """Sketch every rollout of `groups` (mixed, with their advantages) at the model's current weights.
    Returns ({kind: {part: Gram}}, drift dict, per-rollout bf16 mean log-prob)."""
    G = len(groups[0]["rollouts"])
    n = len(groups) * G
    scratch.mkdir(parents=True, exist_ok=True)
    mm = {(k, p): np.lib.format.open_memmap(scratch / f"{tag}_{k}_{p}.npy", mode="w+", dtype=np.float32, shape=(n, sk.d))
          for k in kinds for p in sk.parts}
    drift = {k: np.zeros(n) for k in ("kl", "len", "ratio_mean", "clipped", "adv")}
    lps = np.zeros(n)
    row, t0 = 0, time.time()
    for gi, g in enumerate(groups):
        for j, r in enumerate(g["rollouts"]):
            lr_tok = logp32(model, g["prompt_ids"], r["ids"], dev) - lp0[(g["i"], j)]
            ws, clipped = tok_weights(lr_tok.float(), np.sign(g["adv"][j]))
            drift["kl"][row], drift["len"][row] = -float(lr_tok.sum()), len(r["ids"])
            drift["ratio_mean"][row], drift["clipped"][row] = float(torch.exp(lr_tok).mean()), clipped
            drift["adv"][row] = g["adv"][j]
            for k, grads, lp in grads_of(model, g["prompt_ids"], r["ids"], dev, {k: ws[k] for k in kinds}, amp):
                s = sk(grads)
                for p in sk.parts:
                    mm[(k, p)][row] = s[p].cpu().numpy()
                lps[row] = lp
            row += 1
        if (gi + 1) % 20 == 0:
            print(json.dumps({"stage": "sketch", "tag": tag, "groups": gi + 1, "of": len(groups), "seconds": round(time.time() - t0)}), flush=True)
    model.zero_grad(set_to_none=True)
    grams = {k: {p: gram(mm[(k, p)], dev) for p in sk.parts} for k in kinds}
    return grams, drift, lps, mm


def save_reading(path, grams, drift, rewards, lengths, extra):
    """Block statistics on all parameters per gradient kind (pulled), and the Grams per part (kept on athena)."""
    z = {}
    for k, by_part in grams.items():
        for key, v in stats_from_gram(sum(by_part.values()), rewards, lengths).items():
            z[f"{k}.{key}"] = v
        gd = path.parent.parent / "gram"                    # kept on athena for later questions; not in OUTPUTS
        gd.mkdir(exist_ok=True)
        np.savez(gd / f"{path.stem}_{k}.npz", **{p: v.astype(np.float32) for p, v in by_part.items()})
    z.update({f"drift.{k}": v for k, v in drift.items()})
    tmp = path.with_name(path.stem + ".part.npz")           # a kill mid-write must not leave a file that counts as done
    np.savez(tmp, rewards=rewards, lengths=lengths, **z, **extra)
    tmp.rename(path)
    return z


def train_step(model, opt, batch, lp0, dev):
    """One optimizer step on whole groups with TRL's default loss (`dapo`: the token sum of −min(r·A, clamp(r)·A)
    over the batch, divided by the batch's token count), gradient clipped to norm 1 as TrainingArguments does."""
    ntok = sum(len(r["ids"]) for g in batch for r in g["rollouts"])
    model.zero_grad(set_to_none=True)
    clipped, used = 0.0, 0
    for g in batch:
        for j, r in enumerate(g["rollouts"]):
            a = g["adv"][j]
            if a == 0:
                continue                                     # a group with one reward: zero advantage, zero gradient
            lr_tok = logp32(model, g["prompt_ids"], r["ids"], dev) - lp0[(g["i"], j)]
            ws, c = tok_weights(lr_tok.float(), np.sign(a))
            lp = hidden(model, g["prompt_ids"], r["ids"], dev, amp=False)
            (-(a * ws["clip"].to(lp) * lp).sum() / ntok).backward()
            clipped += c
            used += 1
    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    opt.step()
    model.zero_grad(set_to_none=True)
    return {"grad_norm": gn, "clipped": clipped / max(used, 1), "rollouts": used}


# ---------------------------------------------------------------- the job
def load_groups(path, limit):
    with gzip.open(path, "rt") as f:
        groups = [json.loads(line) for line in f]
    groups = groups[:limit] if limit else groups
    for g in groups:
        r = np.array([x["r"] for x in g["rollouts"]])
        g["mixed"] = bool(0 < r.sum() < len(r))
        g["adv"] = an.advantages(r, "u_std").tolist() if g["mixed"] else [0.0] * len(r)
    return groups


def arrays(groups):
    return (np.array([[x["r"] for x in g["rollouts"]] for g in groups], float),
            np.array([[len(x["ids"]) for x in g["rollouts"]] for g in groups], float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--rollouts")
    ap.add_argument("--mb21", help="MB-21's run folder on athena: meta.json and sketch_<part>.npy at θ0")
    ap.add_argument("--out")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--limit", type=int, default=0, help="first N prompts only (smoke)")
    ap.add_argument("--per-step", type=int, default=16, help="prompts per optimizer step")
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--plan", default="1e-6:1,2,3,4,8,16;1e-5:1,4,16", help="lr:snapshot steps;...")
    ap.add_argument("--seeds", default="0,1,2", help="step-order seeds; the split is fixed")
    ap.add_argument("--dsketch", type=int, default=2 ** 18)
    cfg = ap.parse_args()
    if cfg.selftest:
        return selftest()
    from probe import Sketch
    from transformers import AutoModelForCausalLM
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(cfg.out)
    (out / "t").mkdir(parents=True, exist_ok=True)
    groups = load_groups(cfg.rollouts, cfg.limit)
    G = len(groups[0]["rollouts"])
    perm = np.random.default_rng(0).permutation(len(groups))            # the split: fixed for every seed
    half = len(groups) // 2
    train, held = [groups[i] for i in perm[:half]], [groups[i] for i in perm[half:]]
    assert cfg.steps * cfg.per_step <= len(train), "each train group is used at most once"
    arms = {"stale": [g for g in held if g["mixed"]], "reused": [g for g in train[:cfg.steps * cfg.per_step] if g["mixed"]]}
    for a in arms:
        arms[a] = arms[a][: len(arms[a]) // BLOCK * BLOCK]
    print(json.dumps({"MB26": "split", "prompts": len(groups), "train": len(train), "held": len(held),
                      "mixed": {a: len(v) for a, v in arms.items()}}), flush=True)

    model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=torch.float32, device_map=dev)
    model.eval()
    theta0 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    sk = Sketch(model.named_parameters(), cfg.dsketch, 1, dev)          # MB-21's sketch: seed 0 + 1, same parts
    scratch = out / "scratch"

    t0 = time.time()
    lp0 = {(g["i"], j): logp32(model, g["prompt_ids"], r["ids"], dev) for g in groups for j, r in enumerate(g["rollouts"])}
    print(json.dumps({"MB26": "logp0", "rollouts": len(lp0), "seconds": round(time.time() - t0)}), flush=True)

    # t = 0: the held half at θ0, against MB-21's stored sketches and log-probabilities.
    done0 = out / "t" / "stale_t0.npz"
    if not done0.exists():
        rew, lens = arrays(arms["stale"])
        # (a) MB-21's own pass (bf16) on the held groups, rollout by rollout against its stored sketches
        grams_b, _, lps, mm = reading(model, sk, arms["stale"], lp0, ("raw",), dev, scratch, "t0b", amp=True)
        meta21 = json.loads((Path(cfg.mb21) / "meta.json").read_text())
        pos = {i: k for k, i in enumerate(meta21["mixed_index"])}
        rows21 = np.array([pos[g["i"]] * G + j for g in arms["stale"] for j in range(G)])
        cos, K21 = [], 0
        for p in sk.parts:
            old = np.load(Path(cfg.mb21) / f"sketch_{p}.npy", mmap_mode="r")
            assert old.shape[1] == cfg.dsketch, (old.shape, cfg.dsketch)
            o = np.lib.format.open_memmap(scratch / f"t0old_{p}.npy", mode="w+", dtype=np.float32, shape=(len(rows21), cfg.dsketch))
            for a, r in enumerate(rows21):
                o[a] = old[r]
            new = mm[("raw", p)]
            dot = np.array([float(np.dot(o[a].astype(np.float64), new[a].astype(np.float64))) for a in range(len(rows21))])
            K_old = gram(o, dev)
            cos.append(dot / np.sqrt(np.diag(K_old) * np.diag(grams_b["raw"][p])))
            K21 = K21 + K_old
            del o, new
        cos = np.min(np.stack(cos), 0)
        lp_err = np.abs(lps - np.array(meta21["mean_logprob"])[rows21])
        zb = stats_from_gram(sum(grams_b["raw"].values()), rew, lens)
        bf_deff = an.rho_of(st_of(zb, "u_std.real", G))["deff"]
        old_deff = an.rho_of(st_of(stats_from_gram(K21, rew, lens), "u_std.real", G))["deff"]
        del K21, zb
        # (b) the same groups in float32: step 0 of the series every later reading belongs to
        grams, drift, _, mm32 = reading(model, sk, arms["stale"], lp0, ("raw",), dev, scratch, "t0", amp=False)
        cos32 = np.min(np.stack([[float(np.dot(mm[("raw", p)][a].astype(np.float64), mm32[("raw", p)][a].astype(np.float64)))
                                  / np.sqrt(grams_b["raw"][p][a, a] * grams["raw"][p][a, a]) for a in range(len(rows21))] for p in sk.parts]), 0)
        z = save_reading(done0, grams, drift, rew, lens, {"t": 0})
        new_deff = an.rho_of(st_of(z, "raw.u_std.real", G))["deff"]
        ok, det = controls({k[4:]: v for k, v in z.items() if k.startswith("raw.")}, G, sigmas=4)
        pre = {"cos_min": float(cos.min()), "cos_median": float(np.median(cos)), "logprob_max_err": float(lp_err.max()),
               "deff_bf16": bf_deff, "deff_mb21_same_groups": old_deff, "deff_float32": new_deff,
               "cos_bf16_float32_min": float(cos32.min()), "cos_bf16_float32_median": float(np.median(cos32)),
               "controls": ok, "shuffled": det}
        # float32 against bf16 is reported, not gated: it is a property of bf16, not of this job's bookkeeping
        pre["passed"] = bool(pre["cos_min"] > 0.99 and pre["logprob_max_err"] < 0.01 and abs(bf_deff - old_deff) < 0.002 and ok)
        (out / "t" / "t0_check.json").write_text(json.dumps(pre, indent=2))
        print(json.dumps({"MB26-T0": pre}), flush=True)
        if not pre["passed"]:
            done0.unlink()
            sys.exit("MB26-T0-FAIL: the saved rollouts do not reproduce MB-21 at step 0")
        del grams, grams_b, mm, mm32
        for f in scratch.glob("t0*.npy"):
            f.unlink()

    for spec in cfg.plan.split(";"):
        lr_s, snaps = spec.split(":")
        snaps = [int(x) for x in snaps.split(",")]
        for seed in [int(s) for s in cfg.seeds.split(",")]:
            tag = f"lr{lr_s}_s{seed}"
            fin = out / "t" / f"{tag}.json"
            if fin.exists():
                print(f"MB26 {tag} already done", flush=True)
                continue
            model.load_state_dict({k: v.to(dev) for k, v in theta0.items()})
            opt = torch.optim.AdamW(model.parameters(), lr=float(lr_s), betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
            order = np.random.default_rng(1000 + seed).permutation(cfg.steps * cfg.per_step)
            log = []
            resumed = sorted(f.name for f in (out / "t").glob(f"{tag}_*_t*.npz"))    # readings from an earlier, killed pass:
            # their trajectory is replayed here and GPU arithmetic may not repeat bit for bit, so they are named
            for t in range(1, max(snaps) + 1):
                batch = [train[i] for i in order[(t - 1) * cfg.per_step: t * cfg.per_step]]
                log.append({"t": t, **train_step(model, opt, batch, lp0, dev)})
                print(json.dumps({"MB26": tag, **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in log[-1].items()}}), flush=True)
                todo = [("stale", t)] if t in snaps else []
                todo += [("reused", t)] if t == max(snaps) else []
                for arm, tt in todo:
                    if (out / "t" / f"{tag}_{arm}_t{tt}.npz").exists():   # a resumed trajectory replays its steps only
                        continue
                    rew, lens = arrays(arms[arm])
                    grams, drift, _, _ = reading(model, sk, arms[arm], lp0, KINDS, dev, scratch, f"{tag}_{arm}{tt}")
                    z = save_reading(out / "t" / f"{tag}_{arm}_t{tt}.npz", grams, drift, rew, lens, {"t": tt, "lr": float(lr_s), "seed": seed})
                    ctl = {k: controls({kk[len(k) + 1:]: v for kk, v in z.items() if kk.startswith(k + ".")}, G) for k in KINDS}
                    # drift, the ratio check and the controls only: no ρ or DEFF of real groups is printed here
                    rm = drift["ratio_mean"]
                    rec = {"MB26-READ": tag, "arm": arm, "t": tt, "lr": float(lr_s), "seed": seed, "groups": len(arms[arm]),
                           "kl_per_rollout": round(float(drift["kl"].mean()), 5),
                           "kl_per_token": round(float(drift["kl"].sum() / drift["len"].sum()), 7),
                           "ratio_mean": round(float(rm.mean()), 5), "ratio_se": round(float(rm.std(ddof=1) / np.sqrt(len(rm))), 5),
                           "clipped": round(float(drift["clipped"].mean()), 6),
                           "controls_ok": {k: v[0] for k, v in ctl.items()}, "shuffled": {k: v[1] for k, v in ctl.items()}}
                    print(json.dumps(rec), flush=True)
                    mpath = out / "t" / "metrics.json"       # drift and controls per reading, rewritten as each one lands
                    prev = json.loads(mpath.read_text()) if mpath.exists() else []
                    mpath.write_text(json.dumps(prev + [rec], indent=1))
                    for f in scratch.glob(f"{tag}_*.npy"):
                        f.unlink()
            fin.write_text(json.dumps({"tag": tag, "lr": float(lr_s), "seed": seed, "snaps": snaps, "steps": log, "readings_from_an_earlier_pass": resumed}, indent=1))
    print("MB26-STALE-DONE", flush=True)


# ---------------------------------------------------------------- selftests
def selftest():
    rng = np.random.default_rng(0)
    # 1. The Gram route reproduces analyze.read on the vectors themselves.
    P, G, d = 48, 8, 400
    X = rng.normal(0, 1, (P * G, d)) + rng.normal(0, 0.5, (P, 1, d)).repeat(G, 1).reshape(P * G, d)
    r = rng.integers(0, 2, (P, G)).astype(float)
    r[:, 0], r[:, 1] = 0, 1
    L = rng.integers(100, 400, (P, G)).astype(float)
    z = stats_from_gram(X @ X.T, r, L)
    rows = np.arange(P * G).reshape(P, G)
    for w in WEIGHTS:
        a = an.rho_of(st_of(z, f"{w}.real", G))
        b = an.rho_of(an.block_stats([X], rows, an.weights(r, w, L), BLOCK))
        assert abs(a["rho"] - b["rho"]) < 1e-9 and abs(a["M2"] - b["M2"]) < 1e-6 * b["M2"], (w, a, b)
    assert controls(z, G)[0] is True

    # 2. A planted shared direction, part per prompt and part common to every prompt (the pull-back's two parts).
    #    Under zero-sum advantages DEFF_u must read 1 − s with s the UNCENTRED shared share, and must equal the
    #    variance ratio of a whole-group step to a scattered step simulated directly. An estimator that centred
    #    the common part away would read 1 − (per-prompt share) instead, 0.10 higher at these values.
    P, d, mp, mc = 600, 500, 0.2, 0.1
    common = rng.normal(0, np.sqrt(mc / d), d)
    per = rng.normal(0, np.sqrt(mp / d), (P, 1, d))
    Xg = (common + per + rng.normal(0, np.sqrt((1 - mp - mc) / d), (P, G, d))).reshape(P * G, d)
    r = rng.integers(0, 2, (P, G)).astype(float)
    r[:, 0], r[:, 1] = 0, 1
    rows = np.arange(P * G).reshape(P, G)
    A = an.advantages(r, "u_std")
    g = an.rho_of(an.block_stats([Xg], rows, np.ones((P, G)), BLOCK))
    s_unc = g["c"] / g["M2"]
    u = an.with_ci(an.block_stats([Xg], rows, A, BLOCK), 100, 1)
    U = A.reshape(-1, 1) * Xg
    whole = (U.reshape(P, G, d).sum(1) ** 2).sum() / P
    pick = an.shuffled_rows(P, G, np.random.default_rng(5))
    scat = (U[pick].sum(1) ** 2).sum() / len(pick)
    assert abs(s_unc - (mp + mc)) < 0.02, s_unc
    assert abs(u["deff"] - (1 - s_unc)) < 0.02, (u["deff"], 1 - s_unc)
    assert abs(whole / scat - u["deff"]) < 0.03, (whole / scat, u["deff"])
    assert abs(u["deff"] - (1 - mp)) > 0.06, "the common part must count"
    #    Ratio weights that break the zero sum: the shared direction survives in proportion to (Σ wA)².
    wgt = A * np.where(A > 0, 1.0, 0.6)
    bs = an.block_stats([Xg], rows, wgt, BLOCK)
    broken = an.rho_of(bs)["deff"]
    q = (wgt ** 2).sum(1).mean()
    # siblings share mp + mc with weight product E[w_i·w_j]; strangers share mc with the squared mean weight
    c_w = ((wgt.sum(1) ** 2).mean() - q) / (G * (G - 1)) * (mp + mc)
    gx_w = wgt.mean() ** 2 * mc
    want = 1 + (G - 1) * (c_w - gx_w) / (q / G - gx_w)
    assert abs(broken - want) < 0.03 and broken > u["deff"] + 0.02, (broken, want, u["deff"])

    # 3. The constant-weight form has the gradient of TRL's min(r·A, clamp(r)·A), token by token, for both signs.
    torch.manual_seed(0)
    lin = torch.nn.Linear(6, 11)
    x, y = torch.randn(40, 6), torch.randint(0, 11, (40,))
    old = torch.log_softmax(lin(x), -1).gather(1, y[:, None])[:, 0].detach() + torch.randn(40) * 0.25
    for a in (1.3, -0.7):
        lp = torch.log_softmax(lin(x), -1).gather(1, y[:, None])[:, 0]
        c1 = torch.exp(lp - old)
        trl = -torch.min(c1 * a, torch.clamp(c1, 1 - EPS, 1 + EPS) * a).mean()
        g1 = torch.autograd.grad(trl, lin.weight)[0]
        ws, clipped = tok_weights((lp - old).detach(), np.sign(a))
        lp = torch.log_softmax(lin(x), -1).gather(1, y[:, None])[:, 0]
        g2 = torch.autograd.grad(-(a * ws["clip"] * lp).mean(), lin.weight, retain_graph=True)[0]
        assert torch.allclose(g1, g2, atol=1e-6), (a, (g1 - g2).abs().max())
        assert 0.05 < clipped < 0.95, clipped                # the test has both clipped and unclipped tokens
        cis = -(torch.clamp(c1, max=CAP).detach() * a * lp).mean()
        g3 = torch.autograd.grad(-(a * ws["is"] * lp).mean(), lin.weight, retain_graph=True)[0]
        assert torch.allclose(torch.autograd.grad(cis, lin.weight)[0], g3, atol=1e-6)
    print(f"MB26-SELFTEST-OK gram route exact; planted shares {mp} per prompt + {mc} common: uncentred s {s_unc:.3f}, "
          f"DEFF_u {u['deff']:.3f} (1 − s = {1 - s_unc:.3f}), simulated step ratio {whole / scat:.3f}; "
          f"broken zero sum {broken:.3f} against {want:.3f}; clip and capped-ratio gradients match TRL's loss")


if __name__ == "__main__":
    main()
