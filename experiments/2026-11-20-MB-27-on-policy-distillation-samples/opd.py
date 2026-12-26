"""MB-27: in on-policy distillation, do a prompt's student samples share their gradient?

    python opd.py --rollouts ROLL.jsonl.gz --mb21 MB21_RUN --out OUT     the job (athena)
    python opd.py --selftest                                             synthetic and tiny-model checks, CPU, seconds

MB-21's rollouts (512 GSM8K prompts × 8 samples drawn from Qwen2.5-0.5B-Instruct itself: temperature 1, no top-p,
no top-k) are the student's samples. Nothing is trained. At the student's starting weights, every sample gets three
gradients, each count-sketched with MB-21's sketch. With y_t the sampled token at position t, S the student, T the
teacher, and every weight held constant:

  raw   mean_t ∇log π_S(y_t)                                    MB-21's score: the reference that must read 0
  sf    mean_t [log π_T(y_t) − log π_S(y_t)]·∇log π_S(y_t)      the score-function form (tinker-cookbook's
        train_on_policy.py: advantage = −(sampled − teacher log-probability), per token, no baseline, no discount)
  an    −mean_t ∇KL(π_S(·|y_<t) ‖ π_T(·|y_<t))                  the analytic form, full vocabulary

sf and an have the same sign convention (both are ascent directions on −KL). `mean` is the per-sample token mean;
the token sum (× length) is applied afterwards as a weight, as in MB-21's analyze.py.

Why the two forms are tied (the identity behind check 5). At one position, the expectation of sf's term over the
sampled token is an's term: Σ_v π_S(v)·[log π_T(v) − log π_S(v)]·∇log π_S(v) = −∇KL, because Σ_v π_S(v)·∇log π_S(v)
= 0. Summed over a sample's tokens, both forms therefore have the same expectation μ_p given the prompt. Two
different samples i ≠ j of one prompt are independent draws, so E⟨sf_i, sf_j⟩ = E⟨an_i, an_j⟩ = E⟨sf_i, an_j⟩ = |μ_p|².
The three sibling inner products must agree; a sign error makes the cross one negative, and a form that reads the
wrong student positions makes them differ. It holds for the token sum, not the token mean (1/length depends on the
sample). It holds for ANY teacher that depends only on the prefix, and one teacher pass feeds both forms, so it
does not test the teacher: check 3 does (hostile review, 2026-11-22).

Nothing here prints ρ or DEFF of real groups for sf or an: predictions are sealed first and score27.py reads the
block statistics on the laptop. The raw score's ρ is printed (it is MB-21's known number and a check).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-10-24-MB-21-rollout-placement"))
sys.path.insert(0, str(HERE.parent / "2026-11-18-MB-26-stale-rollout-placement"))
import analyze as an_  # noqa: E402
import stale  # noqa: E402

KINDS = ("raw", "sf", "an")
NORMS = ("mean", "sum")        # each sample's gradient as its token mean, or as its token sum (mean × length)
BLOCK = 8                      # prompts per bootstrap block


# ---------------------------------------------------------------- statistics
def stats_from_gram(K, lengths, seed=1):
    """Block statistics for both normalisations and the three row sets. K: [P·G, P·G], prompt-major, token-mean."""
    P, G = lengths.shape
    X = stale.factor(K)
    rows = np.arange(P * G).reshape(P, G)
    sh_rows = an_.shuffled_rows(P, G, np.random.default_rng(seed))
    cp_rows = np.repeat(rows[:, :1], G, 1)
    out = {}
    for norm in NORMS:
        wt = np.ones((P, G)) if norm == "mean" else lengths.astype(float)
        flat = wt.reshape(-1)
        for name, r, ww in (("real", rows, wt), ("shuf", sh_rows, flat[sh_rows]), ("copy", cp_rows, flat[cp_rows])):
            st = an_.block_stats([X], r, ww, BLOCK)
            for k in ("W", "Q", "K"):
                out[f"{norm}.{name}.{k}"] = st[k]
    return out


def st_of(z, key, G):
    W = z[f"{key}.W"]
    return {"G": G, "n": np.full(len(W), BLOCK), "W": W, "Q": z[f"{key}.Q"], "K": z[f"{key}.K"]}


def controls(z, G, n_boot=300):
    """Shuffled groups: ρ and its bootstrap se per normalisation; copies: ρ. Nothing sums to zero here, so the
    shuffled control has teeth for every gradient, raw included."""
    det = {}
    for norm in NORMS:
        st = st_of(z, f"{norm}.shuf", G)
        det[norm] = {"shuffled": float(an_.rho_of(st)["rho"]), "shuffled_se": stale.boot_se(st, n_boot, 1),
                     "copies": float(an_.rho_of(st_of(z, f"{norm}.copy", G))["rho"])}
    return det


def sibling_products(Kss, Kaa, Ksa, lengths):
    """Per prompt, the mean inner product between two DIFFERENT samples, token-sum weighted: sf·sf, an·an, sf·an.
    Returns z-scores of the paired differences over prompts and of an·an against 0 (the check needs a signal)."""
    P, G = lengths.shape
    L = lengths.reshape(-1).astype(float)
    off = ~np.eye(G, dtype=bool)
    per = {k: np.zeros(P) for k in ("ss", "aa", "sa")}
    for p in range(P):
        i = slice(p * G, (p + 1) * G)
        w = np.outer(L[i], L[i])
        per["ss"][p] = (Kss[i, i] * w)[off].mean()
        per["aa"][p] = (Kaa[i, i] * w)[off].mean()
        per["sa"][p] = (Ksa[i, i] * w)[off].mean()           # row = sf sample, column = an sample, both orders
    z = lambda d: float(d.mean() / (d.std(ddof=1) / np.sqrt(P)))  # noqa: E731
    a = per["aa"].mean()
    return {"z_aa_vs_0": z(per["aa"]), "z_sa_vs_0": z(per["sa"]), "z_ss_vs_0": z(per["ss"]), "z_sa_minus_aa": z(per["sa"] - per["aa"]), "z_ss_minus_aa": z(per["ss"] - per["aa"]),
            "sa_over_aa": float(per["sa"].mean() / a), "ss_over_aa": float(per["ss"].mean() / a)}


def identity_ok(d):
    """Check 5. The signal must be there (an·an over 5 se above 0), the cross product must have the right sign and
    size, and both differences must be within 3 se or within 10% of an·an."""
    near = lambda zz, ratio: abs(zz) < 3 or abs(ratio - 1) < 0.10  # noqa: E731
    return bool(d["z_aa_vs_0"] > 5 and d["z_sa_vs_0"] > 5 and d["sa_over_aa"] > 0.5 and near(d["z_sa_minus_aa"], d["sa_over_aa"])
                and near(d["z_ss_minus_aa"], d["ss_over_aa"]))


# ---------------------------------------------------------------- model passes
def full_logp(model, prompt_ids, ids, dev):
    """Log-probabilities over the whole vocabulary at each of the sample's positions, float32. [len(ids), V]."""
    x = torch.tensor([prompt_ids + ids], device=dev)
    h = model.model(input_ids=x).last_hidden_state[0, len(prompt_ids) - 1:-1]
    return torch.log_softmax(model.lm_head(h).float(), -1)


def three_grads(student, lpT, prompt_ids, ids, dev):
    """One student forward, three backward passes. Yields (kind, grads); returns per-sample scalars via `info`."""
    lpS = full_logp(student, prompt_ids, ids, dev)
    y = torch.tensor(ids, device=dev)[:, None]
    lp_y, lt_y = lpS.gather(1, y)[:, 0], lpT.gather(1, y)[:, 0]
    w = (lt_y - lp_y).detach()
    kl_tok = (lpS.exp() * (lpS - lpT)).sum(-1)               # KL(π_S ‖ π_T) at each position, through the student
    losses = {"raw": lp_y.mean(), "sf": (w * lp_y).mean(), "an": -kl_tok.mean()}
    info = {"lp_s": float(lp_y.detach().mean()), "lp_t": float(lt_y.mean()), "kl_sampled": float(-w.mean()),
            "kl_analytic": float(kl_tok.detach().mean()), "w_sd": float(w.std()) if len(ids) > 1 else 0.0}
    for i, k in enumerate(KINDS):
        student.zero_grad(set_to_none=True)
        losses[k].backward(retain_graph=i < len(KINDS) - 1)
        yield k, [p.grad for p in student.parameters() if p.requires_grad], info


def gram2(a, b, dev, chunk=16384):
    n, d = a.shape
    K = torch.zeros(n, b.shape[0], dtype=torch.float64, device=dev)
    for s in range(0, d, chunk):
        x = torch.from_numpy(np.ascontiguousarray(a[:, s:s + chunk])).to(dev, torch.float64)
        yv = x if b is a else torch.from_numpy(np.ascontiguousarray(b[:, s:s + chunk])).to(dev, torch.float64)
        K += x @ yv.T
    return K.cpu().numpy()


SCAL = ("lp_s", "lp_t", "kl_sampled", "kl_analytic", "w_sd", "lp_t_wrong")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--rollouts")
    ap.add_argument("--mb21", help="MB-21's run folder on athena: meta.json and sketch_<part>.npy")
    ap.add_argument("--out")
    ap.add_argument("--student", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--limit", type=int, default=0, help="first N prompts only (smoke)")
    ap.add_argument("--dsketch", type=int, default=2 ** 18)
    cfg = ap.parse_args()
    if cfg.selftest:
        return selftest()
    from probe import Sketch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(cfg.out)
    (out / "t").mkdir(parents=True, exist_ok=True)
    final = out / "t" / "opd.npz"
    if final.exists():
        print("MB27 already done", flush=True)
        return
    groups = stale.load_groups(cfg.rollouts, cfg.limit)
    groups = groups[: len(groups) // BLOCK * BLOCK]
    P, G = len(groups), len(groups[0]["rollouts"])
    n = P * G
    lengths = np.array([[len(x["ids"]) for x in g["rollouts"]] for g in groups], float)

    ts, tt = AutoTokenizer.from_pretrained(cfg.student), AutoTokenizer.from_pretrained(cfg.teacher)
    assert ts.get_vocab() == tt.get_vocab() and ts.chat_template == tt.chat_template, "student and teacher must share tokens and template"
    student = AutoModelForCausalLM.from_pretrained(cfg.student, dtype=torch.float32, device_map=dev).eval()
    teacher = AutoModelForCausalLM.from_pretrained(cfg.teacher, dtype=torch.float32, device_map=dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    assert student.config.vocab_size == teacher.config.vocab_size
    sk = Sketch(student.named_parameters(), cfg.dsketch, 1, dev)       # MB-21's sketch: same seed, same parts
    scratch = out / "scratch"
    scratch.mkdir(exist_ok=True)
    prog = scratch / "progress.json"
    import hashlib
    sig = {"code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "student": cfg.student, "teacher": cfg.teacher,
           "n": n, "dsketch": cfg.dsketch}                      # rows sketched by other code or settings are not resumed
    old = json.loads(prog.read_text()) if prog.exists() else {}
    start = old.get("groups", 0) if old.get("sig") == sig else 0
    mode = "r+" if start else "w+"
    mm = {(k, p): np.lib.format.open_memmap(scratch / f"{k}_{p}.npy", mode=mode, dtype=np.float32, shape=(n, sk.d))
          for k in KINDS for p in sk.parts}
    scal = np.lib.format.open_memmap(scratch / "scal.npy", mode=mode, dtype=np.float64, shape=(n, len(SCAL)))
    print(json.dumps({"MB27": "start", "prompts": P, "G": G, "resumed_at_group": start, "tokens": int(lengths.sum())}), flush=True)

    t0 = time.time()
    for gi in range(start, P):
        g = groups[gi]
        wrong = groups[(gi + 1) % P]["prompt_ids"]              # another prompt, for the teacher-alignment check
        for j, r in enumerate(g["rollouts"]):
            row = gi * G + j
            with torch.no_grad():
                lpT = full_logp(teacher, g["prompt_ids"], r["ids"], dev)
                lt_wrong = float("nan")
                if j == 0:
                    y = torch.tensor(r["ids"], device=dev)[:, None]
                    lt_wrong = float(full_logp(teacher, wrong, r["ids"], dev).gather(1, y).mean())
            for k, grads, info in three_grads(student, lpT, g["prompt_ids"], r["ids"], dev):
                s = sk(grads)
                for p in sk.parts:
                    mm[(k, p)][row] = s[p].cpu().numpy()
            scal[row] = [info[c] for c in SCAL[:-1]] + [lt_wrong]
            del lpT
        if (gi + 1) % 16 == 0 or gi + 1 == P:
            for m in mm.values():
                m.flush()
            scal.flush()
            prog.write_text(json.dumps({"groups": gi + 1, "sig": sig}))
            print(json.dumps({"stage": "sketch", "groups": gi + 1, "of": P, "seconds": round(time.time() - t0)}), flush=True)
    student.zero_grad(set_to_none=True)
    del teacher

    # Grams per part (kept on athena), summed over parts for the statistics.
    gd = out / "gram"
    gd.mkdir(exist_ok=True)
    K = {}
    for a, b in (("raw", "raw"), ("sf", "sf"), ("an", "an"), ("sf", "an")):
        by_part = {p: gram2(mm[(a, p)], mm[(b, p)], dev) for p in sk.parts}
        np.savez(gd / f"{a}_{b}.npz", **{p: v.astype(np.float32) for p, v in by_part.items()})
        K[(a, b)] = sum(by_part.values())
    z, ctl = {}, {}
    for k in KINDS:
        zk = stats_from_gram(K[(k, k)], lengths)
        ctl[k] = controls(zk, G)
        z.update({f"{k}.{key}": v for key, v in zk.items()})

    # Check 1: the raw score reproduces MB-21 (its sketches were bf16; MB-26 measured float32 against bf16 at a
    # median cosine of 0.9985 and a minimum of 0.980 on these rollouts).
    meta21 = json.loads((Path(cfg.mb21) / "meta.json").read_text())
    pos = {i: k for k, i in enumerate(meta21["mixed_index"])}
    pairs = [(gi * G + j, pos[g["i"]] * G + j) for gi, g in enumerate(groups) if g["i"] in pos for j in range(G)]
    cos = []
    for p in sk.parts:
        old = np.load(Path(cfg.mb21) / f"sketch_{p}.npy", mmap_mode="r")
        assert old.shape[1] == cfg.dsketch
        c = []
        for new_row, old_row in pairs:
            a, b = mm[("raw", p)][new_row].astype(np.float64), old[old_row].astype(np.float64)
            c.append(float(a @ b / np.sqrt((a @ a) * (b @ b))))
        cos.append(c)
    cos = np.min(np.array(cos), 0)
    lp_err = np.abs(scal[[a for a, _ in pairs], 0] - np.array(meta21["mean_logprob"])[[b for _, b in pairs]])
    raw = an_.rho_of(st_of(z, "raw.mean.real", G))
    raw_se = stale.boot_se(st_of(z, "raw.mean.real", G), 300, 1)

    s = np.asarray(scal)
    first = s[::G]
    tok = lengths.reshape(-1)
    kl_s, kl_a = s[:, 2] * tok, s[:, 3] * tok                    # per-sample token sums
    by_prompt = (kl_s - kl_a).reshape(P, G).sum(1)
    check = {
        "prompts": P, "samples": n,
        "1_raw": {"rows_compared": len(pairs), "cos_min": float(cos.min()), "cos_median": float(np.median(cos)),
                  "logprob_max_err": float(lp_err.max()), "rho": float(raw["rho"]), "rho_se": raw_se},
        "2_controls": ctl,
        "3_teacher": {"teacher_logp_per_token": float((s[:, 1] * tok).sum() / tok.sum()),
                      "student_logp_per_token": float((s[:, 0] * tok).sum() / tok.sum()),
                      "first_samples_right_prompt": float(first[:, 1].mean()), "first_samples_wrong_prompt": float(first[:, 5].mean()),
                      "share_right_above_wrong": float((first[:, 1] > first[:, 5]).mean())},
        "4_kl": {"kl_sampled_per_token": float(kl_s.sum() / tok.sum()), "kl_analytic_per_token": float(kl_a.sum() / tok.sum()),
                 "z_difference": float(by_prompt.mean() / (by_prompt.std(ddof=1) / np.sqrt(P))),
                 "weight_sd_per_token": float(s[:, 4].mean())},
        "5_identity": sibling_products(K[("sf", "sf")], K[("an", "an")], K[("sf", "an")], lengths),
    }
    tmp = final.with_name("opd.part.npz")
    np.savez(tmp, lengths=lengths, scal=s, index=np.array([g["i"] for g in groups]), **z)
    (out / "t" / "check.json").write_text(json.dumps(check, indent=1))
    (out / "t" / "metrics.json").write_text(json.dumps({k: check[k] for k in ("prompts", "samples", "1_raw", "3_teacher", "4_kl")}, indent=1))
    tmp.rename(final)
    print(json.dumps({"MB27-CHECK": check}), flush=True)
    for f in scratch.glob("*.npy"):
        f.unlink()
    print("MB27-OPD-DONE", flush=True)


# ---------------------------------------------------------------- selftests
def selftest():
    rng = np.random.default_rng(0)
    # 1. A planted prompt-level share with NO zero-sum weights: part per prompt (0.2), part common to all (0.1).
    #    The centred ρ must read per-prompt / (1 − common) = 0.222 through the Gram route; shuffled 0, copies 1.
    P, G, d, mp, mc = 480, 8, 400, 0.2, 0.1
    X = (rng.normal(0, np.sqrt(mc / d), d) + rng.normal(0, np.sqrt(mp / d), (P, 1, d))
         + rng.normal(0, np.sqrt((1 - mp - mc) / d), (P, G, d))).reshape(P * G, d)
    L = np.full((P, G), 100.0)
    z = stats_from_gram(X @ X.T, L)
    rho = an_.rho_of(st_of(z, "sum.real", G))["rho"]
    c = controls(z, G, 100)["sum"]
    assert abs(rho - mp / (1 - mc)) < 0.02, rho
    assert abs(c["shuffled"]) < 4 * c["shuffled_se"] + 1e-3 and abs(c["copies"] - 1) < 1e-6, c
    #    The sibling-product check passes when sf = an + noise, and fails on a sign error or a broken alignment.
    A = X
    S = A + rng.normal(0, 2.0 / np.sqrt(d), A.shape)
    ok = sibling_products(S @ S.T, A @ A.T, S @ A.T, L)
    bad_sign = sibling_products(S @ S.T, A @ A.T, -(S @ A.T), L)
    Ash = A.reshape(P, G, d)[rng.permutation(P)].reshape(P * G, d)          # the analytic side from another prompt
    bad_align = sibling_products(S @ S.T, Ash @ Ash.T, S @ Ash.T, L)
    assert identity_ok(ok), ok
    assert not identity_ok(bad_sign) and not identity_ok(bad_align), (bad_sign, bad_align)

    # 2. On a tiny autoregressive model, three_grads' sf and an have the same expectation over the student's own
    #    samples (token sums), and the sampled KL matches the analytic KL.
    torch.manual_seed(0)
    V, H = 9, 6

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb, self.lm_head = torch.nn.Embedding(V, H), torch.nn.Linear(H, V)
            self.model = self

        def forward(self, input_ids):                          # the state is the previous token's embedding only
            return type("O", (), {"last_hidden_state": torch.tanh(self.emb(input_ids))})()

    S_, T_ = Tiny(), Tiny()
    prompt, n_s, Lmax = [1, 2], 3000, 5
    sums = {k: 0 for k in KINDS}
    kls, kla = [], []
    for _ in range(n_s):
        ids, prev = [], prompt[-1]
        with torch.no_grad():
            for _t in range(Lmax):
                pr = torch.softmax(S_.lm_head(torch.tanh(S_.emb(torch.tensor(prev)))), -1)
                prev = int(torch.multinomial(pr, 1))
                ids.append(prev)
                if prev == 0:                                  # a stop token: lengths vary with the sample
                    break
            lpT = full_logp(T_, prompt, ids, "cpu")
        for k, grads, info in three_grads(S_, lpT, prompt, ids, "cpu"):
            sums[k] = sums[k] + torch.cat([g.reshape(-1) for g in grads]) * len(ids)
        kls.append(info["kl_sampled"] * len(ids))
        kla.append(info["kl_analytic"] * len(ids))
    cs = lambda a, b: float(a @ b / (a.norm() * b.norm()))  # noqa: E731
    assert cs(sums["sf"], sums["an"]) > 0.95, cs(sums["sf"], sums["an"])
    assert sums["raw"].norm() / n_s < 0.2 * sums["an"].norm() / n_s + 0.05, "the raw score must average to about 0"
    dk = np.array(kls) - np.array(kla)
    assert abs(dk.mean()) < 4 * dk.std(ddof=1) / np.sqrt(n_s), dk.mean()
    print(f"MB27-SELFTEST-OK planted share reads rho {rho:.3f} (0.222); sibling products pass, fail on a sign error "
          f"and on misalignment; tiny model: cos(mean sf, mean an) {cs(sums['sf'], sums['an']):.3f}, "
          f"KL sampled {np.mean(kls):.4f} analytic {np.mean(kla):.4f}")


if __name__ == "__main__":
    main()
