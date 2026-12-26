"""MB-30: on-policy distillation runs that differ only in how a step's samples are spread over prompts.

    python train_opd.py --src DATA --out OUT --B 64 --G 8 --lr 3e-6 --seed 0     one run (athena)
    python train_opd.py --selftest                                              tiny-model checks, CPU, seconds

One update: draw B/G unused GSM8K train prompts, sample G answers to each from the current student (the policy
itself: temperature 1, no top-p, no top-k, MB-21's sampler), then take one AdamW step on

    loss = Σ over the batch's samples and positions of KL(π_S(·|y_<t) ‖ π_T(·|y_<t))  /  (the batch's token count)

over the full vocabulary, differentiated through the student at the sampled prefixes (the analytic form of MB-27,
token sum). G = 1 and G > 1 go through the same code; only the prompt list differs. The student is trained in
float32 (bf16 cannot see updates of 1e-6, MB-26); the teacher is float32 and frozen. No prompt is used twice.

Every `--eval-every` updates, and before the first: on 256 held-out train prompts, one fresh sample each from the
current student, the full-vocabulary KL per token to the teacher and the share of correct final answers.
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
sys.path.insert(0, str(HERE.parent / "2026-10-22-MB-19-exchange-rate-fine-tuning"))

HELD, POOL_SEED = 256, 0


def split(n_train, seed):
    """Held-out prompts (the same for every run) and this run's order through the rest."""
    perm = np.random.default_rng(POOL_SEED).permutation(n_train)
    held, pool = perm[:HELD], perm[HELD:]
    return held, pool[np.random.default_rng(1000 + seed).permutation(len(pool))]


def batch_logp(model, seqs, dev):
    """Full-vocabulary log-probabilities at each sample's positions for a list of (prompt_ids, ids), right-padded
    (causal attention: padding on the right cannot change earlier positions). Returns a list of [len(ids), V]."""
    L = max(len(p) + len(y) for p, y in seqs)
    x = torch.zeros(len(seqs), L, dtype=torch.long, device=dev)
    m = torch.zeros(len(seqs), L, dtype=torch.long, device=dev)
    for i, (p, y) in enumerate(seqs):
        x[i, :len(p) + len(y)] = torch.tensor(p + y, device=dev)
        m[i, :len(p) + len(y)] = 1
    h = model.model(input_ids=x, attention_mask=m).last_hidden_state
    return [torch.log_softmax(model.lm_head(h[i, len(p) - 1:len(p) + len(y) - 1]).float(), -1) for i, (p, y) in enumerate(seqs)]


def kl_sum(student, teacher, seqs, dev, chunk):
    """Yields, chunk by chunk, the summed KL(π_S ‖ π_T) over the chunk's positions (with graph) and its token count."""
    for s in range(0, len(seqs), chunk):
        part = seqs[s:s + chunk]
        with torch.no_grad():
            lt = batch_logp(teacher, part, dev)
        ls = batch_logp(student, part, dev)
        yield sum((a.exp() * (a - b)).sum() for a, b in zip(ls, lt)), sum(len(y) for _, y in part)


def train_step(student, teacher, opt, seqs, dev, chunk, clip=1.0):
    ntok = sum(len(y) for _, y in seqs)
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for kl, _ in kl_sum(student, teacher, seqs, dev, chunk):
        (kl / ntok).backward()
        total += float(kl.detach())
    gn = float(torch.nn.utils.clip_grad_norm_(student.parameters(), clip))
    opt.step()
    opt.zero_grad(set_to_none=True)
    return {"train_kl_per_token": total / ntok, "grad_norm": gn, "tokens": ntok}


@torch.no_grad()
def evaluate(student, teacher, tok, held, dev, chunk, max_new, per_batch, seed):
    from probe import rollouts
    groups = rollouts(student, tok, held, 1, max_new, per_batch, dev, seed)
    seqs = [(g["prompt_ids"], g["rollouts"][0]["ids"]) for g in groups]
    kl = tk = 0.0
    for a, b in kl_sum(student, teacher, seqs, dev, chunk):
        kl, tk = kl + float(a), tk + b
    return {"held_kl_per_token": kl / tk, "held_accuracy": float(np.mean([g["rollouts"][0]["r"] for g in groups])),
            "held_tokens": int(tk), "held_truncated": float(np.mean([not g["rollouts"][0]["ended"] for g in groups]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--src", help="folder with gsm8k_train.parquet")
    ap.add_argument("--out")
    ap.add_argument("--student", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--B", type=int, default=64, help="samples per update")
    ap.add_argument("--G", type=int, default=1, help="samples per prompt")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-at", default="", help="evaluate after exactly these updates (and before the first), e.g. 80,90,100; overrides --eval-every")
    ap.add_argument("--skip-eval0", action="store_true", help="no evaluation before the first update (it is identical in every run)")
    ap.add_argument("--held", type=int, default=HELD, help="held-out prompts evaluated (smoke: fewer)")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--chunk", type=int, default=8, help="sequences per forward pass")
    ap.add_argument("--save-at", default="", help="updates after which the student is saved, e.g. 30,100")
    cfg = ap.parse_args()
    if cfg.selftest:
        return selftest()
    from probe import load_prompts, rollouts
    from transformers import AutoModelForCausalLM, AutoTokenizer
    assert cfg.B % cfg.G == 0
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "run.json").exists():
        print(f"MB30 {out.name} already done", flush=True)
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    import pandas as pd
    n_train = len(pd.read_parquet(Path(cfg.src) / "gsm8k_train.parquet"))
    allp = {p["i"]: p for p in load_prompts(cfg.src, n_train, 0)}
    held_i, order = split(n_train, cfg.seed)
    held = [allp[int(i)] for i in held_i[:cfg.held]]
    P = cfg.B // cfg.G
    assert P * cfg.steps <= len(order), "no prompt may be used twice"
    tok = AutoTokenizer.from_pretrained(cfg.student)
    tt = AutoTokenizer.from_pretrained(cfg.teacher)
    assert tok.get_vocab() == tt.get_vocab() and tok.chat_template == tt.chat_template
    student = AutoModelForCausalLM.from_pretrained(cfg.student, dtype=torch.float32, device_map=dev).eval()
    teacher = AutoModelForCausalLM.from_pretrained(cfg.teacher, dtype=torch.float32, device_map=dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(student.parameters(), lr=cfg.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    torch.manual_seed(cfg.seed)
    save_at = {int(x) for x in cfg.save_at.split(",") if x}
    eval_at = {int(x) for x in cfg.eval_at.split(",") if x}
    tag = {"B": cfg.B, "G": cfg.G, "lr": cfg.lr, "seed": cfg.seed}
    evals, steps, used, t0 = [], [], set(), time.time()

    def do_eval(t):
        e = {"t": t, **evaluate(student, teacher, tok, held, dev, cfg.chunk, cfg.max_new, 64, 777)}
        evals.append(e)
        print(json.dumps({"MB30-EVAL": tag, **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in e.items()},
                          "seconds": round(time.time() - t0)}), flush=True)

    # Right padding must not change a sample's log-probabilities on the real models (the selftest's toy ignores the
    # mask): three held-out prompts of different lengths, alone against in one padded chunk (hostile review, 2026-11-22).
    with torch.no_grad():
        probe_seqs = [(g["prompt_ids"], g["rollouts"][0]["ids"]) for g in rollouts(student, tok, held[:3], 1, 48, 3, dev, 5)]
        for m in (student, teacher):
            alone = [batch_logp(m, [q], dev)[0] for q in probe_seqs]
            pad_err = max(float((a - b).abs().max()) for a, b in zip(alone, batch_logp(m, probe_seqs, dev)))
            print(json.dumps({"MB30-PADDING": tag, "max_abs_logp_difference": pad_err}), flush=True)
            assert pad_err < 1e-3, "padding changes a sample's log-probabilities"
    if not cfg.skip_eval0:
        do_eval(0)
    diverged = None
    for t in range(1, cfg.steps + 1):
        prompts = [allp[int(i)] for i in order[(t - 1) * P: t * P]]
        assert not used & {p["i"] for p in prompts} and not {p["i"] for p in prompts} & set(int(i) for i in held_i)
        used |= {p["i"] for p in prompts}
        groups = rollouts(student, tok, prompts, cfg.G, cfg.max_new, max(1, 64 // cfg.G), dev, 100000 * (cfg.seed + 1) + t)
        seqs = [(g["prompt_ids"], r["ids"]) for g in groups for r in g["rollouts"]]
        # siblings that came out identical would mean the G samples are not separate draws
        dup = float(np.mean([len({tuple(r["ids"]) for r in g["rollouts"]}) < len(g["rollouts"]) for g in groups])) if cfg.G > 1 else 0.0
        s = {"t": t, **train_step(student, teacher, opt, seqs, dev, cfg.chunk), "prompts": len(groups), "samples": len(seqs),
             "truncated": float(np.mean([not r["ended"] for g in groups for r in g["rollouts"]])),
             "groups_with_identical_siblings": dup, "batch_accuracy": float(np.mean([r["r"] for g in groups for r in g["rollouts"]]))}
        steps.append(s)
        print(json.dumps({"MB30-STEP": tag, **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in s.items()},
                          "seconds": round(time.time() - t0)}), flush=True)
        if not np.isfinite(s["grad_norm"]) or not np.isfinite(s["train_kl_per_token"]):
            diverged = t                                    # recorded, and the run ends, so later runs still happen
            print(json.dumps({"MB30-DIVERGED": tag, "t": t}), flush=True)
            break
        if (t in eval_at) if eval_at else (t % cfg.eval_every == 0 or t == cfg.steps):
            do_eval(t)
        if t in save_at:
            student.save_pretrained(out / f"student_t{t}", safe_serialization=True)
    (out / "run.json").write_text(json.dumps({**tag, "steps_planned": cfg.steps, "student": cfg.student, "teacher": cfg.teacher,
                                              "held": len(held), "diverged": diverged, "seconds": round(time.time() - t0), "evals": evals, "steps": steps}, indent=1))
    print("MB30-RUN-DONE", json.dumps(tag), flush=True)


# ---------------------------------------------------------------- selftest
def selftest():
    """On tiny models: (1) right padding leaves every sample's log-probabilities unchanged, so a chunked, padded
    batch has the same loss and gradient as the samples one by one; (2) repeated updates lower the KL on the
    trained samples; (3) the split holds out the same prompts for every seed and never repeats a prompt."""
    torch.manual_seed(0)
    V, H = 11, 8

    class Core(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb, self.rnn = torch.nn.Embedding(V, H), torch.nn.GRU(H, H, batch_first=True)

        def forward(self, input_ids, attention_mask=None):
            return type("O", (), {"last_hidden_state": self.rnn(self.emb(input_ids))[0]})()

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model, self.lm_head = Core(), torch.nn.Linear(H, V)

    S, T = Tiny(), Tiny()
    rng = np.random.default_rng(0)
    seqs = [(rng.integers(0, V, rng.integers(2, 5)).tolist(), rng.integers(0, V, rng.integers(1, 9)).tolist()) for _ in range(10)]
    ntok = sum(len(y) for _, y in seqs)
    one = sum(kl for s in seqs for kl, _ in kl_sum(S, T, [s], "cpu", 1)) / ntok
    g1 = torch.autograd.grad(one, list(S.parameters()))
    many = sum(kl for kl, _ in kl_sum(S, T, seqs, "cpu", 4)) / ntok
    g2 = torch.autograd.grad(many, list(S.parameters()))
    assert abs(float(one) - float(many)) < 1e-5 and all(torch.allclose(a, b, atol=1e-5) for a, b in zip(g1, g2))
    bad = sum((a.exp() * (a - b)).sum() for s in seqs for a, b in zip(batch_logp(S, [(s[0][:-1], s[1])], "cpu"), batch_logp(T, [s], "cpu"))) / ntok
    assert abs(float(bad) - float(one)) > 1e-3, "a shifted student position must change the loss"
    opt = torch.optim.AdamW(S.parameters(), lr=1e-2, weight_decay=0.0)
    first = train_step(S, T, opt, seqs, "cpu", 4)["train_kl_per_token"]
    for _ in range(60):
        last = train_step(S, T, opt, seqs, "cpu", 4)["train_kl_per_token"]
    assert abs(first - float(one)) < 1e-5 and last < 0.5 * first, (first, last)
    h0, o0 = split(7473, 0)
    h1, o1 = split(7473, 1)
    assert (h0 == h1).all() and not set(h0) & set(o0) and len(set(o0)) == len(o0) == 7473 - HELD and (o0 != o1).any()
    assert 64 * 100 <= len(o0)
    print(f"MB30-SELFTEST-OK padded chunks match one-by-one (loss {float(one):.4f}, gradients equal); "
          f"60 updates take the KL from {first:.4f} to {last:.4f}; held-out split fixed, no prompt repeated")


if __name__ == "__main__":
    main()
