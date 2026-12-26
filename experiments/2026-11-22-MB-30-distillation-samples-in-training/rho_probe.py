"""MB-30: the prompt-level share of the distillation gradient (rho) for a student part-way through training.

    python rho_probe.py --src DATA --student PATH_OR_NAME --out OUT/rho_t30.json --t 30      (athena)

MB-27's measurement, analytic gradient only, on 128 prompts x 8 fresh samples from the given student. The prompts
are ones the saved training run never used and that are not held out: positions [skip, skip + 128) of that run's
prompt order (train_opd.split). Each sample's gradient of −KL(π_S ‖ π_T), token mean, is sketched with MB-21's
sketch; the Gram matrix gives rho = (c − Gx)/(M² − Gx) (analyze.rho_of) for the token-sum weighting, the row MB-27
reported as 0.143, with a bootstrap over blocks of 8 prompts. Shuffled groups must read 0 and copies 1.

With the untrained student (--student Qwen/Qwen2.5-0.5B-Instruct, --t 0) this is a check: it must reproduce MB-27's
0.143 on different prompts and samples.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "2026-11-20-MB-27-on-policy-distillation-samples"))
import opd  # noqa: E402  (adds MB-21 and MB-26 to the path)

G, BLOCK = 8, 8


def read(K, lengths, n_boot=2000):
    """rho, its interval and the controls from a token-mean Gram matrix [P·G, P·G] and lengths [P, G]."""
    z = opd.stats_from_gram(K, lengths)
    st = opd.st_of(z, "sum.real", G)
    r = opd.an_.rho_of(st)
    rng, nb, boot = np.random.default_rng(1), len(st["n"]), []
    while len(boot) < n_boot:
        pick = rng.integers(0, nb, nb)
        if len(set(pick.tolist())) > 1:
            boot.append(opd.an_.rho_of(st, pick)["rho"])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"rho": r["rho"], "rho_ci95": [float(lo), float(hi)], "rho_se": float(np.std(boot, ddof=1)),
            "deff_8": 1 + 7 * r["rho"], "deff_4": 1 + 3 * r["rho"], "strangers_over_own": r["Gx"] / r["M2"],
            "controls": opd.controls(z, G)["sum"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--src")
    ap.add_argument("--student")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--out")
    ap.add_argument("--t", type=int, required=False, default=0, help="the update the student was saved after (label only)")
    ap.add_argument("--seed", type=int, default=0, help="the saved run's seed (its prompt order)")
    ap.add_argument("--skip", type=int, default=6400, help="prompts the saved run used")
    ap.add_argument("--prompts", type=int, default=128)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--dsketch", type=int, default=2 ** 18)
    cfg = ap.parse_args()
    if cfg.selftest:
        return selftest()
    import pandas as pd
    from probe import Sketch, load_prompts, rollouts
    from train_opd import split
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out = Path(cfg.out)
    if out.exists():
        print(f"MB30-RHO {out.name} already done", flush=True)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    assert cfg.prompts % BLOCK == 0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n_train = len(pd.read_parquet(Path(cfg.src) / "gsm8k_train.parquet"))
    allp = {p["i"]: p for p in load_prompts(cfg.src, n_train, 0)}
    held_i, order = split(n_train, cfg.seed)
    idx = [int(i) for i in order[cfg.skip: cfg.skip + cfg.prompts]]
    assert len(idx) == cfg.prompts and not set(idx) & set(int(i) for i in held_i) and not set(idx) & set(int(i) for i in order[:cfg.skip])
    prompts = [allp[i] for i in idx]
    tok = AutoTokenizer.from_pretrained(cfg.tokenizer)
    student = AutoModelForCausalLM.from_pretrained(cfg.student, dtype=torch.float32, device_map=dev).eval()
    teacher = AutoModelForCausalLM.from_pretrained(cfg.teacher, dtype=torch.float32, device_map=dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    groups = rollouts(student, tok, prompts, G, cfg.max_new, 8, dev, 4242)
    P, n = len(groups), len(groups) * G
    lengths = np.array([[len(r["ids"]) for r in g["rollouts"]] for g in groups], float)
    sk = Sketch(student.named_parameters(), cfg.dsketch, 1, dev)
    scratch = out.parent / f"scratch_t{cfg.t}"
    scratch.mkdir(exist_ok=True)
    mm = {p: np.lib.format.open_memmap(scratch / f"an_{p}.npy", mode="w+", dtype=np.float32, shape=(n, sk.d)) for p in sk.parts}
    kl, t0 = np.zeros(n), time.time()
    for gi, g in enumerate(groups):
        for j, r in enumerate(g["rollouts"]):
            with torch.no_grad():
                lpT = opd.full_logp(teacher, g["prompt_ids"], r["ids"], dev)
            lpS = opd.full_logp(student, g["prompt_ids"], r["ids"], dev)
            kl_tok = (lpS.exp() * (lpS - lpT)).sum(-1)
            student.zero_grad(set_to_none=True)
            (-kl_tok.mean()).backward()
            s = sk([p.grad for p in student.parameters() if p.requires_grad])
            for p in sk.parts:
                mm[p][gi * G + j] = s[p].cpu().numpy()
            kl[gi * G + j] = float(kl_tok.detach().mean())
        if (gi + 1) % 16 == 0 or gi + 1 == P:
            print(json.dumps({"MB30-RHO": "sketch", "t": cfg.t, "groups": gi + 1, "of": P, "seconds": round(time.time() - t0)}), flush=True)
    student.zero_grad(set_to_none=True)
    del teacher
    K = sum(opd.gram2(mm[p], mm[p], dev) for p in sk.parts)
    res = {"t": cfg.t, "student": cfg.student, "prompts": P, "G": G, **read(K, lengths),
           "kl_per_token": float((kl * lengths.reshape(-1)).sum() / lengths.sum()),
           "truncated": float(np.mean([not r["ended"] for g in groups for r in g["rollouts"]])),
           "accuracy": float(np.mean([r["r"] for g in groups for r in g["rollouts"]])), "seconds": round(time.time() - t0)}
    for f in scratch.glob("*.npy"):
        f.unlink()
    scratch.rmdir()
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({"MB30-RHO": res}), flush=True)


def selftest():
    """A planted prompt share of 0.2 with a common share of 0.1 and equal lengths: rho must read 0.222 and its
    interval must hold it; shuffled groups read 0 and copies 1."""
    rng = np.random.default_rng(3)
    P, d, mp, mc = 128, 300, 0.2, 0.1
    X = (rng.normal(0, np.sqrt(mc / d), d) + rng.normal(0, np.sqrt(mp / d), (P, 1, d))
         + rng.normal(0, np.sqrt((1 - mp - mc) / d), (P, G, d))).reshape(P * G, d)
    got = read(X @ X.T, np.full((P, G), 40.0), 300)
    want = mp / (1 - mc)
    assert got["rho_ci95"][0] < want < got["rho_ci95"][1] and abs(got["rho"] - want) < 0.05, got
    assert abs(got["controls"]["shuffled"]) < 4 * got["controls"]["shuffled_se"] and abs(got["controls"]["copies"] - 1) < 1e-6, got
    print(f"MB30-RHO-SELFTEST-OK planted rho {want:.3f}: read {got['rho']:.3f} {[round(x, 3) for x in got['rho_ci95']]}; "
          f"shuffled {got['controls']['shuffled']:.4f}, copies {got['controls']['copies']:.3f}")


if __name__ == "__main__":
    main()
