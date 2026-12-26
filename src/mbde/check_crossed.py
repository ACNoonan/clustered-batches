"""MB-07 pre-lock check 1: the crossed estimator must return planted correlations.

    python -m mbde.check_crossed

Synthetic gradients g = μ + a_s + b_p + e, with a_s fixed per source, b_p drawn per prompt and e
per chunk, go through the same CrossedStats code as real gradients. The truths are computed from
the planted effects themselves:

  rho_gen     mean ‖a_s − ā‖² / σ²                 σ² = M² − ‖μ + ā‖²
  rho_prompt  E‖b‖² / (M² − G_x)                   G_x = mean over s ≠ t of <μ + a_s, μ + a_t>

Cases:
  planted    rho_gen ≈ 0.03 and rho_prompt ≈ 0.05 must both come back
  null       no source effect: rho_gen must read 0, and must not read the planted case's value
  shuffled   the planted case with source labels permuted within each prompt: rho_gen must read 0.
             This is the negative control: the same data, and the check fails if the estimator
             ignores the labels
  split      one source's two samples as two sources: within-label X must equal between-label X
  uneven     the planted case plus a source with one sample per prompt (the human source's shape)
  losses     the planted case with chunks removed at a different rate per source (a per-chunk screen)
"""
import sys

import numpy as np
import torch

from .measure_generators import CrossedStats

D, S, P, R, BLOCK = 4000, 4, 512, 2, 4


def planted(rng, var_a, var_b, var_e=1.0, mu2=0.2, n_sources=S, samples=None):
    samples = samples or [R] * n_sources
    mu = rng.normal(size=D) * np.sqrt(mu2 / D)
    a = rng.normal(size=(n_sources, D)) * np.sqrt(var_a / D)
    means = mu + a
    M2 = float(np.mean((means ** 2).sum(1)) + var_b + var_e)
    G_mix = float((means.mean(0) ** 2).sum())
    gram = means @ means.T
    G_x = float(gram[~np.eye(n_sources, dtype=bool)].mean())
    truth = {"rho_gen": float(((a - a.mean(0)) ** 2).sum(1).mean() / (M2 - G_mix)), "rho_prompt": var_b / (M2 - G_x)}

    def prompt_grads():
        b = rng.normal(size=D) * np.sqrt(var_b / D)
        return [torch.from_numpy(means[s] + b + rng.normal(size=(samples[s], D)) * np.sqrt(var_e / D))
                for s in range(n_sources)]

    return truth, prompt_grads, samples


def run(rng, prompt_grads, samples, shuffle=False, split=False, drop=0.0):
    nb = P // BLOCK
    st = CrossedStats(2 if split else len(samples), nb)
    for i in range(P):
        g = prompt_grads()
        if drop:   # the screen rejecting chunks: source s loses each chunk with probability drop·(s + 1)
            g = [x[rng.random(len(x)) >= drop * (s + 1)] for s, x in enumerate(g)]
        if shuffle:
            g = [g[j] for j in rng.permutation(len(g))]
        if split:
            f = rng.integers(0, 2)
            g = [g[0][[f]], g[0][[1 - f]]]
        st.add_prompt(i // BLOCK, g)
    st.finish()
    return st.result(None, n_boot=400)


def main():
    rng = np.random.default_rng(0)
    ok = True

    def check(name, got, want, se, tol=4.0):
        nonlocal ok
        good = abs(got - want) <= tol * se
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  {name}: got {got:.5f}, want {want:.5f}, se {se:.5f}")

    truth, pg, smp = planted(rng, var_a=0.04, var_b=0.06)
    r = run(rng, pg, smp)
    check("planted rho_gen", r["rho_gen"], truth["rho_gen"], r["rho_gen_se"])
    check("planted rho_prompt", r["rho_prompt"], truth["rho_prompt"], r["rho_prompt_se"])
    planted_value = truth["rho_gen"]

    r = run(rng, pg, smp, shuffle=True)
    check("shuffled labels rho_gen", r["rho_gen"], 0.0, r["rho_gen_se"])
    far = abs(r["rho_gen"] - planted_value) > 4 * r["rho_gen_se"]
    ok &= far
    print(f"{'PASS' if far else 'FAIL'}  shuffled labels do not read the planted {planted_value:.4f} (the check can fail)")

    r = run(rng, pg, smp, split=True)
    d, lo, hi = r["within_minus_between_over_sigma2"]
    good = lo <= 0 <= hi
    ok &= good
    print(f"{'PASS' if good else 'FAIL'}  split source within − between: {d:.4f} [{lo:.4f}, {hi:.4f}] must cover 0")

    truth0, pg0, smp0 = planted(rng, var_a=0.0, var_b=0.06)
    r = run(rng, pg0, smp0)
    check("null rho_gen", r["rho_gen"], 0.0, r["rho_gen_se"])

    truth_u, pg_u, smp_u = planted(rng, var_a=0.04, var_b=0.06, n_sources=3, samples=[2, 2, 1])
    r = run(rng, pg_u, smp_u)
    check("uneven samples rho_gen", r["rho_gen"], truth_u["rho_gen"], r["rho_gen_se"])
    check("uneven samples rho_prompt", r["rho_prompt"], truth_u["rho_prompt"], r["rho_prompt_se"])

    r = run(rng, pg, smp, drop=0.12)
    check("uneven screen losses rho_gen", r["rho_gen"], truth["rho_gen"], r["rho_gen_se"])
    check("uneven screen losses rho_prompt", r["rho_prompt"], truth["rho_prompt"], r["rho_prompt_se"])

    print("CROSSED-CHECK", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
