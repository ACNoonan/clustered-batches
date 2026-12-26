"""Simulate MB-17's gate before lock: how often each label fires in worlds with a known answer.

    python sim_gates.py [--seeds 4] [--sigma 0.015]

Steps to the early target follow S_min (1 + B_crit / B) with MB-06's fit (S_min 936, B_crit 40.7).
A clustered batch of B costs extra steps E(B); the worlds differ only in E(B):
  noise     E = S(B / D) / S(B) - 1, D = 1.404 (MB-06's behavioural DEFF at 64, early target)
  partial   noise + 0.06 at every B
  persists  E = 0.20 at every B
Every run gets independent log-normal noise sigma (MB-06: 0.8% pooled, 1.5% in its noisiest arm).
The gate itself lives in emit_mb17.py; this file imports it so the simulation tests the same code.
"""
import sys

import numpy as np

from emit_mb17 import BS_SHUF, BS_TEST, score

S_MIN, BC, D = 936.0, 40.7, 1.404


def steps(B):
    return S_MIN * (1 + BC / B)


def world(kind, n_seeds, sigma, rng):
    noise = lambda: float(np.exp(rng.normal(0, sigma)))
    extra = {"noise": lambda B: steps(B / D) / steps(B) - 1,
             "partial": lambda B: steps(B / D) / steps(B) - 1 + 0.06,
             "persists": lambda B: 0.20}[kind]
    runs = {}
    for s in range(n_seeds):
        for B in BS_SHUF:
            runs[("shuf", B, s)] = steps(B) * noise()
        for B in BS_TEST:
            runs[("clus", B, s)] = steps(B) * (1 + extra(B)) * noise()
            runs[("copies", B, s)] = steps(B / 2) * noise()
        runs[("pseudo", 512, s)] = steps(512) * noise()
    return runs


def main():
    arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    n, sigma, reps = arg("--seeds", 4), arg("--sigma", 0.015), arg("--reps", 300)
    rng = np.random.default_rng(0)
    for kind in ("noise", "partial", "persists"):
        labs, F = {}, []
        for _ in range(reps):
            r = score(world(kind, n, sigma, rng), list(range(n)))
            labs[r["label"]] = labs.get(r["label"], 0) + 1
            F.append(r["F"])
        print(f"{kind:9s} seeds {n} sigma {sigma}: F median {np.median(F):.3f}; labels "
              + ", ".join(f"{k} {v / reps:.0%}" for k, v in sorted(labs.items())))


if __name__ == "__main__":
    main()
