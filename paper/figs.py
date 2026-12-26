#!/usr/bin/env python3
"""Paper A figures, drawn from the experiments' own result files (never from numbers typed here).

    .venv/bin/python paper/figs.py            # writes paper/fig/*.svg and *.png

Each figure reads summary.json / verdict.json in the experiment folders. If a file or key is
missing the script stops; it does not fall back to a typed value.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "fig"
INK, MUTED, GRID, BAND, MARK = "#1f2328", "#6b7280", "#e5e7eb", "#d1d5db", "#1d4ed8"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "svg.fonttype": "none",
})


def summary(exp: str) -> dict:
    (f,) = glob.glob(str(ROOT / "experiments" / f"*-{exp}-*" / "out" / "summary.json"))
    return json.load(open(f))


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", OUT / f"{name}.svg")


def fig_step_cost() -> None:
    """Behavioural batch size of a clustered batch of 64 against the band locked before the run."""
    m06, m29, m37 = summary("MB-06"), summary("MB-29"), summary("MB-37")
    rows = []  # (group, label, band, per_seed)
    for name, s in (("16M, rate 3e-4 (MB-06)", m06), ("124M, rate 3e-4 (MB-29)", m29)):
        for arm, lab in (("clus8", "8 articles × 8 chunks"), ("clus16", "4 articles × 16 chunks")):
            for stage in ("early", "late"):
                rows.append((name, f"{lab}, {stage}", s["bands"][stage][arm], s["rows"][stage][arm]["per_seed"]))
    for rate in ("1e-4", "1e-3"):
        for stage in ("early", "late"):
            c = m37["cells"][f"{rate}/{stage}"]
            rows.append((f"16M, rate {rate} (MB-37)", f"8 articles × 8 chunks, {stage}", c["band"], c["clus8"]["per_seed"]))

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    y, ticks, labels, last = 0.0, [], [], None
    for group, lab, band, seeds in rows:
        if group != last:
            y -= 0.9 if last else 0
            ax.text(18.5, y, group, fontsize=9, fontweight="bold", color=INK, va="center", ha="left")
            y -= 1
            last = group
        ax.barh(y, band[1] - band[0], left=band[0], height=0.62, color=BAND, zorder=1)
        ax.scatter(seeds, [y] * len(seeds), s=26, color=MARK, edgecolor="white", linewidth=0.8, zorder=3)
        mean = sum(seeds) / len(seeds)
        ax.plot([mean, mean], [y - 0.36, y + 0.36], color=INK, linewidth=1.6, zorder=4)
        ticks.append(y); labels.append(lab)
        y -= 1
    ax.axvline(64, color=MUTED, linewidth=1, linestyle=(0, (3, 3)), zorder=0)
    ax.text(63.6, y + 0.45, "64 independent\nchunks", color=MUTED, fontsize=8, ha="right", va="bottom")
    ax.set_yticks(ticks); ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(18, 66); ax.set_ylim(y + 0.3, 1.6)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("shuffled batch size that reaches the target in the same number of steps")
    # legend drawn as marks, top left
    lx, ly = 19.0, 1.15
    ax.barh(ly, 3, left=lx, height=0.5, color=BAND); ax.text(lx + 3.5, ly, "band from measured ρ, locked before the run", va="center", fontsize=8, color=INK)
    ax.scatter([lx + 27.5], [ly], s=26, color=MARK, edgecolor="white", linewidth=0.8); ax.text(lx + 28.5, ly, "one seed", va="center", fontsize=8, color=INK)
    ax.plot([lx + 35.5, lx + 35.5], [ly - 0.3, ly + 0.3], color=INK, linewidth=1.6); ax.text(lx + 36.3, ly, "mean", va="center", fontsize=8, color=INK)
    save(fig, "step-cost")


def fig_formula() -> None:
    """Combined equation out of sample (MB-05): predicted against measured variance ratio, 9 checkpoints."""
    s = summary("MB-05")
    rows = [(k, v) for k, v in s.items() if isinstance(v, dict) and "measured" in v]
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    lo, hi = 1.0, 2.6
    ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    ax.text(2.56, 2.5, "predicted = measured", color=MUTED, fontsize=8, ha="right", va="top", rotation=0)
    series = (("full equation (chunks and tokens)", lambda v: v["predicted"], MARK, "o"),
              ("chunk term only", lambda v: v["measured"] / (1 + v["miss_chunks_only"]), "#9ca3af", "s"),
              ("token term only", lambda v: v["measured"] / (1 + v["miss_tokens_only"]), "#9ca3af", "^"))
    for name, f, col, mk in series:
        ax.scatter([f(v) for _, v in rows], [v["measured"] for _, v in rows], s=30, color=col, marker=mk,
                   edgecolor="white", linewidth=0.8, zorder=3 if col == MARK else 2, label=name)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(True)
    ax.set_xlabel("variance ratio predicted from measured correlations")
    ax.set_ylabel("variance ratio measured on held-out batches")
    ax.legend(frameon=False, fontsize=8, loc="upper left", handletextpad=0.3)
    save(fig, "formula")


def fig_model_size() -> None:
    """ρ_doc by Pythia size and training step on never-seen Wikipedia (MB-13)."""
    c = summary("MB-13")["conditions"]
    sizes = [("70m", 70), ("160m", 160), ("410m", 410), ("1.4b", 1400)]
    steps = [("1000", "step 1,000", "#93c5fd"), ("10000", "step 10,000", "#3b82f6"), ("143000", "step 143,000 (final)", "#1e3a8a")]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for st, lab, col in steps:
        ys = [c[f"pythia-{n}@step{st}/wiki_new"]["rho_doc"] for n, _ in sizes]
        es = [1.96 * c[f"pythia-{n}@step{st}/wiki_new"]["se"] for n, _ in sizes]
        xs = [x for _, x in sizes]
        ax.errorbar(xs, ys, yerr=es, color=col, linewidth=2, marker="o", markersize=5, markeredgecolor="white", capsize=0)
        dy = {"1000": -0.004, "10000": 0.004}.get(st, 0.0)  # the two early steps end 0.0003 apart at 1.4B
        ax.text(xs[-1] * 1.12, ys[-1] + dy, lab, color=INK, fontsize=8, va="center")
    ax.set_xscale("log"); ax.set_xticks([x for _, x in sizes]); ax.set_xticklabels(["70M", "160M", "410M", "1.4B"])
    ax.minorticks_off(); ax.set_xlim(55, 5200); ax.set_ylim(0, None)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("Pythia model size (parameters)"); ax.set_ylabel("ρ_doc, 8 chunks of one article")
    save(fig, "model-size")


def fig_familiarity() -> None:
    """ρ_doc against the number of times the articles were trained on (MB-02c), two seeds."""
    (f,) = glob.glob(str(ROOT / "experiments" / "*-MB-02c-*" / "out" / "dose_curve.json"))
    d = json.load(open(f))
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    for i, (seed, v) in enumerate(d["per_seed"].items()):
        lo = [r - c[0] for r, c in zip(v["rho"], v["ci"])]; hi = [c[1] - r for r, c in zip(v["rho"], v["ci"])]
        xs = [e + (i - 0.5) * 0.08 for e in v["exposures"]]
        col = (MARK, "#60a5fa")[i]
        ax.errorbar(xs, v["rho"], yerr=[lo, hi], color=col, linewidth=2, marker="o", markersize=5, markeredgecolor="white", capsize=0)
        ax.text(xs[-1] + 0.15, v["rho"][-1] + (i - 0.5) * 0.003, seed.replace("seed", "seed "), color=INK, fontsize=8, va="center")
    ax.set_xlim(-0.3, 7.4); ax.set_ylim(0, None)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("times the articles were seen in training"); ax.set_ylabel("ρ_doc at step 5,000")
    save(fig, "familiarity")


def fig_rollouts() -> None:
    """Design effect of 8 samples of one prompt in one update: policy gradient against distillation."""
    g = json.load(open(ROOT / "analysis" / "mb21_posthoc.out.json"))["all_groups"]
    m27, m30 = summary("MB-27"), summary("MB-30")
    t0 = m30["rho"]["t0"]
    rows = [
        ("GRPO policy gradient,\nstandardised advantage (MB-21)", g["u_std"]["deff"], g["u_std"]["deff_ci95"]),
        ("GRPO policy gradient,\nraw reward, no baseline (MB-21)", g["r"]["deff"], g["r"]["deff_ci95"]),
        ("on-policy distillation,\nscore-function form (MB-27)", m27["primary"]["deff"], m27["primary"]["deff_ci95"]),
        ("on-policy distillation,\nanalytic KL, untrained student (MB-30)", t0["deff_8"], [1 + 7 * r for r in t0["rho_ci95"]]),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    for i, (lab, d, ci) in enumerate(rows):
        y = -i
        ax.plot(ci, [y, y], color=MARK, linewidth=2, solid_capstyle="round", zorder=2)
        ax.scatter([d], [y], s=42, color=MARK, edgecolor="white", linewidth=0.9, zorder=3)
        ax.text(max(ci[1], d) + 0.035, y, f"{d:.2f}", va="center", fontsize=8.5, color=INK)
    ax.axvline(1, color=MUTED, linewidth=1, linestyle=(0, (3, 3)), zorder=0)
    ax.text(1.012, 0.52, "no cost: 8 samples\ncount as 8", color=MUTED, fontsize=8, va="bottom")
    ax.set_yticks([-i for i in range(len(rows))]); ax.set_yticklabels([r[0] for r in rows])
    ax.tick_params(axis="y", length=0); ax.set_ylim(-len(rows) + 0.4, 1.25); ax.set_xlim(0.9, 2.35)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("design effect of 8 samples per prompt (variance against 8 separate prompts)")
    save(fig, "rollouts")


def fig_token_pairs() -> None:
    """Share of the same-token correlation that comes from repeated tokens (K), by training step (MB-14)."""
    rows = summary("MB-14")["rows"]
    pts = []
    for name, v in rows.items():
        step = int(name.rsplit("_", 1)[1])
        pts.append((step, v["K"], 1.96 * v["se_K"]))
    xs_lab = sorted({p[0] for p in pts})
    pos = {st: i for i, st in enumerate(xs_lab)}
    fig, ax = plt.subplots(figsize=(5.0, 3.3))
    seen = {}
    for st, k, e in sorted(pts):
        j = seen.get(st, 0); seen[st] = j + 1
        n = sum(1 for p in pts if p[0] == st)
        x = pos[st] + (j - (n - 1) / 2) * 0.16
        ax.errorbar([x], [k], yerr=[e], color=MARK, linewidth=2, marker="o", markersize=5.5, markeredgecolor="white", capsize=0)
    ax.axhline(0.45, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(len(xs_lab) - 0.55, 0.465, "cut locked before the run", color=MUTED, fontsize=8, ha="right", va="bottom")
    ax.set_xticks(range(len(xs_lab))); ax.set_xticklabels([f"{st:,}" for st in xs_lab])
    ax.set_xlim(-0.5, len(xs_lab) - 0.5); ax.set_ylim(0, 1)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("training step of the checkpoint (one point per training seed)")
    ax.set_ylabel("share from repeated tokens, K")
    save(fig, "token-pairs")


if __name__ == "__main__":
    fig_step_cost()
    fig_formula()
    fig_model_size()
    fig_familiarity()
    fig_rollouts()
    fig_token_pairs()
