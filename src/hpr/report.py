"""Summarise evaluation CSVs from the Kaggle runs: per-seed rates, seed-level bootstrap intervals and figures.

Usage: python -m hpr.report results/humanoid
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .conditions import TRAIN, split
from .payload import Payload

BLUE, YELLOW, RED, GREEN = "#1f5fbf", "#f2c200", "#d62828", "#5cb85c"
B = 10_000
WALKED_M = 2.0  # an episode counts as "walked" if the robot did not fall and covered at least this far in 1,000 steps
COLOURS = (("nominal", BLUE), ("randomised", RED), ("wide", GREEN))


def load(folder: Path) -> pd.DataFrame:
    return pd.concat([pd.read_csv(f) for f in sorted(folder.glob("eval_*.csv"))], ignore_index=True)


def per_seed(d: pd.DataFrame) -> pd.DataFrame:
    """One row per (condition, seed, payload): fall rate, walked rate, mean distance, median cost of transport."""
    d = d.assign(walked=(~d.fell.astype(bool)) & (d.distance_m >= WALKED_M))
    return (d.groupby(["condition", "seed", "mass_frac", "lateral_offset"])
             .agg(fall=("fell", "mean"), walked=("walked", "mean"), distance=("distance_m", "mean"),
                  cot=("cost_of_transport", lambda x: np.nanmedian(x) if x.notna().any() else np.nan))
             .reset_index())


def boot_mean(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    m = rng.choice(x, size=(B, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarise(d: pd.DataFrame) -> dict:
    rng = np.random.default_rng(0)
    ps = per_seed(d)
    seeds = sorted(ps.seed.unique())
    conds = [c for c in TRAIN if c in set(ps.condition)]
    cells = []
    for (m, o), g in ps.groupby(["mass_frac", "lateral_offset"]):
        row = {"mass_frac": m, "lateral_offset": o, "split": split(Payload(m, o))}
        for cond in conds:
            c = g[g.condition == cond].set_index("seed")
            for k in ("fall", "walked", "distance", "cot"):
                row[f"{cond}_{k}"] = boot_mean(c[k].values, rng)
        for k in ("fall", "walked"):
            pv = g.pivot(index="seed", columns="condition", values=k)
            for a, b in (("randomised", "nominal"), ("wide", "nominal"), ("wide", "randomised")):
                if a in pv and b in pv:
                    both = pv[[a, b]].dropna()
                    row[f"{k}_diff_{a}_minus_{b}"] = boot_mean((both[a] - both[b]).values, rng)
        cells.append(row)
    return {"seeds": [int(s) for s in seeds], "conditions": conds, "episodes_per_cell_per_seed": int(d.groupby(["condition", "seed", "mass_frac", "lateral_offset"]).size().iloc[0]),
            "cells": cells}


def figures(d: pd.DataFrame, s: dict, out: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = pd.DataFrame(s["cells"])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, key, ylabel, scale in [(axes[0], "fall", "Episodes ending in a fall (%)", 100),
                                   (axes[1], "walked", f"Episodes walked ≥{WALKED_M:.0f} m without a fall (%)", 100)]:
        for cond, col in COLOURS:
            if f"{cond}_{key}" not in cells:
                continue
            for off, ls, lab in ((0.0, "-", "centred"), (0.2, "--", "0.2 m off-centre")):
                c = cells[cells.lateral_offset == off].sort_values("mass_frac")
                if off == 0.2:  # the unloaded robot has no offset; start both lines from the same point
                    c = pd.concat([cells[(cells.mass_frac == 0) & (cells.lateral_offset == 0)], c])
                v = np.array([x[0] for x in c[f"{cond}_{key}"]]) * scale
                lo = np.array([x[1] for x in c[f"{cond}_{key}"]]) * scale
                hi = np.array([x[2] for x in c[f"{cond}_{key}"]]) * scale
                x = 100 * c.mass_frac.values
                ax.plot(x, v, ls, color=col, lw=2, marker="o", ms=4, label=f"{cond}, {lab}")
                if off == 0.0:
                    ax.fill_between(x, lo, hi, color=col, alpha=0.12, lw=0)
        ax.axvspan(17.5, 31, color=YELLOW, alpha=0.18, lw=0)
        ax.set_xlabel("Payload (% of body mass)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(-1, 31)
        ax.grid(color="#ddd", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    note = "heavier than\nthe 15% range\n(wide trains\nup to 30%)" if "wide" in s["conditions"] else "heavier than\nthe 15% range\n(not trained on)"
    axes[1].text(24.5, 55, note, ha="center", fontsize=8.5, color="#7a6000")
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    # cost of transport of the unloaded robot, per seed
    ax = axes[2]
    ps = per_seed(d)
    z = ps[(ps.mass_frac == 0) & (ps.lateral_offset == 0)]
    shown = [(c, col) for c, col in COLOURS if c in set(z.condition)]
    for i, (cond, col) in enumerate(shown):
        v = z[z.condition == cond].cot.values
        ax.scatter(np.full(len(v), i) + np.linspace(-0.08, 0.08, len(v)), v, color=col, s=30, zorder=3)
        ax.plot([i - 0.2, i + 0.2], [np.nanmean(v)] * 2, color="#333", lw=2)
    ax.set_xticks(range(len(shown)), [c for c, _ in shown])
    ax.set_xlim(-0.6, len(shown) - 0.4)
    ax.set_ylabel("Cost of transport, no payload (per seed)")
    ax.grid(axis="y", color="#ddd", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    plt.tight_layout()
    plt.savefig(out / "payload_robustness.png", dpi=160)
    plt.close(fig)


def main(argv=None) -> None:
    folder = Path((argv or sys.argv[1:] or ["results/humanoid"])[0])
    d = load(folder)
    s = summarise(d)
    (folder / "summary.json").write_text(json.dumps(s, indent=1))
    env = d.env.iloc[0]
    title = f"{env}: SAC trained without payloads (nominal), with random payloads up to 15% (randomised)"
    if "wide" in s["conditions"]:
        title += " or up to 30% (wide)"
    counts = d.groupby("condition").seed.nunique()
    if counts.nunique() == 1:
        title += f", {int(counts.iloc[0])} seeds"
    else:
        title += ", seeds: " + ", ".join(f"{c} {int(counts[c])}" for c in s["conditions"])
    figures(d, s, folder, title)
    print(json.dumps({k: v for k, v in s.items() if k != "cells"}))


if __name__ == "__main__":
    main()
