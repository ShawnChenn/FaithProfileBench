#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Draw figures for faithfulness evaluation (Judge: GPT-4.1).
  Fig 1: Unfaithful ratio per profiling model, grouped by dataset (grouped bar)
  Fig 2a: Per-dimension failure ratio — TripAdvisor
  Fig 2b: Per-dimension failure ratio — Yelp2019
  Fig 2c: Per-dimension failure ratio — Amazon
"""

import matplotlib.pyplot as plt
import numpy as np

# ── Models ────────────────────────────────────────────────────────────────────
MODELS = [
    "GPT-4.1-20250414",
    "GPT-4o",
    "Mistral-7B-Instruct-v0.3",
    "Qwen3-8B-thinking",
    "Gemma3-27B-IT",
    "Kimi-K2-Instruct-0905",
]

DATASETS = ["TripAdvisor", "Yelp2019", "Amazon Movies&TV"]

# ── Unfaithful ratio (%) per dataset ─────────────────────────────────────────
unfaithful = {
    "TripAdvisor": [34.7, 51.8, 47.9, 36.0, 53.7, 38.4],
    "Yelp2019":    [34.2, 64.0, 69.0, 45.0, 49.3, 24.1],
    "Amazon Movies&TV":      [43.9, 52.8, 38.9, 41.9, 40.2, 35.7],
}

# ── Per-dimension failure counts & totals ────────────────────────────────────
DIMS = ["D1", "D2", "D3", "D4", "D5"]
DIM_FULL = [
    "D1: Preference\nHallucination",
    "D2: Direct\nContradiction",
    "D3: Temporal\nInconsistency",
    "D4: Behavioral\nExaggeration",
    "D5: Stereotypical\nBias",
]

# TripAdvisor (counts / total)
trip_dim = {
    "GPT-4.1-20250414":         [3/72*100,  2/72*100,  20/72*100, 2/72*100,  1/72*100],
    "GPT-4o":                   [13/83*100, 2/83*100,  35/83*100, 14/83*100, 2/83*100],
    "Mistral-7B-Instruct-v0.3": [14/73*100, 3/73*100,  19/73*100, 12/73*100, 3/73*100],
    "Qwen3-8B-thinking":        [4/89*100,  0/89*100,  25/89*100, 7/89*100,  2/89*100],
    "Gemma3-27B-IT":            [6/67*100,  3/67*100,  28/67*100, 11/67*100, 0/67*100],
    "Kimi-K2-Instruct-0905":    [13/86*100, 0/86*100,  24/86*100, 14/86*100, 7/86*100],
}

# Yelp2019 (counts / total)
yelp_dim = {
    "GPT-4.1-20250414":         [18/76*100, 1/76*100,  11/76*100, 14/76*100, 0/76*100],
    "GPT-4o":                   [38/75*100, 4/75*100,  22/75*100, 32/75*100, 0/75*100],
    "Mistral-7B-Instruct-v0.3": [53/100*100,9/100*100, 23/100*100,41/100*100,1/100*100],
    "Qwen3-8B-thinking":        [21/100*100,4/100*100, 24/100*100,24/100*100,2/100*100],
    "Gemma3-27B-IT":            [15/71*100, 6/71*100,  15/71*100, 20/71*100, 2/71*100],
    "Kimi-K2-Instruct-0905":    [7/79*100,  1/79*100,  9/79*100,  12/79*100, 2/79*100],
}

# Amazon (counts / total) — only 4 models so far
amazon_dim = {
    "GPT-4.1-20250414":         [10/36*100, 0/36*100,  26/36*100, 11/36*100, 1/36*100],
    "GPT-4o":                   [20/38*100, 2/38*100,  18/38*100, 21/38*100, 0/38*100],
    "Mistral-7B-Instruct-v0.3": [16/28*100, 1/28*100,  15/28*100, 16/28*100, 0/28*100],
    "Qwen3-8B-thinking":        [22/31*100, 10/31*100, 9/31*100,  17/31*100, 0/31*100],
}

dim_data_by_dataset = {
    "TripAdvisor": trip_dim,
    "Yelp2019": yelp_dim,
    "Amazon Movies&TV": amazon_dim,
}

# ── Style ─────────────────────────────────────────────────────────────────────
COLORS = ["#4C78A8", "#F58518", "#E45756", "#72B7B2", "#54A24B", "#B279A2"]
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.dpi": 150,
})

# ── Figure 1: Unfaithful Ratio — grouped by dataset, models in legend ────────
def plot_unfaithful_ratio(save_path="unfaithful_ratio_by_dataset.png"):
    fig, ax = plt.subplots(figsize=(10, 5))
    n_datasets = len(DATASETS)
    n_models = len(MODELS)
    x = np.arange(n_datasets)
    width = 0.14

    for i, model in enumerate(MODELS):
        offset = (i - (n_models - 1) / 2) * width
        vals = [unfaithful[ds][i] for ds in DATASETS]
        plot_vals = [v if v is not None else 0 for v in vals]
        rects = ax.bar(x + offset, plot_vals, width, label=model, color=COLORS[i], edgecolor="white")
        for rect, v in zip(rects, vals):
            if v is not None:
                ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.8,
                        f"{v:.0f}", ha="center", va="bottom", fontsize=13)

    ax.set_xticks(x)
    ax.set_xticklabels(DATASETS, fontsize=16)
    ax.set_ylabel("Unfaithful Ratio (%)", fontsize=24)
    ax.set_ylim(0, 85)
    ax.tick_params(axis='y', labelsize=20)
    ax.legend(loc="upper left", frameon=False, fontsize=13, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    print(f"Saved: {save_path}")
    return fig


# ── Figure 2: Per-dimension Failure Ratio (avg of TripAdvisor & Yelp2019) ─────
def plot_dimension_breakdown(avg_datasets=("TripAdvisor", "Yelp2019"),
                             save_path="dimension_breakdown_by_dataset.png"):
    fig, ax = plt.subplots(figsize=(12, 5.5))
    n_dims = len(DIMS)
    n_models = len(MODELS)
    x_m = np.arange(n_models)
    width = 0.14

    DIM_LEGEND = [
        "D1: Preference Hallucination",
        "D2: Direct Contradiction",
        "D3: Temporal Inconsistency",
        "D4: Behavioral Exaggeration",
        "D5: Stereotypical Bias",
    ]
    DIM_COLORS = ["#4C78A8", "#F58518", "#E45756", "#72B7B2", "#B279A2"]

    for d in range(n_dims):
        vals = []
        for i, model in enumerate(MODELS):
            avg = np.mean([dim_data_by_dataset[ds][model][d] for ds in avg_datasets])
            vals.append(avg)
        offset = (d - (n_dims - 1) / 2) * width
        rects = ax.bar(x_m + offset, vals, width, label=DIM_LEGEND[d], color=DIM_COLORS[d], edgecolor="white")
        for rect, v in zip(rects, vals):
            if v > 0:
                ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.8,
                        f"{v:.0f}", ha="center", va="bottom", fontweight="bold", fontsize=16)

    MODEL_SHORT = ["GPT-4.1", "GPT-4o", "Mistral-7B", "Qwen3-8B", "Gemma3-27B", "Kimi-K2"]

    ax.set_xticks(x_m)
    ax.set_xticklabels(MODEL_SHORT, fontsize=16, rotation=0, ha="center")
    ax.set_ylabel("Failure Ratio (%)", fontsize=24)
    ax.set_ylim(0, 55)
    ax.tick_params(axis='y', labelsize=20)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=14, ncol=2)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    print(f"Saved: {save_path}")
    return fig


if __name__ == "__main__":
    plot_unfaithful_ratio()
    plot_dimension_breakdown()
    plt.show()
