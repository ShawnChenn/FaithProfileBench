#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Scatter plot: Recommendation Utility (NDCG@10) vs Unfaithfulness Rate (%)
One subplot per dataset, with linear regression line.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# ── Data extracted from the bar chart & table ────────────────────────────────
# Models (same order across all datasets)
MODELS = [
    "GPT-4.1",
    "GPT-4o",
    "Mistral-7B",
    "Qwen3-8B-thinking",
    "Gemma3-27B-IT",
    "Kimi-K2-Instruct-0905",
]

MODEL_MARKERS = {
    "GPT-4.1":               "o",
    "GPT-4o":                "s",
    "Mistral-7B":            "^",
    "Qwen3-8B-thinking":     "D",
    "Gemma3-27B-IT":         "p",
    "Kimi-K2-Instruct-0905": "*",
}

MODEL_COLORS = {
    "GPT-4.1":               "#1f77b4",
    "GPT-4o":                "#ff7f0e",
    "Mistral-7B":            "#d62728",
    "Qwen3-8B-thinking":     "#17becf",
    "Gemma3-27B-IT":         "#2ca02c",
    "Kimi-K2-Instruct-0905": "#9467bd",
}

# Unfaithfulness Rate (%) — from bar chart
unfaithful_rate = {
    "TripAdvisor": {
        "GPT-4.1": 35, "GPT-4o": 52, "Mistral-7B": 48,
        "Qwen3-8B-thinking": 36, "Gemma3-27B-IT": 54, "Kimi-K2-Instruct-0905": 38,
    },
    "Yelp2019": {
        "GPT-4.1": 34, "GPT-4o": 64, "Mistral-7B": 69,
        "Qwen3-8B-thinking": 45, "Gemma3-27B-IT": 49, "Kimi-K2-Instruct-0905": 24,
    },
    "Amazon Movies&TV": {
        "GPT-4.1": 44, "GPT-4o": 53, "Mistral-7B": 39,
        "Qwen3-8B-thinking": 42, "Gemma3-27B-IT": 40, "Kimi-K2-Instruct-0905": 36,
    },
}

# NDCG@10 — from the table
ndcg = {
    "TripAdvisor": {
        "GPT-4.1": 0.1322, "GPT-4o": 0.1618, "Mistral-7B": 0.1276,
        "Qwen3-8B-thinking": 0.1127, "Gemma3-27B-IT": 0.1256, "Kimi-K2-Instruct-0905": 0.1833,
    },
    "Yelp2019": {
        "GPT-4.1": 0.0996, "GPT-4o": 0.1081, "Mistral-7B": 0.0941,
        "Qwen3-8B-thinking": 0.0813, "Gemma3-27B-IT": 0.0988, "Kimi-K2-Instruct-0905": 0.1265,
    },
    "Amazon Movies&TV": {
        "GPT-4.1": 0.3428, "GPT-4o": 0.3155, "Mistral-7B": 0.3060,
        "Qwen3-8B-thinking": 0.2907, "Gemma3-27B-IT": 0.3093, "Kimi-K2-Instruct-0905": 0.3455,
    },
}

DATASETS = ["TripAdvisor", "Yelp2019", "Amazon Movies&TV"]

# ── Plot ─────────────────────────────────────────────────────────────────────
def plot_scatter(save_path="scatter_utility_vs_unfaithful.png"):
    ds = "TripAdvisor"
    fig, ax = plt.subplots(figsize=(8, 6.5))

    x_vals = np.array([ndcg[ds][m] for m in MODELS])
    y_vals = np.array([unfaithful_rate[ds][m] for m in MODELS])

    # Scatter points
    for m in MODELS:
        ax.scatter(
            ndcg[ds][m], unfaithful_rate[ds][m],
            marker=MODEL_MARKERS[m],
            color=MODEL_COLORS[m],
            s=180, zorder=5, edgecolors="white", linewidth=1.2,
        )

    # Linear regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(x_vals, y_vals)
    x_fit = np.linspace(x_vals.min() - 0.005, x_vals.max() + 0.005, 100)
    y_fit = slope * x_fit + intercept
    ax.plot(x_fit, y_fit, "--", color="#888888", linewidth=2.0, alpha=0.8)

    # Spearman correlation
    spearman_r, spearman_p = stats.spearmanr(x_vals, y_vals)
    ax.text(
        0.05, 0.95,
        f"Spearman ρ = {spearman_r:.3f}\np = {spearman_p:.3f}",
        transform=ax.transAxes,
        fontsize=13, fontweight="bold", va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                  edgecolor="#cccccc", alpha=0.9),
    )

    # Annotate model names near points
    DISPLAY_NAMES = {m: m for m in MODELS}
    DISPLAY_NAMES["Kimi-K2-Instruct-0905"] = "Kimi-K2-\nInstruct-0905"
    for m in MODELS:
        x_pt = ndcg[ds][m]
        y_pt = unfaithful_rate[ds][m]
        ax.annotate(
            DISPLAY_NAMES[m], (x_pt, y_pt),
            fontsize=11, fontweight="bold",
            xytext=(6, 6), textcoords="offset points",
            color=MODEL_COLORS[m],
        )

    ax.set_xlabel("NDCG@10", fontsize=16, fontweight="bold")
    ax.set_ylabel("Unfaithfulness Rate (%)", fontsize=16, fontweight="bold")
    ax.set_title(ds, fontsize=18, fontweight="bold", pad=12)
    ax.tick_params(axis="both", labelsize=13)
    ax.grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=200)
    print(f"Saved: {save_path}")
    return fig


if __name__ == "__main__":
    plot_scatter()
    plt.show()
