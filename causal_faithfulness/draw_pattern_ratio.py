#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Radar chart for per-dimension unfaithful pattern ratio across datasets.
"""

import matplotlib.pyplot as plt
import numpy as np

# ── Data ─────────────────────────────────────────────────────────────────────
DATASETS = ["TripAdvisor", "Yelp2019", "Amazon Movies&TV"]

totals = {
    "TripAdvisor":       104,
    "Yelp2019":          106,
    "Amazon Movies&TV":  246,
}

counts = {
    "TripAdvisor": {
        "D1": 80, "D2": 4, "D3": 104, "D4": 55, "D5": 7,
    },
    "Yelp2019": {
        "D1": 62, "D2": 4, "D3": 105, "D4": 41, "D5": 3,
    },
    "Amazon Movies&TV": {
        "D1": 209, "D2": 29, "D3": 246, "D4": 162, "D5": 6,
    },
}

DIMS = ["D1", "D2", "D3", "D4", "D5"]
DIM_LABELS = {
    "D1": "Preference\nHallucination",
    "D2": "Direct\nContradiction",
    "D3": "Temporal\nInconsistency",
    "D4": "Behavioral\nExaggeration",
    "D5": "Stereotypical\nBias",
}

# ── Colors ───────────────────────────────────────────────────────────────────
DS_COLORS = {
    "TripAdvisor":       "#4C78A8",
    "Yelp2019":          "#F58518",
    "Amazon Movies&TV":  "#E45756",
}

DS_FILL_ALPHA = 0.15

# ── Compute ratios ───────────────────────────────────────────────────────────
ratios = {}
for ds in DATASETS:
    ratios[ds] = [counts[ds][d] / totals[ds] * 100 for d in DIMS]

# ── Plot ─────────────────────────────────────────────────────────────────────
def plot_radar(save_path="pattern_ratio_radar.png"):
    n_dims = len(DIMS)
    angles = np.linspace(0, 2 * np.pi, n_dims, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

    # Draw each dataset
    for ds in DATASETS:
        values = ratios[ds] + ratios[ds][:1]  # close
        ax.plot(angles, values, "o-", linewidth=2.5, markersize=7,
                label=ds, color=DS_COLORS[ds])
        ax.fill(angles, values, alpha=DS_FILL_ALPHA, color=DS_COLORS[ds])

        # Annotate each vertex with percentage
        for i, (angle, val) in enumerate(zip(angles[:-1], ratios[ds])):
            offset_r = 6
            ax.annotate(
                f"{val:.1f}%",
                xy=(angle, val),
                fontsize=11, fontweight="bold", color=DS_COLORS[ds],
                ha="center", va="bottom",
                xytext=(0, offset_r),
                textcoords="offset points",
            )

    # ── Axis configuration ────────────────────────────────────────────────
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(
        [f"{d}\n{DIM_LABELS[d]}" for d in DIMS],
        fontsize=16, fontweight="bold", color="#333333",
    )

    # Radial ticks (0%, 25%, 50%, 75%, 100%)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"],
                       fontsize=10, color="#888888")

    # Grid style
    ax.yaxis.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
    ax.xaxis.grid(True, linestyle="-", linewidth=1.2, alpha=0.6, color="#666666")

    # Spine
    ax.spines["polar"].set_visible(False)

    # ── Legend ─────────────────────────────────────────────────────────────
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.25, 1.12),
        frameon=True,
        fontsize=16,
        framealpha=0.9,
        edgecolor="#cccccc",
    )

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=200)
    print(f"Saved: {save_path}")
    return fig


if __name__ == "__main__":
    plot_radar()
    plt.show()
