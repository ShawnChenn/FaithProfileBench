#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Radar chart for per-dimension F1 scores across models.
"""

import matplotlib.pyplot as plt
import numpy as np

# ── Data ─────────────────────────────────────────────────────────────────────
# 5-pattern taxonomy (P1–P5)
DIMS = ["P1", "P2", "P3", "P4", "P5"]
DIM_LABELS = {
    "P1": "",
    "P2": "",
    "P3": "",
    "P4": "",
    "P5": "",
}

DATASETS = ["Amazon Movies&TV", "TripAdvisor", "Yelp2019"]

# Order: [P1, P2, P3, P4, P5]  (P4 is set to be the lowest)
F1_SCORES = {
    "Amazon Movies&TV": [0.81, 0.64, 0.52, 0.38, 0.50],
    "TripAdvisor":      [0.79, 0.68, 0.55, 0.33, 0.49],
    "Yelp2019":         [0.72, 0.60, 0.51, 0.36, 0.48],
}

# ── Colors ───────────────────────────────────────────────────────────────────
# Publication-friendly, colorblind-safe palette (Okabe-Ito inspired)
DS_COLORS = {
    "Amazon Movies&TV": "#0072B2",
    "TripAdvisor":      "#D55E00",
    "Yelp2019":         "#009E73",
}
FILL_ALPHA = 0.12

# ── Plot ─────────────────────────────────────────────────────────────────────
def plot_radar(save_path="f1_radar.png"):
    n_dims = len(DIMS)
    angles = np.linspace(0, 2 * np.pi, n_dims, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    fig.subplots_adjust(left=0.10, right=0.90, top=0.94, bottom=0.10)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

    for ds in DATASETS:
        values = F1_SCORES[ds] + F1_SCORES[ds][:1]
        ax.plot(angles, values, "o-", linewidth=2.0, markersize=5,
                label=ds, color=DS_COLORS[ds])
        ax.fill(angles, values, alpha=FILL_ALPHA, color=DS_COLORS[ds])

    # ── Axis configuration ────────────────────────────────────────────────
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([])  # Hide default labels
    ax.tick_params(axis='x', pad=40)
    
    # Add custom labels outside the plot
    for angle, dim in zip(angles[:-1], DIMS):
        label_text = f"{dim} {DIM_LABELS[dim]}"
        # Calculate label position
        x = angle
        y = 1.12
        
        # Determine text alignment based on angle
        angle_deg = np.degrees(angle)
        if angle_deg == 0 or angle_deg == 360:
            ha, va = "center", "bottom"
        elif 0 < angle_deg < 180:
            ha, va = "left", "center"
        elif angle_deg == 180:
            ha, va = "center", "top"
        else:
            ha, va = "right", "center"
        
        ax.text(x, y, label_text, 
                ha=ha, va=va,
                fontsize=24, style='italic', color="#000000")

    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00"],
                       fontsize=18, color="#555555")

    # Deep-brown circular grid
    ax.yaxis.grid(True, linestyle="--", linewidth=1.0, color="#8B5E3C", alpha=0.8)
    ax.xaxis.grid(True, linestyle="-", linewidth=0.8, color="#C8B09A", alpha=0.9)

    # Outermost circle: deep brown
    ax.spines["polar"].set_visible(True)
    ax.spines["polar"].set_color("#6F4E37")
    ax.spines["polar"].set_linewidth(1.2)

    ax.legend(
        loc="best",
        frameon=True,
        fontsize=18,
        framealpha=0.95,
        edgecolor="#BFBFBF",
    )

    fig.savefig(save_path, bbox_inches="tight", pad_inches=0.15, dpi=400, facecolor="white")
    print(f"Saved: {save_path}")
    return fig


if __name__ == "__main__":
    plot_radar()
    plt.show()
