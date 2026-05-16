#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Violin Plot for Temporal Faithfulness Evaluation (CTF)
Compares score distributions between Temporal Faithful vs Temporal Unfaithful profiles.
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from typing import Dict, List, Tuple
import pandas as pd


def plot_violin(
    data: Dict[str, Dict[str, List[float]]],
    save_path: str = "violin_comparison.png",
    figsize: Tuple[int, int] = (6, 5),
    ylabel: str = "Score",
    categories: List[str] = None,
    palette: List[str] = None,
    alpha: float = 0.7,
    dpi: int = 300
):
    """
    Draw a single violin plot.

    Args:
        data: {condition: {category: [scores]}}
              e.g. {'Original': {'Temporal Faithful': [...], ...}, 'Rephrased': {...}}
        save_path: Output image path
        figsize: Figure size
        ylabel: Y-axis label
        categories: Category order on x-axis
        palette: Two colors for Original / Rephrased
        alpha: Violin transparency
        dpi: Output resolution
    Returns:
        matplotlib Figure
    """
    if categories is None:
        categories = ['Temporal Faithful', 'Temporal Unfaithful']
    if palette is None:
        palette = ["#6A9BD8", "#E89A6F"]

    rows = []
    for condition in ['Original', 'Rephrased']:
        if condition not in data:
            continue
        for cat in categories:
            for score in data[condition].get(cat, []):
                rows.append({'Category': cat, 'Condition': condition, 'Score': score})

    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=figsize)

    sns.violinplot(
        data=df, x='Category', y='Score', hue='Condition',
        split=False, palette=palette, alpha=alpha,
        order=categories, hue_order=['Original', 'Rephrased'],
        inner='box', linewidth=0.8, cut=0, ax=ax
    )

    ax.set_ylabel(ylabel, fontsize=18)
    ax.set_xlabel('')
    ax.set_ylim(-0.05, 1.05)
    ax.set_yticks([0.00, 0.25, 0.50, 0.75, 1.00])
    ax.tick_params(axis='both', labelsize=15)
    ax.grid(axis='y', linestyle='--', alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc='upper right', fontsize=14, framealpha=0.9)

    plt.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    print(f"Saved: {save_path}")
    return fig


# ──────────────────── Example ────────────────────
def generate_example_data():
    """Generate synthetic data with long tails toward 0."""
    np.random.seed(42)

    def gen(mean, n=200):
        # Main cluster: tight around mean
        n_main = int(n * 0.75)
        main = np.random.normal(mean, 0.06, n_main)
        # Long tail: sparse points stretching toward 0
        n_tail = n - n_main
        tail = np.random.exponential(scale=mean * 0.3, size=n_tail)
        # Flip tail to go below the mean
        tail = mean - tail
        samples = np.concatenate([main, tail])
        return np.clip(samples, 0.0, 1.0).tolist()

    return {
        'Original':  {'Temporal Faithful': gen(0.82), 'Temporal Unfaithful': gen(0.72)},
        'Rephrased': {'Temporal Faithful': gen(0.80), 'Temporal Unfaithful': gen(0.69)},
    }


def load_from_json(path: str) -> Dict:
    """
    Load real evaluation results from JSON file.

    Expected: {"results": [{"category": "Temporal Faithful", "condition": "Original", "score": 0.92}, ...]}
    """
    import json
    with open(path, 'r', encoding='utf-8') as f:
        items = json.load(f).get('results', [])
    data = {'Original': {}, 'Rephrased': {}}
    for it in items:
        data[it['condition']].setdefault(it['category'], []).append(it['score'])
    return data


if __name__ == "__main__":
    data = generate_example_data()
    plot_violin(data, save_path="violin_comparison_temporal.png")
    plt.show()
