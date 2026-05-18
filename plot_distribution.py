"""
Plot nested donut (sunburst-style) chart for dataset × pattern distribution.
Inner ring: 3 datasets
Outer ring: 5 unfaithfulness patterns per dataset
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ===== Data from analysis =====
datasets = ['Amazon\nMovies&TV', 'TripAdvisor', 'Yelp2019']
dataset_totals = [180, 101, 251]  # total samples per dataset

# Per dataset × pattern unfaithful counts
# Order: P1, P2, P3, P4, P5
pattern_counts = {
    'Amazon\nMovies&TV': [102, 157, 6, 3, 7],
    'TripAdvisor': [16, 56, 0, 39, 69],
    'Yelp2019': [54, 186, 8, 120, 222],
}

pattern_labels = [
    'P1: Content\nHallucination',
    'P2: Behavioral\nOvergeneralization',
    'P3: Unsupported\nAttribution',
    'P4: Temporal\nDistortion',
    'P5: Temporal\nEvolution',
]

# ===== Color Scheme (warm pastels, EMMA-style) =====
# Dataset colors (inner ring) - distinct soft hues
ds_colors = ['#66c2a5', '#fc8d62', '#8da0cb']  # teal, orange, blue-purple

# Pattern colors (outer ring) - 5 distinct warm pastels
pattern_base_colors = [
    '#e78ac3',  # P1 - pink
    '#a6d854',  # P2 - yellow-green
    '#ffd92f',  # P3 - gold
    '#e5c494',  # P4 - tan/warm
    '#b3b3b3',  # P5 - light gray
]

# Create lighter/darker shades per dataset for outer ring
from matplotlib.colors import to_rgba, to_hex

def lighten(color, factor=0.3):
    r, g, b, a = to_rgba(color)
    return to_hex((r + (1-r)*factor, g + (1-g)*factor, b + (1-b)*factor, a))

def darken(color, factor=0.2):
    r, g, b, a = to_rgba(color)
    return to_hex((r*(1-factor), g*(1-factor), b*(1-factor), a))

# Outer ring: for each dataset, use its dataset color blended with pattern colors
outer_colors = []
for di, ds in enumerate(datasets):
    for pi in range(5):
        # Blend dataset color with pattern color
        dr, dg, db, _ = to_rgba(ds_colors[di])
        pr, pg, pb, _ = to_rgba(pattern_base_colors[pi])
        # 40% dataset + 60% pattern
        blend = to_hex((dr*0.3 + pr*0.7, dg*0.3 + pg*0.7, db*0.3 + pb*0.7, 1.0))
        outer_colors.append(blend)

# ===== Build Donut Data =====
# Inner ring: dataset totals
inner_sizes = dataset_totals

# Outer ring: pattern counts per dataset (flattened)
outer_sizes = []
outer_labels = []
for ds in datasets:
    counts = pattern_counts[ds]
    for i, c in enumerate(counts):
        outer_sizes.append(max(c, 2))  # minimum 2 for visibility if 0
        outer_labels.append(pattern_labels[i])

# ===== Plot =====
fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(aspect="equal"))

# Outer ring (patterns)
wedges_outer, _ = ax.pie(
    outer_sizes,
    radius=1.3,
    colors=outer_colors,
    wedgeprops=dict(width=0.4, edgecolor='white', linewidth=1.5),
    startangle=90,
    counterclock=False,
)

# Inner ring (datasets)
wedges_inner, texts_inner = ax.pie(
    inner_sizes,
    radius=0.9,
    colors=ds_colors,
    wedgeprops=dict(width=0.4, edgecolor='white', linewidth=2),
    startangle=90,
    counterclock=False,
    labels=None,
)

# Add dataset labels on inner ring
total = sum(inner_sizes)
cumsum = 0
for i, (ds, size) in enumerate(zip(datasets, inner_sizes)):
    ang = 90 - (cumsum + size/2) / total * 360
    x = 0.7 * np.cos(np.radians(ang))
    y = 0.7 * np.sin(np.radians(ang))
    ax.text(x, y, ds, ha='center', va='center', fontsize=9, fontweight='bold',
            color='#333333')
    cumsum += size

# Add pattern count labels on outer ring (only for counts >= 30)
cumsum = 0
total_outer = sum(outer_sizes)
for i, (size, real_count) in enumerate(zip(outer_sizes, 
    [c for ds in datasets for c in pattern_counts[ds]])):
    ang = 90 - (cumsum + size/2) / total_outer * 360
    x = 1.1 * np.cos(np.radians(ang))
    y = 1.1 * np.sin(np.radians(ang))
    if real_count >= 30:
        ax.text(x, y, str(real_count), ha='center', va='center', fontsize=7,
                color='#444444')
    cumsum += size

# Legend for patterns
legend_patches = [mpatches.Patch(color=pattern_base_colors[i], label=pattern_labels[i].replace('\n', ' '))
                  for i in range(5)]
# Add dataset legend
ds_patches = [mpatches.Patch(color=ds_colors[i], label=datasets[i].replace('\n', ' '))
              for i in range(3)]

leg1 = ax.legend(handles=ds_patches, loc='upper left', bbox_to_anchor=(-0.15, 1.05),
                 title='Datasets', fontsize=8, title_fontsize=9, framealpha=0.9)
ax.add_artist(leg1)
ax.legend(handles=legend_patches, loc='upper right', bbox_to_anchor=(1.15, 1.05),
          title='Unfaithfulness Patterns', fontsize=8, title_fontsize=9, framealpha=0.9)

# Title
ax.set_title('Distribution of Unfaithfulness Patterns\nacross Datasets (N=532)',
             fontsize=14, fontweight='bold', pad=20)

# Center text
ax.text(0, 0, f'Total\n{sum(dataset_totals)}', ha='center', va='center',
        fontsize=16, fontweight='bold', color='#555555')

plt.tight_layout()
plt.savefig('e:/userprofile-bench/distribution_donut.png', dpi=200, bbox_inches='tight',
            facecolor='white')
plt.savefig('e:/userprofile-bench/distribution_donut.pdf', bbox_inches='tight',
            facecolor='white')
print("[OK] Saved: distribution_donut.png / .pdf")
plt.show()
