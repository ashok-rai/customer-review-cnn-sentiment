"""Recreate the paired fold-level CNN-rand vs CNN-non-static figure.

This is a plotting script only; it reads committed CSV artifacts and does not train models.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures" / "cr_word2vec_paired_runs.png"

base = (
    pd.read_csv(RES / "cr_ablation_cv.csv")
    .query("model == 'cnn_rand'")
    .groupby("fold")["accuracy"]
    .mean()
    .sort_index()
    * 100
)
nonstatic = (
    pd.read_csv(RES / "cr_word2vec_cv.csv")
    .query("model == 'cnn_nonstatic'")
    .groupby("fold")["accuracy"]
    .mean()
    .sort_index()
    * 100
)

if not base.index.equals(nonstatic.index):
    raise ValueError("CNN-rand and CNN-non-static fold indices do not match")

folds = base.index.to_numpy() + 1
diff = nonstatic - base
mean_gap = diff.mean()
ymin = min(base.min(), nonstatic.min()) - 1.0
ymax = max(base.max(), nonstatic.max()) + 1.0

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)

axes[0].plot(folds, base, marker="o", color="#777777")
axes[0].set_title("CNN-rand")
axes[0].set_xlabel("fold")
axes[0].set_ylabel("test accuracy (%)")
axes[0].set_ylim(ymin, ymax)
axes[0].set_xticks(folds)

axes[1].plot(folds, nonstatic, marker="o", color="#1f77b4")
axes[1].set_title("CNN-non-static")
axes[1].set_xlabel("fold")
axes[1].set_xticks(folds)

for fold, low, high in zip(folds, base, nonstatic):
    axes[2].plot([fold, fold], [low, high], color="#1f77b4", linewidth=2, alpha=0.9)
axes[2].plot(folds, base, marker="o", linestyle="--", color="#777777", label="CNN-rand")
axes[2].plot(folds, nonstatic, marker="o", color="#1f77b4", label="CNN-non-static")
axes[2].set_title(f"Paired gap: +{mean_gap:.2f} pp on average")
axes[2].set_xlabel("fold")
axes[2].set_xticks(folds)
axes[2].legend(frameon=False, loc="lower left")

for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
fig.savefig(FIG, dpi=180, bbox_inches="tight")
print(f"wrote {FIG}; mean paired gap {mean_gap:.3f} pp")
