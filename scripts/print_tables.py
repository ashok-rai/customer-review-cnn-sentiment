"""Print every curated customer-review results table without training.

Usage from the repository root:
    python scripts/print_tables.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 30)


def mean_std(df: pd.DataFrame) -> pd.DataFrame:
    out = df.groupby("model")[["accuracy", "f1_macro"]].agg(["mean", "std"]) * 100
    out.columns = [f"{metric}_{stat}" for metric, stat in out.columns]
    return out.round(2)


print("== Linear baselines + CNN-rand reproduction (10-fold CV, %) ==")
base = pd.read_csv(RES / "cr_baseline_cv.csv")
cnn = pd.read_csv(RES / "cr_cnn_rand_cv.csv")
print(mean_std(pd.concat([base, cnn], ignore_index=True)))

print("\n== Ablation (mean ± sample SD over 10 folds, seeds averaged, %) ==")
ablation = pd.read_csv(RES / "cr_ablation_summary.csv")
metric_cols = [c for c in ablation.columns if c != "model" and c != "n_seeds"]
print(ablation.set_index("model")[metric_cols].mul(100).round(2))

print("\n== Ablation paired tests ==")
print(pd.read_csv(RES / "cr_paired_tests.csv").round(4))

print("\n== Word2vec CNN variants (3 seeds × 10 folds, %) ==")
print(pd.read_csv(RES / "cr_word2vec_summary.csv").set_index("model").round(2))

print("\n== Word2vec paired tests ==")
print(pd.read_csv(RES / "cr_word2vec_paired.csv").round(4))

summary_path = RES / "summary_metrics.csv"
if summary_path.exists():
    print("\n== Consolidated summary metrics ==")
    print(pd.read_csv(summary_path).round(2))

seed_summary = RES / "supplementary" / "seed_stability" / "seed_stability_summary.csv"
seed_paired = RES / "supplementary" / "seed_stability" / "seed_stability_paired.csv"
if seed_summary.exists():
    print("\n== Supplementary fixed-fold seed stability (%) ==")
    print(pd.read_csv(seed_summary).round(2))
    print("\nSupplementary paired-by-seed comparisons:")
    print(pd.read_csv(seed_paired).round(4))
