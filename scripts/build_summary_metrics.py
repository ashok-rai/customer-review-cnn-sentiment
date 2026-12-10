"""Build a consolidated, consistently formatted summary-metrics table.

This script only processes committed experiment artifacts; it does not train models.
All output metric columns are percentages.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "summary_metrics.csv"

PAPER_ACCURACY = {
    "tfidf_logreg": np.nan,
    "nbsvm": 81.8,
    "cnn_rand": 79.8,
    "cnn_static": 84.7,
    "cnn_nonstatic": 84.3,
}

METRICS = ["accuracy", "f1_macro", "neg_recall"]


def fold_level(df: pd.DataFrame) -> pd.DataFrame:
    """Average repeated seed runs within each fold before computing fold spread."""
    available = [c for c in METRICS if c in df.columns]
    return df.groupby(["model", "fold"], as_index=False)[available].mean()


def append_fold_rows(rows, df, family, protocol, source):
    # Paper-reference accuracy is meaningful only for direct reproduction rows.
    # It would be misleading on zero-shot transfer or modified ablation settings.
    paper_reproduction_family = family in {
        "baseline_reproduction",
        "cnn_rand_reproduction",
        "word2vec_reproduction",
    }
    fm = fold_level(df)
    for model, group in fm.groupby("model", sort=False):
        row = {
            "experiment_family": family,
            "model": model,
            "accuracy_mean_pct": group["accuracy"].mean() * 100,
            "accuracy_sd_pct": group["accuracy"].std(ddof=1) * 100,
            "f1_macro_mean_pct": group["f1_macro"].mean() * 100,
            "f1_macro_sd_pct": group["f1_macro"].std(ddof=1) * 100,
            "neg_recall_mean_pct": group["neg_recall"].mean() * 100 if "neg_recall" in group else np.nan,
            "neg_recall_sd_pct": group["neg_recall"].std(ddof=1) * 100 if "neg_recall" in group else np.nan,
            "n_folds": int(group["fold"].nunique()),
            "paper_accuracy_pct": PAPER_ACCURACY.get(model, np.nan) if paper_reproduction_family else np.nan,
            "evaluation_protocol": protocol,
            "source_artifact": source,
        }
        rows.append(row)


rows = []

append_fold_rows(
    rows,
    pd.read_csv(RES / "cr_baseline_cv.csv"),
    "baseline_reproduction",
    "stratified 10-fold CV; one run per fold",
    "results/cr_baseline_cv.csv",
)
append_fold_rows(
    rows,
    pd.read_csv(RES / "cr_cnn_rand_cv.csv"),
    "cnn_rand_reproduction",
    "stratified 10-fold CV; one CNN run per fold",
    "results/cr_cnn_rand_cv.csv",
)
append_fold_rows(
    rows,
    pd.read_csv(RES / "cr_transfer_mr.csv"),
    "mr_to_cr_zero_shot_transfer",
    "train on all MR; evaluate on the same 10 CR test folds; CNN seeds 0-2 averaged per fold",
    "results/cr_transfer_mr.csv",
)
# The word2vec comparison uses the same CNN-rand ablation rows as its reference,
# mirroring results/cr_word2vec_summary.csv.
ablation_raw = pd.read_csv(RES / "cr_ablation_cv.csv")
w2v_cols = ["model", "seed", "fold", "accuracy", "f1_macro", "neg_recall"]
w2v_combined = pd.concat([
    ablation_raw.query("model == 'cnn_rand'")[w2v_cols],
    pd.read_csv(RES / "cr_word2vec_cv.csv")[w2v_cols],
], ignore_index=True)
append_fold_rows(
    rows,
    w2v_combined,
    "word2vec_reproduction",
    "stratified 10-fold CV; seeds 0-2 averaged per fold",
    "results/cr_word2vec_cv.csv + CNN-rand rows from results/cr_ablation_cv.csv",
)
append_fold_rows(
    rows,
    ablation_raw,
    "transfer_and_imbalance_ablation",
    "stratified 10-fold CV; CNN seeds 0-2 averaged per fold; linear models one run per fold",
    "results/cr_ablation_cv.csv",
)

# The majority floor is not a trained model and is stored only in the original
# ablation summary artifact. Convert it to the same percentage units here.
ablation_summary = pd.read_csv(RES / "cr_ablation_summary.csv").set_index("model")
if "majority_floor" in ablation_summary.index:
    maj = ablation_summary.loc["majority_floor"]
    rows.append({
        "experiment_family": "reference_floor",
        "model": "majority_floor",
        "accuracy_mean_pct": maj["accuracy_mean"] * 100,
        "accuracy_sd_pct": np.nan,
        "f1_macro_mean_pct": maj["f1_macro_mean"] * 100,
        "f1_macro_sd_pct": np.nan,
        "neg_recall_mean_pct": 0.0,
        "neg_recall_sd_pct": np.nan,
        "n_folds": 10,
        "paper_accuracy_pct": np.nan,
        "evaluation_protocol": "always predict the positive class on each CR test fold",
        "source_artifact": "results/cr_ablation_summary.csv",
    })

summary = pd.DataFrame(rows)
numeric_cols = [c for c in summary.columns if c.endswith("_pct")]
summary[numeric_cols] = summary[numeric_cols].round(3)
summary.to_csv(OUT, index=False)
print(f"wrote {OUT} ({len(summary)} rows)")
