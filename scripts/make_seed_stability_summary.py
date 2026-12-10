"""Reconstruct summary tables for the supplementary fixed-fold seed-stability runs.

The original training notebook for these legacy runs is not present. This script
therefore treats the committed per-seed JSON artifacts as the source of record and
only derives summary statistics from them. It does not train models.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
SEED_DIR = ROOT / "results" / "supplementary" / "seed_stability"
SUMMARY_OUT = SEED_DIR / "seed_stability_summary.csv"
PAIRED_OUT = SEED_DIR / "seed_stability_paired.csv"

MODEL_FILES = {
    "cnn_rand": "cnn_rand_seed{}.json",
    "mr_finetune": "mr_finetune_seed{}.json",
}
METRICS = {
    "test_accuracy": "accuracy",
    "test_f1_macro": "f1_macro",
    "test_neg_recall": "negative_recall",
}

rows = []
for model, pattern in MODEL_FILES.items():
    for seed in range(5):
        path = SEED_DIR / pattern.format(seed)
        with path.open() as handle:
            payload = json.load(handle)
        rows.append({
            "model": model,
            "seed": seed,
            "n_test": payload["n_test"],
            "dev_accuracy": payload["dev_accuracy"],
            "test_accuracy": payload["test_accuracy"],
            "test_f1_macro": payload["test_f1_macro"],
            "test_neg_recall": payload["test_neg_recall"],
        })

df = pd.DataFrame(rows)
summary_rows = []
for model, group in df.groupby("model", sort=False):
    row = {"model": model, "n_seeds": int(group["seed"].nunique()), "n_test": int(group["n_test"].iloc[0])}
    for source_metric, label in METRICS.items():
        row[f"{label}_mean_pct"] = group[source_metric].mean() * 100
        row[f"{label}_sd_pct"] = group[source_metric].std(ddof=1) * 100
    summary_rows.append(row)
summary = pd.DataFrame(summary_rows)
summary.to_csv(SUMMARY_OUT, index=False)

paired_rows = []
pivot = df.pivot(index="seed", columns="model")
for source_metric, label in METRICS.items():
    values = pivot[source_metric].sort_index()
    a = values["mr_finetune"].to_numpy()
    b = values["cnn_rand"].to_numpy()
    diff = a - b
    try:
        wilcoxon_p = wilcoxon(a, b).pvalue
    except ValueError:
        wilcoxon_p = np.nan
    paired_rows.append({
        "model_a": "mr_finetune",
        "model_b": "cnn_rand",
        "metric": label,
        "mean_diff_pp": diff.mean() * 100,
        "sd_diff_pp": diff.std(ddof=1) * 100,
        "wins": int((diff > 0).sum()),
        "n_pairs": int(len(diff)),
        "ttest_p": ttest_rel(a, b).pvalue,
        "wilcoxon_p": wilcoxon_p,
    })
paired = pd.DataFrame(paired_rows)
paired.to_csv(PAIRED_OUT, index=False)

print(f"wrote {SUMMARY_OUT}")
print(f"wrote {PAIRED_OUT}")
print(summary.round(3).to_string(index=False))
print(paired.round(4).to_string(index=False))
