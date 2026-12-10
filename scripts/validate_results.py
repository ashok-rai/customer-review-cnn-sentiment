"""Validate the committed customer-review experiment artifacts.

This validation is intentionally non-training: it checks file presence, schemas,
row counts, internal numerical consistency, figure existence, supplementary
artifacts, and notebook JSON. It exits nonzero if any check fails.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIGURES = ROOT / "figures"
NOTEBOOK = ROOT / "notebooks" / "customer_review.ipynb"

errors = []
checks = 0


def check(condition, message):
    global checks
    checks += 1
    if not condition:
        errors.append(message)


def close(actual, expected, tolerance, message):
    global checks
    checks += 1
    if not np.isfinite(actual) or not np.isfinite(expected) or abs(actual - expected) > tolerance:
        errors.append(f"{message}: expected {expected!r}, got {actual!r}")


def read_result(name):
    return pd.read_csv(RES / name)


def validate_file_table(name, expected_rows, required_columns):
    path = RES / name
    check(path.exists(), f"missing {path}")
    if not path.exists():
        return None
    df = read_result(name)
    check(len(df) == expected_rows, f"{name}: expected {expected_rows} rows, got {len(df)}")
    missing = [c for c in required_columns if c not in df.columns]
    check(not missing, f"{name}: missing columns {missing}")
    return df


base = validate_file_table("cr_baseline_cv.csv", 20, ["model", "fold", "accuracy", "f1_macro"])
cnn_rand = validate_file_table("cr_cnn_rand_cv.csv", 10, ["model", "fold", "accuracy", "f1_macro", "paper_accuracy"])
transfer = validate_file_table("cr_transfer_mr.csv", 50, ["model", "setting", "seed", "fold", "accuracy", "f1_macro"])
ablation = validate_file_table("cr_ablation_cv.csv", 190, ["model", "seed", "fold", "accuracy", "f1_macro", "neg_recall", "dev_acc"])
ablation_summary = validate_file_table("cr_ablation_summary.csv", 10, ["model", "accuracy_mean", "accuracy_sd", "f1_macro_mean", "f1_macro_sd"])
paired = validate_file_table("cr_paired_tests.csv", 14, ["model_a", "model_b", "metric", "mean_diff_pp", "wins", "ttest_p", "wilcoxon_p"])
w2v = validate_file_table("cr_word2vec_cv.csv", 60, ["model", "seed", "fold", "accuracy", "f1_macro", "neg_recall", "dev_acc", "vocab", "in_w2v"])
w2v_summary = validate_file_table("cr_word2vec_summary.csv", 3, ["model", "accuracy_mean", "accuracy_std", "f1_macro_mean", "f1_macro_std", "paper_accuracy"])
w2v_paired = validate_file_table("cr_word2vec_paired.csv", 6, ["model_a", "model_b", "metric", "mean_diff_pp", "wins", "ttest_p", "wilcoxon_p"])
oof = validate_file_table("cr_oof_seed0.csv", 18825, ["idx", "model", "y_true", "p_pos"])

for name, df in [
    ("cr_baseline_cv.csv", base),
    ("cr_cnn_rand_cv.csv", cnn_rand),
    ("cr_transfer_mr.csv", transfer),
    ("cr_ablation_cv.csv", ablation),
    ("cr_word2vec_cv.csv", w2v),
]:
    if df is not None:
        for metric in ["accuracy", "f1_macro"]:
            check(df[metric].between(0, 1).all(), f"{name}: {metric} values must be fractions in [0, 1]")

if base is not None:
    expected_baseline = {
        ("tfidf_logreg", "accuracy"): 0.7848538292228681,
        ("tfidf_logreg", "f1_macro"): 0.7393784287676862,
        ("nbsvm", "accuracy"): 0.8015816355324793,
        ("nbsvm", "f1_macro"): 0.7668474892386727,
    }
    means = base.groupby("model")[["accuracy", "f1_macro"]].mean()
    for (model, metric), expected in expected_baseline.items():
        close(means.loc[model, metric], expected, 1e-8, f"baseline {model} {metric} mean")

if cnn_rand is not None:
    close(cnn_rand["accuracy"].mean(), 0.7909694395846267, 1e-8, "CNN-rand reproduction accuracy mean")
    close(cnn_rand["f1_macro"].mean(), 0.7675826611993981, 1e-8, "CNN-rand reproduction macro-F1 mean")
    check((cnn_rand["paper_accuracy"] == 79.8).all(), "CNN-rand paper reference should be 79.8 on every row")

if ablation is not None and ablation_summary is not None:
    metrics = ["accuracy", "f1_macro", "neg_recall"]
    fm = ablation.groupby(["model", "fold"], as_index=False)[metrics].mean()
    stored = ablation_summary.set_index("model")
    for model in stored.index:
        if model == "majority_floor":
            continue
        vals = fm[fm["model"] == model]
        check(len(vals) == 10, f"ablation {model}: expected 10 fold rows after seed averaging, got {len(vals)}")
        for metric in metrics:
            close(stored.loc[model, f"{metric}_mean"], vals[metric].mean(), 2e-7, f"ablation {model} {metric} mean")
            close(stored.loc[model, f"{metric}_sd"], vals[metric].std(ddof=1), 2e-7, f"ablation {model} {metric} sd")
    close(stored.loc["majority_floor", "accuracy_mean"], 0.6375, 1e-8, "majority-floor accuracy")

    def validate_paired_file(paired_df, fold_metrics, label):
        for row in paired_df.itertuples(index=False):
            a = fold_metrics.query("model == @row.model_a").sort_values("fold")[row.metric].to_numpy()
            b = fold_metrics.query("model == @row.model_b").sort_values("fold")[row.metric].to_numpy()
            check(len(a) == 10 and len(b) == 10, f"{label}: {row.model_a}/{row.model_b} {row.metric} should have 10 paired values")
            if len(a) != 10 or len(b) != 10:
                continue
            diff = a - b
            close(row.mean_diff_pp, diff.mean() * 100, 2e-5, f"{label}: {row.model_a} vs {row.model_b} {row.metric} mean diff")
            close(float(row.wins), float((diff > 0).sum()), 0.1, f"{label}: {row.model_a} vs {row.model_b} {row.metric} wins")
            close(row.ttest_p, ttest_rel(a, b).pvalue, 2e-6, f"{label}: {row.model_a} vs {row.model_b} {row.metric} t-test p")
            close(row.wilcoxon_p, wilcoxon(a, b).pvalue, 2e-6, f"{label}: {row.model_a} vs {row.model_b} {row.metric} Wilcoxon p")

    if paired is not None:
        validate_paired_file(paired, fm, "ablation paired tests")

if w2v is not None and ablation is not None and w2v_summary is not None:
    cols = ["accuracy", "f1_macro", "neg_recall"]
    base_rows = ablation.query("model == 'cnn_rand'")[["model", "seed", "fold"] + cols]
    combined = pd.concat([base_rows, w2v[["model", "seed", "fold"] + cols]], ignore_index=True)
    fm_w2v = combined.groupby(["model", "fold"], as_index=False)[cols].mean()
    stored_w2v = w2v_summary.set_index("model")
    for model in ["cnn_rand", "cnn_static", "cnn_nonstatic"]:
        vals = fm_w2v[fm_w2v["model"] == model]
        check(len(vals) == 10, f"word2vec {model}: expected 10 fold rows, got {len(vals)}")
        for metric in cols:
            close(stored_w2v.loc[model, f"{metric}_mean"], vals[metric].mean() * 100, 0.051, f"word2vec {model} {metric} mean")
            close(stored_w2v.loc[model, f"{metric}_std"], vals[metric].std(ddof=1) * 100, 0.051, f"word2vec {model} {metric} std")
    if w2v_paired is not None:
        validate_paired_file(w2v_paired, fm_w2v, "word2vec paired tests")

if transfer is not None:
    check((transfer["setting"] == "MR→CR").all(), "transfer artifact should only contain MR→CR rows")
    counts = transfer.groupby("model").size().to_dict()
    check(counts.get("tfidf_logreg") == 10, "transfer tfidf_logreg should have 10 rows")
    check(counts.get("nbsvm") == 10, "transfer nbsvm should have 10 rows")
    check(counts.get("cnn_rand") == 30, "transfer cnn_rand should have 30 rows (3 seeds × 10 folds)")

if oof is not None:
    check(oof["idx"].nunique() == 3765, f"OOF artifact should cover 3,765 unique sentences, got {oof['idx'].nunique()}")
    check(oof["model"].nunique() == 5, f"OOF artifact should cover 5 CNN variants, got {oof['model'].nunique()}")
    check(oof["p_pos"].between(0, 1).all(), "OOF probabilities must be in [0, 1]")

summary_path = RES / "summary_metrics.csv"
check(summary_path.exists(), "missing derived results/summary_metrics.csv; run scripts/build_summary_metrics.py")
if summary_path.exists():
    summary = pd.read_csv(summary_path)
    check(len(summary) == 19, f"summary_metrics.csv: expected 19 rows, got {len(summary)}")
    required = {"experiment_family", "model", "accuracy_mean_pct", "f1_macro_mean_pct", "evaluation_protocol", "source_artifact"}
    check(required.issubset(summary.columns), f"summary_metrics.csv missing columns {sorted(required - set(summary.columns))}")
    selected = summary.query("experiment_family == 'word2vec_reproduction' and model == 'cnn_nonstatic'")
    check(len(selected) == 1, "summary_metrics.csv should contain exactly one word2vec cnn_nonstatic row")
    if len(selected) == 1:
        close(selected.iloc[0]["accuracy_mean_pct"], 83.2, 0.06, "consolidated cnn_nonstatic accuracy")
    selected = summary.query("experiment_family == 'transfer_and_imbalance_ablation' and model == 'cnn_mr_finetune'")
    check(len(selected) == 1, "summary_metrics.csv should contain exactly one cnn_mr_finetune row")
    if len(selected) == 1:
        close(selected.iloc[0]["accuracy_mean_pct"], 80.5, 0.06, "consolidated MR fine-tune accuracy")

seed_dir = RES / "supplementary" / "seed_stability"
for pattern, label in [("cnn_rand_seed{}.json", "CNN-rand"), ("mr_finetune_seed{}.json", "MR fine-tune")]:
    files = [seed_dir / pattern.format(seed) for seed in range(5)]
    check(all(p.exists() for p in files), f"supplementary {label}: expected five seed JSON files")

seed_summary_path = seed_dir / "seed_stability_summary.csv"
seed_paired_path = seed_dir / "seed_stability_paired.csv"
check(seed_summary_path.exists(), "missing supplementary seed_stability_summary.csv; run scripts/make_seed_stability_summary.py")
check(seed_paired_path.exists(), "missing supplementary seed_stability_paired.csv; run scripts/make_seed_stability_summary.py")
if seed_summary_path.exists():
    seed_summary = pd.read_csv(seed_summary_path).set_index("model")
    expected_seed = {
        ("cnn_rand", "accuracy_mean_pct"): 78.358,
        ("cnn_rand", "f1_macro_mean_pct"): 75.648,
        ("mr_finetune", "accuracy_mean_pct"): 78.937,
        ("mr_finetune", "f1_macro_mean_pct"): 76.835,
    }
    for (model, metric), expected in expected_seed.items():
        close(seed_summary.loc[model, metric], expected, 0.02, f"supplementary {model} {metric}")
if seed_paired_path.exists():
    seed_paired = pd.read_csv(seed_paired_path)
    acc = seed_paired.query("metric == 'accuracy'")
    check(len(acc) == 1, "supplementary paired table should contain one accuracy row")
    if len(acc) == 1:
        close(acc.iloc[0]["mean_diff_pp"], 0.5836, 0.02, "supplementary paired accuracy difference")

for figure in ["cr_class_balance.png", "cr_confusion_logreg.png", "cr_confusion_best_cnn.png", "cr_word2vec_paired_runs.png"]:
    path = FIGURES / figure
    check(path.exists() and path.stat().st_size > 1000, f"figure missing or suspiciously small: {path}")

check(NOTEBOOK.exists(), f"missing notebook {NOTEBOOK}")
if NOTEBOOK.exists():
    try:
        notebook = json.loads(NOTEBOOK.read_text())
        check(isinstance(notebook.get("cells"), list) and len(notebook["cells"]) >= 30, "notebook JSON should contain at least 30 cells")
        notebook_text = NOTEBOOK.read_text().lower()
        for phrase in ["professor", "movie notebook"]:
            check(phrase not in notebook_text, f"notebook still contains standalone-context wording: {phrase}")
    except Exception as exc:  # noqa: BLE001 - validation should report any parse failure
        errors.append(f"notebook JSON parse failed: {exc}")

if errors:
    print(f"FAILED: {len(errors)} validation error(s) across {checks} checks", file=sys.stderr)
    for error in errors:
        print(f"- {error}", file=sys.stderr)
    sys.exit(1)

print(f"OK: all artifact validation checks passed ({checks} checks)")
