# Results artifact guide

This directory separates **raw experiment outputs**, **derived convenience artifacts**, and **supplementary legacy evidence**.

## Start here

| File | Purpose |
|---|---|
| `summary_metrics.csv` | Consolidated model summary in consistent percentage units. Best first stop for reading results. |
| `experiment_ledger.csv` | Machine-readable provenance mapping experiments to protocols, artifacts, hardware, and limitations. |

## Raw cross-validation artifacts

Metrics in these files are stored as fractions in `[0, 1]` unless noted otherwise.

| File | Rows | Contents |
|---|---:|---|
| `cr_baseline_cv.csv` | 20 | TF-IDF + logistic regression and NBSVM, 10 folds each |
| `cr_cnn_rand_cv.csv` | 10 | Original CNN-rand reproduction, one CNN run per fold |
| `cr_transfer_mr.csv` | 50 | Models trained on MR and evaluated zero-shot on CR test folds; CNN has 3 seeds × 10 folds |
| `cr_ablation_cv.csv` | 190 | CNN and linear-model ablation rows: 5 CNN variants × 3 seeds × 10 folds, plus 4 linear settings × 10 folds |
| `cr_ablation_summary.csv` | 10 | Legacy aggregation of the ablation, including majority floor |
| `cr_paired_tests.csv` | 14 | Paired fold-level tests for the ablation comparisons |
| `cr_word2vec_cv.csv` | 60 | CNN-static and CNN-non-static, 2 variants × 3 seeds × 10 folds |
| `cr_word2vec_summary.csv` | 3 | Word2vec summary table; unlike most raw files, its means/SDs are already percentages rounded to 0.1 |
| `cr_word2vec_paired.csv` | 6 | Paired fold-level tests for word2vec comparisons |
| `cr_oof_seed0.csv` | 18,825 | Seed-0 out-of-fold positive-class probabilities for 3,765 sentences × 5 CNN variants |
| `cr_error_analysis.txt` | — | Classification report and most confident errors for the best no-word2vec CNN |

### Note on `cr_ablation_summary.csv`

That file is preserved as a raw legacy output. Its `n_seeds` column is produced by the original notebook aggregation after seeds have already been averaged within folds; for interpretation, use `n_folds` and the evaluation protocol columns in the curated `summary_metrics.csv` instead.

## Derived artifacts

Derived artifacts are reproducible from raw artifacts without training:

| File/script | Purpose |
|---|---|
| `summary_metrics.csv` via `scripts/build_summary_metrics.py` | Consolidated metrics in consistent percentage units |
| `supplementary/seed_stability/seed_stability_summary.csv` via `scripts/make_seed_stability_summary.py` | Mean/SD over five fixed-fold seeds |
| `supplementary/seed_stability/seed_stability_paired.csv` via `scripts/make_seed_stability_summary.py` | Paired-by-seed comparisons for the supplement |
| `../figures/cr_word2vec_paired_runs.png` via `scripts/plot_word2vec_paired_runs.py` | Paired fold-level word2vec visualization |

## Supplementary seed-stability artifacts

`supplementary/seed_stability/` contains five fixed-fold runs each for CNN-rand and MR-pretrained fine-tuning. The original training notebook for this legacy supplement is not present, so the JSON files are treated as the source of record. The supplement suggests the transfer model is more stable across seeds (accuracy SD about 1.0 pp versus 2.3 pp), but it is **low-power evidence** because all runs evaluate the same single fold.

## Validation

Run:

```bash
python scripts/validate_results.py
```

The validator checks schemas, row counts, fold-level aggregation consistency, paired-test consistency, figure presence, supplementary artifacts, and notebook JSON without training any model.
