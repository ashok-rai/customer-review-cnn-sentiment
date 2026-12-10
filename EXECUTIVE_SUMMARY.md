# Executive Summary

**Project:** Customer-review sentiment classification with convolutional neural networks  
**Author:** Ashok Rai  
**Repository:** `customer-review-cnn-sentiment`

## Problem

Classify short customer-review sentences as positive or negative, while reproducing a published deep-learning result and testing whether transfer learning can improve a small-data CNN without relying on external word vectors.

## Approach

- Reproduced Kim (2014)'s CNN sentence classifier on the Customer Reviews dataset using PyTorch.
- Built strong sparse-text baselines: TF-IDF + logistic regression and NBSVM.
- Used the same stratified 10-fold cross-validation splits across models, with macro-F1 and negative-class recall reported because the dataset is imbalanced.
- Compared random, frozen-word2vec, and fine-tuned-word2vec CNN embeddings.
- Proposed and evaluated a transfer-learning improvement: pretrain the CNN on 10,662 movie-review sentences, then fine-tune it on each customer-review training fold.
- Tested class-weighted loss and minority-class oversampling as class-imbalance interventions.
- Evaluated claims with paired fold-level statistical tests and inspected confident out-of-fold errors.

## Strongest results

| Result | Evidence |
|---|---|
| Reproduced CNN-rand close to the paper | **79.1% accuracy** vs Kim's **79.8%** |
| Reproduced CNN-non-static close to the paper | **83.2 ± 1.5% accuracy** vs Kim's **84.3%** |
| Word2vec is the largest gain | CNN-non-static beats CNN-rand by **+4.1 pp accuracy**, winning **10/10 folds** |
| Transfer-learning improvement | MR pretraining + CR fine-tuning beats CNN-rand by **+1.4 pp accuracy** and **+1.9 pp macro-F1** |
| Best CNN without external word vectors | **80.5 ± 1.7% accuracy**, **78.7 ± 1.9% macro-F1** |
| Honest baseline context | Balanced NBSVM remains strong at **81.2 ± 2.1% accuracy** |

## Engineering and research skills demonstrated

`PyTorch` · `scikit-learn` · NLP preprocessing · convolutional neural networks · transfer learning · class imbalance · cross-validation · statistical testing · experiment tracking · error analysis · reproducible research artifacts · technical writing

## Takeaways

1. The project does more than train a model: it reproduces a published baseline, compares multiple embedding strategies, and evaluates an original transfer-learning intervention under a controlled protocol.
2. The strongest overall model is CNN-non-static with word2vec, but the transfer-learning result is still meaningful because it improves the no-external-vectors CNN setting.
3. The repository is deliberately evidence-oriented: fold-level CSVs, paired tests, confusion matrices, error examples, validation scripts, and an experiment ledger are all included.

## Where to look

- Recruiter-facing overview: [`README.md`](README.md)
- Full technical report: [`report/REPORT.md`](report/REPORT.md) or [`report/customer_review_cnn_report.pdf`](report/customer_review_cnn_report.pdf)
- Executable experiment notebook: [`notebooks/customer_review.ipynb`](notebooks/customer_review.ipynb)
- Consolidated metrics: [`results/summary_metrics.csv`](results/summary_metrics.csv)
- Experiment provenance: [`results/experiment_ledger.csv`](results/experiment_ledger.csv)
