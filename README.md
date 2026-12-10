# Customer-Review Sentiment Classification with CNNs

Reproducing and extending **Kim (2014), _Convolutional Neural Networks for Sentence Classification_**, on the Customer Reviews dataset with PyTorch, scikit-learn, cross-validation, transfer learning, statistical comparison, and error analysis.

[![Validate artifacts](https://github.com/ashok-rai/customer-review-cnn-sentiment/actions/workflows/validate.yml/badge.svg)](https://github.com/ashok-rai/customer-review-cnn-sentiment/actions/workflows/validate.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

![Paired fold-level comparison of CNN-rand and CNN-non-static](figures/cr_word2vec_paired_runs.png)

## At a glance

- **Task:** binary sentiment classification of short customer-review sentences.
- **Data:** 3,765 cleaned sentences from Hu & Liu's Customer Reviews data (`SetFit/CR` on Hugging Face); 2,400 positive and 1,365 negative.
- **Evaluation:** the same stratified 10-fold cross-validation splits for every model, with macro-F1 reported because the data are imbalanced.
- **Paper reproduction:** CNN-rand reaches **79.1% accuracy** versus **79.8%** in Kim (2014); CNN-non-static reaches **83.2%** versus **84.3%**.
- **Main improvement:** pretraining the CNN on movie reviews and fine-tuning on customer reviews improves CNN-rand by **+1.4 percentage points accuracy** and **+1.9 points macro-F1**, significant in paired fold-level tests.
- **Best overall CNN:** CNN-non-static with GoogleNews word2vec, **83.2 ± 1.5% accuracy** and **81.7 ± 1.7% macro-F1**.

## Key results

### Published-result reproduction

Mean ± sample standard deviation over 10 folds. The CNN-rand row in this table is the original one-CNN-run-per-fold reproduction artifact; the word2vec rows average seeds 0–2 within each fold before computing the spread.

| Model | Embedding | Paper accuracy | Reproduced accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| TF-IDF + logistic regression | sparse uni/bigrams | — | 78.5 ± 1.8% | 73.9 ± 2.4% |
| NBSVM | sparse uni/bigrams | 81.8% | 80.2 ± 2.0% | 76.7 ± 2.5% |
| CNN-rand | random, learned | 79.8% | 79.1 ± 1.3% | 76.8 ± 1.6% |
| CNN-static | word2vec, frozen | 84.7% | 82.8 ± 1.5% | 81.1 ± 1.7% |
| CNN-non-static | word2vec, fine-tuned | 84.3% | **83.2 ± 1.5%** | **81.7 ± 1.7%** |

### Transfer-learning and class-imbalance ablation

For these CNN rows, seeds 0–2 are first averaged within each fold, then mean ± sample SD is computed over the 10 folds. This is why the CNN-rand uncertainty here differs from the one-run-per-fold reproduction table above.

| Setting | Accuracy | Macro-F1 | Negative recall |
|---|---:|---:|---:|
| Majority floor | 63.8% | 38.9% | 0.0% |
| CNN-rand reference | 79.1 ± 1.9% | 76.8 ± 2.2% | 65.9 ± 5.0% |
| CNN-rand + class-weighted loss | 79.1 ± 2.0% | 76.9 ± 2.5% | 67.1 ± 6.2% |
| CNN-rand + oversampling | 79.3 ± 2.3% | 77.2 ± 2.3% | 67.8 ± 3.3% |
| **MR pretrain → CR fine-tune** | **80.5 ± 1.7%** | **78.7 ± 1.9%** | **70.8 ± 2.9%** |
| MR pretrain → CR fine-tune + oversampling | 80.7 ± 1.4% | 78.9 ± 1.6% | 71.1 ± 3.4% |
| Balanced NBSVM | 81.2 ± 2.1% | 78.5 ± 2.5% | 63.4 ± 4.1% |

**Interpretation:** MR pretraining is the strongest CNN improvement **without external word vectors**. It does not beat the word2vec CNNs, and balanced NBSVM remains a strong non-neural baseline. The report is explicit about this rather than overclaiming the transfer result.

## What this project demonstrates

- careful NLP preprocessing and leakage control for small datasets
- implementation of Kim's convolutional sentence classifier in PyTorch
- reproduction of published machine-learning results under a fixed evaluation protocol
- transfer learning from movie reviews to product reviews
- class-imbalance analysis using class weights and oversampling
- fold-level paired statistical tests, not only single-number comparisons
- out-of-fold confusion matrices and inspection of confident errors
- reproducible artifact organization, validation scripts, and an experiment ledger

## Main findings

1. **The Kim CNN reproduction is close to the paper.** CNN-rand differs by −0.7 percentage points and CNN-non-static by −1.1 points; most differences are within about one standard deviation. Remaining differences are plausibly due to stricter training-fold vocabulary construction, slightly different data counts, random folds, implementation details, and hardware.
2. **Pretrained word2vec is the largest performance factor.** CNN-non-static improves over CNN-rand by **+4.1 pp accuracy** and **+4.9 pp macro-F1**, winning 10/10 folds. CNN-static improves by **+3.6 pp**, winning 9/10 folds.
3. **Movie-review pretraining transfers after fine-tuning.** Zero-shot MR→CR performance is near the majority floor because of domain and prior shift, but fine-tuning on CR gives a significant improvement over CNN-rand.
4. **Class balancing is not a free win for the CNN.** Class weights and oversampling slightly increase negative recall but do not significantly improve CNN accuracy. They help the linear baselines more clearly, especially macro-F1.
5. **The hardest errors are genuinely ambiguous or contrastive.** The most confident mistakes are mostly negative sentences predicted positive, often mixed-quality statements such as a good feature paired with a consequential drawback.

## Quickstart: inspect and validate the committed results

This does **not** train models. It checks the committed artifacts and prints the result tables.

```bash
git clone https://github.com/ashok-rai/customer-review-cnn-sentiment.git
cd customer-review-cnn-sentiment
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-check.txt

python scripts/validate_results.py
python scripts/print_tables.py
```

Useful convenience targets:

```bash
make check    # validate committed artifacts
make tables   # print all tables
make derive   # rebuild derived summaries and the paired-runs figure
```

## Full reproduction

Full reproduction runs the experiment notebook and rewrites files in `results/` and `figures/`:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/customer_review.ipynb
```

Important runtime notes:

- Sections 1–15 train many small CNNs and took roughly **45–60 minutes** on Apple MPS; the ablation alone trains 150 CNNs.
- Sections 16–17 download GoogleNews word2vec (**about 1.7 GB**) and were originally run on a Colab T4 GPU.
- CR and MR data download automatically from Hugging Face. No token is required.
- Apple MPS is not fully deterministic; small differences around ±0.1–0.3 percentage points are expected.
- Model checkpoints (`*.pt`) are intentionally not committed.

## Repository map

```text
├── notebooks/customer_review.ipynb      # executable experiment notebook with reference outputs
├── report/REPORT.md                     # full technical report
├── report/customer_review_cnn_report.pdf
├── EXECUTIVE_SUMMARY.md                 # one-page recruiter-facing summary
├── results/                             # raw, supplementary, and derived experiment artifacts
│   ├── experiment_ledger.csv
│   ├── summary_metrics.csv
│   └── supplementary/seed_stability/
├── figures/                             # committed plots used in the README/report
├── scripts/                             # non-training validation, tables, summaries, plots
├── data/README.md                       # dataset access notes; data are not vendored
└── Makefile                             # convenience commands
```

## Artifact guide

- `results/summary_metrics.csv` is the best starting point: one consolidated table in consistent percentage units.
- `results/experiment_ledger.csv` maps each experiment to its protocol, source notebook section, artifacts, and limitations.
- Raw result CSVs are preserved so fold-level analyses can be inspected or recomputed.
- `results/supplementary/seed_stability/` contains a legacy fixed-fold seed-stability supplement. It is useful stability evidence but has low statistical power because it evaluates only one fold with five seeds.

See [`results/README.md`](results/README.md) for exact artifact descriptions and units.

## Limitations

- Cross-validation folds share training data, so paired fold-level p-values are somewhat optimistic; they should not be interpreted as independent-sample evidence.
- There is no fully independent held-out test set because the original dataset and paper use cross-validation.
- Word2vec sections ran on a Colab T4, while earlier sections ran on Apple MPS. The folds, seeds, and code were the same, but hardware noise is possible.
- The improvement claim is specifically **MR pretraining beats CNN-rand without external vectors**. It is not a claim of superiority over word2vec CNNs or balanced NBSVM.
- The supplementary fixed-fold seed-stability experiment is included for completeness but is not part of the main statistical evidence.

## References

- Kim, Y. (2014). [Convolutional Neural Networks for Sentence Classification](https://aclanthology.org/D14-1181/). EMNLP.
- Hu, M. & Liu, B. (2004). Mining and Summarizing Customer Reviews. KDD.
- Pang, B. & Lee, L. (2005). Seeing Stars: Exploiting Class Relationships for Sentiment Categorization with Respect to Rating Scales. ACL.
- Wang, S. & Manning, C. D. (2012). Baselines and Bigrams: Simple, Good Sentiment and Topic Classification. ACL.
- Mikolov, T. et al. (2013). Distributed Representations of Words and Phrases and their Compositionality. NeurIPS.
- Nadeau, C. & Bengio, Y. (2003). Inference for the Generalization Error. Machine Learning 52.
- Data: Hugging Face [`SetFit/CR`](https://huggingface.co/datasets/SetFit/CR) and [`cornell-movie-review-data/rotten_tomatoes`](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes).
- Reference implementation: [`yoonkim/CNN_sentence`](https://github.com/yoonkim/CNN_sentence).

## License

MIT — see [`LICENSE`](LICENSE).
