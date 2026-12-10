---
title: "Customer-Review Sentiment Classification with Convolutional Neural Networks"
subtitle: "Reproduction of Kim (2014), transfer learning from movie reviews, and controlled ablation analysis"
author: "Ashok Rai"
date: "December 2026"
geometry: margin=1in
fontsize: 11pt
---

## Abstract

This project reproduces the Customer Reviews (CR) column of Kim (2014)'s convolutional neural network sentence-classification experiments and evaluates a transfer-learning improvement for the small CR dataset. Using a cleaned set of 3,765 customer-review sentences and a fixed stratified 10-fold evaluation protocol, the reproduction reaches 79.1% accuracy for CNN-rand versus 79.8% in the paper and 83.2% for CNN-non-static versus 84.3%. Pretraining the CNN on 10,662 movie-review sentences and fine-tuning it on customer reviews improves CNN-rand by +1.4 percentage points of accuracy and +1.9 points of macro-F1, with consistent paired fold-level differences. The improvement is the strongest CNN result without external word vectors, although word2vec CNN-non-static remains better overall and balanced NBSVM remains a strong non-neural baseline. The repository preserves fold-level artifacts, paired tests, confusion matrices, confident-error examples, validation scripts, and an experiment ledger to make the evidence inspectable.

## 1. Introduction

Kim (2014) showed that a relatively simple one-layer convolutional neural network can perform strongly on sentence-level classification when combined with pretrained word vectors. This project focuses on the **Customer Reviews (CR)** dataset: short product-review sentences labeled positive or negative.

The work has three goals:

1. reproduce the published CR results under an explicit and controlled evaluation protocol;
2. measure the effect of random versus GoogleNews word2vec embeddings;
3. test whether pretraining on movie reviews (MR) and fine-tuning on CR improves the CNN-rand setting without using external word vectors.

The project is intentionally evaluation-focused. Because CR is small and imbalanced, accuracy alone is insufficient: macro-F1, negative-class recall, the majority-class floor, paired fold-level comparisons, and error analysis are all reported.

## 2. Reproduction target

Kim's paper reports the following CR results:

| Model | Paper accuracy |
|---|---:|
| CNN-rand | 79.8% |
| CNN-static | 84.7% |
| CNN-non-static | 84.3% |
| NBSVM | 81.8% |

The CNN architecture uses 300-dimensional word embeddings, convolutional filters of widths 3, 4, and 5 with 100 feature maps each, ReLU activations, max-over-time pooling, dropout, and a two-class softmax output. Training details not fully specified in the paper are taken from Kim's released code where possible: Adadelta with learning rate 1.0, rho = 0.95, epsilon = 10^-6, batch size 50, 25 epochs, max-norm 3, and best-development-epoch early stopping.

## 3. Data and preprocessing

The CR data are loaded from Hugging Face `SetFit/CR`, a copy of the customer-review data collected by Hu and Liu. The available splits are merged because the original study uses cross-validation rather than an official train/test split.

| Property | Value |
|---|---:|
| Downloaded rows | 3,770 |
| Exact duplicates removed | 5 |
| Final rows | 3,765 |
| Positive / negative | 2,400 / 1,365 |
| Majority-class floor | about 63.8% |
| Positive-class share | about 64% |

![CR class balance](../figures/cr_class_balance.png){width=58%}

Preprocessing follows Kim's `clean_str` tokenization: lowercase, punctuation separation, and no stop-word removal. Stop-word removal is deliberately avoided because words such as “not” and “no” carry sentiment. Exact duplicate sentences are removed because cross-validation could otherwise place identical text in both training and test folds.

Two leakage controls are important:

- vectorizers and vocabularies are fitted inside training folds only;
- words that appear only in a test fold map to `UNK` rather than contributing to vocabulary construction.

This vocabulary policy is stricter than Kim's released code, which built vocabulary from all sentences.

## 4. Models and methods

### 4.1 Sparse-text baselines

Two non-neural baselines are evaluated:

- **TF-IDF + logistic regression:** unigram and bigram TF-IDF features with logistic regression.
- **NBSVM:** binary count features reweighted by log-count ratios between classes, followed by a linear support vector machine.

Class-balanced versions are also evaluated in the ablation. These baselines matter because NBSVM is a strong reference on small sentiment datasets.

### 4.2 Kim CNN-rand

CNN-rand initializes all embeddings randomly from U[−0.25, 0.25] and learns them during training. Filters of widths 3, 4, and 5 act like learned n-gram detectors. Max-over-time pooling keeps the strongest response from each filter, producing a fixed-size sentence representation.

### 4.3 CNN-static and CNN-non-static

For the word2vec variants, vocabulary words with GoogleNews vectors are initialized from 300-dimensional pretrained embeddings. Words without a vector keep random initialization.

- **CNN-static:** embedding weights are frozen.
- **CNN-non-static:** embedding weights are fine-tuned with the rest of the network.

### 4.4 Movie-review pretraining and customer-review fine-tuning

The improvement experiment first trains the CNN on all 10,662 MR sentences. The learned convolutional filters and classifier weights are then used as initialization for training on each CR training fold. The fine-tuning vocabulary is the union of the MR vocabulary and CR training-fold vocabulary; CR-only embedding rows keep random initialization.

A zero-shot diagnostic shows why direct transfer is difficult: MR is balanced and movie-domain, while CR is product-domain and approximately 64% positive. Nevertheless, the polarity-sensitive convolutional filters may still provide a useful initialization after fine-tuning.

### 4.5 Class-imbalance interventions

Two interventions are evaluated on training data only:

- class-weighted cross-entropy loss;
- random oversampling of the minority negative class.

The test folds are never resampled.

## 5. Experimental protocol

| Component | Setting |
|---|---|
| Evaluation | Stratified 10-fold cross-validation, shuffle seed 42 |
| Development split | 10% of each training fold, stratified, `random_state=fold` |
| CNN seeds | 0–2 for main CNN ablations; original CNN-rand reproduction has one run per fold |
| Architecture | widths 3/4/5, 100 filters each, 300 output features before classifier |
| Optimization | Adadelta lr 1.0, rho 0.95, epsilon 1e-6 |
| Batch size / epochs | 50 / 25 |
| Regularization | dropout 0.5 and max-norm 3 |
| Early stopping | keep best development-accuracy epoch |
| Hardware | Apple MPS for sections 1–15; Colab T4 GPU for word2vec sections 16–17 |

Every model uses the same outer CV folds. For CNN settings with multiple seeds, seed scores are averaged within each fold before computing the mean and sample standard deviation across folds. This differs from the original one-run-per-fold CNN-rand reproduction artifact, so the two uncertainty estimates are labelled separately in the tables.

## 6. Results

### 6.1 Reproduction of the published baselines

| Model | Paper accuracy | Reproduced accuracy | Macro-F1 |
|---|---:|---:|---:|
| TF-IDF + logistic regression | — | 78.5 ± 1.8% | 73.9 ± 2.4% |
| NBSVM | 81.8% | 80.2 ± 2.0% | 76.7 ± 2.5% |
| CNN-rand | 79.8% | 79.1 ± 1.3% | 76.8 ± 1.6% |
| CNN-static | 84.7% | 82.8 ± 1.5% | 81.1 ± 1.7% |
| CNN-non-static | 84.3% | **83.2 ± 1.5%** | **81.7 ± 1.7%** |

The CNN-rand gap is −0.7 percentage points, NBSVM is −1.6 points, and CNN-non-static is −1.1 points. CNN-static is −1.9 points, slightly outside one sample standard deviation. These differences are plausible given the stricter training-fold vocabulary, 10 fewer sentences than the paper count, different random folds, the simplified NBSVM implementation, framework differences, and hardware nondeterminism.

### 6.2 Zero-shot transfer diagnostic

Training on MR and testing directly on CR gives near-majority-floor performance:

| Model | Zero-shot accuracy | Zero-shot macro-F1 |
|---|---:|---:|
| TF-IDF + logistic regression | 63.9 ± 1.6% | 63.8 ± 1.6% |
| NBSVM | 62.8 ± 1.3% | 62.7 ± 1.3% |
| CNN-rand trained on MR | 63.9 ± 1.5% | 63.6 ± 1.4% |

This is not evidence against fine-tuning. It shows that direct transfer fails because of domain shift and label-prior shift. The improvement question is whether MR-trained filters are useful as initialization after CR fine-tuning.

### 6.3 Word2vec comparison

![Paired fold-level CNN-rand versus CNN-non-static accuracy](../figures/cr_word2vec_paired_runs.png){width=100%}

Paired fold-level differences against CNN-rand (static = CNN-static; nonstatic = CNN-non-static):

| Comparison | Metric | Mean difference | Wins | paired t p | Wilcoxon p |
|---|---|---:|---:|---:|---:|
| static − rand | accuracy | +3.64 pp | 9/10 | 0.0005 | 0.0039 |
| static − rand | macro-F1 | +4.34 pp | 9/10 | 0.0005 | 0.0039 |
| nonstatic − rand | accuracy | **+4.07 pp** | **10/10** | **0.00008** | **0.0020** |
| nonstatic − rand | macro-F1 | **+4.92 pp** | **10/10** | **0.00006** | **0.0020** |
| nonstatic − static | accuracy | +0.43 pp | 6/10 | 0.145 | 0.203 |

Pretrained embeddings are therefore the largest performance factor in this project. Fine-tuning the embeddings gives only a small, non-significant additional gain over frozen embeddings.

### 6.4 Transfer fine-tuning and class-imbalance ablation

| Setting | Accuracy | Macro-F1 | Negative recall |
|---|---:|---:|---:|
| Majority floor | 63.8% | 38.9% | 0.0% |
| TF-IDF + LogReg | 78.5 ± 1.8% | 73.9 ± 2.4% | 50.8 ± 3.8% |
| TF-IDF + LogReg balanced | 79.8 ± 2.2% | 78.5 ± 2.3% | 76.5 ± 3.9% |
| NBSVM | 80.2 ± 2.0% | 76.7 ± 2.5% | 57.4 ± 3.9% |
| NBSVM balanced | **81.2 ± 2.1%** | 78.5 ± 2.5% | 63.4 ± 4.1% |
| CNN-rand | 79.1 ± 1.9% | 76.8 ± 2.2% | 65.9 ± 5.0% |
| CNN-rand + class weights | 79.1 ± 2.0% | 76.9 ± 2.5% | 67.1 ± 6.2% |
| CNN-rand + oversampling | 79.3 ± 2.3% | 77.2 ± 2.3% | 67.8 ± 3.3% |
| **MR → CR fine-tune** | **80.5 ± 1.7%** | **78.7 ± 1.9%** | **70.8 ± 2.9%** |
| MR → CR fine-tune + oversampling | 80.7 ± 1.4% | 78.9 ± 1.6% | 71.1 ± 3.4% |

Key paired comparisons (MR-FT = MR fine-tune; OS = oversampling; CW = class weights):

| Comparison | Metric | Mean difference | Wins | paired t p | Wilcoxon p |
|---|---|---:|---:|---:|---:|
| MR-FT − rand | accuracy | **+1.37 pp** | 9/10 | **0.0045** | **0.0039** |
| MR-FT − rand | macro-F1 | **+1.89 pp** | **10/10** | **0.0006** | **0.0020** |
| FT+OS − rand | accuracy | +1.55 pp | 9/10 | 0.0025 | 0.0039 |
| FT+OS − FT | accuracy | +0.18 pp | 5/10 | 0.496 | 0.557 |
| CW − rand | accuracy | −0.04 pp | 4/10 | 0.835 | 0.758 |
| OS − rand | accuracy | +0.17 pp | 4/10 | 0.581 | 0.938 |

The transfer-learning improvement is consistent and statistically supported within this CV design. The additional oversampling increment is not significant. Class balancing is much more helpful for the linear models than for the CNN.

### 6.5 Supplementary fixed-fold seed stability

A legacy supplementary experiment compares CNN-rand and MR fine-tuning on fixed test fold 0 (`n = 377`) for seeds 0–4:

| Model | Accuracy | Macro-F1 | Negative recall |
|---|---:|---:|---:|
| CNN-rand | 78.36 ± 2.26% | 75.65 ± 3.09% | 62.48 ± 6.92% |
| MR fine-tune | 78.94 ± 1.02% | 76.84 ± 1.10% | 67.45 ± 4.60% |

The paired accuracy difference is +0.58 pp and not significant (paired t p = 0.639, Wilcoxon p = 0.938). This supplement is not part of the main claim because one fixed fold provides low statistical power. Its main useful observation is stability: the fine-tuned model has lower spread across seeds in this small sample.

## 7. Error analysis

The best CNN without external word vectors is MR fine-tuning with oversampling. Its seed-0 out-of-fold predictions cover all 3,765 sentences.

![Out-of-fold confusion matrix for the best no-word2vec CNN](../figures/cr_confusion_best_cnn.png){width=72%}

Per-class performance:

| Class | Precision | Recall |
|---|---:|---:|
| Negative | 0.75 | 0.70 |
| Positive | 0.84 | 0.86 |

The most confident errors are negative sentences predicted positive with probability close to 1.0. They are often:

- contrastive or mixed sentences, where one clause is positive and another negative;
- context-dependent statements, where the label depends on information outside the sentence;
- genuinely ambiguous or possibly noisy labels.

This pattern explains why negative recall is lower than positive recall even when class balancing is used. It also shows why macro-F1 and negative recall are more informative than accuracy alone on this dataset.

## 8. Limitations

1. **Cross-validation dependence:** folds share training data, so paired p-values over folds are somewhat optimistic compared with independent-sample evaluation.
2. **No independent test split:** the dataset and paper use cross-validation; there is no fully untouched test set.
3. **Hardware differences:** sections 1–15 ran on Apple MPS and word2vec sections ran on a Colab T4. The protocol and code were the same, but small hardware effects are possible.
4. **Dataset/version differences:** the Hugging Face copy and cleaning pipeline yield 3,765 sentences, while the paper reports 3,775.
5. **Simplified NBSVM:** the implementation is close but not identical to Wang and Manning's full system.
6. **Single-domain evidence:** conclusions are limited to customer-review sentences and should not be generalized to all sentiment tasks.
7. **Supplementary evidence:** the fixed-fold seed-stability supplement is low-power and its original training notebook is unavailable; only its per-seed JSON artifacts are preserved.

## 9. Conclusion

The project reproduces Kim's CR results closely enough to support the implementation and evaluation protocol. Word2vec provides the largest gain, with CNN-non-static reaching 83.2% accuracy and improving over CNN-rand on every fold. The main improvement experiment shows that movie-review pretraining followed by customer-review fine-tuning significantly improves CNN-rand without external word vectors: +1.4 pp accuracy and +1.9 pp macro-F1. Class balancing helps linear models but does not significantly improve the CNN.

Future work should use an independent held-out dataset or repeated nested cross-validation, compare corrected resampled statistical tests, initialize from word2vec before MR pretraining, and test whether freezing convolutional filters during fine-tuning improves stability.

## 10. Reproducibility

The canonical executable experiment is `notebooks/customer_review.ipynb`. Raw and derived artifacts are indexed in `results/experiment_ledger.csv`. The quickest non-training verification is:

```bash
pip install -r requirements-check.txt
python scripts/validate_results.py
python scripts/print_tables.py
```

Full reproduction requires the pinned `requirements.txt`, internet access for Hugging Face datasets, and approximately 1.7 GB for the GoogleNews word2vec download. Model checkpoints are not committed.

## References

- Kim, Y. (2014). Convolutional Neural Networks for Sentence Classification. EMNLP. https://aclanthology.org/D14-1181/
- Hu, M. & Liu, B. (2004). Mining and Summarizing Customer Reviews. KDD.
- Pang, B. & Lee, L. (2005). Seeing Stars: Exploiting Class Relationships for Sentiment Categorization with Respect to Rating Scales. ACL.
- Wang, S. & Manning, C. D. (2012). Baselines and Bigrams: Simple, Good Sentiment and Topic Classification. ACL.
- Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). Distributed Representations of Words and Phrases and their Compositionality. NeurIPS.
- Zeiler, M. D. (2012). ADADELTA: An Adaptive Learning Rate Method. arXiv:1212.5701.
- Srivastava, N. et al. (2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. JMLR 15.
- Nadeau, C. & Bengio, Y. (2003). Inference for the Generalization Error. Machine Learning 52.
- Reference code: https://github.com/yoonkim/CNN_sentence
- Data: Hugging Face `SetFit/CR`; Hugging Face `cornell-movie-review-data/rotten_tomatoes`.
