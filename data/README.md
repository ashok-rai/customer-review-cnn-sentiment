# Data access

No dataset or embedding binary is vendored in this repository.

## Customer Reviews (CR)

The notebook loads [`SetFit/CR`](https://huggingface.co/datasets/SetFit/CR), a Hugging Face copy of the customer-review data collected by Hu & Liu (2004). The experiment merges the available splits because the original paper evaluates with cross-validation rather than an official train/test split.

After missing-value and exact-duplicate cleaning, the experiment uses **3,765 sentences**: **2,400 positive** and **1,365 negative**.

## Movie Reviews (MR)

The transfer experiments load [`cornell-movie-review-data/rotten_tomatoes`](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes) and combine train/validation/test into 10,662 sentences. MR is used only as a source domain for pretraining/zero-shot analysis; it is not part of the CR evaluation labels.

## GoogleNews word2vec

Sections 16–17 of the notebook load `word2vec-google-news-300` through `gensim.downloader`. The download is approximately **1.7 GB** and is not committed to git.

## Runtime cache

Downloaded datasets and embeddings are expected to live in user-level Hugging Face/gensim caches or in ignored local cache directories. Do not commit them.
