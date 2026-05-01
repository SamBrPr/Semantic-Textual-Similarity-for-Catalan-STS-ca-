# Semantic Textual Similarity for Catalan (STS-ca)

**Authors:** Sergi Flores & Sam Brumwell

A comparative study of different architectures and embedding techniques for the task of Semantic Textual Similarity (STS) in Catalan, using the STS-ca dataset from the [AINA project](https://projecte-aina.org/).

---

## Overview

This project develops, implements, and evaluates multiple NLP models for predicting the semantic similarity between pairs of Catalan sentences. Similarity scores are on a scale from 0 to 5, and models are compared primarily using the Pearson correlation coefficient, supplemented by MSE and MAE.

The project also includes a bonus section applying the best-performing embeddings to a **text classification** task using the TECLA dataset.

---

## Requirements

### Python Dependencies

```bash
pip install numpy pandas tensorflow scipy scikit-learn matplotlib seaborn
pip install gensim datasets transformers torch spacy
python -m spacy download ca_core_news_md
```

### Pre-trained Model

This project requires the **FastText pre-trained word vectors for Catalan** (`cc.ca.300.vec`). Download it from the FastText website under the Catalan model section:

👉 https://fasttext.cc/docs/en/crawl-vectors.html

Place the file at `../cc.ca.300.vec` relative to the notebook, or update the `WV_MODEL_PATH` variable accordingly.

---

## Datasets

| Dataset | Source | Task |
|---|---|---|
| STS-ca | `projecte-aina/sts-ca` (Hugging Face) | Semantic Textual Similarity |
| TECLA | `projecte-aina/tecla` (Hugging Face) | Text Classification |

Both datasets are loaded automatically via the `datasets` library.

---

## Project Structure

### 1. Embedding Preparation
Word2Vec embeddings (`cc.ca.300.vec`) are loaded and truncated to multiple dimensionalities (50D, 100D, 150D, 300D) to analyze the effect of dimensionality on model performance.

### 2. Baseline: Cosine Similarity
Simple cosine similarity between average word embeddings, evaluated with and without TF-IDF weighting. This establishes a reference Pearson score of **0.356** (TF-IDF, 150D).

### 3. Model 1 – Aggregated Embeddings (Neural Network)
A dense neural network that takes concatenated sentence vectors as input. The architecture includes:
- L2 normalization of inputs
- Element-wise difference and product features
- Batch normalization and dropout regularization
- Huber loss for robustness to outliers

**Best result: Pearson 0.440 (300D)**

### 4. Model 2 – Sequence Embeddings with Attention
A model that processes sentences as sequences of word embeddings, using a custom attention mechanism to weight word importance. Three embedding configurations are evaluated:
- **Frozen** pre-trained embeddings
- **Trainable** pre-trained embeddings
- **Random** initialization

Frozen embeddings consistently outperform trainable ones, suggesting the pre-trained semantic knowledge is more valuable than task-specific fine-tuning for this architecture.

**Best result: Pearson 0.284 (frozen, 50D)**

### 5. Advanced Experimentation
Additional embedding methods are benchmarked:

| Method | Best Pearson |
|---|---|
| One-Hot Encoding (baseline) | 0.287 |
| spaCy `ca_core_news_md` | 0.222 |
| RoBERTa Base (`roberta-base-ca-v2`) | 0.485 |
| **RoBERTa STS Fine-tuned** | **0.750** |

### 6. Conclusions
RoBERTa STS Fine-tuned is the best-performing model overall, achieving Pearson 0.750 with well-calibrated predictions (MSE 0.324, MAE 0.422). For resource-constrained environments, aggregated Word2Vec embeddings (300D) offer the best efficiency-performance trade-off.

### 7. Bonus: Text Classification with TECLA
A KNN classifier is trained using three embedding types (RoBERTa, TF-IDF/Word2Vec 150D, and aggregated embeddings) on the TECLA Catalan text classification dataset. Results mirror the STS findings: RoBERTa achieves the highest accuracy, while TF-IDF and aggregated embeddings offer competitive performance at much lower computational cost.

---

## Results Summary

| Model | Best Pearson |
|---|---|
| Cosine Baseline (TF-IDF, 150D) | 0.356 |
| Aggregated NN (300D) | 0.440 |
| Sequence + Attention (frozen, 50D) | 0.284 |
| RoBERTa Base (300D) | 0.485 |
| **RoBERTa STS Fine-tuned** | **0.750** |

---

## Notes

- GPU acceleration is optional but recommended, especially for RoBERTa-based experiments.
- RoBERTa embedding generation is computationally expensive. For large datasets, consider batching or reducing sample sizes during initial experiments.
- All results are reported on the **validation set** unless otherwise stated. Final evaluation on the test set is performed using the best model (RoBERTa STS Fine-tuned).
