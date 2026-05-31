# NLP-Based Financial Sentiment Analysis
### Comparative Study: Random Forest · MLP + Word2Vec · FinBERT

[![Open in nbviewer](https://img.shields.io/badge/Open%20in-nbviewer-orange?logo=jupyter)](https://nbviewer.org/github/R0bson91/NLP-Sentiment-Analysis/blob/main/thesis_nlp_sentiment_final.ipynb)
[![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)](https://www.python.org/)
[![Dataset](https://img.shields.io/badge/Dataset-TFNS%20%28HuggingFace%29-yellow)](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment)

---

## Project Overview

This project presents a **comparative analysis of three NLP approaches** applied to financial sentiment classification. Tweets from the Twitter Financial News Sentiment (TFNS) dataset are classified into three categories:

| Label | Meaning |
|---|---|
| 🐻 Bearish | Negative market outlook |
| 🐂 Bullish | Positive market outlook |
| ➖ Neutral | No clear directional signal |

**Primary metric:** F1-Score Macro (chosen to handle class imbalance — Neutral dominates at ~65%)

---

## Models Compared

| # | Model | Text Representation | Architecture | F1-Score Macro |
|---|---|---|---|---|
| 1 | Baseline | TF-IDF (10k features, bigrams) | Random Forest (100 trees) | ~0.68 |
| 2 | Generation II | Word2Vec (dim=100, window=5) | MLP (Dense → Dropout → Softmax) | ~0.72 |
| 3 | **Generation III** | **WordPiece tokenisation** | **FinBERT (fine-tuned BERT)** | **~0.84** |

---

## Key Findings

- **FinBERT significantly outperforms** both classical approaches, confirming that domain-specific pre-training and contextual embeddings are crucial for financial NLP.
- **TF-IDF + Random Forest** is a surprisingly competitive baseline, but loses word order and context.
- **Word2Vec + MLP** improves upon TF-IDF by capturing semantic similarity, but averaging vectors loses sequential information.
- The **Neutral class** is the hardest to classify across all models due to subtle linguistic cues.

---

## Extended Analysis – Ticker-Level Sentiment

The final section applies FinBERT to generate **per-ticker sentiment scores** across the full TFNS dataset:

- Hybrid ticker extraction (6 regex patterns, 342-ticker whitelist, 157 company→ticker mappings)
- Batch inference with confidence scoring
- Aggregated rankings: most bullish / most bearish tickers
- Case study: Tesla ($TSLA) sentiment distribution
- CSV exports for further analysis

---

## Dataset

**Twitter Financial News Sentiment (TFNS)**
- Source: [HuggingFace – zeroshot/twitter-financial-news-sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment)
- Split: train + validation
- Labels: 0 = Bearish, 1 = Bullish, 2 = Neutral

---

## Requirements

See [`requirements.txt`](requirements.txt) for the full list. Key libraries:

```
transformers · datasets · torch · scikit-learn · gensim · tensorflow · pandas · matplotlib · seaborn
```

Install all dependencies:

```bash
pip install -r requirements.txt
```

---

## How to Run

1. Clone the repository:
```bash
git clone https://github.com/R0bson91/NLP-Sentiment-Analysis.git
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Open the notebook:
```bash
jupyter notebook thesis_nlp_sentiment_final.ipynb
```

> ⚠️ Fine-tuning FinBERT (Section 5) requires a **GPU**. Use Google Colab (Runtime → Change runtime type → T4 GPU) for best results.

---

## Project Structure

```
NLP-Sentiment-Analysis/
│
├── thesis_nlp_sentiment_final.ipynb   # Main notebook (all models + analysis)
├── requirements.txt                   # Python dependencies
└── README.md                          # This file
```

---

## Limitations & Future Work

- The TFNS dataset lacks timestamps, preventing direct sentiment–price correlation analysis.
- FinBERT was fine-tuned for 3 epochs due to compute constraints — longer training may improve results.
- Future work could explore **FinBERT + LSTM** hybrid architectures or larger LLMs (e.g. FinGPT).

---

*Postgraduate thesis project · 2026*
