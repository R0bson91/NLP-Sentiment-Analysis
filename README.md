# Financial sentiment classification

[![View the full notebook on GitHub Pages](https://img.shields.io/badge/View%20notebook-GitHub%20Pages-176b85)](https://r0bson91.github.io/NLP-Sentiment-Analysis/) · [Jupyter notebook](sentiment.ipynb) · [Figures](results/)

Robert · SGH postgraduate thesis project · 2026

This project compares three approaches to classifying financial news as bearish, bullish or neutral. The [Twitter Financial News Sentiment dataset](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) contains 9,543 training tweets and 2,388 validation tweets.

## Validation results

| Model | Macro F1 | Accuracy | Bearish F1 | Bullish F1 | Neutral F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest + TF-IDF | 0.7404 | 0.8224 | 0.6261 | 0.7101 | 0.8851 |
| Word2Vec + MLP | 0.6177 | 0.6847 | 0.4968 | 0.5641 | 0.7921 |
| FinBERT | **0.8376** | **0.8748** | **0.7850** | **0.8123** | **0.9156** |

FinBERT leads on all three classes. Its largest gain over Random Forest is on bearish tweets, where F1 rises from 0.6261 to 0.7850. The revised Word2Vec and MLP pipeline improved from 0.4252 to 0.6177 macro F1 across runs. The changes were tested together, so the gain cannot be attributed to one parameter.

Macro F1 averages the three class scores equally. Neutral tweets make up 65% of the training set. FinBERT checkpoint selection used the validation split, so these results describe validation performance.

![FinBERT confusion matrix](results/finbert.png)

## Ticker analysis

The notebook aggregates predictions from both splits for tickers with at least 15 matched tweets. It uses cashtags, uppercase symbols and whole company aliases. The mean score ranges from −1 (bearish) to +1 (bullish). A single tweet can contribute to multiple tickers. The analysis uses a single prediction per tweet and includes training examples.

The rules matched 3,701 tweets and retained 47 tickers. QQQ leads with 256 tweets. Of 127 tweets mentioning TSLA, 63 were classified as neutral, 40 as bullish and 24 as bearish.

![Frequency and sentiment for the 15 most frequent tickers](results/tickers.png)

[Sentiment by frequency](results/frequency.png) · [Tesla case study](results/tesla.png) · [Random Forest](results/random-forest.png) · [MLP](results/mlp.png) · [Training loss](results/mlp-loss.png)

## Run locally

Use Python 3.13 in a fresh virtual environment. The first run downloads the dataset, NLTK resources and [ProsusAI FinBERT](https://huggingface.co/ProsusAI/finbert). Set `PYTHONHASHSEED=42` before launching Jupyter to reproduce the Word2Vec initialization. Training time and scores can vary by hardware.

```powershell
python -m pip install -r requirements.txt
$env:PYTHONHASHSEED = "42"
python -m notebook sentiment.ipynb
```

In Colab, upload the notebook and requirements.txt, select a GPU runtime and run the setup cell. Restart the runtime if prompted, then start with the Data section.

## Project files

- [sentiment.ipynb](sentiment.ipynb) contains the analysis, code and saved results.
- [results/](results/) contains the seven figures exported from the notebook.
- [requirements.txt](requirements.txt) lists the versions used locally.
- [LICENSE](LICENSE) covers the project code under MIT. The dataset and model retain their original terms.
- The gh-pages branch contains the standalone HTML export.

The Pages link depends on repository visibility and the GitHub plan. The figures are also available directly in this README.
