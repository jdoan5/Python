# Next-Day Direction Classifier with RAG

A machine learning project that predicts whether a stock or ETF will close higher on the next trading day, with a local assistant that answers questions about the saved training runs.

## Stages

- **Stage 1 — Trend-based baseline:** trains Logistic Regression for one ticker on 10 price and volume features and compares it with a majority-class baseline. Its dashboard also shows the prediction for the next trading day.
- **Stage 2 — Multi-model, multi-stock:** trains Logistic Regression, Random Forest and Gradient Boosting for a list of tickers on 17 price and volume features. The best model for each ticker is picked by macro-F1 on the validation data.

Both stages use daily prices from Yahoo Finance, split the data by time (no shuffling) and save every run under `runs/`. The assistant searches the saved run files with TF-IDF and answers common questions directly from the metrics. It does not use a language model.

## How to run

The setup and all commands are in the [Stage 1 README](Next-Day%20Direction%20Classifier%20with%20RAG%20%28Stage%201%29/README.md) and the [Stage 2 README](Next-Day%20Direction%20Classifier%20with%20RAG%20%28Stage%202%29/README.md): train, evaluate, build the index and ask questions. Run them inside the stage folder.

Then open the dashboard from the same folder to see the metrics, the confusion matrix and the top features of a run:

```bash
streamlit run app.py
```

Educational project, not investment advice.
