# Fake News Learning with Machine Learning

A text classifier that labels news articles as Real or Fake, built in three stages with scikit-learn and Streamlit. The 9,900 labelled articles come from the Kaggle dataset [Fake News Detection](https://www.kaggle.com/datasets/vishakhdapat/fake-news-detection).

## Stages

- **Stage 1:** a baseline with TF-IDF word features and Logistic Regression. Accuracy: **0.9899**. ([README](Fake%20News%20Learning%20with%20Machine%20Learning%20%28Stage%201%29/README.md))
- **Stage 2:** adds word pairs (`--use-bigrams`) and compares Logistic Regression, Linear SVM and Naive Bayes. Best model: Linear SVM, accuracy **0.9980**. ([README](Fake%20News%20Learning%20with%20Machine%20Learning%20%28Stage%202%29/README.md))
- **Stage 3:** goes back to single words, tunes the same three models with a 5-fold grid search, then picks the decision threshold with `src/evaluate.py`. Best model: Linear SVM, accuracy **0.9970**; with the chosen threshold of 0.47 the evaluation report gives **0.9980**. ([README](Fake%20News%20Learning%20with%20Machine%20Learning%20%28Stage%203%29/README.md))

All three stages are measured on the same test split of 1,980 articles. The best model of Stage 2 and the threshold of Stage 3 were also picked on that split, so both values of 0.9980 may be slightly too high. The numbers are saved in `artifacts/metrics.json` (Stage 1) and `reports/metrics.json` (Stages 2 and 3).

## Dashboards

Each stage has a Streamlit dashboard with the metrics, a prediction for your own text and the misclassified articles. The trained models are in the repository, so it starts without training. From a stage folder:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The commands for training and scoring are in the stage READMEs. To get the numbers above, add `--use-bigrams` to the Stage 2 training command and run `python src/evaluate.py` after the Stage 3 training.
