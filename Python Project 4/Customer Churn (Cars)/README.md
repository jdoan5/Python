# Customer Churn (Cars)

This project demonstrates a small, end-to-end **customer churn prediction** pipeline for car customers.

It uses:

- Synthetic customer data (no real customer information)
- Text features (`text` column) encoded with **TF-IDF**
- A **Logistic Regression** classifier
- A saved model + decision threshold
- A CLI tool (`predict.py`) that scores new customers from a CSV and writes predictions to a new CSV

---

## Project Structure

```text
Customer Churn (Cars)/
├── data/
│   ├── customers_churn_synthetic.csv     # full synthetic dataset (created by train.py)
│   ├── new_customers.csv                 # example input file for prediction
│   └── new_customers_predictions.csv     # example output file with predictions
├── models/
│   ├── tfidf_logreg_churn.joblib         # trained TF-IDF + LogReg pipeline
│   └── threshold.json                    # chosen decision threshold + metadata
├── predict.py                            # load model + threshold, score new CSV
└── train.py                              # generate data, train, tune, evaluate, save artifacts
```

---

## Pipeline Overview

```mermaid
flowchart LR
    subgraph Training
        A[train.py] --> B[Generate synthetic churn data]
        B --> C[Split into train, validation, test]
        C --> D[Preprocess features with TF-IDF]
        D --> E[Train logistic regression model]
        E --> F[Select probability threshold]
        F --> G[Save trained model]
        F --> H[Save threshold metadata]
    end

    subgraph Inference
        I[predict.py] --> J[Load model and threshold]
        J --> K[Read input CSV]
        K --> L[Apply preprocessing and model]
        L --> M[Compute churn probability]
        M --> N[Apply decision threshold]
        N --> O[Write output CSV with predictions]
    end

```

---

## Requirements

- Python **3.9+**
- Recommended: a virtual environment

Install dependencies:

```bash
pip install numpy pandas scikit-learn joblib
```

(Or put them into a `requirements.txt` and run `pip install -r requirements.txt`.)

---

## 1. Training the Model

From the project root (**Customer Churn (Cars)**):

```bash
python train.py
```

`train.py` will:

1. **Generate synthetic churn data**

   - Saves to: `data/customers_churn_synthetic.csv`
   - Contains columns such as (simplified):
     - `customer_id`
     - `car_model`
     - `contract_type`
     - `tenure_months`
     - `service_calls_last_3m`
     - `satisfaction_score`
     - `monthly_payment`
     - `complaint_level`
     - `text` – free-text description of the customer’s situation
     - `churn` – target (0 = stays, 1 = churns)

2. **Split data** into train / validation / test sets.

3. **Build and train the model**

   - Text column → **TF-IDF** vectorization.
   - Logistic Regression classifier.

4. **Pick a decision threshold**

   - Uses validation probabilities to pick the threshold with the lowest total cost (a missed churner costs 5, a false alarm costs 1).

5. **Save artifacts** into `models/`:

   - `tfidf_logreg_churn.joblib` – complete scikit-learn pipeline (preprocessing + model).
   - `threshold.json` – contains:
     - `threshold` – chosen probability cutoff
     - `cost_fp` and `cost_fn` – the error costs used to choose it

---

## 2. Scoring New Customers

Use `predict.py` to generate churn predictions for any CSV that has a `text` column with no empty cells.

### Example input

You can create an example file from the synthetic data:

```bash
head -n 50 data/customers_churn_synthetic.csv > data/new_customers.csv
```

### Running predictions

```bash
python predict.py   --input data/new_customers.csv   --output data/new_customers_predictions.csv
```

What `predict.py` does:

1. Loads `models/tfidf_logreg_churn.joblib` and `models/threshold.json`.
2. Reads the input CSV (`--input`).
3. Applies the **same preprocessing** as during training (TF-IDF on the `text` column).
4. Computes:
   - `churn_proba` – probability of churn (0–1).
   - `churn_pred` – final 0/1 prediction using the stored threshold.
5. Writes a new file to `--output` (e.g. `data/new_customers_predictions.csv`) containing all original columns plus `churn_proba` and `churn_pred`.

---

## 3. Adapting This Template

Ways you can extend this project:

- Change the synthetic data generator to match your own business logic.
- In `train.py`, load a **real dataset** instead of calling `generate_synthetic_churn_data()`, and remove the `to_csv` line below it so that your data is not saved over the synthetic file. The model needs only a `text` column (no empty cells) and a 0/1 `churn` column.
- Adjust the **costs** and thresholding logic in `train.py` to match your cost of false positives vs false negatives.
- Swap Logistic Regression for other models (RandomForest, Gradient Boosting, etc.) while keeping the same pipeline interface.

---

Happy experimenting with churn prediction 🚗📉
