# Customer Metrics Pipeline & API
A small, reviewer-friendly project that:
1) **builds a churn-style model** from generated customer data with a one-command pipeline, and  
2) **serves predictions** through a **FastAPI** endpoint with saved artifacts.

This repo is intentionally lightweight: clear run steps, visible outputs, and a simple API surface.

---

## What this project demonstrates
- **Synthetic data → model training → saved artifacts** (model + feature schema)
- **FastAPI inference service** loading the saved artifacts
- A reproducible, “easy to evaluate” workflow (single command to rebuild artifacts)

---

## Repository layout (as in this folder)
```text
Customer Metrics Pipeline & API/
├─ bruno/
├─ customer_metrics/
│  ├─ api/
│  │  ├─ __init__.py
│  │  └─ main.py
│  ├─ pipeline/
│  │  ├─ __init__.py
│  │  └─ train_model.py
│  ├─ data/
│  │  └─ customers_synthetic.csv
│  ├─ artifacts/
│  │  ├─ customer_churn_model.joblib
│  │  └─ feature_columns.json
│  ├─ __init__.py
│  └─ config.py
├─ data/                  # sample and placeholder files, not used by the code
├─ README.md
├─ requirements.txt
└─ run_pipeline.py
```

---

## Pipeline flow (Mermaid)
```mermaid
flowchart TD
  A[run_pipeline.py] --> B[train_model.py]
  B -->|generates 5,000 customers| C[customer_metrics/data/customers_synthetic.csv]
  C -->|trains| D[Logistic regression]
  D --> E[customer_metrics/artifacts/customer_churn_model.joblib]
  B --> F[customer_metrics/artifacts/feature_columns.json]
  E --> G[FastAPI API service]
  F --> G
```

---

## Re-run everything (clean rebuild)
These steps rebuild outputs from scratch and are the simplest “reviewer path.”

### 1) Create a virtual environment
macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows:
```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

### 3) Rebuild artifacts (data → model)
```bash
python run_pipeline.py
```

After the run, you should see:
- `customer_metrics/artifacts/customer_churn_model.joblib`
- `customer_metrics/artifacts/feature_columns.json`
- `customer_metrics/data/customers_synthetic.csv`

---

## Run the API locally
### Start the server
From the project root:
```bash
python -m uvicorn customer_metrics.api.main:app --reload
```

### Quick checks
Health check:
```bash
curl http://127.0.0.1:8000/health
```

OpenAPI docs:
- `http://127.0.0.1:8000/docs`

---

## How to call `/score_customer`
The API expects a JSON payload matching the feature schema used by the model.

Recommended way to confirm the expected inputs:
- Open `customer_metrics/artifacts/feature_columns.json`
- Inspect the columns in `customer_metrics/data/customers_synthetic.csv` (all except `churn`, which is the label)

Example request:
```bash
curl -X POST "http://127.0.0.1:8000/score_customer"   -H "Content-Type: application/json"   -d '{
    "age": 45,
    "tenure_months": 24,
    "avg_monthly_spend": 120.0,
    "num_support_tickets": 1,
    "is_premium": 1
  }'
```

Example response (the exact probability depends on the trained model):
```json
{
  "churn_probability": 0.0323,
  "churn_label": 0,
  "feature_order": ["age", "tenure_months", "avg_monthly_spend", "num_support_tickets", "is_premium"]
}
```

A missing field, or a value outside these limits, returns `422`: `age` 0–120, `is_premium` 0 or 1, the other three 0 or more. All except `avg_monthly_spend` must be whole numbers.

---

## Test with Bruno
The `bruno/` folder is a [Bruno](https://www.usebruno.com/) collection that covers both endpoints and every input limit.

With the API running on port 8000, open the `bruno` folder in the Bruno app, pick the `local` environment and run the collection. Or use the command line (needs Node.js):
```bash
cd bruno
npx -y @usebruno/cli run --env local
```

---

## What to review (fast evaluator guide)
If you only have 2–3 minutes:
1. `run_pipeline.py` — single entrypoint for rebuild
2. `customer_metrics/pipeline/train_model.py` — data generation → training → saved artifacts
3. `customer_metrics/api/main.py` — model loading + `/health` + `/score_customer`
4. `customer_metrics/artifacts/` — saved model + schema

---

## Notes / assumptions (honest scope)
- This is a **portfolio-style** pipeline and inference service: the goal is clarity and reproducibility over production scale.
- If you want to harden this further: add unit tests and a minimal CI workflow (lint + tests).
