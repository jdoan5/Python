# Customer Metrics Pipeline & API
A small, reviewer-friendly project that:
1) **builds a churn-style model** from a customer CSV via a simple ETL/feature pipeline, and  
2) **serves predictions** through a **FastAPI** endpoint with saved artifacts.

This repo is intentionally lightweight: clear run steps, visible outputs, and a simple API surface.

---

## What this project demonstrates
- **ETL → features → model training → saved artifacts** (model + feature schema)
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
│  │  ├─ ingest_customers.py
│  │  ├─ build_features.py
│  │  └─ train_model.py
│  ├─ artifacts/
│  │  ├─ customer_churn_model.joblib
│  │  └─ feature_columns.json
│  ├─ __init__.py
│  └─ config.py
├─ data/
│  ├─ raw/
│  │  └─ customers_raw.csv
│  ├─ processed/
│  │  └─ customers_features.csv
│  └─ models/
│     ├─ churn_model.joblib
│     └─ feature_columns.json
├─ README.md
├─ requirements.txt
└─ run_pipeline.py
```

> Note on artifacts: this project may write **two copies** of artifacts:
> - `customer_metrics/artifacts/` (used by the API at runtime)
> - `data/models/` (a convenient, “easy to find” export for reviewers)
>
> If you prefer only one location, keep `customer_metrics/artifacts/` as the source of truth and remove/ignore `data/models/`.

---

## Pipeline flow (Mermaid)
```mermaid
flowchart TD
  A[data/raw/customers_raw.csv] --> B[ingest_customers.py]
  B --> C[build_features.py]
  C --> D[train_model.py]
  D --> E[customer_metrics/artifacts/customer_churn_model.joblib]
  D --> F[customer_metrics/artifacts/feature_columns.json]
  C --> G[data/processed/customers_features.csv]
  D --> H[data/models/churn_model.joblib]
  D --> I[data/models/feature_columns.json]
  E --> J[FastAPI API service]
  F --> J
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

### 3) Rebuild artifacts (ETL → features → model)
```bash
python run_pipeline.py
```

After the run, you should see:
- `customer_metrics/artifacts/customer_churn_model.joblib`
- `customer_metrics/artifacts/feature_columns.json`
- `data/processed/customers_features.csv`
- (optional export) `data/models/*`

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
- Inspect the raw columns in `data/raw/customers_raw.csv`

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

A missing field, or a value outside these limits, returns `422`: `age` 0–120, `is_premium` 0 or 1, the other three 0 or more.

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
2. `customer_metrics/pipeline/*` — ingestion → features → training
3. `customer_metrics/api/main.py` — model loading + `/health` + `/score_customer`
4. `customer_metrics/artifacts/` — saved model + schema

---

## Notes / assumptions (honest scope)
- This is a **portfolio-style** pipeline and inference service: the goal is clarity and reproducibility over production scale.
- If you want to harden this further: add unit tests and a minimal CI workflow (lint + tests).
