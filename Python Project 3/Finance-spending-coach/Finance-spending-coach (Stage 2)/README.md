# Finance Spending Coach — Stage 2 (UI + Coach API)

Stage 2 builds on the Stage 1 API by:

-   Keeping the same **overspending risk model** and `/score_profile` endpoint.
-   Extending the **browser UI** (`index.html`) served by FastAPI with an “Ask AI coach” button and panel.
-   Introducing a **coach endpoint** `/coach_profile` that adds narrative guidance for the risk level to the model output (no KB/RAG yet).
-   Keeping the **Dockerfile** from Stage 1, so the whole app can be run as a self‑contained container.

> This is a good “full‑stack but small” demo: Python + FastAPI backend, minimal HTML/JS front‑end, and a persisted ML model artifact.

---

## Repository layout (Stage 2)

```text
app/
  static/
    index.html          # Front-end single page (form + JS calls to API)
  __init__.py
  api.py                # FastAPI app, routes, and static hosting
  features.py           # Feature engineering for the model
  model.py              # Train / load / score overspending model
  rag.py                # Coach messages for /coach_profile: fixed text per risk level (no KB yet)
  schemas.py            # Pydantic request/response models

data/
  model_artifacts/
    model.pkl           # Fitted scikit-learn pipeline (StandardScaler + LogisticRegression)
  transactions_monthly.csv  # Monthly synthetic features (+ overspend_flag)
  transactions_raw.csv      # Same amounts, one row per customer, month and category (not read by the app)

scripts/
  generate_fake_transactions.py  # Helper to regenerate synthetic CSVs

Dockerfile
requirements.txt
README.md                 # This file
```

---

## Architecture (Stage 2 only)

```mermaid
graph TD
    user[Browser UI / Swagger UI] -->|HTTP JSON| api[FastAPI service]
    api --> score[ML model and scoring]

    score --> monthly[(transactions_monthly.csv)]
    score --> artifact[(model.pkl)]

    api --> coach
    coach["Coach messages (rag.py) – fixed text per risk level"]
```

**Flow:**

1.  The browser UI (or Swagger) sends a JSON payload describing a monthly spending profile.
2.  FastAPI validates it against `SpendingProfile` (Pydantic) from `schemas.py`.
3.  `model.py` converts the profile into numeric features (`features.py`), runs the scikit‑learn pipeline, and returns the overspending probability.
4.  `/score_profile` responds with probability + simple suggestions (used for both Swagger and the UI).
5.  `/coach_profile` (Stage 2) runs the same scoring and adds a `coach_message` for the risk level, which the UI shows in its “AI coach” panel.

---

## Running locally (no Docker)

From the Stage 2 project root:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 1. (Optional) Regenerate synthetic data

If you want to rebuild the CSVs or tweak their parameters:

```bash
python scripts/generate_fake_transactions.py
```

`model.py` is written to train a model lazily if `data/model_artifacts/model.pkl` is missing or cannot be loaded. In Stage 2, a pre‑trained `model.pkl` is already committed, so you can run without retraining. To train on changed data, delete `model.pkl` first.

### 2. Start the FastAPI app

```bash
uvicorn app.api:app --reload
```

Then:

-   UI front‑end: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
-   API docs (Swagger): [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## Running via Docker

From the Stage 2 project root:

```bash
# Build image
docker build -t finance-spending-coach .

# Run container
docker run --rm -p 8000:8000 finance-spending-coach
```

Then open:

-   UI: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
-   Swagger: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

The image:

-   Uses `python:3.11-slim` as a base.
-   Installs `requirements.txt`.
-   Copies the app, data, and artifacts into `/app`.
-   Runs `uvicorn app.api:app --host 0.0.0.0 --port 8000`.

---

## API surface (Stage 2)

### `GET /health`

Simple healthcheck; returns `{"status": "ok"}` if the service is ready.

### `POST /score_profile`

Input body (`savings_rate` is a fraction: 0.10 means 10%):

```json
{
  "income": 4000,
  "housing": 1400,
  "food": 600,
  "transport": 250,
  "shopping": 300,
  "entertainment": 200,
  "other": 150,
  "savings_rate": 0.10
}
```

Response (example, probability rounded):

```json
{
  "probability": 0.00007,
  "risk_level": "low",
  "suggestions": [
    "You are on track; keep saving consistently each month.",
    "Consider nudging savings towards ~15–20% of income."
  ]
}
```

This is what drives the **Result** panel in the front‑end.

### `POST /coach_profile`

Stage 2 adds a higher‑level “coach” endpoint that:

-   Calls the same scoring logic as `/score_profile`.
-   Returns the same fields plus `coach_message`, a short message with advice for the risk level.

Input body: the same plain profile as for `/score_profile`.

Response (example, probability rounded):

```json
{
  "probability": 0.00007,
  "risk_level": "low",
  "suggestions": [
    "You are on track; keep saving consistently each month.",
    "Consider nudging savings towards ~15–20% of income."
  ],
  "coach_message": "Your spending pattern looks sustainable. Keep your current habits and review recurring expenses every few months. You could slowly increase your savings rate if it feels comfortable."
}
```

In Stage 2 this message is **template‑based / rule‑driven**, not truly RAG‑grounded yet: `app/rag.py` picks one of three fixed texts by risk level. Stage 3 adds a question field and a KB + retrieval layer.

---

## Front‑end behaviour (index.html)

The HTML/JS front‑end:

-   Renders an input grid for income + 6 spending categories + savings rate.
-   Provides two main actions:
    -   **Score my month** – `POST /score_profile`, shows probability, risk level, and a suggestions list.
    -   **Ask AI coach** – `POST /coach_profile`, shows the same result plus the coach message in an “AI coach” panel.
-   Shows a short helper text: `Calls /score_profile or /coach_profile under the hood.`
-   Displays error messages inline if any API call fails (e.g. network / validation errors).

This makes Stage 2 suitable as a **live demo page** on a portfolio site: a visitor can open the page, change the inputs, and see the model + coach responses instantly.

---

## How Stage 2 differs from Stage 1

-   **Same dataset** (`transactions_raw.csv`, `transactions_monthly.csv`) and model design.
-   **Same:** Persistent model artifact in `data/model_artifacts/model.pkl` to avoid training on every startup.
-   **Changed:** `/score_profile` returns the probability as `probability` (Stage 1: `overspend_probability`).
-   **Extended:** `static/index.html` front‑end, with a new layout and a panel for the coach message.
-   **New:** `/coach_profile` endpoint and corresponding UI button (“Ask AI coach”). The coach explanation is still template‑based (no KB yet).

Stage 3 extends this with:

-   A local Markdown knowledge base in `kb/`.
-   A TF-IDF index (in memory, built at startup).
-   A RAG‑style coach that takes a question and grounds its tips in the KB.