# Customer Churn Prediction

A compact, **diagram‑first** project for training a churn classifier and scoring customers from the command line.  
The first diagram shows what the scripts do; the later ones sketch a possible production design.

> **Tech highlights:** Python, scikit‑learn (logistic regression), SHAP, permutation importance, reproducible runs.

---

## How It Works

```mermaid
flowchart TB
  DATA["data.csv<br/>7 features, 1 churn label"]

  DATA --> BASE["baseline.py<br/>predicts the<br/>most common class"]
  BASE --> BASEOUT["Baseline accuracy<br/>(printed)"]

  subgraph TRAIN["train.py"]
    CLEAN["Clean column names<br/>and churn labels"]
    SPLIT["Hold-out split<br/>80/20, stratified"]
    FIT["Fit one pipeline:<br/>impute, scale,<br/>one-hot encode,<br/>logistic regression"]
    COST["Score the test rows,<br/>pick the threshold<br/>with the lowest cost"]
    CLEAN --> SPLIT
    SPLIT -->|"training rows"| FIT
    SPLIT -->|"test rows"| COST
    FIT --> COST
  end

  DATA --> CLEAN
  FIT --> MODEL["models/churn_model.joblib<br/>(the whole pipeline)"]
  COST --> THRESH["runs/threshold.json"]
  COST --> CURVES["runs/roc_curve.png<br/>runs/pr_curve.png"]

  MODEL --> PREDICT["predict.py<br/>scores customers from<br/>JSON or a CSV file"]
  THRESH --> PREDICT
  PREDICT --> SCORES["Churn probability and<br/>0/1 prediction, printed<br/>or saved to predictions.csv"]

  MODEL --> SHAP["shap_explain.py<br/>SHAP values for each row"]
  DATA --> SHAP
  SHAP --> SHAPPLOT["runs/shap_summary.png"]

  MODEL --> PERM["perm_importance.py<br/>shuffles each feature"]
  DATA --> PERM
  PERM --> PERMTABLE["runs/perm_importance.csv"]
```

In the threshold step, a missed churner costs 5 and a false alarm costs 1; both costs are set in `train.py`.

`data.csv` is a 6-row sample, enough to run every script. For meaningful scores, replace it with a larger file that has the same columns and Yes/No churn labels.

---

## Quick Start

> Requires Python 3.9+

```bash
# 1) (optional) create & activate a venv
python3 -m venv .venv && source .venv/bin/activate  # Windows: python -m venv .venv, then .venv\Scripts\activate

# 2) install common deps
pip install -U pandas numpy scikit-learn shap matplotlib joblib

# 3) run a baseline
python baseline.py

# 4) train a model (steps 5 and 6 load it)
python train.py

# 5) explainability (SHAP + permutation importance)
python shap_explain.py
python perm_importance.py

# 6) predict
python predict.py --json '{"tenure": 12, "monthly_charges": 70.35, "total_charges": 844.2, "contract": "Month-to-month", "payment_method": "Credit card", "gender": "Female", "senior_citizen": 0}'
```

---

## Folder Layout

```
.
├── data.csv              # sample data
├── config.yaml           # settings sketch, not read by the scripts
├── baseline.py
├── train.py
├── predict.py
├── shap_explain.py
├── perm_importance.py
├── models/               # churn_model.joblib
└── runs/                 # threshold.json, the plots and perm_importance.csv
```

---

## CLI (Arguments Summary)

- `baseline.py` — quick sanity check: predicts the most common class for the test rows and prints the accuracy
- `train.py` — trains, evaluates (ROC-AUC, precision, recall, F1), saves `models/churn_model.joblib`, `runs/threshold.json`, `runs/roc_curve.png` and `runs/pr_curve.png`
- `predict.py` — loads artifacts and scores a single JSON row (`--json`) or a CSV (`--file`); CSV results go to `predictions.csv` or the path in `--out`
- `shap_explain.py` — SHAP summary plot, saved as `runs/shap_summary.png`
- `perm_importance.py` — permutation feature importance, saved as `runs/perm_importance.csv`

> `predict.py --help` shows its options; the other scripts take none.

---

## Possible Production Design (Not Built Here)

> These diagrams sketch how the project could run in production. This folder contains the five local scripts described above; it has no API, database, model registry, monitoring, drift checks or test suite, and no script reads `config.yaml`.

### Serving Flow (Request → Decision)

```mermaid
sequenceDiagram
  participant Client
  participant API as FastAPI /predict (optional)
  participant X as Transformer
  participant M as Model
  Client->>API: JSON payload
  API->>X: validate + transform
  X->>M: ndarray(features)
  M-->>API: probability p(churn)
  API-->>Client: {prob: p, label: (p>=τ)}
```

### Data Model (Simplified)

```mermaid
erDiagram
  CUSTOMER ||--o{ ACCOUNT : has
  CUSTOMER {
    string customer_id PK
    date   signup_date
    string segment
    bool   is_active
    int    tenure_months
  }
  ACCOUNT {
    string account_id PK
    string customer_id FK
    string plan_type
    float  monthly_fee
    bool   auto_pay
  }
  USAGE }o--|| CUSTOMER : belongs_to
  USAGE {
    string customer_id FK
    int    calls_last_30d
    float  data_gb_last_30d
    int    support_tickets_90d
    bool   promo_used
    bool   churn_label
  }
```

### Experiment Lifecycle

```mermaid
stateDiagram-v2
  [*] --> DraftConfig
  DraftConfig --> TrainRun : lock seed & params
  TrainRun --> Evaluate : metrics logged
  Evaluate --> Explain : SHAP, PermImport
  Explain --> Register : save model+preproc
  Register --> Release : tag version
  Release --> [*]
```

### Config at a Glance (Optional)

```mermaid
flowchart TB
  CFG[config.yaml]
  CFG --> HP[hyperparameters]
  CFG --> FE2[feature_list]
  CFG --> THR[decision_threshold τ]
  CFG --> PATHS[artifact_paths]
```

### Quality Gates

```mermaid
flowchart LR
  M[Candidate Model] --> TESTS[Unit & Data Tests]
  TESTS --> BIAS[Drift & Bias Checks]
  BIAS --> OK{Meets Gates?}
  OK -- Yes --> REG[(Registry)]
  OK -- No --> REWORK[Revise features/params]
```

### Rollback Strategy

```mermaid
flowchart LR
  LIVE[(Prod Model vN)] --> MON[Monitor]
  MON --> BAD{Degradation?}
  BAD -- Yes --> RB[Rollback to vN-1]
  BAD -- No --> KEEP[Keep vN]
```

---

## Rendering Mermaid Locally

GitHub renders Mermaid diagrams automatically.  
For local preview, use VS Code with **Markdown Preview Mermaid Support** extension.

---

## License

MIT, see [LICENSE](../../LICENSE) in the repository root.
