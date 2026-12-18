# Mini Data Mart with DuckDB (Python)

A small **star-schema “mini data mart”** built with **DuckDB** + **Python**.  
It’s designed as a portfolio-friendly analytics project: repeatable build scripts, clean dimensional modeling, and example queries.

> **Data note:** All data is **synthetic / generated** for learning and demo purposes (no real customer or production data).

---

## Instructions to run the project

- Build a **DuckDB database file** (`mini_data_mart.duckdb`)
- Load a **star schema**:
  - `dim_customer`, `dim_product`, `dim_date`
  - `fact_sales`
- Run **analytics queries** (examples provided)
- (Optional) Export results to **CSV / JSON**
- In Stage 2: edit a CSV file and **rebuild** the warehouse to instantly reflect new data

---

## Architecture overview

```mermaid
flowchart TB
  A["Source data\nStage 1: hardcoded seed rows\nStage 2: fact_sales.csv"] --> B["mini_data_mart.py\nBuild / ETL"]
  B --> C["DuckDB file\nmini_data_mart.duckdb"]

  C --> D["explore_mini_data_mart.py\nAnalytics queries"]
  C --> E["inspect_duckdb.py\n(optional) schema/table checks"]
  C --> F["export_to_csv.py / export_to_json.py\n(optional) exports"]
  F --> G["data/CSV-export/*.csv\ndata/JSON-export/*.json"]
```

---

## Star schema (logical model)

```mermaid
erDiagram
    DIM_CUSTOMER ||--o{ FACT_SALES : customer_id
    DIM_PRODUCT  ||--o{ FACT_SALES : product_id
    DIM_DATE     ||--o{ FACT_SALES : order_date

    DIM_CUSTOMER {
        INT customer_id PK
        VARCHAR customer_name
        VARCHAR region
    }

    DIM_PRODUCT {
        INT product_id PK
        VARCHAR product_name
        VARCHAR category
    }

    DIM_DATE {
        DATE date PK
        INT year
        INT month
        VARCHAR day_of_week
    }

    FACT_SALES {
        INT sale_id PK
        INT customer_id FK
        INT product_id FK
        DATE order_date FK
        INT quantity
        DOUBLE unit_price
    }
```

---

## Stages 

### Stage 1 — Hardcoded seed data

- `mini_data_mart.py` creates the schema and inserts a small synthetic dataset directly in code.
- Great for: proving the schema + queries work end-to-end.

### Stage 2 — CSV-driven build (repeatable pipeline)

- `fact_sales.csv` becomes the **source-of-truth** for the fact table input.
- The build script loads to a staging table and **auto-builds dimensions** from distinct names/dates.
- Great for: real “data pipeline” workflow (edit input → rebuild DB → rerun analytics).

---

## Project structure (typical)

Stage 1 (example):

```
Mini Data Mart with DuckDB (Stage 1)/
├─ mini_data_mart.py
├─ explore_mini_data_mart.py
├─ inspect_duckdb.py
├─ export_to_csv.py
├─ export_to_json.py
├─ run.py
├─ requirements.txt
└─ README.md
```

Stage 2 (example):

```
Mini Data Mart with DuckDB (Stage 2)/
├─ mini_data_mart.py
├─ explore_mini_data_mart.py
├─ inspect_duckdb.py
├─ export_to_csv.py
├─ export_to_json.py
├─ fact_sales.csv
├─ fact_sales.template.csv
├─ mini_data_mart.duckdb          # generated
└─ data/
   ├─ CSV-export/                 # generated
   └─ JSON-export/                # generated
```

---

## Requirements

- **Python 3.11+** recommended
- Python packages:
  - `duckdb`
  - `pandas`

---

## Setup

Run all commands in the folder of the stage you want to try.

### 1) Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

---

## Run the project

### Stage 1 (seeded)

Build the database + run analytics:

```bash
python3 mini_data_mart.py
python3 explore_mini_data_mart.py
```

If you have a helper runner:

```bash
python3 run.py
```

### Stage 2 (CSV-driven)

1) Build (creates/rebuilds the schema + loads from CSV):

```bash
python3 mini_data_mart.py
```

2) Explore:

```bash
python3 explore_mini_data_mart.py
```

3) Optional inspection:

```bash
python3 inspect_duckdb.py
```

4) Optional exports:

```bash
python3 export_to_csv.py
python3 export_to_json.py
```

---

## CSV input format (Stage 2)

To use your own data, copy the template and edit the copy. This replaces the sample data in `fact_sales.csv`, so skip this step if you only want to try the project:

```bash
cp fact_sales.template.csv fact_sales.csv
```

Expected columns (`sale_id`, `region` and `category` are optional; to leave one out, delete its name from the header row and its value from every row):

- `sale_id` (integer; leave it empty in every row, or leave the column out, to number the rows automatically)
- `customer_name`
- `region` (may be empty or left out; `Unknown` is used)
- `product_name`
- `category` (may be empty or left out; `Unknown` is used)
- `order_date` (YYYY-MM-DD)
- `quantity` (integer)
- `unit_price` (number)

The template has three example rows. In the last one, `region` and `category` are empty.

Example:

```csv
sale_id,customer_name,region,product_name,category,order_date,quantity,unit_price
1,Alice,North,Laptop,Electronics,2025-01-01,1,1200.00
```

After you edit `fact_sales.csv`, rebuild:

```bash
python3 mini_data_mart.py
python3 explore_mini_data_mart.py
```

---

## Reset / rebuild from scratch

Safe cleanup (removes generated outputs):

```bash
rm -f mini_data_mart.duckdb
rm -rf data/CSV-export data/JSON-export
python3 mini_data_mart.py
python3 explore_mini_data_mart.py
```

---

## Troubleshooting

### `ModuleNotFoundError: duckdb`

Activate your venv and install dependencies:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

### `Table ... does not exist`

You ran explore/export before building the database:

```bash
python3 mini_data_mart.py
python3 explore_mini_data_mart.py
```

### Stage 2 `Unsupported fact_sales.csv format`

The header row of `fact_sales.csv` is missing a required column (`customer_name`, `product_name`, `order_date`, `quantity` or `unit_price`), or a row has a different number of values than the header row.  
Fix by starting from `fact_sales.template.csv`.

---


