# Mini Data Mart with DuckDB — Stage 2 (CSV-Driven Load)

Stage 2 upgrades the mini data mart from **hardcoded seed inserts** (Stage 1) to a **repeatable CSV → DuckDB build**.
When you update `fact_sales.csv`, you can rebuild the database and immediately see the changes in analytics queries.

> **Data source:** Synthetic / generated dataset for learning and demonstration purposes (no real customer or production data).

---

## Stage 2 pipeline (Mermaid)

```mermaid
flowchart TB
  A[fact_sales.csv<br/>names-based input] --> B[mini_data_mart.py<br/>Build / ETL]
  B --> C[DuckDB staging<br/>stg_sales]
  C --> D[Build dimensions<br/>dim_customer / dim_product / dim_date]
  D --> E[Load fact table<br/>fact_sales]
  E --> F[mini_data_mart.duckdb<br/>Star schema ready]

  F --> G[explore_mini_data_mart.py<br/>Analytics queries]
  F --> H[inspect_duckdb.py<br/>Optional: quick schema check]
  F --> I[export_to_csv.py / export_to_json.py<br/>Optional exports]
  I --> J[data/CSV-export & data/JSON-export<br/>Generated outputs]
```

---

## What Stage 2 adds

- **CSV-driven fact load** (and automatic dimension building)
- **Rebuildable pipeline**: build → query → export
- **Input validation** for dates and numeric fields
- A **names-based CSV format** so you can edit the dataset without managing IDs manually

---

## Project structure

```
Mini Data Mart with DuckDB (Stage 2)/
├─ mini_data_mart.py              # Build script: reads CSV → creates star schema in DuckDB
├─ explore_mini_data_mart.py      # Example analytics queries (reads DuckDB)
├─ inspect_duckdb.py              # (Optional) quick schema/table inspection helper
├─ export_to_csv.py               # (Optional) export to data/CSV-export/
├─ export_to_json.py              # (Optional) export to data/JSON-export/
├─ fact_sales.csv                 # Your input data (edit this for new rows)
├─ fact_sales.template.csv        # Template showing expected CSV columns
├─ requirements.txt               # Python packages for this stage
├─ mini_data_mart.duckdb          # GENERATED (database file)
└─ data/
   ├─ CSV-export/                 # GENERATED (optional exporters)
   └─ JSON-export/                # GENERATED (optional exporters)
```

---

## Requirements

- Python 3.11+ recommended  
- DuckDB Python package  
- Pandas, for `inspect_duckdb.py` and `export_to_csv.py`

### Install (virtualenv recommended)

From the Stage 2 project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate

python -m ensurepip --upgrade
python -m pip install --upgrade pip

pip install -r requirements.txt
```

To build and query only, `pip install duckdb` is enough.

---

## Input CSV format (Stage 2)

### Preferred: names-based CSV (recommended)

To use your own data, copy the template and edit the copy. This replaces the sample data in `fact_sales.csv`, so skip this step if you only want to try the project:

```bash
cp fact_sales.template.csv fact_sales.csv
```

**Expected columns** (`sale_id`, `region` and `category` are optional; to leave one out, delete its name from the header row and its value from every row):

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

**How it loads:**
- `mini_data_mart.py` reads your CSV into a staging table (`stg_sales`)
- It builds:
  - `dim_customer` from distinct `(customer_name, region)`
  - `dim_product` from distinct `(product_name, category)`
  - `dim_date` from distinct `order_date`
- It loads `fact_sales` by joining the staging rows to those dimensions
- `sale_id` is taken from the CSV; if it is empty or the column is missing, the row gets its row number

---

## Run steps

### 1) Build (creates/rebuilds the DuckDB star schema)

```bash
python3 mini_data_mart.py
```

### 2) Explore (run analytics queries)

```bash
python3 explore_mini_data_mart.py
```

### 3) Optional: Inspect database quickly

```bash
python3 inspect_duckdb.py
```

### 4) Optional: Export outputs

If you have `export_to_csv.py` / `export_to_json.py` in the folder:

```bash
python3 export_to_csv.py
python3 export_to_json.py
```

If you prefer DuckDB-native exports, you can also do:

```sql
COPY (SELECT * FROM fact_sales) TO 'data/CSV-export/fact_sales.csv' (HEADER, DELIMITER ',');
```

---

## Rebuild from scratch (clean reset)

Use this when you want a “fresh start”:

```bash
rm -f mini_data_mart.duckdb
rm -rf data/CSV-export data/JSON-export

python3 mini_data_mart.py
python3 explore_mini_data_mart.py
```

Notes:
- `mini_data_mart.py` also drops/recreates tables each run, so deleting the DB file is not strictly required.
- Deleting the DB is helpful if you want to guarantee there is no leftover state.

---

## If you edit `fact_sales.csv`, what must you rerun?

- To reflect CSV changes in DuckDB: **rerun `mini_data_mart.py`**
- To see results after rebuild: rerun `explore_mini_data_mart.py`

---

## Common errors and fixes

### `Table with name fact_sales does not exist`
You ran the explore script before successfully building the database.

Fix:

```bash
python3 mini_data_mart.py
python3 explore_mini_data_mart.py
```

### `Unsupported fact_sales.csv format`
The header row of `fact_sales.csv` is missing a required column, or a row has a different number of values than the header row. The error lists the column names that were found.

Fix:
- Ensure the header row has `customer_name`, `product_name`, `order_date`, `quantity` and `unit_price` (`sale_id`, `region` and `category` are optional)
- Ensure every row has one value for each name in the header row
- Start from `fact_sales.template.csv`

### `No module named pip`, `No module named duckdb` or `No module named pandas`
Your virtualenv is missing pip and/or packages.

Fix (inside the venv):

```bash
python -m ensurepip --upgrade
python -m pip install --upgrade pip
pip install -r requirements.txt
```
