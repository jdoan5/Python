# Support Ticket Analytics (Ops KPIs)

Small analytics playground for IT/support tickets.

This project shows an end-to-end path from **raw tickets → curated “mini mart” (DuckDB) → KPI queries for reporting/dashboards**.

## What this project demonstrates

- **Data generation**: create a realistic synthetic support ticket CSV (or swap in a real export).
- **ETL + data modeling**: clean/enrich ticket data and build a **DuckDB** mini data mart.
- **Ops KPIs**: ticket volume, simple SLA proxy measures, and trend slices.

---

## High-level architecture (Mermaid)

```mermaid
flowchart LR
  A["Generate synthetic tickets<br/>generate_fake_tickets.py"] --> B["Raw CSV<br/>data/raw/support_tickets.csv"] 
  B --> C["ETL + enrichment<br/>etl_build_mart.py"]
  C --> D["DuckDB mini mart<br/>tickets.duckdb"]
  C --> E["Processed outputs<br/>data/processed/kpi_ticket_volume_daily.csv, kpi_by_priority.csv"]

  D --> F["KPIs / queries<br/>inspect_duckdb.py"]
  D --> G["Dashboards / reporting<br/>Dash (plotly, Streamlit, etc.)"]

  subgraph Notes["Notes"]
    N1["Replace synthetic CSV with real data (same columns)<br/>or update ETL mappings"]
  end

  N1 -.-> C
```

If the diagram does not render in your viewer, open this README on GitHub, which supports Mermaid.

---

## Project structure

```text
Support Ticket Analytics/
├─ data/
│  ├─ raw/          # Source CSV files (generated or downloaded)
│  └─ processed/    # Outputs from ETL (cleaned / enriched CSVs)
├─ etl_build_mart.py
├─ generate_fake_tickets.py
├─ inspect_duckdb.py
├─ requirements.txt
├─ tickets.duckdb
|─ app.py           #(optional) Dash (plotly app for dashboard)
|- streamlit_app.py #(optional) Streamlit app for dashboard
└─ README.md
```

---

## Setup

```bash
# 1. Create a virtual environment, recommended
python3 -m venv .venv
source .venv/bin/activate        # Windows: python -m venv .venv, then .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

---

## How to run

### 1) Generate synthetic tickets

```bash
python generate_fake_tickets.py
```

Output:

- `data/raw/support_tickets.csv`

Notes:

- You can **delete** and re-generate `data/raw/support_tickets.csv` whenever you want.
- If you replace it with a real export, keep the expected columns or update the ETL script accordingly.

### 2) Build the DuckDB mini mart + processed outputs

```bash
python etl_build_mart.py
```

This step will:

- Read `data/raw/support_tickets.csv`
- Clean and enrich the ticket data (e.g., normalize fields, derive time features, compute simple SLA signals)
- Write:
  - `tickets.duckdb` (DuckDB database)
  - processed CSVs into `data/processed/`

Why it might take time:

- Larger CSVs mean more rows to parse, type-infer, and transform. CSV parsing and grouping can take longer as file size grows.

### 3) Inspect the mart (optional)

```bash
python inspect_duckdb.py
```

You should see:

- A list of tables (for example `fact_tickets`)
- A small sample printed to the console

### 4) Open a dashboard (optional)

Both read the CSVs in `data/processed/` from step 2. `python app.py` serves the Dash app at http://127.0.0.1:8050, `streamlit run streamlit_app.py` the Streamlit app at http://localhost:8501. Each keeps running until you press Ctrl+C. The first `streamlit run` on a computer asks for an e-mail address; press Enter to skip it.

```bash
python app.py
streamlit run streamlit_app.py
```

---

## KPIs you can compute (examples)

Typical operational KPIs you can build from a ticket mart:

- **Ticket volume**: tickets created per day/week, by queue/category
- **Backlog**: open tickets over time; aging buckets (e.g., > 7 days open)
- **SLA proxy**: percent resolved within X hours/days (depending on your schema)
- **Ops health**: mean/median time-to-first-response, mean/median time-to-resolution

---

## Troubleshooting

### Mermaid diagram does not render

- Confirm your Markdown viewer supports Mermaid.
- GitHub typically renders Mermaid diagrams in README files.

### “File not found” errors

- Ensure `data/raw/support_tickets.csv` exists (run `generate_fake_tickets.py` first).
- Ensure you are running commands from the project root folder.

### Slow ETL on large CSVs

- This is normal: more rows mean more parsing + transformations.
- Optional improvements (future):
  - Use DuckDB to read CSVs directly and push down filtering/aggregation.
  - Predefine column types to avoid expensive inference.
  - Partition raw data by date for incremental runs.

---

## License

Personal portfolio project. Use freely for learning and demos.
