import duckdb
from pathlib import Path

# Paths
JSON_DIR = Path("data/JSON-export")
JSON_DIR.mkdir(exist_ok=True)

con = duckdb.connect("mini_data_mart.duckdb")

tables = ["dim_customer", "dim_product", "dim_date", "fact_sales"]

print("=== Exporting tables to JSON ===")
for t in tables:
    out_path = JSON_DIR / f"{t}.json"
    print(f"Exporting {t} → {out_path}")

    # One JSON array per table
    con.execute(f"COPY {t} TO '{out_path}' (FORMAT JSON, ARRAY true);")

print("\nDone! JSONs saved in data/JSON-export/")