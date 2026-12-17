# Recommended entry point: build the data mart, then run the example queries

import runpy
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

for script in ("mini_data_mart.py", "explore_mini_data_mart.py"):
    runpy.run_path(str(BASE_DIR / script), run_name="__main__")
