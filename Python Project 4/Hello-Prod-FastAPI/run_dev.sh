#!/usr/bin/env bash
# Start the API with auto-reload on http://127.0.0.1:8000
set -euo pipefail
cd "$(dirname "$0")"
exec uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
