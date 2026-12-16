# Hello-Prod FastAPI

A tiny **production-style FastAPI starter** you can run locally in minutes:

- Clear app structure (`app/`, `tests/`, config module)
- Versioned API router (`app/api/v1.py`)
- Health check + tests (`tests/test_health.py`)
- Scripted dev run (`run_dev.sh`)
- Interactive docs (Swagger / ReDoc)

---

## Project structure

```
Hello-Prod-FastAPI/
├─ app/
│  ├─ __init__.py
│  ├─ config.py
│  ├─ main.py
│  └─ api/
│     ├─ __init__.py
│     └─ v1.py
├─ bruno/
├─ tests/
│  └─ test_health.py
├─ requirements.txt
├─ run_dev.sh
└─ README.md
```

---

## Prerequisites

- Python **3.11+** (3.10 is usually fine)
- `pip` + `venv`
- macOS/Linux shell or Windows PowerShell

---

## How to re-run everything (clean end-to-end)

### 1) Create / refresh your virtual environment

**macOS / Linux**
```bash
cd Hello-Prod-FastAPI
rm -rf .venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Windows (PowerShell)**
```powershell
cd Hello-Prod-FastAPI
Remove-Item -Recurse -Force .venv -ErrorAction SilentlyContinue
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2) Run the API (dev)

Option A — use the script (macOS / Linux):
```bash
./run_dev.sh
```

Option B — run Uvicorn directly:
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 3) Smoke test locally

Leave the server running, open a second terminal in the project folder and activate the environment there too: `source .venv/bin/activate` (Windows: `.\.venv\Scripts\Activate.ps1`).

Open:
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

Or via curl:
```bash
curl -s http://127.0.0.1:8000/api/v1/health | python -m json.tool
```

### 4) Run tests

```bash
pip install pytest httpx
python -m pytest -q
```

If tests fail after dependency changes, repeat step (1) to rebuild the environment.

### 5) Test with Bruno

The `bruno/` folder is a [Bruno](https://www.usebruno.com/) collection that covers every API route and the Swagger page, plus the 404 and 405 cases.

With the API running on port 8000, open the `bruno` folder in the Bruno app, pick the `local` environment and run the collection. Or use the command line (needs Node.js):

```bash
cd bruno
npx -y @usebruno/cli run --env local
```

---

## Endpoints (typical)

These are the common “reviewer” endpoints in this repo:

- `GET /api/v1/health` — health check used by tests and smoke checks
- `GET /docs` — Swagger UI (OpenAPI)

(Additional routes live under `app/api/v1.py`.)

---

## Request flow (Mermaid)

High-level request path through the app (startup → routing → handler → response):

```mermaid
flowchart TD
  U[Client] -->|HTTP request| ASGI[Uvicorn ASGI server]
  ASGI --> APP[FastAPI app<br/>app.main]
  APP --> RT[Router / versioned API<br/>app.api.v1]
  RT --> H[Endpoint handler]
  H --> RESP[JSON response]
  RESP --> U

  H -->|raises error| EH[Exception handling]
  EH --> RESP
```

> If Mermaid doesn’t render on your viewer, ensure the renderer supports Mermaid *and* that the fenced block is exactly ```mermaid.

---

## Notes

- `app/config.py` typically centralizes settings (env vars, defaults). If you add env vars later, document them here.
- Unexpected errors return a JSON `500`. To get the full traceback in the response while developing, set `DEBUG=true` in the environment or in a `.env` file in this folder, then restart the server.
- Keep `tests/` aligned with your public endpoints so reviewers can run `python -m pytest` and trust the health checks.
