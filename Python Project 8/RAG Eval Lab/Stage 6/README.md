# Stage 6: a live demo

**Live:** [rag-eval-lab.streamlit.app](https://rag-eval-lab.streamlit.app). When it has had no visitors for a
while, Community Cloud puts it to sleep, and the next visitor wakes it with a click.

A Streamlit app that shows what the earlier stages built and measured, with **no API key and no LLM call**:

| Page | What it shows | Where it comes from |
|---|---|---|
| **Ask the docs** | Your question searched over the pinned FastAPI docs (release 0.165.0): the top 5 sections from Stage 3's selected pipeline, heading+hybrid+rerank (hhr), each with its heading path, a snippet and a link to fastapi.tiangolo.com, and the search time. A checkbox shows BM25 (heading+bm25) beside it. | Stage 3's own retrieval code, run live on the CPU (two small local models) |
| **Leaderboard** | Stage 3's 35 retrieval configurations by its five headline metrics, each mean with its 95% interval, sortable, with a role column marking the configuration the plan selected (the one Ask the docs runs), the chain's reference, the baseline and the exploratory variants; the confirmatory chain with its verdicts; the quality and cost chart. | `Stage 3/results/summary.json`, `Stage 3/results/quality_cost.svg` |
| **Pilot answers** | Any of the 12 pilot questions with the hhr and baseline cited answers side by side: each unit with the support judge's label (and its reason on hover) and its citations, the correctness judge's verdict, or why there is none, and supported-correct (SC). The pilot's findings in three sentences, labelled as a 12-question pilot. | `Stage 4/pilot/answers.json` (made by `Stage 4/analysis/export_pilot.py`), `Stage 4/pilot/REPORT.json` |

The answers on the third page are the pilot's stored ones, generated and judged when the pilot ran: the app never
calls a model API and reads no secret. Documentation and answer text is shown escaped or as code, never as HTML.

## How it works

- `demo.py` holds all the logic and imports no Streamlit, so it is tested without a browser. `app.py` only lays
  it out.
- `raglab/` is Stage 3's package, copied byte for byte. The search is Stage 3's code with Stage 3's settings:
  heading chunks with their breadcrumb, BM25 and dense retrieval (bge-small-en-v1.5) fused by reciprocal rank
  fusion, then the cross-encoder (ms-marco-MiniLM-L6-v2) re-scoring the fused top 100.
- Stage 3's retrievers rank heading chunks, and 211 sections are cut into more than one (up to 28;
  `tests/test_demo.py` counts them). So the page asks for the top 100 chunks and shows each section once, at its
  best chunk.
- On this machine, the one that ran Stage 3, the demo's section rankings equal Stage 3's stored ones
  (`Stage 3/results/questions.jsonl`) on all 98 golden questions for both pipelines, and the 5 sections the page
  shows are their first 5 (`tests/test_demo.py` with `RAGLAB_ALL_GOLDEN=1`; by default it checks BM25 on all 98
  and hhr on the first 5). Another CPU can differ in the models' last bits, so near-ties may order differently
  on the host.
- A question's results are cached per pipeline (up to 512 entries per server process), so ticking the BM25 box
  or asking the same question again doesn't search again; the time shown is the first search's.
- The corpus and both models are fetched on first use and checked against `corpus.lock.json` and
  `models.lock.json` exactly as `raglab corpus fetch` and `raglab models fetch` do. They go to a cache folder
  outside the repository: `RAGLAB_DEMO_DATA` if set, else the project's `data/` if a checkout already fetched
  both there, else `~/.cache/rag-eval-lab-demo`. The first question after a server start shows the progress.
- `vectors/` ships the heading chunks' dense vectors (1,538 x 384 float32, 2.3 MiB), built by `build_vectors.py`
  from the same chunks and model. `vectors/manifest.json` records the corpus fingerprint, the model's revision
  and fingerprint, the chunker, the texts' SHA-256 and the file's own. If any of them differs from what the
  host has, the file is rejected and every chunk is embedded on the host instead (the progress bar says so).
  Re-embedding every chunk here reproduced the shipped file exactly (largest difference 0.0).
- Links go to the page's own anchor only where the docs' author wrote one (`{ #anchor }`), else to the page.
  The live site follows FastAPI's current release, so a section changed since 0.165.0 may read differently.

## Run it locally

From the project folder (`Python Project 8/RAG Eval Lab`), with the venv the other stages use:

```bash
.venv/bin/pip install -r "Stage 6/requirements.txt"     # adds streamlit and pandas to Stage 3's requirements
cd "Stage 6"
../.venv/bin/python -m streamlit run app.py
```

If Stage 3's `python -m raglab corpus fetch` and `python -m raglab models fetch` already filled `data/`, the demo
uses them; otherwise the first question downloads about 220 MiB to `~/.cache/rag-eval-lab-demo`: 216 MiB of
models (`models.lock.json`) and the docs (464 files, about 3 MB, fetched with `git`).

Tests (the page's tests skip when Streamlit isn't installed; the index's when the corpus or models aren't
fetched, unless `RAGLAB_REQUIRE_CORPUS=1` / `RAGLAB_REQUIRE_MODELS=1`):

```bash
cd "Stage 6" && ../.venv/bin/python -m pytest
RAGLAB_ALL_GOLDEN=1 ../.venv/bin/python -m pytest -k "ranks_sections or first_five"   # hhr on all 98 questions
```

`../.venv/bin/python coldstart.py` re-measures `results/coldstart.json`; `../.venv/bin/python build_vectors.py`
rebuilds `vectors/` (only needed if the corpus lock, the embedder or the chunker changes).

## Deploy on Streamlit Community Cloud

The entry point is `rag-eval-lab-demo/streamlit_app.py` at the repository root: a shim that puts this folder
on `sys.path` and runs `app.py`. Its `requirements.txt` sits beside it, because Community Cloud looks for one in
the entry point's folder first, and its installer breaks on a requirements path with spaces in it. The root
`requirements.txt` stays the Job Search Agent's. No `packages.txt` and no secrets are needed.

1. Push the commit with Stage 6 and `rag-eval-lab-demo/` to `main`.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, click **Create app**, then
   **Yup, I have an app**.
3. **Repository**: this repository, **Branch** `main`, **Main file path** `rag-eval-lab-demo/streamlit_app.py`.
   Optionally pick an app URL.
4. **Advanced settings**: **Python version** 3.12. Leave **Secrets** empty. **Save**. The requirements file
   pins a CPU-only PyTorch wheel for 3.12 and 3.13 only: on another version PyPI's CUDA build would be
   installed instead.
5. **Deploy**. The build installs `rag-eval-lab-demo/requirements.txt`: PyTorch as one CPU-only wheel, pinned by
   URL and SHA-256, and every other package from PyPI at the version the demo's tests passed with.
6. Open the app and ask a question: the first one fetches and checks the corpus and models, then builds the
   index (the status panel shows each step). Later questions, from anyone, reuse that index.
7. After pushing changes under `Stage 6/` (code or data), open **Manage app** and choose **Reboot app**.
   Streamlit only reloads modules in the entry point's folder, and `Stage 6/` is outside it, so without a
   reboot the new data would meet the old code.

## Cold start, speed and memory

Measured here (`results/coldstart.json`: Apple M5 Max, Python 3.14.7, torch 2.15.0, corpus and models already
on disk):

| Step | This machine |
|---|---|
| Import torch and sentence-transformers | 1.9 s |
| Build the index with the shipped vectors (check the files, read 153 pages, cut 1,538 heading chunks, BM25, load both models) | 0.5 s |
| Embedding every heading chunk instead (what the shipped vectors save) | 20.1 s with 4 threads, 23.4 s with 2 |
| Search, hhr, median of 5 golden questions | 803 ms with 4 threads, 932 ms with 2 |
| Search, BM25 | 0.1 ms |
| Peak memory once the index is built (Streamlit and pandas imported too) | 902 MiB |

On Community Cloud, measured on 2026-12-05 with two questions right after the first deploy (the app's own
timings):

- The first question after a start fetched the docs, downloaded the models (about 220 MiB in all), imported
  and built the index in 23 s. Without the shipped vectors it would also embed every chunk, an estimated 47 to
  94 s there, which is why they ship.
- The two hhr searches took 4.2 s and 4.8 s (the cross-encoder scores 100 pairs one at a time, as Stage 3
  did, with Stage 3's fixed 4 torch threads); BM25 took 1 ms.
- Memory was not measured there; it is about 0.9 GiB here. Streamlit documents Community Cloud's limits as
  approximate (as of February 2024): 690 MB minimum and 2.7 GB maximum memory, up to 2 CPU cores, 50 GB
  storage. The demo fits under the maximum, not under the minimum.

## Limits

- The tests ran only here, on Python 3.14.7 and macOS: every file parses as Python 3.12 (`tests/test_demo.py`)
  and `pyproject.toml` requires 3.12 or later. The live app, on Community Cloud's Linux, was checked by hand
  (all three pages, 2026-12-05).
- The corpus fetch uses `git`, as Stage 3's does; Community Cloud's host has it. On a host without `git`, Ask
  the docs says search isn't available, with the error under "What went wrong", and asking again retries; the
  other two pages still work.
- One index per server process, shared by every visitor. Visitors' questions run at the same time in separate
  threads and share the host's CPUs; each hhr search uses Stage 3's 4 torch threads.
- hhr always lists the 5 closest sections, even when the docs don't answer the question: it has no relevance
  cut-off. BM25 lists only sections sharing a word with the question, so it can show fewer, or none.

## Files

| Path | What it is |
|---|---|
| `app.py` | The Streamlit page |
| `demo.py` | Everything the page shows: data, vectors, search, leaderboard, pilot, Markdown escaping |
| `raglab/` | Stage 3's package, unchanged |
| `vectors/` | The shipped heading-chunk vectors and their manifest |
| `build_vectors.py` | Builds `vectors/` |
| `coldstart.py`, `results/coldstart.json` | The measurements above |
| `tests/` | `test_demo.py` (logic, vectors, rankings against Stage 3), `test_app.py` (the page, headless) |
| `requirements.txt`, `pyproject.toml` | Local dependencies and pytest settings |
| `../../../rag-eval-lab-demo/` | Community Cloud's entry point and its requirements |
