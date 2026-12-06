#  RAG Eval Lab

Question answering over the FastAPI documentation — built so that every choice
in the pipeline is **measured** rather than assumed.

Most retrieval-augmented generation demos show that a pipeline answers a few
questions. This project asks a harder one: *which* chunking strategy and
retriever actually work, by how much, and at what cost — answered with a
labelled question set, standard retrieval metrics, and a CI gate that keeps
those numbers from quietly regressing.

It grew out of a gap my own [Job Search Agent](../../Python%20Project%203/Job%20Search%20Agent/)
found: across job postings, the requirements it most often couldn't match to
evidence were *practical RAG with chunking, ranking and citation grounding*
and *an evaluation harness with regression suites and reproducible artifacts*.
This project takes on both: Stages 1 to 3 measure chunking and ranking, Stage
4 built cited answers and LLM judges for them but stopped after a
12-question pilot, and Stage 5 adds a CI gate on the retrieval numbers.

## Stages

| Stage | What it adds | Status |
|---|---|---|
| [1](Stage%201/) | Pinned corpus, three chunking strategies, BM25 and TF-IDF retrievers | ✅ done |
| [2](Stage%202/) | Golden set of 98 questions labelled by section; recall@k, MRR, nDCG, answer coverage, each with 95% intervals; paired tests; versioned run manifests | ✅ done |
| [3](Stage%203/) | Dense embeddings, hybrid fusion, reranking — each measured against Stage 2 under a [pre-registered plan](Stage%203/PLAN.md). Supported: the reranked hybrid beats BM25 on MRR@10 (+0.09; its blind-round confirmation is fragile per page). Exploratory: the hybrid alone scored 0.72 to the reranked hybrid's 0.71 (reranking it changed MRR@10 by −0.014, 95% CI −0.073 to +0.048), at a median 6 ms a question instead of 758 ms on one Apple M5 Max CPU, one text at a time; whether the hybrid alone is enough needs new questions | ✅ done |
| [4](Stage%204/) | Cited answers (Claude Haiku 5.5) scored claim by claim by LLM judges (Claude Opus 5.5) under a [pre-registered plan](Stage%204/PLAN.md). Stopped after a 12-question pilot ($1.72 of API spend): exploratory results, no confirmatory one. Under the pilot's prompt none of the 36 hhr and baseline answers (30 of them judged) was supported-correct, mostly because claims were left uncited | wrapped up after the pilot |
| [5](Stage%205/) | GitHub Actions regression gate: the tests and judge-free retrieval metrics on every PR, with a tolerance, no API key or secret, and no LLM-judged run. Its first run, on Linux from an empty cache (14 minutes), reproduced Stage 3's numbers exactly | ✅ done |
| [6](Stage%206/) | Live demo on Streamlit Community Cloud: search the docs, Stage 3's leaderboard, and the pilot's stored answers and verdicts, with no API key and no LLM call | ✅ live at [rag-eval-lab.streamlit.app](https://rag-eval-lab.streamlit.app) |

## Layout

```
RAG Eval Lab/
  corpus.lock.json   the pinned corpus: FastAPI tag, commit, SHA-256 per file (kept in git)
  models.lock.json   the pinned models: Hugging Face repo, revision, SHA-256 and size per file (kept in git)
  golden/            the questions every stage is scored against, with graded section labels
  data/              the fetched docs, models and caches (git-ignored; rebuilt from the locks)
  .venv/             one environment shared by every stage (git-ignored)
  Stage N/           a self-contained snapshot of the project at that stage
```

Each stage folder carries its own copy of the `raglab` package and runs from
its own directory (`python -m raglab ...`), so earlier stages stay runnable
exactly as they were while one shared environment holds the heavy
dependencies.

## The corpus

The FastAPI documentation, English edition, pinned at release `0.165.0`.
FastAPI and its documentation are © Sebastián Ramírez, used under the MIT
License. The docs are fetched at build time and never committed to this
repository as such; the annotations (the golden set's and Stage 4's) and
Stage 4's answers quote short passages from them, under that license and with
this attribution.
