# RAG Mini Chat — Stage 3 (Logging & Polish)

Stage 3 is the "tunable" version of the [RAG Mini Chat](../README.md), a small terminal chat to learn how Retrieval-Augmented Generation (RAG) works. It uses the same three `.txt` files as Stage 2 and adds:

- A TF-IDF search across all files that returns the best passages (chunks) with their scores
- A grounded prompt: these passages and your question, with the instruction to use only that context
- Settings for the search and the display in `rag/config.yml`
- A log of every question in `logs/`

The large language model (LLM) step is a **local stub** (`rag/llm_client.py`): it shows the finished prompt instead of calling a model. So the chat needs no API key, and you can see exactly what a model would get. [Stage 2](../RAG%20Mini%20Chat%20%28Stage%202%29/README.md) includes a version that calls OpenAI.

---

## Project structure

```text
RAG Mini Chat (Stage 3)/
├─ data/
│  └─ source/                 # your knowledge base (.txt files)
│     ├─ product_overview.txt
│     ├─ Special_Order_Overview.txt
│     └─ support_faq.txt
├─ index/                     # created by build_index3.py
│  ├─ chunks.parquet
│  ├─ tfidf_matrix.joblib
│  └─ vectorizer.joblib
├─ logs/                      # one file per chat session, with examples
├─ rag/
│  ├─ build_index3.py         # builds / refreshes the TF-IDF index
│  ├─ retrieval.py            # search() + scoring and ranking
│  ├─ chat_cli_stage3.py      # interactive chat: search, prompt, reply, log
│  ├─ llm_client.py           # local stub for the LLM step
│  ├─ config.yml              # settings
│  ├─ chat_cli_stage2.py      # copy of the Stage 2 chat, not used here
│  └─ __init__.py
├─ __init__.py
├─ README.md
└─ requirements.txt
```

## High-level flow (Mermaid)

```mermaid
flowchart LR
    A["Text files in data/source"]
    B["build_index3.py builds TF-IDF index"]
    C["Index files in index/<br/>chunks.parquet, tfidf_matrix.joblib, vectorizer.joblib"]
    D["retrieval.search() ranks the passages by score"]
    E["chat_cli_stage3.py builds the prompt from the best passages"]
    F["llm_client.ask_llm() (local stub)"]
    G["Reply and sources printed in the terminal"]
    H["Question, passages and answer saved in logs/"]

    A --> B --> C
    C --> D --> E --> F --> G --> H
```

---

## How to run

Use Python 3.11 or newer. Run the commands in this folder (on Windows, type `python` instead of `python3`):

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python rag/build_index3.py
python rag/chat_cli_stage3.py
```

Type a question, `:config` to see the settings, or `exit` to leave. Under each reply, the chat lists its sources. For "How long does it take to handle a special order?" they are:

```text
Sources:
  [1] Special_Order_Overview.txt (chunk 4) — score=0.768
  [2] Special_Order_Overview.txt (chunk 3) — score=0.528
  [3] Special_Order_Overview.txt (chunk 2) — score=0.280
  [4] Special_Order_Overview.txt (chunk 0) — score=0.228
```

A score of 0.000 means that the passage has no word in common with the question (very common words such as "the" are ignored). The chat lists the four best passages (setting `k` below), even if none of them fits the question.

Run `build_index3.py` again after you change the files in `data/source/`.

---

## Settings (`rag/config.yml`)

| Setting | Value | What it does |
| --- | --- | --- |
| `retrieval.k` | 4 | Number of passages to retrieve |
| `retrieval.max_context_chars` | 2400 | Maximum number of characters for all passages in the prompt together; passages beyond it are left out, but still listed as sources |
| `display.show_sources` | true | Lists the sources under the reply |
| `display.show_scores` | true | Adds the scores to this list |

The chat reads the file when it starts. The other settings in the file (`min_score`, `show_raw_context` and the `llm` section) have no effect yet.

---

## Run logs

Every question adds one line of JSON to `logs/rag3_<date>_<time>.jsonl`:

- `ts` and `session_id`: when it was asked, and in which session
- `question` and `answer` (the answer contains the whole prompt, because the LLM step is a stub)
- `hits`: the retrieved passages with file name, chunk number, text and score
- `retrieval_cfg`: the search settings

The logs in this folder are from earlier sessions. Three of them were reformatted afterwards, so one entry takes up many lines.
