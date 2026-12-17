# RAG Mini Chat — Stage 1 (Retrieval Only)

A small "retrieval-first" chat for the terminal. It searches local text files and shows the passages that match your question best. There is no large language model (LLM) yet: this is the first of [three stages](../README.md) and covers only the **R**etrieval part of Retrieval-Augmented Generation (RAG), which keeps the steps transparent and easy to debug.

---

## What Stage 1 does

1. You put `.txt` files into `data/source/`. Two sample files are included.
2. `build_index1.py`:
   - reads all `.txt` files
   - splits the text into small passages (chunks) at the blank lines
   - builds a TF-IDF index (a keyword index in which rare words count more)
   - saves the passages and the index in the `index/` folder
3. `chat_cli1.py`:
   - takes your question from the terminal
   - encodes it with the same TF-IDF vectorizer
   - finds the three most similar passages
   - prints them with their score and source file, then joins them into a draft answer

A score of 0.000 means that the passage has no word in common with your question (very common words such as "the" are ignored). The chat shows the three best passages, even if fewer of them fit your question.

---

## Project structure

```text
RAG Mini Chat (Stage 1)/
├─ data/
│  └─ source/                 # your .txt files
│     ├─ product_overview.txt
│     └─ support_faq.txt
├─ index/                     # created by build_index1.py
│  ├─ chunks.parquet          # passages with file name and chunk number
│  ├─ tfidf_matrix.joblib
│  └─ vectorizer.joblib
├─ rag/
│  ├─ build_index1.py         # reads the files, splits the text, builds the TF-IDF index
│  ├─ chat_cli1.py            # terminal chat that does the search
│  └─ __init__.py
├─ __init__.py
├─ README.md
└─ requirements.txt
```

## Architecture diagram (Mermaid)

```mermaid
flowchart TD
    A["Text files in data/source"] --> B["build_index1.py"]
    B --> C["Chunks + TF-IDF index in index/"]
    D["User question in chat_cli1.py"] --> E["Encode with TF-IDF vectorizer"]
    C --> F["Similarity search over chunks"]
    E --> F
    F --> G["Show the three best passages with score and source"]
```

---

## How to run

Use Python 3.11 or newer. Run the commands in this folder (on Windows, type `python` instead of `python3`):

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python rag/build_index1.py
python rag/chat_cli1.py
```

Type a question, or `exit` to leave. Example (shortened):

```text
You: How do I reset my password?

Top matching passages:
- [score=0.728] support_faq.txt (chunk 1):
  How do I reset my password?
You can reset your password by clicking "Forgot password" on the login page.
We will send a reset link to your email address.
```

Run `build_index1.py` again after you change the files in `data/source/`.
