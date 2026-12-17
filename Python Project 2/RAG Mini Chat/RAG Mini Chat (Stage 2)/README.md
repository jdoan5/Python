# RAG Mini Chat — Stage 2 (Multi-Doc RAG)

This is Stage 2 of the [RAG Mini Chat](../README.md), a small terminal chat to learn how Retrieval-Augmented Generation (RAG) works. It builds on Stage 1 by adding:

- A third document, so the index covers three `.txt` files in `data/source/`.
- A shorter reply: one matching passage with its source file, instead of a list with scores.
- A separate **OpenAI version**, where a language model writes the reply from the matching passages.

The version in `rag/` is local: it calls no language model, needs no API key and sends nothing over the network.

---

## How the search works

The chat looks for passages that contain the text you type (upper and lower case make no difference) and replies with the shortest one, which can be just a title line. So type a word or a short phrase from the documents, such as `password` or `shipping`. A whole question only works if it is written exactly as in the documents. Leave out characters such as `$` or `(`: the search reads them as a pattern, so it can miss a match or stop with an error.

`build_index2.py` also saves a TF-IDF index, but the chat in this stage does not use it. Stage 3 searches with TF-IDF again.

---

## Project layout

```text
RAG Mini Chat (Stage 2)/
├─ data/
│  └─ source/
│     ├─ product_overview.txt
│     ├─ support_faq.txt
│     └─ Special_Order_Overview.txt
├─ index/                          # created by build_index2.py
│  ├─ chunks.parquet               # passages with file name and chunk number
│  ├─ tfidf_matrix.joblib          # not used by this stage's chat
│  └─ vectorizer.joblib            # not used by this stage's chat
├─ rag/
│  ├─ build_index2.py              # builds the index from data/source
│  ├─ retrieval.py                 # search() + answer_question()
│  ├─ chat_cli_stage2.py           # command-line chat loop
│  ├─ llm_client.py                # local stub for the LLM step, not used by the local chat
│  ├─ chat_cli1.py                 # copy of the Stage 1 chat, not used here
│  └─ __init__.py
├─ retrieval-version-with-OpenAI   # OpenAI version of rag/retrieval.py
├─ OpenAI-API-version              # OpenAI version of rag/llm_client.py
├─ local-version                   # copy of rag/llm_client.py
├─ __init__.py
└─ README.md
```

## Data → Index → Chat (overview)

```mermaid
flowchart LR
  A["Text files in data/source"] --> B["build_index2.py (creates chunks.parquet)"]
  B --> C["search() in retrieval.py (finds matching passages)"]
  C --> D["Local version: shortest passage and its source file"]
  C --> E["OpenAI version: ask_llm() sends up to four passages in a prompt"]
  D --> F["chat_cli_stage2.py (CLI conversation)"]
  E --> F
```

---

## How to run

Use Python 3.11 or newer. Run the commands in this folder (on Windows, type `python` instead of `python3`):

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install pandas scikit-learn pyarrow

python rag/build_index2.py
python rag/chat_cli_stage2.py
```

Type a word or phrase, or `exit` to leave. Example:

```text
You: password

Assistant: Source: support_faq.txt

How do I reset my password?
You can reset your password by clicking "Forgot password" on the login page.
We will send a reset link to your email address.
```

Run `build_index2.py` again after you change the files in `data/source/`.

---

## OpenAI version (optional)

It uses the same search, but puts up to four matching passages into a prompt that tells the model to use only this context.

1. Install two more packages and copy the two files over the local ones:

   ```bash
   pip install openai python-dotenv
   cp retrieval-version-with-OpenAI rag/retrieval.py
   cp OpenAI-API-version rag/llm_client.py
   ```

2. Create a file named `.env` in the `rag/` folder with your API key. In this repository, Git ignores this file, so the key is not published.

   ```text
   OPENAI_API_KEY=your-key
   ```

3. Start the chat again with `python rag/chat_cli_stage2.py`.

If a passage matches, your text and the passages are sent to OpenAI, which charges your account for it. Without a key (in `rag/.env` or in your shell), the chat shows the prompt instead.

The model is `gpt-4.1-mini`. OpenAI shuts it down on January 14, 2027; after that, this version must be adapted to a newer model.

To go back to the local version, run this before you add or commit the two files in Git (in a ZIP download, unpack them again instead):

```bash
git restore rag/retrieval.py rag/llm_client.py
```
