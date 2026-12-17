# RAG Mini Chat (Stages 1–3)

A small question-and-answer chat in the terminal, built in three stages to learn how Retrieval-Augmented Generation (RAG) works: search the documents first, then give the best passages to a language model. Together, the three stages go as far as the finished prompt, and you can see which passages each reply was built from.

All three stages run on your own computer and need no API key: they show passages from the documents and do not call a large language model (LLM). Only a separate version in Stage 2 calls one, through the OpenAI API.

## TL;DR (What to review)
- **Stage 1:** a working baseline (TF-IDF search that shows the best passages with their scores)
- **Stage 2:** more documents, replies with their source file, and the OpenAI version
- **Stage 3:** logging & polish (grounded prompt, settings in a file, a log of every question)

---

## Stages

### Stage 1 — Retrieval Only
**Goal:** Establish a baseline for the search.

**Includes:**
- Two text files, split into passages (chunks) at the blank lines
- TF-IDF search that shows the three best passages with their scores and source files
- A simple Q&A loop that joins these passages into a draft answer (no LLM yet)

**Review for:** does the search put the right passage first?

---

### Stage 2 — Multi-Doc RAG
**Goal:** Extend the chat to more documents and reply with a single passage.

**Includes:**
- An index over three text files
- A simple text search: the reply is the shortest passage that contains the word or phrase you type, with its source file
- A separate OpenAI version (two extra files) that sends up to four matching passages with a prompt to use only that context

**Review for:** does the reply come from the right source file?

---

### Stage 3 — Logging & Polish
**Goal:** Make the system easier to evaluate and troubleshoot.

**Includes:**
- TF-IDF search across all three text files that returns the best passages (top-k)
- A grounded prompt: the best passages and your question, with the instruction to use only that context
- A local stub for the LLM step: it shows this prompt and does not call a model
- Settings in `rag/config.yml`, such as the number of passages and the context limit
- Run logs: the question, the retrieved passages with their scores, the answer and the search settings

**Review for:** can a reviewer quickly see *which* passages each reply was built from?

---

## How to run

Get the code and open a stage folder. The quotes are needed, because the folder names contain spaces and brackets:

```bash
git clone https://github.com/jdoan5/Python.git
cd "Python/Python Project 2/RAG Mini Chat/RAG Mini Chat (Stage 1)"
```

Each stage folder has its own README with the setup, the commands and an example: [Stage 1](RAG%20Mini%20Chat%20%28Stage%201%29/README.md), [Stage 2](RAG%20Mini%20Chat%20%28Stage%202%29/README.md) and [Stage 3](RAG%20Mini%20Chat%20%28Stage%203%29/README.md).

After the setup, run these commands in the stage folder:

| Stage | Build the index | Start the chat |
| --- | --- | --- |
| 1 | `python rag/build_index1.py` | `python rag/chat_cli1.py` |
| 2 | `python rag/build_index2.py` | `python rag/chat_cli_stage2.py` |
| 3 | `python rag/build_index3.py` | `python rag/chat_cli_stage3.py` |

---

## Notes
- This is a learning/prototype project. The emphasis is on a clear workflow and on seeing where each reply comes from, not on production deployment.
- The documents in `data/source/` are short sample texts with questions and answers. You can replace them with your own `.txt` files (UTF-8, with a blank line between the passages) and build the index again. If your files are private, do not commit `data/`, `index/` or `logs/`, because all three then contain their text.
- TF-IDF compares words, not meaning. "What does the product cost?" does not put the price first, because the documents say "price", not "cost".
