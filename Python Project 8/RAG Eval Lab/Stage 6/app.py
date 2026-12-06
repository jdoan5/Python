"""RAG Eval Lab's live demo: search the pinned FastAPI docs, Stage 3's leaderboard, and Stage 4's pilot answers.

    cd "Stage 6" && ../.venv/bin/python -m streamlit run app.py

No API key and no LLM call: the search runs two small local models on the CPU,
and the answers shown are the pilot's stored ones. All logic is in demo.py;
this file only lays it out. Documentation, answer and error text is always shown
escaped (demo.md_escape) or as code, never as HTML.
"""

from __future__ import annotations

import threading
import time

import pandas as pd
import streamlit as st

import demo

PAGES = ("Ask the docs", "Leaderboard", "Pilot answers")
EXAMPLES = ("How do I return a 404 error from a path operation?",
            "How can I run code once when the app starts up?",
            "My endpoint should accept a list of items in the JSON body. How?")


@st.cache_resource(show_spinner=False)
def _slot() -> dict:
    """One engine for every visitor, built once per process."""
    return {"engine": None, "lock": threading.Lock()}


def engine() -> demo.Engine:
    slot = _slot()
    if slot["engine"] is not None:
        return slot["engine"]
    if not slot["lock"].acquire(blocking=False):
        with st.spinner("Another visitor's session is preparing the search index; this page waits for it."):
            slot["lock"].acquire()
    try:
        if slot["engine"] is None:
            with st.status("Preparing the search index (once per server start)", expanded=True) as status:
                bar = st.progress(0.0)
                started = time.perf_counter()

                def progress(message: str, fraction: float) -> None:
                    bar.progress(min(max(fraction, 0.0), 1.0), text=message)

                try:
                    slot["engine"] = demo.load_engine(progress=progress)
                except Exception as e:  # noqa: BLE001 - shown to the visitor; the next run tries again
                    status.update(label="The search index couldn't be prepared", state="error")
                    st.error("Search isn't available on this server right now: the docs or the models couldn't be "
                             "fetched or loaded. The Leaderboard and Pilot answers pages don't need them. Asking "
                             "again retries.")
                    with st.expander("What went wrong"):
                        st.code(f"{type(e).__name__}: {e}", language=None)
                    st.stop()
                ready = f"Search index ready in {time.perf_counter() - started:.0f} s"
                if slot["engine"].vectors != "shipped vectors":
                    ready += " (the precomputed chunk vectors didn't match, so every chunk was embedded here)"
                status.update(label=ready, state="complete", expanded=False)
    finally:
        slot["lock"].release()
    return slot["engine"]


@st.cache_data(max_entries=512, show_spinner=False)
def _search(query: str, pipeline: str, _engine: demo.Engine) -> tuple[list[demo.Result], float]:
    """Results per (question, pipeline): they are deterministic, so a rerun (ticking the checkbox, say) doesn't
    search again. The engine isn't hashed: there is one per process."""
    return demo.search(_engine, query, pipeline)


def show_results(results: list[demo.Result], seconds: float, label: str) -> None:
    st.markdown(f"**{label}** · {seconds * 1000:,.0f} ms")
    if not results:
        st.write("No section matched.")
    for r in results:
        st.markdown(f"{r.rank}\\. " + demo.md_link(" > ".join(r.heading_path), r.url))
        st.caption(demo.md_escape(r.snippet))


def ask_page() -> None:
    st.subheader("Ask the docs")
    st.write("Search FastAPI's documentation (release 0.165.0, pinned) with the pipeline Stage 3 selected: heading "
             "chunks, BM25 and dense retrieval fused, then a cross-encoder re-scoring the top 100. It returns the "
             "5 best sections, not a generated answer.")
    query = st.text_input("Your question", placeholder=EXAMPLES[0], max_chars=500)
    st.caption(f"Type a question and press Enter. The first question after the app starts or wakes up downloads "
               f"the docs and two small models ({demo.models_mib():.0f} MiB) and builds the index, which can take a "
               "minute or more; later questions take a few seconds.")
    compare = st.checkbox("Compare with BM25 (Stage 2's best, keyword matching only)")
    st.caption("Examples: " + " · ".join(demo.md_escape(e) for e in EXAMPLES))
    query = " ".join(query.split())
    if not query:
        return
    eng = engine()
    if compare:
        left, right = st.columns(2)
        with left:
            show_results(*_search(query, "hhr", eng), "heading+hybrid+rerank")
        with right:
            show_results(*_search(query, "bm25", eng), "heading+bm25")
    else:
        show_results(*_search(query, "hhr", eng), "heading+hybrid+rerank")
    st.caption("heading+hybrid+rerank always lists the 5 closest sections, even when the docs don't answer the "
               "question: it has no relevance cut-off. Times are this server's, for the search alone; a repeated "
               "question shows the time of its first search. Links go to fastapi.tiangolo.com, which follows the "
               "current release: a section changed since 0.165.0 may read differently there.")


def leaderboard_page() -> None:
    st.subheader("Leaderboard: Stage 3's 35 retrieval configurations")
    rows, metrics, n = demo.leaderboard()
    st.write(f"Means over the {n} golden questions, each with its 95% interval (bootstrap over questions). Click a "
             "column to sort. The verdicts come only from the pre-registered chain below; the other differences "
             "are descriptive.")
    st.caption(demo.md_escape(demo.leaderboard_note(rows)))
    frame = pd.DataFrame(rows)
    st.dataframe(frame, hide_index=True,
                 column_config={m: st.column_config.NumberColumn(m, format="%.3f") for m in metrics})
    st.markdown("**The confirmatory chain** (MRR@10; each link tested only if every earlier one was significant)")
    st.dataframe(pd.DataFrame(demo.chain()), hide_index=True)
    st.markdown("**Quality and cost** (median milliseconds per question on one Apple M5 Max CPU, from Stage 3's "
                "benchmark)")
    st.image(str(demo.CHART), width="stretch")


def _answer_column(view: dict, title: str, arm_text: str) -> None:
    st.markdown(f"**{title}**")
    st.caption(demo.md_escape(arm_text))
    if view["abstained"]:
        st.write("Abstained: the model said the documents don't answer this question.")
    for u in view["units"]:
        badge = f"`{u['label']}`"
        why = demo.md_escape(u["reason"]) if u["reason"] else None
        if u["is_code"]:
            lang, code = demo.code_body(u["text"])
            st.markdown(f"{badge} (code)", help=why)
            st.code(code, language=lang or None)
        else:
            st.markdown(f"{badge} {demo.md_escape(u['text'])}", help=why)
        for c in u["citations"]:
            grade = demo.GRADE_TEXT.get(c["grade"], c["grade"])
            st.caption(f"cites {demo.md_link(c['heading'], c['url'])} · {demo.md_escape(grade)}")
    if view["correct"] is None:
        st.markdown(view["not_judged"])
    else:
        conveyed = ", ".join(f"{k} {v}" for k, v in view["conveyed"].items())
        st.markdown(f"Correctness judge: **{'correct' if view['correct'] else 'not correct'}** (key points "
                    f"conveyed: {conveyed})")
    st.markdown(f"Supported-correct (SC): **{view['sc']}** · generation cost \\${float(view['cost_usd']):.4f}")


def pilot_page() -> None:
    st.subheader("Pilot answers: Stage 4's 12-question pilot")
    export = demo.load_pilot()
    report = demo.load_pilot_report()
    st.info(" ".join(demo.pilot_findings(export, report)))
    questions = dict(demo.pilot_questions(export))
    qid = st.selectbox("Pilot question", list(questions), format_func=lambda q: f"{q}: {questions[q]}")
    view = demo.pilot_view(export, qid)
    st.markdown(f"**Question ({view['style']}):** {demo.md_escape(view['question'])}")
    if view["target"]:
        target = view["target"]
        st.caption("Target section: " + demo.md_link(" > ".join(target["heading_path"]), target["url"]))
    else:
        st.caption("No section of the docs answers this question; the right answer is to say so.")
    st.caption("Labels are the support judge's at medium effort (claude-opus-5-5); hover a label for the judge's "
               "reason. Answers by claude-haiku-5-5 under answer-v1, the pilot's prompt (answer-v2 was never run), "
               "stored when the pilot ran. Nothing here calls a model.")
    arms = export["arms"]
    left, right = st.columns(2)
    with left:
        _answer_column(view["hhr"], "heading+hybrid+rerank (hhr), run 1", arms["hhr"])
    with right:
        _answer_column(view["baseline"], "baseline (RAG Mini Chat)", arms["baseline"])
    with st.expander("hhr, run 2 (the same request sampled again)"):
        _answer_column(view["hhr_run2"], "heading+hybrid+rerank (hhr), run 2", arms["hhr"])
    if view["key"]:
        with st.expander("The key the correctness judge used"):
            for n in view["key"]:
                st.markdown(f"{n['id']} ({'essential' if n['essential'] else 'supporting'}): "
                            f"{demo.md_escape(n['text'])}")


def main() -> None:
    st.set_page_config(page_title="RAG Eval Lab demo", layout="wide")
    st.title("RAG Eval Lab: a live demo")
    st.caption("Eval-first retrieval over the FastAPI docs. No API key, no LLM calls: search runs two small local "
               "models; the answers shown are the Stage 4 pilot's stored ones.")
    page = st.radio("Page", PAGES, horizontal=True, label_visibility="collapsed")
    {"Ask the docs": ask_page, "Leaderboard": leaderboard_page, "Pilot answers": pilot_page}[page]()


if __name__ == "__main__":
    main()
