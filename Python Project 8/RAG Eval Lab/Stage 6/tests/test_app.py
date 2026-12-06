"""The page, headless (streamlit.testing.v1.AppTest): each page renders, and one question is searched."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("pandas")
from streamlit.testing.v1 import AppTest  # noqa: E402

STAGE = Path(__file__).resolve().parents[1]
APP = STAGE / "app.py"
SHIM = STAGE.parents[2] / "rag-eval-lab-demo" / "streamlit_app.py"


def _clean(at: AppTest) -> AppTest:
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_each_page_renders_without_building_the_index():
    at = _clean(AppTest.from_file(str(APP), default_timeout=60).run())
    assert at.title[0].value == "RAG Eval Lab: a live demo"
    assert len(at.text_input) == 1 and len(at.checkbox) == 1  # nothing is loaded until someone asks

    at = _clean(at.radio[0].set_value("Leaderboard").run())
    assert len(at.dataframe) == 2
    board = at.dataframe[0].value
    assert len(board) == 35 and board.iloc[0]["configuration"].startswith("heading+hybrid+rerank")
    selected = board[board["configuration"] == "heading+hybrid+rerank"]
    assert list(selected["role"]) == ["selected by the plan's rule; Ask the docs runs it"]
    assert board.iloc[0]["role"] == "exploratory variant"
    assert any("Ask the docs runs heading" in c.value for c in at.caption)

    at = _clean(at.radio[0].set_value("Pilot answers").run())
    assert len(at.selectbox[0].options) == 12
    assert "12-question pilot" in at.info[0].value
    for index in (3, 11):  # p04 (every answer abstained) and p12 (a target-less question baseline answered)
        at = _clean(at.selectbox[0].select_index(index).run())
        shown = [m.value for m in at.markdown]
        assert any("Abstained" in v for v in shown) and any("it has no key" in v for v in shown)
    at = _clean(at.selectbox[0].select_index(5).run())  # p06: it has a key, and only the baseline abstained
    shown = [m.value for m in at.markdown]
    assert sum(v.startswith("Correctness: not judged. The answer abstained") for v in shown) == 1
    assert not any("no key" in v for v in shown) and len(at.expander) == 2  # run 2, and the key
    assert any(v.startswith("Correctness judge: **") for v in shown)
    assert all("generation cost \\$0." in v for v in shown if "generation cost" in v)


def test_the_cloud_entry_point_runs_the_same_app():
    at = _clean(AppTest.from_file(str(SHIM), default_timeout=60).run())
    assert at.title[0].value == "RAG Eval Lab: a live demo"


@pytest.mark.corpus
@pytest.mark.models
def test_one_question_is_searched_with_both_pipelines(data):
    at = _clean(AppTest.from_file(str(APP), default_timeout=600).run())
    at.checkbox[0].check()
    at = _clean(at.text_input[0].input("How do I return a 404 error from a path operation?").run())
    shown = [m.value for m in at.markdown]
    assert any(v.startswith("**heading+hybrid+rerank**") and v.endswith(" ms") for v in shown)
    assert any(v.startswith("**heading+bm25**") for v in shown)
    links = [v for v in shown if "](https://fastapi.tiangolo.com/" in v]
    assert len(links) == 10
