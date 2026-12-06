from __future__ import annotations

import ast
import collections
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import demo
from raglab.golden import default_golden_path, load_golden
from raglab.metrics import section_ranking

STAGE = Path(__file__).resolve().parents[1]
REPO = STAGE.parents[2]
SHIM = REPO / "rag-eval-lab-demo" / "streamlit_app.py"
QUESTIONS = STAGE.parent / "Stage 3" / "results" / "questions.jsonl"
CONFIGS = {"hhr": "heading+hybrid+rerank", "bm25": "heading+bm25"}
# BM25 takes 0.1 ms a question, so every golden question is checked; hhr about 1 s, so the first 5 unless
# RAGLAB_ALL_GOLDEN=1 (all 98).
HHR_QUESTIONS = None if os.environ.get("RAGLAB_ALL_GOLDEN") == "1" else 5

# ---------------------------------------------------------------------------------------------------- display


def test_markdown_escaping_leaves_no_live_markup():
    hostile = "[click](javascript:alert(1)) ![x](y) <script>x</script> $e=mc^2$ :red[x] **b** `c` # h \\ end"
    out = demo.md_escape(hostile)
    assert not re.search(r"[!-/:-@\[-`{-~]", re.sub(r"\\[!-/:-@\[-`{-~]", "", out))
    assert re.sub(r"\\([!-/:-@\[-`{-~])", r"\1", out) == hostile
    assert demo.md_escape("plain words 42") == "plain words 42"


def test_links_show_their_text_literally_and_cannot_end_early():
    assert demo.md_link("Path > [Params]", "https://x.test/a b/(c)<d>") == \
        "[Path \\> \\[Params\\]](https://x.test/a%20b/%28c%29%3Cd%3E)"


def test_page_and_section_urls_follow_the_sites_directory_urls():
    assert demo.page_url("index") == "https://fastapi.tiangolo.com/"
    assert demo.page_url("tutorial/index") == "https://fastapi.tiangolo.com/tutorial/"
    assert demo.page_url("tutorial/first-steps") == "https://fastapi.tiangolo.com/tutorial/first-steps/"
    authored = demo.authored_anchors("# First Steps { #first-steps }\n\n## Recap {#recap}\n\n## No anchor\n")
    assert authored == {"first-steps", "recap"}
    assert demo.section_url("tutorial/first-steps", "recap", authored).endswith("/tutorial/first-steps/#recap")
    assert demo.section_url("tutorial/first-steps", "no-anchor", authored).endswith("/tutorial/first-steps/")


def test_snippets_are_one_short_line_of_prose():
    text = "# Title\n\nUse **`HTTPException`**   to raise\nerrors.\n\n```python\nraise HTTPException(404)\n```\n"
    assert demo.snippet(text) == "Use `HTTPException` to raise errors. raise HTTPException(404)"
    long = demo.snippet("word " * 200, limit=50)
    assert long.endswith(" …") and len(long) <= 52 and "  " not in long


def test_code_units_lose_their_fences_but_keep_a_glued_sentence():
    assert demo.code_body("```python\nprint(1)\n```") == ("python", "print(1)")
    assert demo.code_body("Run it: ```bash\nfastapi dev\n```") == ("bash", "Run it:\nfastapi dev")
    assert demo.code_body("no fence at all") == ("", "no fence at all")


# ---------------------------------------------------------------------------------------------------- leaderboard


def test_the_leaderboard_has_all_35_configurations_best_mrr_first_with_intervals():
    rows, metrics, n = demo.leaderboard()
    summary = json.loads(demo.SUMMARY.read_text(encoding="utf-8"))
    assert n == 98 and len(rows) == 35 and len(metrics) == 5
    assert {r["configuration"] for r in rows} == set(summary["configs"])
    mrr = [r["MRR@10"] for r in rows]
    best = max(summary["configs"], key=lambda c: summary["summary"][c]["mrr@10"]["mean"])
    assert mrr == sorted(mrr, reverse=True) and rows[0]["configuration"] == best
    assert best.startswith("heading+hybrid+rerank")  # the re-ranking depth 10 variant, exploratory
    assert rows[0]["role"] == "exploratory variant"
    roles = {r["configuration"]: r["role"] for r in rows}
    assert roles["heading+hybrid+rerank"] == "selected by the plan's rule; Ask the docs runs it"
    assert summary["label_check"]["stage4_inherits"] == "heading+hybrid+rerank"
    assert roles["heading+bm25"].startswith("Stage 2's best") and roles["baseline (RAG Mini Chat)"] == "the baseline"
    assert sum(r == "exploratory variant" for r in roles.values()) == sum("[" in c for c in summary["configs"])
    note = demo.leaderboard_note(rows)
    position = [r["configuration"] for r in rows].index("heading+hybrid+rerank") + 1
    assert "runs heading+hybrid+rerank" in note and f"row {position} when sorted by MRR@10" in note
    assert "links 4 and 5 were never reached" in note
    top = summary["summary"][best]["mrr@10"]
    assert rows[0]["MRR@10"] == top["mean"]
    assert rows[0]["MRR@10 95% CI"] == f"{top['lo']:.2f}–{top['hi']:.2f}"
    assert all(re.fullmatch(r"\d\.\d\d–\d\.\d\d", r[f"{m} 95% CI"]) for r in rows for m in metrics)


def test_the_chain_is_stage_3s_own():
    links = demo.chain()
    assert [link["verdict"] for link in links[:3]] == ["supported", "supported", "inconclusive"]
    assert links[0]["comparison"] == "heading+hybrid+rerank vs heading+bm25"
    assert all(link["verdict"].startswith("not reached") for link in links[3:]) and len(links) == 5


# ---------------------------------------------------------------------------------------------------- the pilot


def test_every_pilot_question_shows_both_arms_with_labels_and_verdicts():
    export = demo.load_pilot()
    questions = demo.pilot_questions(export)
    assert [q for q, _ in questions] == [f"p{n:02d}" for n in range(1, 13)]
    labels = set(demo.SUPPORT_TEXT.values()) | {"not judged"}
    abstained = set()
    for qid, _ in questions:
        view = demo.pilot_view(export, qid)
        assert (view["hhr"]["arm"], view["hhr"]["run"], view["baseline"]["arm"], view["hhr_run2"]["run"]) == \
            ("hhr", 1, "baseline", 2)
        for side in ("hhr", "baseline", "hhr_run2"):
            assert view[side]["sc"] == 0 and all(u["label"] in labels for u in view[side]["units"])
            assert all(c["url"].startswith(demo.SITE + "/") for u in view[side]["units"] for c in u["citations"])
        if view["hhr"]["abstained"]:
            abstained.add(qid)
    assert abstained == {q["id"] for q in export["questions"] if q["target"] is None} == {"p04", "p12"}
    judged = demo.pilot_view(export, "p01")["hhr"]
    assert judged["correct"] in (True, False) and judged["support_rate"] is not None
    assert any(u["label"] != "not judged" for u in judged["units"])


def test_answers_without_a_correctness_verdict_say_why():
    export = demo.load_pilot()
    p06 = demo.pilot_view(export, "p06")  # it has a key; only its baseline answer abstained
    assert p06["key"] and p06["baseline"]["abstained"] and p06["baseline"]["correct"] is None
    assert p06["baseline"]["not_judged"].startswith("Correctness: not judged. The answer abstained")
    assert "no key" not in p06["baseline"]["not_judged"] and p06["hhr"]["not_judged"] is None
    p04 = demo.pilot_view(export, "p04")  # no section answers it, and every answer abstained
    assert p04["key"] is None
    for side in ("hhr", "baseline", "hhr_run2"):
        assert "it has no key" in p04[side]["not_judged"] and "the right outcome" in p04[side]["not_judged"]
    p12 = demo.pilot_view(export, "p12")["baseline"]  # no key, and this answer didn't abstain
    assert not p12["abstained"] and p12["not_judged"].startswith("Correctness: not judged. No section answers")
    assert set(demo.GRADE_TEXT) == {"2", "1", "0", "unjudged", "heading only"}
    grades = {c["grade"] for q, _ in demo.pilot_questions(export) for side in ("hhr", "baseline", "hhr_run2")
              for u in demo.pilot_view(export, q)[side]["units"] for c in u["citations"]}
    assert grades <= set(demo.GRADE_TEXT)


def test_the_pilot_findings_quote_the_files_and_say_it_is_a_pilot():
    export, report = demo.load_pilot(), demo.load_pilot_report()
    findings = demo.pilot_findings(export, report)
    assert len(findings) == 3
    answers = [a for q in export["questions"] for a in q["answers"]]
    abstained = sum(a["abstained"] for a in answers)
    assert (len(answers), abstained) == (36, 6)
    assert findings[0].startswith(f"On 12 made-up questions, supported-correct (SC, the plan's primary metric) was "
                                  f"0 for all 36 answers: {abstained} abstained, which scores 0, and of the 30 the "
                                  "judges read at medium effort, the correctness judge called 20 of the 29 it graded "
                                  "correct, but 28 left at least one claim uncited.")
    shares = report["rule2_prompt_fix"]["prose_citation_share"]
    assert f"{shares['hhr']:.0%} (hhr)" in findings[1]
    arms = report["rule3_low_effort"]["arms"]
    assert (f"{arms['hhr']['sc_agree']} of {arms['hhr']['sc_compared']} (hhr) and {arms['baseline']['sc_agree']} of "
            f"{arms['baseline']['sc_compared']} (baseline) SC verdicts, which says little") in findings[2]
    assert f"{arms['hhr']['units']:.0%} (hhr) and {arms['baseline']['units']:.0%} (baseline) of unit labels" \
        in findings[2]
    assert findings[2].endswith("This is a 12-question pilot, not a confirmatory result.")


# ---------------------------------------------------------------------------------------------------- vectors


def _toy(revision: str = "r1"):
    lock = SimpleNamespace(ref="0.0.1", fingerprint="f" * 64)
    spec = SimpleNamespace(repo="org/model", revision=revision, fingerprint="e" * 64)
    texts = ["first chunk", "second chunk", "third chunk"]
    array = np.eye(3, 4, dtype=np.float32)
    return lock, spec, texts, array


def test_shipped_vectors_load_only_when_everything_matches(tmp_path: Path):
    lock, spec, texts, array = _toy()
    assert demo.load_vectors(tmp_path, lock, spec, texts) == (None, "no shipped vectors")
    demo.write_vectors(tmp_path, {"built_with": {"note": "toy"}}, lock, spec, texts, array)
    table, how = demo.load_vectors(tmp_path, lock, spec, texts)
    assert how == "shipped vectors" and np.array_equal(table["second chunk"], array[1])

    _, other_spec, _, _ = _toy("r2")
    assert demo.load_vectors(tmp_path, lock, other_spec, texts)[1].endswith("different embedder")
    other_lock = SimpleNamespace(ref="0.0.2", fingerprint=lock.fingerprint)
    assert demo.load_vectors(tmp_path, other_lock, spec, texts)[1].endswith("different corpus")
    assert demo.load_vectors(tmp_path, lock, spec, texts[::-1])[1].endswith("different texts_sha256")
    assert demo.load_vectors(tmp_path, lock, spec, texts[:2])[1].endswith("different texts")

    raw = bytearray((tmp_path / "heading-chunks.npy").read_bytes())
    raw[-1] ^= 1
    (tmp_path / "heading-chunks.npy").write_bytes(bytes(raw))
    assert demo.load_vectors(tmp_path, lock, spec, texts) == (None, "the vectors file doesn't match its manifest")


def test_vectors_that_are_not_unit_rows_are_refused(tmp_path: Path):
    lock, spec, texts, array = _toy()
    demo.write_vectors(tmp_path, {}, lock, spec, texts, array * 2)
    assert demo.load_vectors(tmp_path, lock, spec, texts)[0] is None


def test_chunk_vectors_answer_chunks_from_the_table_and_questions_from_the_model():
    calls = []

    class Model:
        settings = {"model": "toy"}

        def embed(self, texts, instruction):
            calls.append((tuple(texts), instruction))
            return np.ones((len(texts), 2), dtype=np.float32)

    table = {"a": np.array([1, 0], dtype=np.float32), "b": np.array([0, 1], dtype=np.float32)}
    vectors = demo.ChunkVectors(Model(), table)
    assert vectors.settings == {"model": "toy"}
    assert np.array_equal(vectors.embed(["b", "a"]), np.array([[0, 1], [1, 0]]))
    assert calls == []
    vectors.embed(["a"], "Represent this: ")
    vectors.embed(["a", "unknown"])
    assert calls == [(("a",), "Represent this: "), (("a", "unknown"), "")]


# ---------------------------------------------------------------------------------------------------- data


def test_the_data_folder_is_the_override_then_the_projects_data_then_a_home_cache(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("RAGLAB_DEMO_DATA", str(tmp_path / "chosen"))
    assert demo.data_dir() == tmp_path / "chosen"
    monkeypatch.delenv("RAGLAB_DEMO_DATA")
    monkeypatch.setattr(demo, "PROJECT", tmp_path / "project")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert demo.data_dir() == tmp_path / "home" / ".cache" / "rag-eval-lab-demo"
    (tmp_path / "project" / "data" / "corpus").mkdir(parents=True)
    (tmp_path / "project" / "data" / "models").mkdir()
    assert demo.data_dir() == tmp_path / "project" / "data"


def test_the_corpus_and_models_are_fetched_only_when_missing_or_different(tmp_path: Path, monkeypatch):
    fetched, drift = [], []
    monkeypatch.setattr(demo, "fetch_corpus", lambda ref, dest, expected: fetched.append(("corpus", ref, dest)))
    monkeypatch.setattr(demo, "verify_corpus", lambda folder, lock: list(drift))
    lock, folder = demo.ensure_corpus(tmp_path)
    assert fetched == [("corpus", lock.ref, folder)] and folder == tmp_path / "corpus" / f"fastapi-{lock.ref}"
    folder.mkdir(parents=True)
    fetched.clear()
    demo.ensure_corpus(tmp_path)
    assert fetched == []
    drift.append("docs/index.md: SHA-256 differs")
    demo.ensure_corpus(tmp_path)
    assert len(fetched) == 1

    missing = {"BAAI/bge-small-en-v1.5"}
    monkeypatch.setattr(demo, "problems", lambda spec, folder: ["missing"] if spec.repo in missing else [])
    monkeypatch.setattr(demo, "fetch", lambda spec, folder: fetched.append(("model", spec.repo, folder)))
    fetched.clear()
    mlock, models = demo.ensure_models(tmp_path)
    assert fetched == [("model", "BAAI/bge-small-en-v1.5", tmp_path / "models")]


# ---------------------------------------------------------------------------------------------------- the code itself


def test_every_file_parses_as_python_3_12():
    files = sorted(STAGE.rglob("*.py")) + [SHIM]
    assert SHIM.is_file() and len(files) > 20
    for path in files:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 12))


def test_the_demo_reads_no_secret_calls_no_model_api_and_renders_no_html():
    for path in (STAGE / "app.py", STAGE / "demo.py", STAGE / "build_vectors.py", STAGE / "coldstart.py", SHIM):
        source = path.read_text(encoding="utf-8")
        for banned in ("unsafe_allow_html", "st.secrets", "anthropic", "API_KEY", "st.html", "components.v1"):
            assert banned not in source, f"{path.name} mentions {banned}"


# ---------------------------------------------------------------------------------------------------- the real index


@pytest.mark.corpus
@pytest.mark.models
def test_the_shipped_vectors_match_this_corpus_and_model(engine: demo.Engine):
    assert engine.vectors == "shipped vectors"


def _evaluated(pipeline: str) -> dict[str, list]:
    """Stage 3's stored section ranking of every golden question for one pipeline."""
    out = {}
    for line in QUESTIONS.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["config"] == CONFIGS[pipeline]:
            out[row["question"]] = row["ranking"]
    return out


def _golden(pipeline: str) -> list:
    questions = load_golden(default_golden_path(2)).questions
    return list(questions if pipeline == "bm25" else questions[:HHR_QUESTIONS])


@pytest.mark.corpus
@pytest.mark.models
@pytest.mark.parametrize("pipeline", ["hhr", "bm25"])
def test_search_ranks_sections_exactly_as_stage_3_evaluated_them(engine: demo.Engine, pipeline: str):
    evaluated = _evaluated(pipeline)
    for q in _golden(pipeline):
        ranking = section_ranking(demo.spans(engine, q.text, pipeline, len(engine.chunks)), engine.index)
        assert ranking == evaluated[q.id], q.id


@pytest.mark.corpus
@pytest.mark.models
@pytest.mark.parametrize("pipeline", ["hhr", "bm25"])
def test_the_page_shows_the_first_five_sections_of_stage_3s_ranking(engine: demo.Engine, pipeline: str):
    evaluated = _evaluated(pipeline)
    for q in _golden(pipeline):
        results, _ = demo.search(engine, q.text, pipeline)
        assert [r.location for r in results] == [s for s in evaluated[q.id] if s is not None][:5], q.id
        assert [r.rank for r in results] == [1, 2, 3, 4, 5]


@pytest.mark.corpus
@pytest.mark.models
def test_search_returns_linked_sections_with_snippets(engine: demo.Engine):
    results, seconds = demo.search(engine, "  How do I return a 404 error   from a path operation? ")
    assert [r.rank for r in results] == [1, 2, 3, 4, 5] and 0 < seconds < 60
    assert all(r.url.startswith(demo.SITE + "/") and r.heading_path and r.snippet for r in results)
    assert any("error" in r.location for r in results)
    assert len({r.location for r in results}) == 5  # sections, not chunks: a split section is shown once
    assert demo.search(engine, "   ") == ([], 0.0)
    assert demo.search(engine, "the and of to", "bm25")[0] == []  # BM25 lists only chunks sharing a word


@pytest.mark.corpus
@pytest.mark.models
def test_a_section_split_into_several_chunks_is_shown_once(engine: demo.Engine):
    question = ("Can dependencies with yield depend on other dependencies with yield, and in what order does their "
                "exit code run?")  # golden q028: its two best chunks are in the same section
    by_section = collections.Counter(c.location for c in engine.chunks)
    assert (len(engine.chunks), sum(n > 1 for n in by_section.values()), max(by_section.values())) == (1538, 211, 28)
    chunks = engine.retrievers["hhr"].search(question, 2)
    assert chunks[0].chunk.location == chunks[1].chunk.location
    results, _ = demo.search(engine, question, "hhr")
    assert results[0].location == chunks[0].chunk.location and results[0].score == chunks[0].score
    assert len({r.location for r in results}) == len(results) == 5
