"""analysis/export_pilot.py: the pilot's public answers file, built from a toy store, and the committed file's
checks (nothing that must stay private; every number it shares with pilot/REPORT.json the same)."""

from __future__ import annotations

import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))

import export_pilot as ex  # noqa: E402
from raglab.blocks import window_documents  # noqa: E402
from raglab.judge import Nugget, ReferenceSection, check_correctness, check_support  # noqa: E402
from raglab.judgeplan import Graded, Stored  # noqa: E402
from raglab.judging import JudgeLine  # noqa: E402
from raglab.ledger import Pricing  # noqa: E402
from raglab.plan4 import PlanLine  # noqa: E402
from raglab.sections import SectionIndex  # noqa: E402
from raglab.sets import AskedQuestion  # noqa: E402
from raglab.store import Record, Store  # noqa: E402
from raglab.units import parse_reply  # noqa: E402
from raglab.verdicts import Judgment  # noqa: E402
from tests.conftest import make_doc  # noqa: E402

STAGE = Path(__file__).resolve().parents[1]
PAGE = """\
# Errors { #errors }

Use `HTTPException` to return errors.

## Raise one { #raise-one }

Raise it with a status code, such as 404, and the client gets a JSON body.

## A heading with no anchor of its own

Handlers can be added with `@app.exception_handler`, and they run for that exception.
"""


def key(n: int) -> str:
    return f"{n:056x}{0:08x}"


def cid(n: int, sample: int = 0) -> str:
    return f"r{key(n)[:56]}s{sample:02d}"


def line(n: int, condition: str, question: str, sample: int, model: str, mode: str = "batch") -> PlanLine:
    return PlanLine(cid(n, sample), key(n), condition, question, sample, model, key(n + 1000), 4000, mode=mode)


def record(pl: PlanLine, response: dict) -> Record:
    return Record(pl.custom_id, pl.request_key, pl.condition, pl.body_sha256, "pilot", "succeeded", response, None,
                  "msgbatch_toy0000000001", "req_toy00000000001", "2026-12-02T00:00:00+00:00", "g1")


def usage(inp: int, out: int, thinking: int = 0) -> dict:
    return {"input_tokens": inp, "output_tokens": out, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0,
            "output_tokens_details": {"thinking_tokens": thinking}, "inference_geo": "global", "service_tier": "batch"}


def cite(docs, d: int, start: int, end: int) -> dict:
    return {"type": "content_block_location", "document_index": d, "start_block_index": start,
            "end_block_index": end, "document_title": docs[d].title,
            "cited_text": "".join(b.text for b in docs[d].blocks[start:end])}


@pytest.fixture
def toy(tmp_path: Path):
    """One question, its three exported answers (hhr runs 1 and 2, the baseline), and their medium verdicts in a
    store written to disk; hhr run 1 also has a low verdict from F alone, so its low SC is unknown."""
    doc = make_doc(PAGE, "tutorial/handling-errors")
    index = SectionIndex([doc])
    docs = window_documents([(doc.doc_id, 0, len(doc.text.rstrip()))], {doc.doc_id: doc}, index)
    corpus = tmp_path / "corpus" / "docs" / "tutorial"
    corpus.mkdir(parents=True)
    (corpus / "handling-errors.md").write_text(PAGE, encoding="utf-8")
    raise_one = next(k for k, b in enumerate(docs[0].blocks) if "404" in b.text)
    handlers = next(k for k, b in enumerate(docs[0].blocks) if "exception_handler" in b.text)
    reply = {"model": "claude-haiku-5-5", "stop_reason": "end_turn", "usage": usage(1000, 200, 50), "content": [
        {"type": "text", "text": "Raise `HTTPException` with a status code.", "citations": [cite(docs, 0, raise_one,
                                                                                                    raise_one + 1)]},
        {"type": "text", "text": " Add a handler for it.", "citations": [cite(docs, 0, handlers, handlers + 1)]},
        {"type": "text", "text": " It always returns plain text.", "citations": None}]}
    q = AskedQuestion("p01", "How do I return a 404?", "keyword", "tutorial/handling-errors#raise-one",
                      frozenset({"tutorial/handling-errors#raise-one"}))
    key = (Nugget("N1", "Raise HTTPException with status_code=404.", True),)
    reference = (ReferenceSection("tutorial/handling-errors#raise-one", "Errors > Raise one", "Raise it with 404."),)
    store = Store(tmp_path / "pilot.jsonl")
    stored, judgments, judge_lines = {}, {}, []
    n = 0
    for condition, sample, _ in ex.EXPORTED:
        n += 1
        gen = line(n, condition, q.id, sample, "claude-haiku-5-5")
        store.add(record(gen, reply))
        answer = parse_reply(reply, docs)
        stored[gen.custom_id] = Stored(gen, answer, tuple(docs))
        items = [("pilot-medium", 0)] + ([("pilot-low", 0)] if sample == 0 and condition.startswith("hhr") else [])
        for item, s in items:
            judges = ("F", "C") if item == "pilot-medium" else ("F",)
            for judge in judges:
                n += 1
                jl = JudgeLine(line(n, f"{judge}:{gen.custom_id}", q.id, s, "claude-opus-5-5"), judge,
                               gen.custom_id, "primary", item)
                judge_lines.append(jl)
                if judge == "F":
                    out = {"units": [
                        {"id": "U1", "claim": True, "support": "supported", "reason": "the excerpt says so",
                         "quotes": [{"excerpt": "U1.E1", "quote": "Raise it with a status code"}]},
                        {"id": "U2", "claim": True, "support": "partial", "reason": "only for one exception",
                         "quotes": [{"excerpt": "U2.E1", "quote": "Handlers can be added"}]},
                        {"id": "U3", "claim": True, "support": "unsupported", "reason": "nothing cited",
                         "quotes": []}]}
                    verdict = check_support(out, answer, docs)
                    response = {"model": "claude-opus-5-5", "stop_reason": "end_turn", "usage": usage(3000, 600, 100),
                                "content": [{"type": "text", "text": json.dumps(out)}]}
                else:
                    out = {"nuggets": [{"id": "N1", "conveyed": "yes"}], "abstention": "none", "resolves": "yes",
                           "contradiction": {"present": False}}
                    verdict = check_correctness(out, key, reference)
                    response = {"model": "claude-opus-5-5", "stop_reason": "end_turn", "usage": usage(2000, 300),
                                "content": [{"type": "text", "text": json.dumps(out)}]}
                store.add(record(jl.line, response))
                judgments[(judge, gen.custom_id, item, None, s)] = Judgment(judge, gen.custom_id, item, None,
                                                                            "verdict", verdict, jl.line.custom_id)
    reread = Store(tmp_path / "pilot.jsonl")
    export = ex.build(questions=[q], stored=stored, graded={q.id: Graded(key, reference)},
                      labels={q.id: {"tutorial/handling-errors#raise-one": 2}}, all_judgments=judgments,
                      judge_lines=judge_lines, records={r.custom_id: r for r in reread}, index=index,
                      links=ex.DocsLinks(tmp_path / "corpus"), pricing=Pricing.load(STAGE / "pricing.json"),
                      generation_modes={c: s.line.mode for c, s in stored.items()},
                      corpus={"ref": "0.0.0", "fingerprint": "abcdef012345"})
    return export, stored, reread


def test_a_toy_pilot_exports_its_answers_units_citations_and_verdicts(toy) -> None:
    export, _, _ = toy
    (q,) = export["questions"]
    assert [(a["arm"], a["run"]) for a in q["answers"]] == [("hhr", 1), ("hhr", 2), ("baseline", 1)]
    assert q["target"]["url"] == "https://fastapi.tiangolo.com/tutorial/handling-errors/#raise-one"
    assert q["key"] == [{"id": "N1", "text": "Raise HTTPException with status_code=404.", "essential": True,
                         "alternatives": []}]
    a = q["answers"][0]
    assert [u["text"] for u in a["units"]] == ["Raise `HTTPException` with a status code.", "Add a handler for it.",
                                                "It always returns plain text."]
    first, second = a["units"][0]["citations"][0], a["units"][1]["citations"][0]
    assert first["grade"] == "2" and first["sections"][0]["heading_path"] == ["Errors", "Raise one"]
    # The author's own { #anchor } links to the section; a generated slug only to its page.
    assert first["sections"][0]["url"].endswith("/tutorial/handling-errors/#raise-one")
    assert second["sections"][0]["url"] == "https://fastapi.tiangolo.com/tutorial/handling-errors/"
    assert second["grade"] == "unjudged" and a["units"][2]["citations"] == []
    f = next(v for v in a["verdicts"] if v["item"] == "pilot-medium" and v["judge"] == "F")
    assert [(u["support"], u["supported"]) for u in f["units"]] == [
        ("supported", True), ("partial", False), ("uncited", False)]  # code's correction: no citation, uncited
    c = next(v for v in a["verdicts"] if v["item"] == "pilot-medium" and v["judge"] == "C")
    assert c["correct"] is True and c["conveyed"] == {"N1": "yes"}
    assert a["outcomes"]["pilot-medium"]["sc"] == 0  # correct, but not every claim supported
    assert a["outcomes"]["pilot-low"]["sc"] is None  # C wasn't asked at low here, so SC is unknown
    assert "pilot-low" not in q["answers"][1]["outcomes"]  # run 2 is judged at medium only


def test_every_call_is_priced_as_the_ledger_prices_it_and_nothing_private_is_kept(toy) -> None:
    export, stored, store = toy
    pricing = Pricing.load(STAGE / "pricing.json")
    a = export["questions"][0]["answers"][0]
    gen = a["generation"]
    assert gen["usage"] == {"input_tokens": 1000, "output_tokens": 200, "cache_read_input_tokens": 0,
                            "cache_creation_input_tokens": 0, "thinking_tokens": 50}
    assert Decimal(gen["cost_usd"]) == pricing.usage_cost("claude-haiku-5-5", usage(1000, 200, 50), "batch")[0]
    total = sum(pricing.usage_cost(r.response["model"], r.response["usage"], "batch")[0] for r in store)
    calls = export["totals"]["generation"]["calls"] + export["totals"]["judging"]["calls"]
    assert calls == len(store) == 3 + 7  # three answers, seven verdicts
    assert Decimal(export["totals"]["generation"]["cost_usd"]) + Decimal(export["totals"]["judging"]["cost_usd"]) \
        == total
    text = ex.dumps(export)
    assert ex.forbidden(export) == []
    for leaked in ("msgbatch_", "req_toy", "2026-12-02T", next(iter(stored))):
        assert leaked not in text
    assert ex.dumps(json.loads(text)) == text  # sorted keys, stable order: the same bytes every time


def test_the_check_names_what_must_never_be_public() -> None:
    assert ex.forbidden({"ok": "Raise it", "units": [{"id": "U1"}]}) == []
    found = ex.forbidden({"request_id": "x", "a": ["see /Users/someone/x"], "b": {"c": cid(5)},
                          "d": "f" * 64, "e": "sk-" + "ant-x", "f": "msgbatch_0123456789",
                          "g": "C:\\Users\\someone\\x", "h": "hf_" + "a1B2" * 9, "i": "gh" + "p_" + "Z9y8" * 10})
    assert found == ["$.request_id: a forbidden key", "$.a[0]: a personal path", "$.b.c: a custom_id",
                     "$.d: a 64-hex digest (an HMAC or a key)", "$.e: an API key", "$.f: a request or batch id",
                     "$.g: a personal path", "$.h: a token", "$.i: a token"]


def test_page_urls_follow_the_sites_directory_urls() -> None:
    assert ex.page_url("index") == "https://fastapi.tiangolo.com/"
    assert ex.page_url("tutorial/index") == "https://fastapi.tiangolo.com/tutorial/"
    assert ex.page_url("advanced/security/index") == "https://fastapi.tiangolo.com/advanced/security/"
    assert ex.page_url("tutorial/first-steps") == "https://fastapi.tiangolo.com/tutorial/first-steps/"


def test_the_committed_export_is_public_and_agrees_with_the_pilot_report() -> None:
    path = STAGE / "pilot" / "answers.json"
    if not path.is_file():
        pytest.skip("pilot/answers.json isn't written yet (analysis/export_pilot.py)")
    raw = path.read_text(encoding="utf-8")
    export = json.loads(raw)
    assert ex.forbidden(export) == []
    assert ex.dumps(export) == raw
    assert [q["id"] for q in export["questions"]] == [f"p{n:02d}" for n in range(1, 13)]
    assert all([(a["arm"], a["run"]) for a in q["answers"]] == [("hhr", 1), ("hhr", 2), ("baseline", 1)]
               for q in export["questions"])
    report = json.loads((STAGE / "pilot" / "REPORT.json").read_text(encoding="utf-8"))
    assert ex.check_against_report(export, report) == []
