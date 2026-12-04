"""The judge-free metrics on a hand-built window and answer (invented text), with answers worked out by hand."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from raglab import params
from raglab.blocks import Block, Citation, CitationError, WindowDoc
from raglab.evaluate4 import citation_failure_stop
from raglab.freemetrics import (
    BUCKETS, answer_metrics, arm_summary, citation_grade, citation_integrity, essential_quotes, key_blocks,
)
from raglab.judge import quote_holds
from raglab.ledger import Pricing, money
from raglab.stats import RESAMPLES, SEED, bootstrap_indices, mean_ci, wilson_ci
from raglab.units import Answer, Unit, code_gate, parse_reply

STAGE = Path(__file__).resolve().parents[1]
PRICING = Pricing.load(STAGE / "pricing.json")

MAKE, PAINT, SHELF, STORE = "guide/gizmos#make-one", "guide/paint#paint-it", "guide/misc#shelves", "guide/misc#store"
GRADES = {MAKE: 2, PAINT: 1, SHELF: 0}  # STORE is never graded
QUESTION = "How do I make a `Sprocket` gizmo?"
USAGE = {"input_tokens": 1500, "output_tokens": 420, "cache_read_input_tokens": 200,
         "cache_creation_input_tokens": 0}


def block(doc: str, start: int, text: str, section: str | None, code: bool = False) -> Block:
    return Block(doc, start, start + len(text), text, section, code)


DOCS = (
    WindowDoc(("guide/gizmos", 0, 200), "Gizmos > Make one", (
        block("guide/gizmos", 0, "## Make one", None),
        block("guide/gizmos", 13, "Call `make_gizmo()` with a size of 12 to build one.", MAKE),
        block("guide/gizmos", 66, "The gizmo comes back as a `Gizmo` object.", MAKE),
        block("guide/gizmos", 110, "```python\ng = make_gizmo(size=12)\n```", MAKE, True),
    )),
    WindowDoc(("guide/paint", 0, 120), "Paint > Paint it > Colours 7 and `Brush`", (
        block("guide/paint", 0, "## Paint it", None),
        block("guide/paint", 13, "Use `paint()` to colour a gizmo.", PAINT),
        block("guide/paint", 48, "Paint dries in a few seconds.", PAINT),
    )),
    WindowDoc(("guide/misc", 0, 120), "Misc > Storage", (
        block("guide/misc", 0, "Keep gizmos on a `Shelf` when idle.", STORE),
        block("guide/misc", 40, "A shelf holds ten gizmos.", SHELF),
    )),
)

KEY = {"nuggets": [
    {"id": "N1", "text": "Call make_gizmo with a size", "essential": True, "alternatives": [],
     "quotes": [{"section": "R1", "quote": "size of 12 to build one.\n\n  The gizmo comes back"}]},
    {"id": "N2", "text": "Paint dries fast", "essential": True, "alternatives": ["it dries quickly"],
     "quotes": [{"section": "R2", "quote": "Paint dries in a few seconds."}]},
    {"id": "N3", "text": "A shelf holds ten", "essential": False, "alternatives": [],
     "quotes": [{"section": "R3", "quote": "A shelf holds ten gizmos."}]},
], "reference": [MAKE, PAINT, SHELF], "trimmed": 0, "removed_by_cap": []}


def cite(d: int, start: int, end: int) -> dict:
    return {"type": "content_block_location", "document_index": d, "start_block_index": start,
            "end_block_index": end, "document_title": DOCS[d].title,
            "cited_text": "".join(b.text for b in DOCS[d].blocks[start:end])}


def reply() -> dict:
    parts = [
        ("## Making gizmos\n", []),
        ("Call `make_gizmo()` with a size of 12.", [cite(0, 1, 3)]),           # grade 2: answering and key blocks
        (" It is painted with `paint()`.", [cite(1, 0, 2)]),                    # a heading and a grade-1 block
        (" Gizmos have 7 colours and come with a `Brush` in the box.", []),    # in a title only, and uncited
        (" They rest on a `Shelf` or call `frobnicate()` to wake up.", [cite(2, 0, 2)]),  # unjudged and grade 0
        (" See the heading.", [cite(1, 0, 1)]),                                 # heading only
        (" Storage is easy for a `Sprocket` too.", [cite(2, 0, 1)]),            # unjudged only
    ]
    return {"content": [{"type": "text", "text": t, "citations": c or None} for t, c in parts],
            "stop_reason": "end_turn"}


def the_answer() -> Answer:
    return parse_reply(reply(), DOCS)


def metrics(answer: Answer | None = None, docs=DOCS, usage=USAGE, titled: bool = True) -> dict:
    return answer_metrics(answer or the_answer(), docs, QUESTION, GRADES, essential_quotes(KEY), usage, PRICING,
                          titled=titled)


def unit_answer(*texts: str, cited: bool = False) -> Answer:
    units, pos = [], 0
    for i, text in enumerate(texts, start=1):
        c = (Citation(0, 1, 2, DOCS[0].blocks[1].text),) if cited else ()
        units.append(Unit(f"U{i}", pos, pos + len(text), text, text.startswith("```"), c))
        pos += len(text) + 1
    return Answer("\n".join(texts), "ok", None, tuple(units), 0, 0, False)


# ---------------------------------------------------------------------------------------------------- one answer


def test_every_metric_of_one_answer_by_hand():
    answer = the_answer()
    assert [u.text for u in answer.units][:2] == ["## Making gizmos", "Call `make_gizmo()` with a size of 12."]
    m = metrics(answer)
    assert m["units"] == 7 and m["cited_units"] == 5  # the heading and the colours sentence carry none
    assert m["code_gate"] is False and m["code_gate"] == code_gate(answer)
    assert m["citations"] == {"2": 1, "1": 1, "0": 1, "unjudged": 1, "heading only": 1}
    # Distinct cited blocks: (0,1) (0,2) (1,0) (1,1) (2,0) (2,1); the window holds 9, MAKE's 3 answer, and the
    # essential quotes mark (0,1) (0,2) (spanning two blocks) and (1,2).
    assert m["blocks"] == {"cited": 6, "cited_answering": 2, "cited_key": 2, "window": 9, "window_answering": 3,
                           "window_key": 3}
    assert m["cites_answering"] is True and m["cites_key"] is True
    assert m["long_units"] == 2 and m["title_only"] == 1  # the colours sentence: 7 and `Brush` are in a title only
    assert m["names"] == 6 and m["unknown_names"] == 1  # `frobnicate()`; `Brush` is in a title, `Sprocket` asked
    assert m["tokens"] == {"input": 1500, "output": 420, "cache_read": 200, "cache_write": 0}
    assert m["usd"] == {"batch": "0.000181", "standard": "0.000362"} and m["usage_flags"] == []


def test_dollars_are_the_ledgers_own_prices_at_batch_and_standard():
    usage = {**USAGE, "cache_creation_input_tokens": 300, "inference_geo": "us"}
    m = metrics(usage=usage)
    for mode in ("batch", "standard"):
        cost, flags = PRICING.usage_cost(params.GENERATOR, usage, mode)
        assert m["usd"][mode] == money(cost) and Decimal(m["usd"][mode]) == cost
        assert m["usage_flags"] == flags
    assert m["tokens"]["cache_write"] == 300 and any("US-only" in f for f in m["usage_flags"])


def test_a_citation_counts_under_its_highest_judged_grade_and_heading_only_when_no_block_has_a_section():
    make, paint, misc = DOCS[0].blocks, DOCS[1].blocks, DOCS[2].blocks
    assert citation_grade(make[:1], GRADES) == "heading only"
    assert citation_grade(paint[:2], GRADES) == "1"            # a heading beside a graded block takes its grade
    assert citation_grade(misc[:1], GRADES) == "unjudged"
    assert citation_grade(misc[:2], GRADES) == "0"              # unjudged only if no section is judged
    assert citation_grade((*paint[1:2], *make[1:2]), GRADES) == "2"
    assert citation_grade(misc[:1], {STORE: 2}) == "2"          # the top-up labels count like v3's
    with pytest.raises(ValueError, match="0, 1 or 2"):
        citation_grade(misc[:1], {STORE: 3})


def test_a_citation_two_units_share_counts_once():
    m = metrics(unit_answer("A first sentence here.", "A second one.", cited=True))
    assert m["citations"] == {"2": 1, "1": 0, "0": 0, "unjudged": 0, "heading only": 0}
    assert (m["units"], m["cited_units"], m["blocks"]["cited"]) == (2, 2, 1)


def test_citing_an_answering_block_that_holds_no_key_quote():
    text = "Build it in code with the make_gizmo call and a size."
    cited = (Citation(0, 3, 4, DOCS[0].blocks[3].text),)  # MAKE's code block: grade 2, but no essential quote
    answer = Answer(text, "ok", None, (Unit("U1", 0, len(text), text, False, cited),), 1, 0, False)
    m = metrics(answer)
    assert (m["cites_answering"], m["cites_key"]) == (True, False)
    assert (m["blocks"]["cited_answering"], m["blocks"]["cited_key"]) == (1, 0)


def test_a_key_quote_marks_every_block_it_spans_and_nothing_outside_one_document():
    assert key_blocks(DOCS, ["The gizmo comes back as a `Gizmo` object."]) == {(0, 2)}
    assert key_blocks(DOCS, ["of 12 to build one. The gizmo"]) == {(0, 1), (0, 2)}
    assert key_blocks(DOCS, ["one.\n\nThe   gizmo comes back as a `Gizmo` object. ```python g ="]) == \
        {(0, 1), (0, 2), (0, 3)}
    assert key_blocks(DOCS, ["Paint dries in a few seconds. Keep gizmos"]) == set()  # two documents
    assert key_blocks(DOCS, ["Gizmos > Make one"]) == set()                          # a title is no block
    assert key_blocks(DOCS, ["The gizmo comes back as a `Gizmo` object, always."]) == set()
    assert key_blocks(DOCS, ["", "   "]) == set()
    for d, doc in enumerate(DOCS):  # within one block it is judge.quote_holds exactly
        for k, b in enumerate(doc.blocks):
            for quote in ("gizmo", "a few  seconds", "`Shelf`"):
                assert ((d, k) in key_blocks(DOCS, [quote])) == quote_holds(quote, b.text)


def test_only_essential_quotes_make_key_blocks():
    assert essential_quotes(KEY) == ["size of 12 to build one.\n\n  The gizmo comes back",
                                     "Paint dries in a few seconds."]
    assert essential_quotes(None) == []
    again = {**KEY, "nuggets": [KEY["nuggets"][0], {**KEY["nuggets"][0], "id": "N2"}]}
    assert essential_quotes(again) == [KEY["nuggets"][0]["quotes"][0]["quote"]]
    for bad in ({"nuggets": "N1"}, {"nuggets": [{"essential": "yes", "quotes": []}]},
                {"nuggets": [{"essential": True, "quotes": [{"section": "R1"}]}]}, ["N1"]):
        with pytest.raises(ValueError):
            essential_quotes(bad)


def test_long_units_take_the_code_gates_40_characters_but_keep_heading_lines():
    short, long = "x" * 39, "x" * 40
    for text, gate, n_long in ((short, True, 0), (long, False, 1), ("# " + long, True, 1)):
        answer = unit_answer(text)
        m = metrics(answer)
        assert (m["code_gate"], m["long_units"]) == (gate, n_long) and code_gate(answer) is gate
    titled = "Gizmos come in 7 shades of paint, each one sold apart."           # 44 non-whitespace characters
    assert metrics(unit_answer(titled))["title_only"] == 1
    assert metrics(unit_answer(titled.replace("7", "17")))["title_only"] == 0  # a number only as a whole token
    assert metrics(unit_answer("Each gizmo comes in 7 shades.", ))["title_only"] == 0  # under 40 characters
    assert metrics(unit_answer("## Using the `Brush` with all 7 colours, today"))["title_only"] == 0  # 38 characters
    heading = unit_answer("## Using the `Brush` with all 7 colours, today and later")  # 46: the gate passes it over
    assert (metrics(heading)["long_units"], metrics(heading)["title_only"], code_gate(heading)) == (1, 1, True)
    assert metrics(unit_answer("Use the `Shelf` and the `Brush` for 12 gizmos at once."))["title_only"] == 1
    assert metrics(unit_answer("Use the `Shelf` and keep exactly 12 gizmos there at once."))["title_only"] == 0


def test_a_name_in_a_title_and_a_block_is_not_title_only():
    m = metrics(unit_answer("Every `Gizmo` object comes back from the factory at once."))  # `Gizmo` is in (0, 2)
    assert (m["long_units"], m["title_only"]) == (1, 0)


def test_a_number_in_a_title_counts_only_as_a_whole_token():
    docs = (WindowDoc(DOCS[0].span, "Gizmos > Model 17", DOCS[0].blocks),)
    m = metrics(unit_answer("Gizmos come in 7 shades of paint, each one sold apart."), docs=docs)
    assert (m["long_units"], m["title_only"]) == (1, 0)


def test_an_untitled_arms_window_has_no_titles():
    titled, untitled = metrics(), metrics(titled=False)
    # The colours sentence's 7 and `Brush` are only in a title the untitled request never carried.
    fields = ("long_units", "title_only", "names", "unknown_names")
    assert [titled[k] for k in fields] == [2, 1, 6, 1] and [untitled[k] for k in fields] == [2, 0, 6, 2]
    assert {k: v for k, v in untitled.items() if k not in ("title_only", "unknown_names")} == \
        {k: v for k, v in titled.items() if k not in ("title_only", "unknown_names")}
    with pytest.raises(ValueError, match="titles flag"):
        metrics(titled=None)


def test_titles_and_the_question_count_as_known_but_closed_book_knows_only_the_question():
    answer = unit_answer("Use `Brush`, `Sprocket`, `Shelf` and `widgetize()` together.")
    m = metrics(answer)
    assert (m["names"], m["unknown_names"]) == (4, 1)
    closed = answer_metrics(answer, (), QUESTION, GRADES, essential_quotes(KEY), USAGE, PRICING, titled=False)
    assert (closed["names"], closed["unknown_names"]) == (4, 3)
    assert closed["blocks"] == dict.fromkeys(closed["blocks"], 0) and closed["citations"] == dict.fromkeys(BUCKETS, 0)
    assert closed["cites_answering"] is closed["cites_key"] is False


def test_malformed_input_is_refused():
    with pytest.raises(ValueError, match="usage mapping"):
        metrics(usage=None)
    with pytest.raises(ValueError, match="count of tokens"):
        metrics(usage={**USAGE, "output_tokens": -1})
    stray = Answer("x", "ok", None, (Unit("U1", 0, 1, "x", False, (Citation(5, 0, 1, "x"),)),), 1, 0, False)
    with pytest.raises(CitationError):
        metrics(stray)


# ---------------------------------------------------------------------------------------------------- one arm


def row(units, cited_units, gate, grades, blocks, long_units, title_only, names_, unknown, output, usd) -> dict:
    return {"units": units, "cited_units": cited_units, "code_gate": gate,
            "citations": dict(zip(BUCKETS, grades)), "cites_answering": blocks[1] > 0, "cites_key": blocks[2] > 0,
            "blocks": dict(zip(("cited", "cited_answering", "cited_key", "window", "window_answering", "window_key"),
                               blocks)),
            "long_units": long_units, "title_only": title_only, "names": names_, "unknown_names": unknown,
            "tokens": {"input": 1000, "output": output, "cache_read": 0, "cache_write": 0},
            "usd": {"batch": usd[0], "standard": usd[1]}, "usage_flags": []}


ROWS = {
    "q002": row(2, 2, True, (1, 1, 0, 0, 0), (2, 1, 0, 8, 3, 2), 1, 0, 2, 0, 300, ("0.0003", "0.0006")),
    "q001": row(4, 3, True, (2, 0, 0, 1, 0), (3, 2, 1, 10, 2, 1), 2, 1, 3, 1, 100, ("0.0001", "0.0002")),
    "q003": row(1, 0, False, (0, 0, 0, 0, 0), (0, 0, 0, 6, 1, 1), 1, 0, 1, 1, 200, ("0.0002", "0.0004")),
}


def test_an_arm_pools_its_answers_by_hand():
    s = arm_summary(ROWS)
    assert s["answers"] == 3
    assert s["units"]["mean"] == pytest.approx(7 / 3)
    assert s["cited_share"]["share"] == pytest.approx(5 / 7) and (s["cited_share"]["num"], s["cited_share"]["den"]) \
        == (5, 7)
    assert s["code_gate"]["share"] == pytest.approx(2 / 3) and (s["code_gate"]["yes"], s["code_gate"]["n"]) == (2, 3)
    assert [s["citations"][b]["share"] for b in BUCKETS] == pytest.approx([3 / 5, 1 / 5, 0, 1 / 5, 0])
    # Lift over the two answers that cite: (2 + 1) / (3 + 2) of their cited blocks answer, (2 + 3) / (10 + 8) of
    # their windows' blocks do; q003 cites nothing and stays out.
    lift = s["answering_lift"]
    assert (lift["cited_share"], lift["window_share"], lift["answers"]) == (
        pytest.approx(0.6), pytest.approx(5 / 18), 2)
    assert lift["lift"] == pytest.approx(0.6 / (5 / 18))
    assert s["key_lift"]["lift"] == pytest.approx((1 / 5) / (3 / 18))
    assert s["title_only"]["share"] == pytest.approx(1 / 4) and s["unknown_names"]["share"] == pytest.approx(2 / 6)
    assert s["tokens"] == {"mean": {"input": 1000.0, "output": 200.0, "cache_read": 0.0, "cache_write": 0.0},
                           "median_output": 200}
    assert s["usd_per_1000"] == {"batch": "0.2", "standard": "0.4"}


def test_the_intervals_are_the_seeded_question_bootstrap():
    s = arm_summary(ROWS)
    indices = bootstrap_indices(3, RESAMPLES, SEED)  # questions in sorted order: q001, q002, q003
    units = np.array([4.0, 2.0, 1.0])
    assert (s["units"]["mean"], s["units"]["lo"], s["units"]["hi"]) == mean_ci(units, indices)
    cited = np.array([3.0, 2.0, 0.0])
    boots = cited[indices].sum(axis=1) / units[indices].sum(axis=1)
    assert [s["cited_share"]["lo"], s["cited_share"]["hi"]] == list(np.percentile(boots, [2.5, 97.5]))
    assert (s["code_gate"]["share"], s["code_gate"]["lo"], s["code_gate"]["hi"]) == wilson_ci([1.0, 1.0, 0.0])
    # A resample of q003 alone cites nothing, so it has no lift: dropped and counted.
    only_q003 = int((indices == 2).all(axis=1).sum())
    assert s["answering_lift"]["undefined_resamples"] == only_q003 > 0
    cn, cd, wn, wd = (np.array(v, float) for v in ((2, 1, 0), (3, 2, 0), (2, 3, 0), (10, 8, 0)))
    r = [x[indices].sum(axis=1) for x in (cn, cd, wn, wd)]
    ok = (r[1] > 0) & (r[2] > 0)
    lifts = (r[0][ok] / r[1][ok]) / (r[2][ok] / r[3][ok])
    assert [s["answering_lift"]["lo"], s["answering_lift"]["hi"]] == list(np.percentile(lifts, [2.5, 97.5]))


def test_an_arm_with_nothing_to_pool_says_so():
    s = arm_summary({"q003": ROWS["q003"]})
    assert s["answering_lift"]["lift"] is None and s["answering_lift"]["lo"] is None
    assert s["answering_lift"]["undefined_resamples"] == RESAMPLES
    assert s["citations"]["2"] == {"share": None, "lo": None, "hi": None, "num": 0, "den": 0,
                                   "undefined_resamples": RESAMPLES}


def test_a_lift_whose_windows_hold_no_such_block_has_no_interval():
    # q009 cites a block, but its window holds no answering block: 0 / 0, never a share.
    lone = row(1, 1, True, (0, 0, 1, 0, 0), (1, 0, 0, 5, 0, 0), 0, 0, 0, 0, 100, ("0.0001", "0.0002"))
    s = arm_summary({"q009": lone})["answering_lift"]
    assert (s["lift"], s["lo"], s["hi"], s["undefined_resamples"]) == (None, None, None, RESAMPLES)
    mixed = arm_summary({**ROWS, "q009": lone})["answering_lift"]
    assert math.isfinite(mixed["lo"]) and math.isfinite(mixed["hi"]) and 0 < mixed["undefined_resamples"] < RESAMPLES


def test_an_arm_summary_does_not_depend_on_the_order_given():
    rows = {f"q{i:03d}": row(u_, min(u_, c_), True, (c_, 0, 0, 0, 0), (c_, c_, 0, 9, 3, 1), 1, 0, 1, 0, 100 + i,
                             ("0.0001", "0.0002"))
            for i, (u_, c_) in enumerate(((1, 1), (2, 0), (3, 2), (5, 4), (8, 1), (13, 7)), start=1)}
    assert arm_summary(dict(reversed(list(rows.items())))) == arm_summary(rows)


def test_the_median_is_nearest_rank():
    assert arm_summary({"q001": ROWS["q001"], "q002": ROWS["q002"]})["tokens"]["median_output"] == 100  # of 100, 300


def test_an_arm_summary_refuses_what_answer_metrics_did_not_write():
    with pytest.raises(ValueError, match="no answers"):
        arm_summary({})
    bad = {k: v for k, v in ROWS["q001"].items() if k != "names"}
    with pytest.raises(ValueError, match="not an answer_metrics row"):
        arm_summary({"q001": bad})
    for field, value in (("cited_units", 9), ("code_gate", 1), ("usd", {"batch": "cheap", "standard": "0"}),
                         ("citations", {"2": 1}), ("blocks", {**ROWS["q001"]["blocks"], "cited_key": 4}),
                         ("units", -1), ("tokens", {"input": 1, "output": 1.5, "cache_read": 0, "cache_write": 0})):
        with pytest.raises(ValueError):
            arm_summary({"q001": {**ROWS["q001"], field: value}})


def test_one_answers_metrics_feed_an_arm_summary():
    s = arm_summary({"q001": metrics()})
    assert s["answering_lift"]["lift"] == pytest.approx((2 / 6) / (3 / 9))
    assert s["usd_per_1000"] == {"batch": "0.181", "standard": "0.362"}


# ---------------------------------------------------------------------------------------------------- integrity


def counted(total: int, failed: int) -> Answer:
    return Answer("x", "ok", None, (), total, failed, False)


def test_more_than_half_a_percent_of_an_arms_citations_failing_stops_the_stage():
    by_arm = {"base-4.8k-med": [counted(150, 1), counted(49, 0)],   # 1 of 199: just over 0.5%
              "hhr-4.8k-med": [counted(100, 1), counted(100, 0)],   # 1 of 200: exactly 0.5%, no stop
              "closed-med": [counted(0, 0)]}
    out = citation_integrity(by_arm)
    assert out["stop"] == ["base-4.8k-med"] == citation_failure_stop({a: (v["failed"], v["total"])
                                                                       for a, v in out["arms"].items()})
    assert list(out["arms"]) == ["hhr-4.8k-med", "base-4.8k-med", "closed-med"]  # params.CONDITIONS order
    assert out["arms"]["hhr-4.8k-med"] == {"answers": 2, "losing": 1, "failed": 1, "total": 200, "share": 0.005}
    assert out["arms"]["closed-med"]["share"] is None and out["limit"] == params.CITATION_FAILURE_STOP
    with pytest.raises(ValueError, match="not golden arms"):
        citation_integrity({"hhr-4.8k-med-v2": []})
    with pytest.raises(ValueError, match="failed of"):
        citation_integrity({"hhr-4.8k-med": [counted(1, 2)]})


def test_losing_counts_answers():
    arm = citation_integrity({"hhr-4.8k-med": [counted(10, 2), counted(5, 0)]})["arms"]["hhr-4.8k-med"]
    assert (arm["answers"], arm["losing"], arm["failed"], arm["total"]) == (2, 1, 2, 15)


def test_a_failed_citation_is_counted_and_never_reaches_a_unit():
    message = reply()
    message["content"][1]["citations"][0]["cited_text"] = "not what the blocks say"
    answer = parse_reply(message, DOCS)
    assert (answer.citations_total, answer.citations_failed) == (5, 1)
    assert metrics(answer)["citations"]["2"] == 0
    assert citation_integrity({"hhr-4.8k-med": [answer]})["arms"]["hhr-4.8k-med"]["losing"] == 1


# ---------------------------------------------------------------------------------------------------- determinism


def snapshot() -> str:
    """Every number this module computes on the toy data, as canonical JSON."""
    answer = the_answer()
    out = {"answer": metrics(answer), "arm": arm_summary(ROWS), "one": arm_summary({"q001": metrics(answer)}),
           "integrity": citation_integrity({"hhr-4.8k-med": [answer, counted(10, 1)]}),
           "keys": sorted(key_blocks(DOCS, essential_quotes(KEY)))}
    return json.dumps(out, sort_keys=True, allow_nan=False)


def test_every_number_is_the_same_on_every_run_and_hash_seed():
    first = snapshot()
    assert snapshot() == first
    env = {**os.environ, "PYTHONPATH": str(STAGE), "PYTHONDONTWRITEBYTECODE": "1"}
    for seed in ("0", "random"):
        run = subprocess.run([sys.executable, "-c", "from tests.test_freemetrics import snapshot; print(snapshot())"],
                             cwd=STAGE, env={**env, "PYTHONHASHSEED": seed}, capture_output=True, text=True,
                             check=True)
        assert run.stdout.strip() == first
