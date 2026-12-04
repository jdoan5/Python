"""Toy inputs for the hand-graded check: a made-up pilot, golden set and draw, and the exports a sheet gives.

Invented text only. `toy_world()` is shaped like cli4_human.practice_world():
five questions about lanterns (four keyed), each answered in run 1 by hhr and
the baseline (hhr twice, as in the pilot), with S on hhr's window; a run-1
request can be made to error (no answer stored). `golden_world()` is the same
for twelve keyed golden toy questions, shaped like cli4_human.golden_world(),
with `toy_lines()` their request list, and `golden_sheet()` builds the golden
sheet the draw over them gives (sheet.golden_draw), with `toy_draw()` its
human/draw.json. `toy_export()` writes what the sheet's script exports for a
finished sitting (raglab/sheet.html, exportObject), so the importer can be
tested without a browser.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Iterator, Mapping, Sequence

from raglab import params
from raglab.blocks import window_documents
from raglab.generate import generation_body
from raglab.judgeplan import graded_questions, stored_answers
from raglab.llm import fake_message
from raglab.plan4 import line_for
from raglab.sections import SectionIndex
from raglab.sets import AskedQuestion
from raglab.sheet import (
    ARMS, EXPORT_FORMAT, OK, build_payload, golden_draw, payload_sha256, run_one_requests, sheet_question, sheet_sha256,
)
from raglab.store import Record
from raglab.windows import CONDITIONS
from tests.conftest import make_doc

PAGE = """\
# Lanterns { #lanterns }

A lantern keeps a small flame alive in a draft.

## Lighting one { #lighting-one }

Turn the brass key twice to raise the wick before you strike a match.

The glass chimney must sit flat, or the flame smokes.

```text
key: twice
wick: raised
```

## Refilling { #refilling }

Pour lamp oil through the side cap until the gauge reads full.

## Storing { #storing }

Store a cold lantern upright in a dry cupboard.
"""
DOC_ID = "guide/lanterns"
LIGHTING, REFILLING, STORING = (f"{DOC_ID}#{s}" for s in ("lighting-one", "refilling", "storing"))

QUESTIONS = (
    AskedQuestion("t01", "How do I light a lantern?", "keyword", LIGHTING, frozenset({LIGHTING})),
    AskedQuestion("t02", "Why would a lantern smoke?", "paraphrase", LIGHTING, frozenset({LIGHTING})),
    AskedQuestion("t03", "My lantern ran dry on a walk: what now?", "scenario", REFILLING, frozenset({REFILLING})),
    AskedQuestion("t04", "Where should a lantern be kept?", "keyword", STORING, frozenset({STORING})),
    AskedQuestion("t05", "Can a lantern float on a pond?", "scenario", None, frozenset()),
)
KEYS = {
    "t01": {"nuggets": [{"id": "N1", "text": "Turn the brass key twice", "essential": True},
                        {"id": "N2", "text": "Keep the chimney flat", "essential": False,
                         "alternatives": ["Seat the glass level", "Do not tilt the glass"]}],
            "reference": [LIGHTING]},
    "t02": {"nuggets": [{"id": "N1", "text": "A chimney that doesn't sit flat makes it smoke", "essential": True}],
            "reference": [LIGHTING]},
    "t03": {"nuggets": [{"id": "N1", "text": "Pour oil through the side cap", "essential": True},
                        {"id": "N2", "text": "Stop when the gauge reads full", "essential": True}],
            "reference": [REFILLING]},
    "t04": {"nuggets": [{"id": "N1", "text": "Upright, cold, in a dry cupboard", "essential": True}],
            "reference": [STORING]},
}
S_HHR = {"t01": "yes", "t02": "partly", "t03": "no", "t04": "yes", "t05": "no"}
RUNS = ((ARMS[0], 0), (ARMS[0], 1), (ARMS[1], 0))  # hhr twice, the baseline once

# Twelve keyed golden toy questions, each about one section, with its toy key; S says hhr's window misses a third.
_SECTION_KEY = {LIGHTING: "t01", REFILLING: "t03", STORING: "t04"}
GOLDEN_QUESTIONS = tuple(
    AskedQuestion(f"q{n:03d}", f"Golden lantern question {n}: what does the guide advise?",
                  ("keyword", "paraphrase", "scenario")[n % 3], (LIGHTING, REFILLING, STORING)[n % 3],
                  frozenset({(LIGHTING, REFILLING, STORING)[n % 3]}))
    for n in range(1, 13))
GOLDEN_KEYS = {q.id: KEYS[_SECTION_KEY[q.target]] for q in GOLDEN_QUESTIONS}
GOLDEN_S_HHR = {q.id: ("yes", "partly", "no")[n % 3 if n % 4 else 2] for n, q in enumerate(GOLDEN_QUESTIONS, start=1)}


def corpus():
    doc = make_doc(PAGE, DOC_ID)
    index = SectionIndex([doc])
    return {doc.doc_id: doc}, index


def window(by_id, index):
    """Every toy question is asked over the same three sections."""
    return window_documents([(DOC_ID, index.get(loc).start, index.get(loc).end) for loc in (LIGHTING, REFILLING,
                                                                                               STORING)], by_id, index)


def _cite(docs, d: int, b: int) -> dict:
    return {"type": "content_block_location", "document_index": d, "start_block_index": b, "end_block_index": b + 1,
            "cited_text": docs[d].blocks[b].text}


def reply(docs, question: str, arm: str) -> dict:
    """hhr: a heading, a cited sentence, an uncited one and cited code. The baseline: two cited sentences."""
    if arm == ARMS[0]:
        content = [{"type": "text", "text": "## Short answer\n\n"},
                   {"type": "text", "text": f"For {question}, turn the brass key twice before you strike a match.",
                    "citations": [_cite(docs, 0, 0)]},
                   {"type": "text", "text": " It catches within a minute.\n\n"},
                   {"type": "text", "text": "```text\nkey: twice\nwick: raised\n```", "citations": [_cite(docs, 0, 2)]}]
    else:
        content = [{"type": "text", "text": f"Pour lamp oil through the side cap ({question}).",
                    "citations": [_cite(docs, 1, 0)]},
                   {"type": "text", "text": " Store it upright once it is cold.", "citations": [_cite(docs, 2, 0)]}]
    return fake_message(content=content)


def abstention() -> dict:
    return fake_message(params.ABSTENTION_SENTENCE)


def truncated() -> dict:
    return fake_message("Turn the brass key", stop_reason="max_tokens")


def toy_world(replies: Mapping[tuple[str, str], dict] | None = None, conditions: Mapping[str, str] | None = None,
              questions: Sequence[AskedQuestion] = QUESTIONS, keys: Mapping[str, Mapping] = KEYS,
              s_hhr: Mapping[str, str] = S_HHR, errored: Sequence[tuple[str, str]] = ()):
    """(questions, stored, graded, s_hhr), as cli4_human.practice_world() returns them.

    `replies` replaces the reply of (question, arm)'s run 1; `errored` lists the (question, arm) pairs whose run-1
    request errored, so the store holds no answer for it; `conditions` renames arms in the stored records, to
    show that nothing on the sheet depends on them.
    """
    replies = replies or {}
    conditions = conditions or {}
    by_id, index = corpus()
    docs = window(by_id, index)
    built, records = {}, []
    for q in questions:
        for arm, sample in RUNS:
            body = generation_body(CONDITIONS[arm], q.text, docs, 1000, "answer", "closed")
            line = line_for(arm, q.id, sample, body)
            if arm in conditions:
                line = line.__class__(**{**line.to_json(), "condition": conditions[arm]})
            built[line.custom_id] = (line, body, docs)
            if sample == 0 and (q.id, arm) in errored:
                continue
            msg = replies.get((q.id, arm), reply(docs, q.id, arm)) if sample == 0 else reply(docs, q.id, arm)
            records.append(Record(line.custom_id, line.request_key, line.condition, line.body_sha256, "pilot",
                                  "succeeded", msg, None, None, None, "2026-11-21T00:00:00+00:00"))
    stored = stored_answers(records, built)
    graded = graded_questions(list(questions), keys, by_id, index)
    return list(questions), stored, graded, dict(s_hhr)


def golden_world(replies: Mapping[tuple[str, str], dict] | None = None, errored: Sequence[tuple[str, str]] = ()):
    """The golden toy questions, shaped like toy_world() and cli4_human.golden_world()."""
    return toy_world(replies, questions=GOLDEN_QUESTIONS, keys=GOLDEN_KEYS, s_hhr=GOLDEN_S_HHR, errored=errored)


def toy_lines(questions: Sequence[AskedQuestion] = GOLDEN_QUESTIONS) -> list:
    """The toy questions' request list, as plan/requests.jsonl holds it: every run of each arm, answered or not."""
    by_id, index = corpus()
    docs = window(by_id, index)
    return [line_for(arm, q.id, sample, generation_body(CONDITIONS[arm], q.text, docs, 1000, "answer", "closed"))
            for q in questions for arm, sample in RUNS]


# ---------------------------------------------------------------------------------------------------- the golden sheet


def golden_sheet(world, practice_world, practice: Sequence[tuple[str, str, str]], n: int,
                 left_out: Sequence[tuple[str, str]] = ()) -> tuple[dict, list[tuple[str, str, str, bool]], list[str]]:
    """The golden sheet the draw over `world` gives, as `human draw` builds it: the practice answers' re-grade
    ((custom_id, question, arm) rows from the dry run, answers of `practice_world`), then the first n questions of
    sheet.golden_draw over the toy's request list, each with the arms the draw keeps (one with nothing to grade
    shown by its status). `left_out` drops (question, arm) pairs from the sheet, as a wrongly built one would.

    Returns (payload, rows: (custom_id, question, arm, gradable) of the drawn answers, the draw's order).
    """
    questions, stored, graded, s_hhr = world
    picked = golden_draw(questions, s_hhr, run_one_requests(toy_lines(questions)), stored)
    by_id = {q.id: q for q in questions}
    rows = [(cid, q, arm, cid in stored and stored[cid].answer.status == OK)
            for q, arms in picked[:n] for arm, cid in arms.items()]
    shown = [sheet_question(by_id[q], graded[q], stored, [cid for arm, cid in arms.items() if (q, arm) not in left_out])
             for q, arms in picked[:n]]
    p_questions, p_stored, p_graded, _ = practice_world
    p_by_id = {q.id: q for q in p_questions}
    regrade = [sheet_question(p_by_id[q], p_graded[q], p_stored, [cid for cid, qq, _ in practice if qq == q])
               for q in dict.fromkeys(q for _, q, _ in practice)]
    return build_payload("golden", shown, practice=regrade), rows, [q for q, _ in picked]


def toy_draw(payload: Mapping, order: Sequence[str], n: int, pace: float, dry_run_sha256: str | None = None) -> dict:
    """human/draw.json for a golden toy sheet, as `human draw` writes it."""
    draw = {"format": "raglab-draw/1", "order": list(order), "n_sitting_one": n, "pace_minutes_per_question": pace,
            "sheet_sha256": sheet_sha256(payload), "payload_sha256": payload_sha256(payload), "inputs": {}}
    if dry_run_sha256 is not None:
        draw["inputs"]["human/dry-run.json"] = dry_run_sha256
    return draw


# ---------------------------------------------------------------------------------------------------- exports


def _clock(start: str, seconds: int = 60) -> Iterator[str]:
    t = datetime.strptime(start, "%Y-%m-%dT%H:%M:%SZ")
    while True:
        yield t.strftime("%Y-%m-%dT%H:%M:%SZ")
        t += timedelta(seconds=seconds)


def support_labels(answer: Mapping, guess: str = "cant-tell") -> dict:
    """A finished sitting-1 form: every unit but a heading a claim, supported if cited, with code's fixed values."""
    units = {}
    for u in answer["units"]:
        if u["heading"]:
            units[u["id"]] = {"claim": False, "support": "n/a"}
        else:
            units[u["id"]] = {"claim": True, "support": "supported" if u["excerpts"] else "uncited"}
    return {"units": units, "guess": guess}


def correctness_labels(question: Mapping) -> dict:
    return {"nuggets": {n["id"]: "yes" for n in question["key"]}, "contradiction": False, "abstention": "none",
            "resolves": "yes"}


def toy_export(payload: Mapping, sitting: int, start: str | None = None, seconds_per_event: int = 60) -> dict:
    """What the sheet exports when sitting 1 or 2 is finished, one event a minute (or `seconds_per_event`), in the
    sheet's order, from `start`: by default 14:00 UTC, sitting 2 the day after sitting 1. An answer the sheet shows
    by its status only is timed like the others (the grader goes on past it) and takes no labels."""
    clock = _clock(start or ("2026-12-20T14:00:00Z" if sitting == 1 else "2026-12-21T14:00:00Z"), seconds_per_event)
    started = next(clock)
    labels: dict[str, dict] = {"practice": {}, "answers": {}}
    keys, times = {}, {}
    for block in ("practice", "answers"):
        for step in payload["sittings"][str(sitting)][block]:
            if sitting == 1:
                t = {"shown": next(clock), "locked": None, "done": None}
                t["locked"] = t["done"] = next(clock)
                times[step] = t
                if payload["answers"][step]["status"] == OK:
                    labels[block][step] = support_labels(payload["answers"][step])
                continue
            question = payload["questions"][step["question"]]
            for tok in step["answers"]:
                times[tok] = {"shown": next(clock), "locked": next(clock), "done": None}
                if payload["answers"][tok]["status"] == OK:
                    labels[block][tok] = correctness_labels(question)
            if block == "answers":
                keys[step["question"]] = {"right": True}
            done = next(clock)
            for tok in step["answers"]:
                times[tok]["done"] = done
    return {"format": EXPORT_FORMAT, "payload_sha256": payload_sha256(payload), "sitting": sitting,
            "practice": labels["practice"], "answers": labels["answers"], "keys": keys,
            "times": {"started": started, "finished": max(t["done"] for t in times.values()), "answers": times}}
