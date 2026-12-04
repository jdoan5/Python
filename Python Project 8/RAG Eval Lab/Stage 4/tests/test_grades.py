"""The grades' import: both sittings' exports checked and merged, and the grader's labels scored by the judges' code.

No API, no network and no git: freeze and authorization state reach `human import` through cli4_human's hooks,
and every file is written under a temporary folder.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import re
from dataclasses import astuple, replace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console
from typer.testing import CliRunner

from raglab import cli, cli4, cli4_human, grades, human, params, sheet
from raglab.freeze import FreezeError
from raglab.judge import (
    SUPPORT_LEVELS, CorrectnessVerdict, InvalidVerdict, SupportVerdict, UnitVerdict, check_correctness, check_support,
    excerpts, outcome,
)
from raglab.llm import fake_message
from raglab.plan4 import write_plan
from tests.sealed_toy import (
    ARMS, abstention, golden_sheet, golden_world, toy_draw, toy_export, toy_lines, toy_world,
)

runner = CliRunner()
SHAS = {"1": "1" * 64, "2": "2" * 64}
GOLDEN_WORLD = cli4_human.golden_world  # the hook's own default, before any test replaces it


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(scope="module")
def base():
    """The dry run and the golden sittings on the toys, built once: tests copy what they change.

    The dry run's sitting 2 takes two minutes an event, so its pace (9 minutes a question) gives N = 8, the floor,
    and the golden sheet holds the practice re-grade and the draw's first 8 questions.
    """
    pw = toy_world()
    p_payload, picked = cli4_human.practice_payload(pw)
    p_rows = [grades.Drawn(*row) for row in picked]
    d1, d2 = toy_export(p_payload, 1), toy_export(p_payload, 2, seconds_per_event=120)
    dry = grades.merge_dry_run(d1, d2, p_payload, p_rows, sheet_sha256=sheet.sheet_sha256(p_payload),
                               exports_sha256=SHAS)
    gw = golden_world()
    payload, rows, order = golden_sheet(gw, pw, picked, dry["n_sitting_one"])
    draw = toy_draw(payload, order, dry["n_sitting_one"], dry["pace_minutes_per_question"], sha(grades.p_form(dry)))
    steps = payload["sittings"]["2"]["answers"]
    pair = next(s["answers"] for s in steps if len(s["answers"]) == 2)
    return SimpleNamespace(
        pw=pw, p_payload=p_payload, picked=picked, p_rows=p_rows, d1=d1, d2=d2, dry=dry,
        gw=gw, payload=payload, rows=[grades.Drawn(*row) for row in rows], order=order, draw=draw,
        e1=toy_export(payload, 1), e2=toy_export(payload, 2),
        hhr=next(sheet.token(cid) for cid, _, arm, _ in rows if arm == ARMS[0]),
        base=next(sheet.token(cid) for cid, _, arm, _ in rows if arm == ARMS[1]),
        prac=payload["sittings"]["1"]["practice"][0], pair=pair, q=steps[0]["question"],
        pq=payload["sittings"]["2"]["practice"][0]["question"])


@pytest.fixture(scope="module")
def nothing(base):
    """The golden sittings when drawn answers hold nothing to grade: the draw's first question's baseline answer is
    truncated, and its second question's hhr request errored (no answer) while its baseline answer is empty."""
    first, second = base.order[:2]
    gw = golden_world(replies={(first, ARMS[1]): fake_message("Lanterns hum at dusk", stop_reason="max_tokens"),
                               (second, ARMS[1]): fake_message("")}, errored=[(second, ARMS[0])])
    payload, rows, order = golden_sheet(gw, base.pw, base.picked, 8)
    assert order == base.order  # nothing to grade isn't a code flag: the draw is the same
    draw = toy_draw(payload, order, 8, base.dry["pace_minutes_per_question"], sha(grades.p_form(base.dry)))
    cid = {(q, arm): c for c, q, arm, _ in rows}
    return SimpleNamespace(gw=gw, payload=payload, rows=[grades.Drawn(*row) for row in rows], draw=draw,
                           e1=toy_export(payload, 1), e2=toy_export(payload, 2), first=first, second=second,
                           cut=cid[(first, ARMS[1])], kept=cid[(first, ARMS[0])], errored=cid[(second, ARMS[0])],
                           empty=cid[(second, ARMS[1])])


def merge(b, e1=None, e2=None, rows=None, payload=None, **kw) -> dict:
    args = {"draw": b.draw, "dry_run": b.dry, "draw_sha256": "d" * 64, "sheet_sha256": sheet.sheet_sha256(b.payload),
            "exports_sha256": SHAS}
    args.update(kw)
    return grades.merge_grades(e1 or b.e1, e2 or b.e2, payload or b.payload, b.rows if rows is None else rows, **args)


def reorder(obj):
    """The same JSON value with every object's keys in reverse order: what a merge reads mustn't depend on it."""
    if isinstance(obj, dict):
        return {k: reorder(obj[k]) for k in reversed(list(obj))}
    if isinstance(obj, list):
        return [reorder(x) for x in obj]
    return obj


def doc_texts(payload) -> set[str]:
    """Every documentation-like text a sheet shows: questions, key, reference, answers, units, excerpts."""
    out = set()
    for q in payload["questions"].values():
        out |= {q["text"], *(n["text"] for n in q["key"]), *(r["text"] for r in q["reference"])}
    for a in payload["answers"].values():
        out |= {a["text"], *(u["text"] for u in a["units"]), *(x["text"] for u in a["units"] for x in u["excerpts"])}
    return out


# ---------------------------------------------------------------------------------------------------- round trips


def test_the_dry_run_merges_both_forms_by_custom_id_with_the_pace_and_n(base, tmp_path) -> None:
    b = base
    e1, e2 = toy_export(b.p_payload, 1), toy_export(b.p_payload, 2)
    data = grades.merge_dry_run(e1, e2, b.p_payload, b.p_rows, sheet_sha256="5" * 64, exports_sha256=SHAS)
    assert set(data) == set(grades.DRY_RUN_KEYS) and data["format"] == "raglab-dry-run/1"
    assert data["sheet_sha256"] == "5" * 64 and data["payload_sha256"] == sheet.payload_sha256(b.p_payload)
    assert data["exports_sha256"] == SHAS
    # No arm: the grader commits the file, then re-grades these answers in each golden sitting, guess included.
    assert data["practice"] == sorted(({"custom_id": cid, "question": q} for cid, q, _ in b.picked),
                                      key=lambda r: r["custom_id"])  # the order carries no arm either
    assert {(q, a) for _, q, a in b.picked} == {(q, a) for q in ("t01", "t03") for a in ARMS}
    for cid, _, _ in b.picked:
        tok = sheet.token(cid)
        assert data["labels"][cid] == {"support": e1["answers"][tok], "correctness": e2["answers"][tok]}
    assert data["keys"] == {"t01": {"right": True}, "t03": {"right": True}}
    # The toy's clock: sitting 1 shows 4 answers, an event a minute (7 minutes from the first shown to the last
    # done); sitting 2 grades 2 questions of 2 answers (9 minutes), so 4.5 minutes a question.
    assert data["minutes"] == {"1": 7.0, "2": 9.0} and data["pace_minutes_per_question"] == 4.5
    assert data["n_sitting_one"] == human.sitting_one_size(4.5, 55) == 12
    path = tmp_path / "human" / "dry-run.json"
    grades.write_bytes(path, grades.p_form(data))
    assert grades.load_dry_run(path) == data and not list(path.parent.glob("*.tmp"))
    text = path.read_text(encoding="utf-8")
    assert not any(t in text for t in doc_texts(b.p_payload)) and not any(tok in text for tok in b.p_payload["answers"])
    assert not any(arm in text for arm in ARMS)  # the toy's guesses are all "can't tell"


def test_the_golden_grades_hold_each_drawn_answer_with_its_arm_place_labels_keys_and_regrades(base, tmp_path) -> None:
    b = base
    data = merge(b)
    assert set(data) == set(grades.GRADES_KEYS) and data["format"] == "raglab-grades-merged/1"
    assert data["questions"] == b.order[:8] and data["n_sitting_one"] == 8 == b.payload["n_questions"]
    assert set(data["answers"]) == {r.custom_id for r in b.rows} and len(data["answers"]) == 16
    places = set()
    for r in b.rows:
        tok = sheet.token(r.custom_id)
        step = next(s for s in b.payload["sittings"]["2"]["answers"] if tok in s["answers"])
        assert data["answers"][r.custom_id] == {
            "question": r.question, "arm": r.arm, "position": step["answers"].index(tok) + 1,
            "support": b.e1["answers"][tok], "correctness": b.e2["answers"][tok]}
        places.add((r.arm, data["answers"][r.custom_id]["position"]))
    assert places == {(arm, n) for arm in ARMS for n in (1, 2)}  # either arm comes first somewhere
    assert data["keys"] == {q: {"right": True} for q in b.order[:8]}
    regraded = [p["custom_id"] for p in b.dry["practice"]]
    assert data["practice"] == {
        "1": {cid: {"support": b.e1["practice"][sheet.token(cid)]} for cid in regraded},
        "2": {cid: {"correctness": b.e2["practice"][sheet.token(cid)]} for cid in regraded}}
    # Sitting 1: 20 answers at 2 events a minute apart; sitting 2: 10 questions of 2 answers at 5 events each.
    assert data["minutes"] == {"1": grades.minutes(b.e1), "2": grades.minutes(b.e2)} == {"1": 39.0, "2": 49.0}
    assert (data["draw_sha256"], data["exports_sha256"]) == ("d" * 64, SHAS)
    assert data["sheet_sha256"] == sheet.sheet_sha256(b.payload) and data["payload_sha256"] == b.draw["payload_sha256"]
    path = tmp_path / "grades.json"
    grades.write_bytes(path, grades.p_form(data))
    assert grades.load(path) == data and grades.graded_answers(data) == sorted(data["answers"])
    text = path.read_text(encoding="utf-8")
    assert not any(t in text for t in doc_texts(b.payload)) and not any(tok in text for tok in b.payload["answers"])


def test_the_written_bytes_depend_only_on_the_grades(base) -> None:
    b = base
    first = grades.p_form(merge(b))
    again = grades.p_form(merge(b, e1=reorder(b.e1), e2=reorder(b.e2), rows=list(reversed(b.rows)),
                                payload=reorder(b.payload), draw=reorder(b.draw), dry_run=reorder(b.dry)))
    assert first == again
    dry = grades.merge_dry_run(b.d1, b.d2, b.p_payload, b.p_rows, sheet_sha256="5" * 64, exports_sha256=SHAS)
    dry_again = grades.merge_dry_run(reorder(b.d1), reorder(b.d2), reorder(b.p_payload), b.p_rows,
                                     sheet_sha256="5" * 64, exports_sha256=reorder(SHAS))
    assert grades.p_form(dry) == grades.p_form(dry_again)
    # P form: indent 1, sorted keys, UTF-8 as is, LF, a final newline.
    assert grades.p_form({"é": 1.5, "a": [None, True]}) == '{\n "a": [\n  null,\n  true\n ],\n "é": 1.5\n}\n'.encode()
    assert first == (json.dumps(merge(b), indent=1, sort_keys=True) + "\n").encode("utf-8") and b"\r" not in first
    with pytest.raises(ValueError):
        grades.p_form({"x": float("nan")})


def test_a_merged_file_is_replaced_whole_or_not_at_all(tmp_path, monkeypatch) -> None:
    path = tmp_path / "human" / "grades.json"
    grades.write_bytes(path, b"old\n")

    def fail(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(grades.os, "replace", fail)  # the write stops between <name>.tmp and the swap
    with pytest.raises(OSError, match="disk full"):
        grades.write_bytes(path, b"new\n")
    assert path.read_bytes() == b"old\n"


# ---------------------------------------------------------------------------------------------------- export refusals


def _unit(e, tok, uid, **label):
    e["answers"][tok]["units"][uid].update(label)


def _time(e, tok, **times):
    e["times"]["answers"][tok].update(times)


def _plus(t: str, seconds: int) -> str:
    return (datetime.strptime(t, "%Y-%m-%dT%H:%M:%SZ") + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _move(e, tok, src, dst):
    e[dst][tok] = e[src].pop(tok)


def _shown_before_the_key_verdict(e, b):
    """The next question's first answer shown once the last answer before it locked, but before its key verdict."""
    first, then = b.payload["sittings"]["2"]["answers"][:2]
    _time(e, then["answers"][0], shown=max(e["times"]["answers"][t]["locked"] for t in first["answers"]))


S1_BROKEN = {
    "the format": (lambda e, b: e.update(format="raglab-grades/0"), "isn't a grading sheet's export"),
    "another sheet": (lambda e, b: e.update(payload_sha256="0" * 64), "another grading sheet"),
    "a sitting given as true": (lambda e, b: e.update(sitting=True), "not sitting 1's"),
    "free text at the top": (lambda e, b: e.update(notes="looked fine"), "unknown key 'notes'"),
    "an answer not graded": (lambda e, b: e["answers"].pop(b.hhr), "answers: missing 'A"),
    "an unknown token": (lambda e, b: e["answers"].update(A0123456789=e["answers"][b.hhr]),
                         "unknown key 'A0123456789'"),
    "practice graded as an answer": (lambda e, b: _move(e, b.prac, "practice", "answers"), "practice: missing 'A"),
    "a guess in words": (lambda e, b: e["answers"][b.hhr].update(guess="probably hhr"), "guess: must be one of"),
    "a note on a unit": (lambda e, b: _unit(e, b.hhr, "U2", note="close call"), "unknown key 'note'"),
    "an unknown unit": (lambda e, b: e["answers"][b.hhr]["units"].update(U9={"claim": True, "support": "supported"}),
                        "unknown key 'U9'"),
    "a unit left out": (lambda e, b: e["answers"][b.hhr]["units"].pop("U2"), "missing 'U2'"),
    "a claim in words": (lambda e, b: _unit(e, b.hhr, "U2", claim="yes"), "claim must be true or false"),
    "a level not on F's scale": (lambda e, b: _unit(e, b.hhr, "U2", support="mostly"), "support must be one of"),
    "uncited on a cited unit": (lambda e, b: _unit(e, b.hhr, "U2", support="uncited"), "a cited claim marked uncited"),
    "n/a on a cited claim": (lambda e, b: _unit(e, b.hhr, "U4", support="n/a"), "a cited claim marked n/a"),
    "a heading made a claim": (lambda e, b: _unit(e, b.hhr, "U1", claim=True, support="uncited"), "a heading line"),
    "a level on a non-claim": (lambda e, b: _unit(e, b.hhr, "U2", claim=False, support="supported"),
                               "not a claim, so code sets n/a"),
    "a level on an uncited claim": (lambda e, b: _unit(e, b.hhr, "U3", support="supported"), "no citations"),
    "a key verdict in sitting 1": (lambda e, b: e["keys"].update({b.q: {"right": True}}), "keys: unknown key 'Q"),
    "an unfinished answer": (lambda e, b: _time(e, b.hhr, done=None), "the step isn't finished"),
    "an unfinished sitting": (lambda e, b: e["times"].update(finished=None), "times.finished: no time"),
    "a local time": (lambda e, b: _time(e, b.hhr, shown="2026-12-20 14:03:11"), "must be a UTC time"),
    "no such month": (lambda e, b: _time(e, b.hhr, shown="2026-13-20T14:03:11Z"), "must be a UTC time"),
    "no times for an answer": (lambda e, b: e["times"]["answers"].pop(b.hhr), "times.answers: missing"),
    "locked before shown": (lambda e, b: _time(e, b.hhr, shown="2026-12-20T23:00:00Z"),
                            "shown, locked and done must come in that order"),
    "shown before the step before it was done": (
        lambda e, b: _time(e, b.payload["sittings"]["1"]["practice"][1], shown=e["times"]["started"]),
        "shown before the sitting started or the step before it was done"),
    "finished before the last answer": (lambda e, b: e["times"].update(finished=e["times"]["started"]),
                                        "earlier than the last answer done"),
}

S2_BROKEN = {
    "sitting 1's labels in sitting 2": (lambda e, b: e["answers"].update({b.hhr: {"units": {}, "guess": "cant-tell"}}),
                                        "unknown key 'units'"),
    "a nugget left out": (lambda e, b: e["answers"][b.hhr]["nuggets"].pop("N1"), "missing 'N1'"),
    "an unknown nugget": (lambda e, b: e["answers"][b.hhr]["nuggets"].update(N7="yes"), "unknown key 'N7'"),
    "a nugget in words": (lambda e, b: e["answers"][b.hhr]["nuggets"].update(N1="mostly"),
                          "nuggets.N1: must be one of yes, partly, no"),
    "a contradiction in words": (lambda e, b: e["answers"][b.hhr].update(contradiction="no"),
                                 "contradiction: must be true or false"),
    "an abstention off C's enum": (lambda e, b: e["answers"][b.hhr].update(abstention="some"),
                                   "abstention: must be one of none, partial, full"),
    "resolves off C's enum": (lambda e, b: e["answers"][b.hhr].update(resolves=True), "resolves: must be one of"),
    "a reason given": (lambda e, b: e["answers"][b.hhr].update(reason="because"), "unknown key 'reason'"),
    "a key verdict missing": (lambda e, b: e["keys"].pop(b.q), "keys: missing 'Q"),
    "a key verdict in words": (lambda e, b: e["keys"][b.q].update(right="yes"), "right: must be true or false"),
    "a key verdict with a comment": (lambda e, b: e["keys"][b.q].update(why="too strict"), "unknown key 'why'"),
    "a key verdict on a practice question": (lambda e, b: e["keys"].update({b.pq: {"right": True}}),
                                             "keys: unknown key 'Q"),
    "a second answer shown before the first locked": (
        lambda e, b: _time(e, b.pair[1], shown=e["times"]["answers"][b.pair[0]]["shown"]),
        "the answer before it, was locked"),
    "locked after done": (lambda e, b: _time(e, b.hhr, locked=_plus(e["times"]["answers"][b.hhr]["done"], 1)),
                          "shown, locked and done must come in that order"),
    "the next question shown before the key verdict": (
        _shown_before_the_key_verdict, "shown before the sitting started or the step before it was done"),
}


@pytest.mark.parametrize("case", sorted(S1_BROKEN))
def test_a_sitting_one_export_is_refused_unless_it_is_what_the_sheet_writes(base, case) -> None:
    e = copy.deepcopy(base.e1)
    grades.check_export(e, base.payload, 1)  # the untouched export passes
    edit, message = S1_BROKEN[case]
    edit(e, base)
    with pytest.raises(grades.GradesError, match="nothing is imported") as info:
        grades.check_export(e, base.payload, 1)
    assert message in str(info.value), str(info.value)


@pytest.mark.parametrize("case", sorted(S2_BROKEN))
def test_a_sitting_two_export_is_refused_unless_it_is_what_the_sheet_writes(base, case) -> None:
    e = copy.deepcopy(base.e2)
    grades.check_export(e, base.payload, 2)
    edit, message = S2_BROKEN[case]
    edit(e, base)
    with pytest.raises(grades.GradesError, match="nothing is imported") as info:
        grades.check_export(e, base.payload, 2)
    assert message in str(info.value), str(info.value)


def test_a_second_answer_shown_before_the_first_locked_is_named(base) -> None:
    e = copy.deepcopy(base.e2)
    first, then = base.pair
    _time(e, then, shown=e["times"]["answers"][first]["shown"])
    with pytest.raises(grades.GradesError, match=f"{then}: shown before {first}, the answer before it, was locked"):
        grades.check_export(e, base.payload, 2)
    # Shown the second the first locked is fine: the sheet shows the next answer as the lock is pressed.
    _time(e, then, shown=e["times"]["answers"][first]["locked"])
    grades.check_export(e, base.payload, 2)


def test_every_problem_is_listed_and_another_sheet_or_sitting_stops_at_once(base) -> None:
    e = copy.deepcopy(base.e1)
    e["answers"][base.hhr]["guess"] = "hhr"
    e["answers"][base.base]["units"]["U1"]["support"] = "uncited"
    e["times"]["finished"] = None
    with pytest.raises(grades.GradesError, match=r"has 3 problem\(s\)"):
        grades.check_export(e, base.payload, 1)
    e = copy.deepcopy(base.e2)
    e["answers"].clear()
    with pytest.raises(grades.GradesError, match=r"has 1 problem\(s\).*\n  sitting: this is sitting 2's export, not "
                                                 r"sitting 1's$"):
        grades.check_export(e, base.payload, 1)
    with pytest.raises(grades.GradesError, match="another grading sheet"):
        grades.check_export(base.d1, base.payload, 1)  # the dry run's export, on the golden sheet
    for bad in (None, [], "x", {"format": "raglab-grades/1"}):
        with pytest.raises(grades.GradesError, match="must be an object|missing"):
            grades.check_export(bad, base.payload, 1)


def test_an_export_file_must_be_json_with_unique_keys(tmp_path, base) -> None:
    path = tmp_path / "s1.json"
    path.write_text(json.dumps(base.e1, indent=1) + "\n", encoding="utf-8")
    export, digest = grades.read_export(path)
    assert export == base.e1 and digest == sha(path.read_bytes())
    for data, message in ((b'{"a": 1, "a": 2}', "unique keys"), (b"{", "unique keys"), (b"[]", "isn't a grading sheet"),
                          (b"\xff", "unique keys")):
        path.write_bytes(data)
        with pytest.raises(grades.GradesError, match=message):
            grades.read_export(path)
    with pytest.raises(grades.GradesError, match="doesn't exist"):
        grades.read_export(tmp_path / "missing.json")


# ---------------------------------------------------------------------------------------------------- merge refusals


def test_the_dry_run_is_merged_only_on_its_own_sheet_and_answers(base) -> None:
    b = base
    kw = {"sheet_sha256": "5" * 64, "exports_sha256": SHAS}
    with pytest.raises(grades.GradesError, match="practice sheet"):
        grades.merge_dry_run(b.e1, b.e2, b.payload, b.p_rows, **kw)
    stored = b.pw[1]
    first = b.p_rows[0]
    second_run = next(cid for cid, s in stored.items() if s.line.sample == 1 and s.line.question == first.question)
    swapped = [grades.Drawn(second_run, b.p_rows[0].question, b.p_rows[0].arm), *b.p_rows[1:]]
    with pytest.raises(grades.GradesError, match="aren't the practice answers"):
        grades.merge_dry_run(b.d1, b.d2, b.p_payload, swapped, **kw)
    with pytest.raises(grades.GradesError, match="listed twice"):
        grades.merge_dry_run(b.d1, b.d2, b.p_payload, [*b.p_rows, b.p_rows[0]], **kw)
    last = b.p_rows[-1]
    with pytest.raises(grades.GradesError, match="gradable"):
        grades.merge_dry_run(b.d1, b.d2, b.p_payload, [*b.p_rows[:-1], grades.Drawn(*astuple(last)[:3], False)], **kw)
    other = grades.Drawn(b.p_rows[0].custom_id, "t04", b.p_rows[0].arm)
    with pytest.raises(grades.GradesError, match="under another question"):
        grades.merge_dry_run(b.d1, b.d2, b.p_payload, [other, *b.p_rows[1:]], **kw)
    with pytest.raises(grades.GradesError, match="both sittings' exports are hashed"):
        grades.merge_dry_run(b.d1, b.d2, b.p_payload, b.p_rows, sheet_sha256="5" * 64, exports_sha256={"1": "1" * 64})


def test_the_golden_grades_are_merged_only_on_the_sheet_and_draw_freeze_point_3_records(base) -> None:
    b = base
    with pytest.raises(grades.GradesError, match="golden sheet"):
        merge(b, e1=b.d1, e2=b.d2, payload=b.p_payload)
    with pytest.raises(grades.GradesError, match="records another sheet"):
        merge(b, sheet_sha256="0" * 64)
    with pytest.raises(grades.GradesError, match="records another sheet"):
        merge(b, draw={**b.draw, "payload_sha256": "0" * 64})
    with pytest.raises(grades.GradesError, match="takes N from human/dry-run.json"):
        merge(b, dry_run={**b.dry, "n_sitting_one": 9})
    with pytest.raises(grades.GradesError, match="first N of the draw's order"):
        merge(b, draw={**b.draw, "order": [b.order[1], b.order[0], *b.order[2:]]})
    other = [{**b.dry["practice"][0], "custom_id": "r" + "0" * 56 + "s00"}, *b.dry["practice"][1:]]
    with pytest.raises(grades.GradesError, match="the dry run's practice answers"):
        merge(b, dry_run={**b.dry, "practice": other})
    with pytest.raises(grades.GradesError, match="aren't the drawn answers"):
        merge(b, rows=b.rows[1:])
    stored = b.gw[1]
    beyond = b.order[8]
    extra = next(cid for cid, s in stored.items() if s.line.question == beyond and s.line.sample == 0)
    with pytest.raises(grades.GradesError, match="outside the draw's first N"):
        merge(b, rows=[*b.rows, grades.Drawn(extra, beyond, ARMS[0], False)])
    twice = next(cid for cid, s in stored.items() if s.line.question == b.rows[0].question and s.line.sample == 1)
    with pytest.raises(grades.GradesError, match="at most once"):
        merge(b, rows=[*b.rows, grades.Drawn(twice, b.rows[0].question, b.rows[0].arm, False)])


def test_the_sheet_must_ask_for_labels_exactly_where_the_drawn_answer_has_something_to_grade(base, nothing) -> None:
    b, n = base, nothing
    first = b.rows[0]
    with pytest.raises(grades.GradesError, match=f"the sheet shows {first.custom_id} for labels, but its run-1 answer "
                                                 "holds nothing to grade"):
        merge(b, rows=[grades.Drawn(*astuple(first)[:3], False), *b.rows[1:]])
    marked = [grades.Drawn(*astuple(r)[:3], True) if r.custom_id == n.cut else r for r in n.rows]
    with pytest.raises(grades.GradesError, match=rf"the sheet shows {n.cut} by its status \(truncated\) only, but its "
                                                 "run-1 answer holds an answer to grade"):
        merge(b, n.e1, n.e2, marked, n.payload, draw=n.draw, sheet_sha256=sheet.sheet_sha256(n.payload))
    # A sheet that leaves out an answer the draw keeps is refused, whatever it holds otherwise.
    short, _, _ = golden_sheet(n.gw, b.pw, b.picked, 8, left_out=[(n.first, ARMS[1])])
    with pytest.raises(grades.GradesError, match="aren't the drawn answers"):
        merge(b, toy_export(short, 1), toy_export(short, 2), n.rows, short,
              draw=toy_draw(short, b.order, 8, b.dry["pace_minutes_per_question"]),
              sheet_sha256=sheet.sheet_sha256(short))


def test_an_answer_shown_by_its_status_is_timed_and_takes_no_labels(nothing) -> None:
    n = nothing
    shown_only = {sheet.token(n.cut): "truncated", sheet.token(n.errored): "error", sheet.token(n.empty): "empty"}
    assert {t: a["status"] for t, a in n.payload["answers"].items() if a["status"] != "ok"} == shown_only
    for sitting, e in ((1, n.e1), (2, n.e2)):
        grades.check_export(e, n.payload, sitting)
        assert not set(shown_only) & set(e["answers"]) and set(shown_only) <= set(e["times"]["answers"])
        for tok, status in shown_only.items():
            labelled = copy.deepcopy(e)
            labelled["answers"][tok] = copy.deepcopy(e["answers"][sheet.token(n.kept)])
            with pytest.raises(grades.GradesError, match=rf"answers\.{tok}: the sheet shows it by its status "
                                                         rf"\({status}\) only, with nothing to grade"):
                grades.check_export(labelled, n.payload, sitting)
            untimed = copy.deepcopy(e)
            untimed["times"]["answers"].pop(tok)
            with pytest.raises(grades.GradesError, match=f"times.answers: missing '{tok}'"):
                grades.check_export(untimed, n.payload, sitting)


def test_an_answer_the_draw_keeps_with_nothing_to_grade_gets_null_labels_and_scores_zero(base, nothing,
                                                                                          tmp_path) -> None:
    """Only a code-flagged abstention leaves the draw (PLAN.md, "The draw"): a truncated, errored or empty run-1
    answer stays, with null labels and no place in sitting 2, and scores 0. A question whose two answers both hold
    nothing to grade stays too, and its key is still judged."""
    b, n = base, nothing
    data = merge(b, n.e1, n.e2, n.rows, n.payload, draw=n.draw, sheet_sha256=sheet.sheet_sha256(n.payload))
    assert data["questions"] == b.order[:8] and len(data["answers"]) == 16
    for cid, question, arm in ((n.cut, n.first, ARMS[1]), (n.errored, n.second, ARMS[0]),
                               (n.empty, n.second, ARMS[1])):
        assert data["answers"][cid] == {"question": question, "arm": arm, "position": None, "support": None,
                                        "correctness": None}
    tok = sheet.token(n.kept)  # its question's only answer graded, so first in sitting 2 whatever the order shown
    assert data["answers"][n.kept] == {"question": n.first, "arm": ARMS[0], "position": 1,
                                       "support": n.e1["answers"][tok], "correctness": n.e2["answers"][tok]}
    assert data["keys"][n.second] == {"right": True}
    path = tmp_path / "grades.json"
    grades.write_bytes(path, grades.p_form(data))
    assert grades.load(path) == data
    assert grades.graded_answers(data) == sorted(set(data["answers"]) - {n.cut, n.errored, n.empty})
    _, stored, graded, _ = n.gw
    assert n.errored not in stored  # an errored request has no answer: the generation seal lists it, SC 0
    for cid, question in ((n.cut, n.first), (n.empty, n.second)):
        answer = stored[cid].answer
        verdicts = grades.quotes_off(grades.support_verdict(None, answer),
                                     grades.correctness_verdict(None, graded[question].key))
        assert verdicts == (None, None) and outcome(answer, *verdicts).sc == 0
    placed = copy.deepcopy(data)
    placed["answers"][n.cut]["position"] = 1
    path.write_bytes(grades.p_form(placed))
    with pytest.raises(grades.GradesError, match="has no place in sitting 2"):
        grades.load(path)


def test_an_answer_with_no_unit_is_imported_and_read_back(base, tmp_path) -> None:
    """A reply with no letter or digit is status ok with no unit: its sitting-1 labels hold no unit at all."""
    first = base.picked[0]
    pw = toy_world(replies={(first[1], first[2]): fake_message("... --- !!!")})
    p_payload, picked = cli4_human.practice_payload(pw)
    assert picked == base.picked and p_payload["answers"][sheet.token(first[0])]["units"] == []
    d1, d2 = toy_export(p_payload, 1), toy_export(p_payload, 2)
    assert d1["answers"][sheet.token(first[0])]["units"] == {}
    dry = grades.merge_dry_run(d1, d2, p_payload, [grades.Drawn(*row) for row in picked], sheet_sha256="5" * 64,
                               exports_sha256=SHAS)
    path = tmp_path / "dry-run.json"
    grades.write_bytes(path, grades.p_form(dry))
    assert grades.load_dry_run(path) == dry


def test_sitting_two_is_merged_only_if_it_started_after_sitting_one_was_finished(base) -> None:
    """Sitting 1 is graded with no reference and no key (PLAN.md, "Sitting 1, support"), which sitting 2 shows."""
    b = base
    late = toy_export(b.p_payload, 1, start="2026-12-22T10:00:00Z")  # sitting 1 graded the day after sitting 2
    message = (f"sitting 2 was started at {b.d2['times']['started']}, before sitting 1 was finished at "
               f"{late['times']['finished']}: sitting 1 is graded with no reference and no key")
    with pytest.raises(grades.GradesError, match=re.escape(message)):
        grades.merge_dry_run(late, b.d2, b.p_payload, b.p_rows, sheet_sha256="5" * 64, exports_sha256=SHAS)
    interleaved = toy_export(b.payload, 2, start="2026-12-20T14:05:00Z")  # opened while sitting 1 was still open
    assert b.e1["times"]["started"] < interleaved["times"]["started"] < b.e1["times"]["finished"]
    with pytest.raises(grades.GradesError, match="before sitting 1 was finished"):
        merge(b, e2=interleaved)
    # Opened the second sitting 1 finished: in order.
    assert merge(b, e2=toy_export(b.payload, 2, start=b.e1["times"]["finished"]))["minutes"] == {"1": 39.0, "2": 49.0}


# ---------------------------------------------------------------------------------------------------- scoring


def _labels_with(answer, uid: str, claim: bool, support: str) -> dict:
    """Sitting-1 labels for an answer: one unit as given, the rest with code's values for a claim."""
    units = {}
    for u in answer.units:
        units[u.id] = {"claim": True, "support": "supported" if u.citations else "uncited"}
    units[uid] = {"claim": claim, "support": support}
    return {"units": units, "guess": "cant-tell"}


def _f_output(answer, docs, labels) -> dict:
    """F's output saying what the labels say, with a quote that holds wherever F needs one."""
    ex = excerpts(answer, docs)
    units = []
    for u in answer.units:
        label = labels["units"][u.id]
        quotes = []
        if label["claim"] and label["support"] in ("supported", "partial") and u.citations:
            quotes = [{"excerpt": f"{u.id}.E1", "quote": ex[f"{u.id}.E1"][:30]}]
        units.append({"id": u.id, "claim": label["claim"], "support": label["support"], "quotes": quotes,
                      "reason": "as labelled"})
    return {"units": units}


def _view(v: SupportVerdict) -> tuple:
    return tuple((u.id, u.claim, u.support) for u in v.units), v.warnings


def test_the_support_adapter_applies_check_supports_code_rules_to_the_graders_labels(base) -> None:
    _, stored, _, _ = base.gw
    q = base.order[0]
    compared = raised = 0
    for arm in ARMS:
        s = stored[sheet.run_one(stored, q, arm)]
        for unit in s.answer.units:
            for claim, level in itertools.product((True, False), SUPPORT_LEVELS):
                labels = _labels_with(s.answer, unit.id, claim, level)
                try:
                    judge_v = check_support(_f_output(s.answer, s.docs, labels), s.answer, s.docs)
                except InvalidVerdict:
                    with pytest.raises(grades.GradesError, match="a cited claim marked"):
                        grades.support_verdict(labels, s.answer)
                    raised += 1
                    continue
                grader_v = grades.support_verdict(labels, s.answer)
                assert _view(grader_v) == _view(judge_v)
                assert all(u.quotes_held == u.quotes_failed == 0 and u.reason == "" for u in grader_v.units)
                assert not any(u.supported for u in grader_v.units)  # no quote: nothing is supported until quotes_off
                judge_off, _ = grades.quotes_off(judge_v, None)
                grader_off, _ = grades.quotes_off(grader_v, None)
                assert [u.supported for u in grader_off.units] == [u.supported for u in judge_off.units] \
                    == [u.supported for u in judge_v.units]  # F's quotes held, so quotes_off changes nothing there
                assert (grader_off.all_supported, grader_off.support_rate, grader_off.any_unbacked) == \
                    (judge_v.all_supported, judge_v.support_rate, judge_v.any_unbacked)
                compared += 1
    assert compared > 50 and raised > 0
    s = stored[sheet.run_one(stored, q, ARMS[0])]
    with pytest.raises(grades.GradesError, match="another answer"):
        grades.support_verdict({"units": {"U1": {"claim": False, "support": "n/a"}}, "guess": "cant-tell"}, s.answer)
    with pytest.raises(grades.GradesError, match="unknown support level"):
        grades.support_verdict(_labels_with(s.answer, "U2", True, "mostly"), s.answer)


def _c_output(labels, key, quote: str) -> dict:
    return {"nuggets": [{"id": n.id, "conveyed": labels["nuggets"][n.id], "reason": "as labelled"} for n in key],
            "contradiction": {"present": labels["contradiction"], "reference_quote": quote if labels["contradiction"]
                              else "", "reason": "as labelled"},
            "abstention": labels["abstention"], "resolves": labels["resolves"]}


def test_the_correctness_adapter_takes_the_graders_contradiction_as_c_does_one_whose_quote_holds(base) -> None:
    _, _, graded, _ = base.gw
    g = next(graded[q] for q in base.order if len(graded[q].key) == 2)
    holds = next(line for line in g.reference[0].text.split("\n") if line and not line.startswith("#"))[:25]
    seen = set()
    for values in itertools.product(("yes", "partly", "no"), ("yes", "partly", "no"), (True, False),
                                    ("none", "partial", "full"), ("yes", "partly", "no")):
        n1, n2, contradiction, abstention_, resolves = values
        labels = {"nuggets": {"N1": n1, "N2": n2}, "contradiction": contradiction, "abstention": abstention_,
                  "resolves": resolves}
        grader_v = grades.correctness_verdict(labels, g.key)
        judge_v = check_correctness(_c_output(labels, g.key, holds), g.key, g.reference)
        assert grader_v == CorrectnessVerdict(judge_v.conveyed, judge_v.essential, judge_v.contradiction,
                                              judge_v.contradiction_claimed, judge_v.abstention, judge_v.resolves, ())
        assert grader_v.correct == judge_v.correct and grader_v.contradiction == grader_v.contradiction_claimed
        # A judge whose contradiction quote fails isn't counted; with quotes off it is, as the grader's always is.
        failing = check_correctness(_c_output(labels, g.key, "words the reference never says"), g.key, g.reference)
        assert replace(grades.quotes_off(None, failing)[1], warnings=()) == grades.quotes_off(None, grader_v)[1] \
            == grader_v
        seen.add(grader_v.correct)
    assert seen == {True, False}
    labels = {"nuggets": {"N1": "yes"}, "contradiction": False, "abstention": "none", "resolves": "yes"}
    with pytest.raises(grades.GradesError, match="another question"):
        grades.correctness_verdict(labels, g.key)
    for field, value in (("abstention", "some"), ("resolves", "maybe"), ("contradiction", "no")):
        bad = {"nuggets": {"N1": "yes", "N2": "no"}, "contradiction": False, "abstention": "none", "resolves": "yes"}
        bad[field] = value
        with pytest.raises(grades.GradesError):
            grades.correctness_verdict(bad, g.key)


def test_quotes_off_counts_a_supported_claim_and_a_stated_contradiction_whatever_their_quotes() -> None:
    units = (UnitVerdict("U1", True, "supported", 0, 2, "r"), UnitVerdict("U2", True, "partial", 0, 1, ""),
             UnitVerdict("U3", False, "n/a", 0, 0, ""), UnitVerdict("U4", True, "supported", 3, 0, ""))
    support = SupportVerdict(units, ("a warning",))
    correctness = CorrectnessVerdict({"N1": "yes"}, ("N1",), False, True, "none", "yes", ("not counted",))
    s, c = grades.quotes_off(support, correctness)
    assert [u.supported for u in support.units] == [False, False, False, True] and not support.all_supported
    assert [u.supported for u in s.units] == [True, False, False, True] and not s.all_supported  # partial isn't
    assert [u.quotes_held for u in s.units] == [1, 0, 0, 3] and [u.quotes_failed for u in s.units] == [2, 1, 0, 0]
    assert s.warnings == support.warnings and [u.reason for u in s.units] == ["r", "", "", ""]
    assert correctness.correct and c.contradiction and not c.correct and c.warnings == correctness.warnings
    assert grades.quotes_off(None, None) == (None, None)
    assert grades.quotes_off(s, c) == (s, c)  # applying it twice changes nothing more


def test_the_graders_sc_follows_the_judges_rules(base) -> None:
    _, stored, graded, _ = base.gw
    q = next(q for q in base.order if any(not n.essential for n in graded[q].key))
    s = stored[sheet.run_one(stored, q, ARMS[0])]  # a heading, a cited claim, an uncited sentence, cited code
    key = graded[q].key
    assert [u.citations != () for u in s.answer.units] == [False, True, False, True]

    def sc(units: dict, nuggets: dict, contradiction=False, abstention_="none", answer=s.answer):
        labels = {"units": units, "guess": "cant-tell"}
        c = {"nuggets": nuggets, "contradiction": contradiction, "abstention": abstention_, "resolves": "yes"}
        return outcome(answer, *grades.quotes_off(grades.support_verdict(labels, answer),
                                                  grades.correctness_verdict(c, key)))

    ok = {"U1": {"claim": False, "support": "n/a"}, "U2": {"claim": True, "support": "supported"},
          "U3": {"claim": False, "support": "n/a"}, "U4": {"claim": True, "support": "supported"}}
    yes = {n.id: "yes" for n in key}
    assert sc(ok, yes).sc == 1 and sc(ok, yes).support_rate == 1.0
    assert sc({**ok, "U3": {"claim": True, "support": "uncited"}}, yes).sc == 0  # every claim must be supported
    rated = sc({**ok, "U3": {"claim": True, "support": "uncited"}, "U4": {"claim": True, "support": "partial"}}, yes)
    assert rated.sc == 0 and rated.support_rate == pytest.approx(1 / 3)
    essential = next(n.id for n in key if n.essential)
    assert sc(ok, {**yes, essential: "partly"}).sc == 0  # every essential nugget yes
    supporting = next(n.id for n in key if not n.essential)
    assert sc(ok, {**yes, supporting: "no"}).sc == 1  # a supporting nugget doesn't decide it
    assert sc(ok, yes, contradiction=True).sc == 0 and sc(ok, yes, contradiction=True).penalized == -1
    full = sc(ok, yes, abstention_="full")
    assert full.sc == 0 and full.abstained
    no_claim = {u: {"claim": False, "support": "n/a"} for u in ok}
    assert sc(no_claim, yes).sc == 0  # nothing claimed is nothing supported
    flagged = toy_world(replies={("t02", ARMS[0]): abstention()})[1]
    gave_up = next(v.answer for v in flagged.values() if v.answer.abstained)
    assert sc({"U1": {"claim": True, "support": "uncited"}}, yes, answer=gave_up).sc == 0


# ---------------------------------------------------------------------------------------------------- time


@pytest.mark.parametrize("seconds, pace, n", [(60, 4.5, 12), (80, 6.0, 9), (100, 7.5, 8), (120, 9.0, 8)])
def test_sitting_one_stops_where_the_dry_runs_pace_fills_sitting_twos_hour_less_the_regrade(base, seconds, pace,
                                                                                            n) -> None:
    e2 = toy_export(base.p_payload, 2, seconds_per_event=seconds)
    assert grades.pace(e2) == pace and grades.sitting_one_size(pace) == n
    data = grades.merge_dry_run(base.d1, e2, base.p_payload, base.p_rows, sheet_sha256="5" * 64, exports_sha256=SHAS)
    assert (data["pace_minutes_per_question"], data["n_sitting_one"]) == (pace, n)


def test_n_is_never_below_the_floor_of_8_nor_above_the_12_drawn() -> None:
    assert params.HAND_GRADED == {"questions": 12, "floor": 8} and grades.SITTING_MINUTES == 55
    for pace, n in ((1.0, 12), (4.58, 12), (4.6, 11), (5.0, 11), (5.5, 10), (6.1, 9), (6.875, 8), (7.0, 8),
                    (55.0, 8), (240.0, 8)):
        assert grades.sitting_one_size(pace) == n, pace
    # The hour opens with the ~5-minute practice re-grade: at 6 minutes a question, 60 minutes would give 10.
    assert human.sitting_one_size(6.0, 60) == 10 and grades.sitting_one_size(6.0) == 9


def test_the_pace_leaves_out_a_golden_sittings_practice_regrade_and_needs_sitting_two(base) -> None:
    e2 = base.e2
    times = e2["times"]["answers"]
    shown = min(times[t]["shown"] for t in e2["answers"])
    done = max(times[t]["done"] for t in e2["answers"])
    span = (datetime.fromisoformat(done) - datetime.fromisoformat(shown)).total_seconds() / 60
    assert grades.pace(e2) == round(span / 8, 6) and grades.minutes(e2) > span  # minutes count the re-grade
    with pytest.raises(grades.GradesError, match="sitting 2's export"):
        grades.pace(base.e1)
    still = copy.deepcopy(e2)
    for t in still["times"]["answers"].values():
        t.update(shown="2026-12-20T14:00:00Z", locked="2026-12-20T14:00:00Z", done="2026-12-20T14:00:00Z")
    still["times"].update(started="2026-12-20T14:00:00Z", finished="2026-12-20T14:00:00Z")
    grades.check_export(still, base.payload, 2)
    with pytest.raises(grades.GradesError, match="no time per question"):
        grades.pace(still)


# ---------------------------------------------------------------------------------------------------- reading


def _edit_answer(data, field, value):
    cid = sorted(data["answers"])[0]
    data["answers"][cid][field] = value


def _one_more_question(data):
    data["questions"].append("q099")
    data["keys"]["q099"] = {"right": True}
    data["n_sitting_one"] = len(data["questions"])


def _same_arm_twice(data):
    a, b = sorted(data["answers"], key=lambda c: (data["answers"][c]["question"], data["answers"][c]["arm"]))[:2]
    data["answers"][b]["arm"] = data["answers"][a]["arm"]


GRADES_BROKEN = {
    "the format": (lambda d: d.update(format="raglab-grades-merged/0"), "format: must be"),
    "a comment": (lambda d: d.update(comment="graded tired"), "unknown key 'comment'"),
    "a hash": (lambda d: d.update(draw_sha256="abc"), "draw_sha256: must be a SHA-256"),
    "an arm not in link 1": (lambda d: _edit_answer(d, "arm", "bm25-4.8k-med"), "arm: must be one of"),
    "a guess in words": (lambda d: _edit_answer(d, "support", {**d["answers"][sorted(d["answers"])[0]]["support"],
                                                                 "guess": "hhr I think"}), "guess: must be one of"),
    "no place": (lambda d: _edit_answer(d, "position", 0), "position: must be its place"),
    "one form only": (lambda d: _edit_answer(d, "support", None), "support: must be an object"),
    "a key verdict missing": (lambda d: d["keys"].pop(d["questions"][0]), "keys: missing"),
    "N off": (lambda d: d.update(n_sitting_one=9), "n_sitting_one: must be the number of questions graded"),
    "practice answers differ": (lambda d: d["practice"]["2"].pop(sorted(d["practice"]["2"])[0]),
                                "same practice answers"),
    "negative minutes": (lambda d: d["minutes"].update({"1": -1.0}), "minutes.1: must be minutes"),
    "an arm graded twice": (_same_arm_twice, "graded twice"),
    "a question with nothing graded": (_one_more_question, "nothing graded for q099"),
}


@pytest.mark.parametrize("case", sorted(GRADES_BROKEN))
def test_a_hand_edited_grades_file_is_refused_whole(base, tmp_path, case) -> None:
    data = merge(base)
    edit, message = GRADES_BROKEN[case]
    edit(data)
    path = tmp_path / "grades.json"
    path.write_bytes(grades.p_form(data))
    with pytest.raises(grades.GradesError, match="never edit it by hand") as info:
        grades.load(path)
    assert message in str(info.value), str(info.value)


def test_a_dry_run_file_is_read_only_in_its_format(base, tmp_path) -> None:
    path = tmp_path / "dry-run.json"
    for edit, message in ((lambda d: d.update(n_sitting_one=9), "n_sitting_one: must be 8"),
                          (lambda d: d.update(pace_minutes_per_question=0), "pace_minutes_per_question"),
                          (lambda d: d["practice"][0].update(arm=ARMS[0]), "practice[0]: unknown key 'arm'"),
                          (lambda d: d.update(practice=None), "practice: must list the practice answers"),
                          (lambda d: d["practice"][0].update(question=[]), "practice[0].question: must be a question"),
                          (lambda d: d["practice"][0].update(question={}), "practice[0].question: must be a question"),
                          (lambda d: d["labels"].popitem(), "labels: missing"),
                          (lambda d: d["keys"].update(t09={"right": False}), "keys: unknown key 't09'")):
        data = copy.deepcopy(base.dry)
        edit(data)
        path.write_bytes(grades.p_form(data))
        with pytest.raises(grades.GradesError, match="never edit it by hand") as info:
            grades.load_dry_run(path)
        assert message in str(info.value), str(info.value)
    path.write_text('{"format": "raglab-dry-run/1", "format": "x"}', encoding="utf-8")
    with pytest.raises(grades.GradesError, match="unique keys"):
        grades.load_dry_run(path)
    with pytest.raises(grades.GradesError, match="doesn't exist"):
        grades.load(tmp_path / "nothing.json")


def test_the_draw_is_read_for_its_order_n_and_hashes(base, tmp_path) -> None:
    path = tmp_path / "draw.json"
    path.write_bytes(grades.p_form(base.draw))
    draw, digest = grades.read_draw(path)
    assert draw == base.draw and digest == sha(path.read_bytes())
    for edit, message in ((lambda d: d.pop("order"), "missing 'order'"), (lambda d: d.update(n_sitting_one=13),
                                                                           "n_sitting_one"),
                          (lambda d: d.update(format="raglab-draw/0"), "format"),
                          (lambda d: d.update(order=["q001", "q001"]), "distinct")):
        broken = copy.deepcopy(base.draw)
        edit(broken)
        path.write_bytes(grades.p_form(broken))
        with pytest.raises(grades.GradesError, match=message):
            grades.read_draw(path)


# ---------------------------------------------------------------------------------------------------- the command


@pytest.fixture
def env(base, tmp_path, monkeypatch):
    """`human import` on the toys: human/ under a temporary stage; origin/main, freeze point 3 and the golden world
    (`world.golden`, the toys' unless a test sets another) through hooks."""
    human_dir = tmp_path / "Stage 4" / "human"
    origin: dict[str, str] = {}
    required: list[tuple[int, str]] = []
    monkeypatch.setattr(cli4, "console", Console(width=250))
    monkeypatch.setattr(cli4_human, "human_dir", lambda: human_dir)
    monkeypatch.setattr(cli4_human, "pushed_sha256", lambda rel: origin.get(rel))
    monkeypatch.setattr(cli4_human, "require_freeze_point", lambda fp, what: required.append((fp, what)))
    monkeypatch.setattr(cli4_human, "practice_world", lambda: base.pw)
    world = SimpleNamespace(golden=base.gw)
    monkeypatch.setattr(cli4_human, "golden_world", lambda: world.golden)
    requests = tmp_path / "plan" / "requests.jsonl"
    write_plan(requests, toy_lines())  # every request, answered or not, as freeze point 2 pushes it
    monkeypatch.setattr(cli4, "REQUEST_LISTS", {**cli4.REQUEST_LISTS, "generation": requests})

    def export(e: dict, name: str) -> Path:
        path = tmp_path / "exports" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(e, indent=1) + "\n", encoding="utf-8")  # as the sheet's script writes it
        return path

    def sheet_file(payload: dict, name: str) -> Path:
        path = tmp_path / "sheets" / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(sheet.render(payload))
        return path

    return SimpleNamespace(human=human_dir, origin=origin, required=required, export=export, sheet=sheet_file,
                           tmp=tmp_path, world=world)


def _import(*args: str):
    return runner.invoke(cli.app, ["human", "import", *args])


def test_human_import_dry_run_writes_dry_run_json_and_prints_no_arm(base, env) -> None:
    s1, s2 = env.export(base.d1, "s1.json"), env.export(base.d2, "s2.json")
    page = env.sheet(base.p_payload, "practice-sheet.html")
    r = _import("--dry-run", str(s1), str(s2), "--sheet", str(page))
    assert r.exit_code == 0, r.output
    written = (env.human / "dry-run.json").read_bytes()
    exports = {"1": sha(s1.read_bytes()), "2": sha(s2.read_bytes())}
    expected = grades.merge_dry_run(base.d1, base.d2, base.p_payload, base.p_rows, sheet_sha256=sha(page.read_bytes()),
                                    exports_sha256=exports)
    assert written == grades.p_form(expected) and expected["n_sitting_one"] == 8
    assert "pace 9 min per question: sitting 1 grades 8 questions" in r.output
    assert ("commit human/dry-run.json before freeze point 2 is pushed, without opening it or its diff: each golden "
            "sitting re-grades these answers without seeing the first grades") in r.output
    assert not any(cid in r.output or arm in r.output for cid, _, arm in base.picked)
    assert env.required == []  # the dry run needs no freeze point
    # dry-run.json records the SHA-256 of the file graded, so the import never stands in a rebuilt one for it.
    (env.human / "dry-run.json").unlink()
    r = _import("--dry-run", str(s1), str(s2))
    assert r.exit_code == 1 and "pass --sheet: the practice sheet file the dry run was graded on" in r.output
    assert not (env.human / "dry-run.json").exists()


@pytest.mark.parametrize("case", ["no sheet", "another sheet file", "draw here", "draw pushed", "pushed other bytes",
                                  "exports swapped", "golden exports"])
def test_human_import_dry_run_refuses(base, env, case) -> None:
    s1, s2 = env.export(base.d1, "s1.json"), env.export(base.d2, "s2.json")
    page = ["--sheet", str(env.sheet(base.p_payload, "practice-sheet.html"))]
    args = ["--dry-run", str(s1), str(s2), *page]
    message = {"no sheet": "pass --sheet", "another sheet file": "isn't the practice sheet", "draw here": "pinned",
               "draw pushed": "pinned", "pushed other bytes": "on origin/main with other bytes",
               "exports swapped": "not sitting 1's", "golden exports": "another grading sheet"}[case]
    if case == "no sheet":
        args = args[:3]
    elif case == "another sheet file":
        args[-1] = str(env.sheet(base.payload, "golden-sheet.html"))
    elif case == "draw here":
        env.human.mkdir(parents=True)
        (env.human / "draw.json").write_bytes(grades.p_form(base.draw))
    elif case == "draw pushed":
        env.origin["human/draw.json"] = "a" * 64
    elif case == "pushed other bytes":
        env.origin["human/dry-run.json"] = "a" * 64
    elif case == "exports swapped":
        args = ["--dry-run", str(s2), str(s1), *page]
    else:
        args = ["--dry-run", str(env.export(base.e1, "g1.json")), str(env.export(base.e2, "g2.json")), *page]
    r = _import(*args)
    assert r.exit_code == 1 and message in " ".join(r.output.split()), r.output  # Rich wraps a long path
    assert not (env.human / "dry-run.json").exists()


def test_human_import_dry_run_may_run_again_when_origin_holds_the_same_bytes(base, env) -> None:
    s1, s2 = env.export(base.d1, "s1.json"), env.export(base.d2, "s2.json")
    page = str(env.sheet(base.p_payload, "practice-sheet.html"))
    assert _import("--dry-run", str(s1), str(s2), "--sheet", page).exit_code == 0
    env.origin["human/dry-run.json"] = sha((env.human / "dry-run.json").read_bytes())
    r = _import("--dry-run", str(s1), str(s2), "--sheet", page)
    assert r.exit_code == 0, r.output


def _golden_files(base, env, draw=None, sittings=None) -> tuple[Path, Path, Path]:
    """human/dry-run.json and human/draw.json in place, and the golden sittings' exports and sheet: `base`'s, or
    those of `sittings` (a namespace with payload, draw, e1 and e2)."""
    g = sittings or base
    env.human.mkdir(parents=True, exist_ok=True)
    (env.human / "dry-run.json").write_bytes(grades.p_form(base.dry))
    (env.human / "draw.json").write_bytes(grades.p_form(draw or g.draw))
    return env.export(g.e1, "s1.json"), env.export(g.e2, "s2.json"), env.sheet(g.payload, "golden-sheet.html")


def test_human_import_writes_grades_json_on_the_sheet_the_draw_records(base, env) -> None:
    s1, s2, page = _golden_files(base, env)
    r = _import(str(s1), str(s2), "--sheet", str(page))
    assert r.exit_code == 0, r.output
    expected = merge(base, draw_sha256=sha((env.human / "draw.json").read_bytes()),
                     sheet_sha256=sha(page.read_bytes()),
                     exports_sha256={"1": sha(s1.read_bytes()), "2": sha(s2.read_bytes())})
    assert (env.human / "grades.json").read_bytes() == grades.p_form(expected)
    assert env.required == [(3, "importing the grades")]
    assert "8 questions, 16 answers graded" in r.output and "keys judged wrong: none" in r.output
    assert not any(row.custom_id in r.output for row in base.rows) and not any(arm in r.output for arm in ARMS)
    assert grades.load(env.human / "grades.json") == expected


def test_human_import_gives_null_labels_to_the_drawn_answers_with_nothing_to_grade(base, nothing, env) -> None:
    """The rows come from the draw's inputs, not from the sheet: the truncated, errored and empty run-1 answers
    the draw keeps reach grades.json with null labels."""
    n = nothing
    env.world.golden = n.gw
    s1, s2, page = _golden_files(base, env, sittings=n)
    r = _import(str(s1), str(s2), "--sheet", str(page))
    assert r.exit_code == 0, r.output
    expected = merge(base, n.e1, n.e2, n.rows, n.payload, draw=n.draw,
                     draw_sha256=sha((env.human / "draw.json").read_bytes()), sheet_sha256=sha(page.read_bytes()),
                     exports_sha256={"1": sha(s1.read_bytes()), "2": sha(s2.read_bytes())})
    assert (env.human / "grades.json").read_bytes() == grades.p_form(expected)
    assert {cid for cid, a in expected["answers"].items() if a["support"] is None} == {n.cut, n.errored, n.empty}
    assert "8 questions, 13 answers graded, 3 with nothing to grade" in r.output


def test_the_golden_import_waits_for_the_golden_world_human_draw_brings(base, env, monkeypatch) -> None:
    with pytest.raises(grades.GradesError, match="needs the golden world that `human draw` brings"):
        GOLDEN_WORLD()
    monkeypatch.setattr(cli4_human, "golden_world", GOLDEN_WORLD)
    s1, s2, page = _golden_files(base, env)
    r = _import(str(s1), str(s2), "--sheet", str(page))
    assert r.exit_code == 1 and "needs the golden world that `human draw` brings" in r.output, r.output
    assert not (env.human / "grades.json").exists()


@pytest.mark.parametrize("case", ["judging authorized", "freeze point 3 not reached", "no sheet", "another sheet",
                                  "dry run changed", "pushed other bytes", "no draw", "sitting 1 twice",
                                  "another draw order", "another order after N", "other answers to grade"])
def test_human_import_refuses(base, nothing, env, monkeypatch, case) -> None:
    s1, s2, page = _golden_files(base, env)
    args = [str(s1), str(s2), "--sheet", str(page)]
    message = {"judging authorized": "frozen: phase 'judging' was authorized at commit aaaaaaaa",
               "freeze point 3 not reached": "needs freeze point 3", "no sheet": "pass --sheet",
               "another sheet": "isn't the sheet human/draw.json records",
               "dry run changed": "isn't the one human/draw.json was drawn from",
               "pushed other bytes": "on origin/main with other bytes", "no draw": "doesn't exist",
               "sitting 1 twice": "not sitting 2's", "another draw order": "isn't the draw its inputs give now",
               "another order after N": "isn't the draw its inputs give now",
               "other answers to grade": "for labels, but its run-1 answer holds nothing to grade"}[case]
    if case == "another draw order":  # the sheet is the one the file records; the draw's inputs give another order
        (env.human / "draw.json").write_bytes(grades.p_form({**base.draw, "order": [*base.order[1:], base.order[0]]}))
    elif case == "another order after N":  # the whole order counts, not only the questions sitting 1 grades
        order = [*base.order[:-2], base.order[-1], base.order[-2]]
        (env.human / "draw.json").write_bytes(grades.p_form({**base.draw, "order": order}))
    elif case == "other answers to grade":  # the store now holds nothing to grade where the sheet asked for labels
        env.world.golden = nothing.gw
    elif case == "judging authorized":
        records = [{"phase": "generation", "commit": "b" * 40}, {"phase": "judging", "commit": "a" * 40}]
        (cli4.api_dir() / "authorization.json").write_text(json.dumps(records), encoding="utf-8")
    elif case == "freeze point 3 not reached":
        def closed(fp, what):
            raise FreezeError(f"{what} needs freeze point {fp} on origin/main; not there yet: human/draw.json")
        monkeypatch.setattr(cli4_human, "require_freeze_point", closed)
    elif case == "no sheet":
        args = args[:2]
    elif case == "another sheet":
        args[-1] = str(env.sheet(base.p_payload, "practice-sheet.html"))
    elif case == "dry run changed":
        (env.human / "dry-run.json").write_bytes(grades.p_form({**base.dry, "keys": {"t01": {"right": False},
                                                                                     "t03": {"right": True}}}))
    elif case == "pushed other bytes":
        env.origin["human/grades.json"] = "a" * 64
    elif case == "no draw":
        (env.human / "draw.json").unlink()
    else:
        args[1] = str(s1)
    r = _import(*args)
    assert r.exit_code == 1 and message in " ".join(r.output.split()), r.output  # Rich wraps a long path
    assert not (env.human / "grades.json").exists()


def test_a_generation_authorization_alone_doesnt_freeze_the_grades(base, env) -> None:
    (cli4.api_dir() / "authorization.json").write_text(json.dumps([{"phase": "generation", "commit": "b" * 40}]),
                                                       encoding="utf-8")
    s1, s2, page = _golden_files(base, env)
    r = _import(str(s1), str(s2), "--sheet", str(page))
    assert r.exit_code == 0, r.output


def test_the_command_line_lists_human_import() -> None:
    r = runner.invoke(cli.app, ["human", "--help"])
    assert r.exit_code == 0 and "import" in r.output and "practice" in r.output
    r = runner.invoke(cli.app, ["human", "import", "--help"])
    assert r.exit_code == 0 and "--dry-run" in r.output and "--sheet" in r.output
