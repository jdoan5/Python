"""The grades: both sittings' exports checked and merged, and the grader's labels scored by the judges' code.

PLAN.md, "The hand-graded check" and "The instrument check" (part 3). The
grading sheet (raglab/sheet.py) exports one `raglab-grades/1` file per
sitting. `human import` (raglab/cli4_human.py) reads both, never one alone,
because what it writes names each answer's arm:
- the dry run (PLAN.md, "Dry run") writes human/dry-run.json: the practice
  answers' first grades, both sittings' minutes, the pace and N. It names no
  arm: it is committed before each golden sitting re-grades the same answers;
- the golden sittings write human/grades.json, pushed at freeze point 4:
  every graded run-1 answer's labels by custom_id, with its question, arm and
  place in sitting 2, the key verdicts, each sitting's practice re-grade
  (PLAN.md, "Consistency") and minutes, and the SHA-256s of the draw, the
  sheet, its payload and both exports. The exports themselves are never
  committed.

An export is refused whole, every problem listed, unless it is what the
sheet's script writes for a finished sitting of this very sheet:
- its payload's SHA-256 and its sitting;
- every answer with something to grade, and its units, nuggets, guess and key
  verdict, labelled in the sheet's enums and nothing else: no free text, no
  unknown key or token; and no label at all on an answer the sheet shows by
  its status only (refused, empty, truncated or errored: the draw keeps it,
  with null labels, and judge.outcome scores it 0);
- code's values where code sets them: a heading is not a claim, a non-claim is
  n/a, a claim without citations is uncited, and a cited claim is never
  uncited;
- every answer shown, locked and done, each only after the one before it, so
  that in sitting 2 no answer appeared before the one before it was locked.
The two exports are merged only if sitting 2 was started after sitting 1 was
finished: sitting 1 is graded with no reference and no key.

Time (PLAN.md, "Time"): sitting 1 stops, at least at the floor of 8, at the
number of questions the dry run's pace says sitting 2 can finish in about an
hour. The pace is sitting 2's minutes per question: wall time from the first
answer shown to the last one done, over the questions graded. Each sitting's
hour opens with the practice re-grade (about 5 minutes), so N is
human.sitting_one_size(pace, 55).

Scoring the grades: "The same code derives SC, correct and claim support from
the grader's labels as from the judges'." `support_verdict` and
`correctness_verdict` apply judge.check_support's and check_correctness's
code rules to the labels. The grader gives no quotes, so `quotes_off` turns
the quote requirement off: a claim marked supported counts as supported, and
a contradiction counts as stated. The grader's SC is judge.outcome(answer,
*quotes_off(support_verdict(...), correctness_verdict(...))); part 3 compares
it with the judges' run-1 SC passed through the same `quotes_off`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from raglab import human, sheet
from raglab.golden import strict_json
from raglab.judge import SUPPORT_LEVELS, CorrectnessVerdict, Nugget, SupportVerdict, UnitVerdict, is_heading
from raglab.units import Answer

STAGE = Path(__file__).resolve().parents[1]
HUMAN = STAGE / "human"
GRADES = HUMAN / "grades.json"
DRY_RUN = HUMAN / "dry-run.json"
DRAW = HUMAN / "draw.json"

EXPORT_FORMAT = sheet.EXPORT_FORMAT
DRY_RUN_FORMAT = "raglab-dry-run/1"
GRADES_FORMAT = "raglab-grades-merged/1"
DRAW_FORMAT = "raglab-draw/1"
SITTING_MINUTES = 55.0  # each sitting's hour opens with the practice re-grade, about 5 minutes

EXPORT_KEYS = ("format", "payload_sha256", "sitting", "practice", "answers", "keys", "times")
TIME_KEYS = ("started", "finished", "answers")
ANSWER_TIME_KEYS = ("shown", "locked", "done")
SUPPORT_KEYS = ("units", "guess")
UNIT_KEYS = ("claim", "support")
CORRECTNESS_KEYS = ("nuggets", "contradiction", "abstention", "resolves")
GUESSES = tuple(value for value, _ in sheet.GUESSES)
DRY_RUN_KEYS = ("format", "sheet_sha256", "payload_sha256", "exports_sha256", "practice", "labels", "keys", "minutes",
                "pace_minutes_per_question", "n_sitting_one")
GRADES_KEYS = ("format", "draw_sha256", "sheet_sha256", "payload_sha256", "exports_sha256", "n_sitting_one",
               "questions", "answers", "keys", "practice", "minutes")
GRADED_KEYS = ("question", "arm", "position", "support", "correctness")

_TIME = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_SHA = re.compile(r"^[0-9a-f]{64}$")
_CUSTOM_ID = re.compile(r"^r[0-9a-f]{56}s\d{2}$")
_UNIT = re.compile(r"^U\d+$")
_SHOWN = 25  # problems listed in a refusal
_EXPORT_FIX = "Pass each sitting's export of this sheet, sitting 1's first, as the sheet saved it; never edit one"
_FILE_FIX = "Write it again with `human import`; never edit it by hand"


class GradesError(ValueError):
    """Grades that can't be imported or read as the plan says; the message says what to do instead."""


@dataclass(frozen=True)
class Drawn:
    """A run-1 answer the draw grades: its custom_id, question and arm (None for a practice answer as
    human/dry-run.json lists it, without its arm). `gradable` is False for an answer the draw keeps but that holds
    nothing to grade (refused, empty, errored or truncated): the sheet shows its status only and takes no labels,
    its labels are null, and judge.outcome scores it 0."""

    custom_id: str
    question: str
    arm: str | None
    gradable: bool = True


def _rounded(x: float) -> float:
    return round(float(x), 6)  # as evaluate._rounded rounds every result


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------------------------------- checks


def _refuse(what: str, problems: Sequence[str], fix: str) -> None:
    if problems:
        shown = "\n  ".join(problems[:_SHOWN])
        more = f"\n  … and {len(problems) - _SHOWN} more" if len(problems) > _SHOWN else ""
        raise GradesError(f"{what} has {len(problems)} problem(s), so nothing is imported. {fix}:\n  {shown}{more}")


def _exact(obj: object, keys: Iterable[str], where: str, problems: list[str]) -> bool:
    """True when obj is an object with exactly these keys; otherwise each difference is a problem."""
    if not isinstance(obj, dict):
        problems.append(f"{where}: must be an object")
        return False
    keys = list(keys)
    before = len(problems)
    problems += [f"{where}: missing {k!r}" for k in keys if k not in obj]
    problems += [f"{where}: unknown key {k!r}" for k in obj if k not in keys]
    return len(problems) == before


def _when(value: object, where: str, problems: list[str]) -> datetime | None:
    """A time as the sheet writes it: UTC, to the second."""
    if value is None:
        problems.append(f"{where}: no time: the step isn't finished. Finish the sitting on the sheet, then export it")
        return None
    if isinstance(value, str) and _TIME.fullmatch(value):
        try:
            return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    problems.append(f"{where}: must be a UTC time to the second, such as 2026-12-20T14:03:11Z")
    return None


def _one_of(value: object, allowed: Sequence[str], where: str, problems: list[str]) -> None:
    if not (isinstance(value, str) and value in allowed):
        problems.append(f"{where}: must be one of {', '.join(allowed)}")


def _boolean(value: object, where: str, problems: list[str]) -> None:
    if not isinstance(value, bool):
        problems.append(f"{where}: must be true or false")


def _unit_problem(label: Mapping, unit: Mapping) -> str | None:
    """What is wrong with one unit's sitting-1 label, against what the sheet showed (None if nothing)."""
    claim, support = label["claim"], label["support"]
    if not isinstance(claim, bool):
        return "claim must be true or false"
    if not (isinstance(support, str) and support in SUPPORT_LEVELS):
        return f"support must be one of {', '.join(SUPPORT_LEVELS)}"
    if unit["heading"]:
        return None if (claim, support) == (False, "n/a") else "a heading line, which code sets as not a claim (n/a)"
    if not claim:
        return None if support == "n/a" else f"not a claim, so code sets n/a, not {support}"
    if not unit["excerpts"]:
        return None if support == "uncited" else f"a claim with no citations, which code sets as uncited, not {support}"
    return None if support in sheet.SUPPORT_CHOICES else f"a cited claim marked {support}"


def _support_problems(labels: object, shown: Mapping, where: str, problems: list[str]) -> None:
    """Sitting 1's labels for one answer: claim and level for every unit the sheet showed, and the guess."""
    if not _exact(labels, SUPPORT_KEYS, where, problems):
        return
    _one_of(labels["guess"], GUESSES, f"{where}.guess", problems)
    units = labels["units"]
    _exact(units, [u["id"] for u in shown["units"]], f"{where}.units", problems)
    for unit in shown["units"] if isinstance(units, dict) else ():
        w = f"{where}.units.{unit['id']}"
        if unit["id"] in units and _exact(units[unit["id"]], UNIT_KEYS, w, problems):
            problem = _unit_problem(units[unit["id"]], unit)
            if problem:
                problems.append(f"{w}: {problem}")


def _correctness_problems(labels: object, question: Mapping, where: str, problems: list[str]) -> None:
    """Sitting 2's labels for one answer: every nugget of the question's key, and C's three enums."""
    if not _exact(labels, CORRECTNESS_KEYS, where, problems):
        return
    nuggets = labels["nuggets"]
    ids = [n["id"] for n in question["key"]]
    _exact(nuggets, ids, f"{where}.nuggets", problems)
    for nid in ids if isinstance(nuggets, dict) else ():
        if nid in nuggets:
            _one_of(nuggets[nid], sheet.CONVEYED, f"{where}.nuggets.{nid}", problems)
    _boolean(labels["contradiction"], f"{where}.contradiction", problems)
    _one_of(labels["abstention"], sheet.ABSTENTION, f"{where}.abstention", problems)
    _one_of(labels["resolves"], sheet.RESOLVES, f"{where}.resolves", problems)


def _steps(payload: Mapping, sitting: int) -> list[tuple[str, list[str]]]:
    """A sitting's steps in the sheet's order, (block, answer tokens shown one after another): one answer each in
    sitting 1, one question's answers in sitting 2. The practice re-grade comes first."""
    block = payload["sittings"][str(sitting)]
    if sitting == 1:
        return [(b, [tok]) for b in ("practice", "answers") for tok in block[b]]
    return [(b, list(step["answers"])) for b in ("practice", "answers") for step in block[b]]


def _gradable(payload: Mapping, tok: str) -> bool:
    """Whether the sheet asks for labels on an answer: not when it shows the answer's status only."""
    return payload["answers"][tok]["status"] == sheet.OK


def _time_problems(times: object, steps: Sequence[tuple[str, list[str]]], problems: list[str]) -> None:
    """Every answer shown, locked and done, in that order, each step only after the one before it is done, and in
    a step each answer only after the one before it is locked (PLAN.md, "Sitting 2, correctness")."""
    if not _exact(times, TIME_KEYS, "times", problems):
        return
    started = _when(times["started"], "times.started", problems)
    finished = _when(times["finished"], "times.finished", problems)
    tokens = [tok for _, step in steps for tok in step]
    answers = times["answers"]
    _exact(answers, tokens, "times.answers", problems)
    at: dict[str, tuple[datetime, ...]] = {}
    for tok in tokens if isinstance(answers, dict) else ():
        if tok in answers and _exact(answers[tok], ANSWER_TIME_KEYS, f"times.answers.{tok}", problems):
            got = [_when(answers[tok][k], f"times.answers.{tok}.{k}", problems) for k in ANSWER_TIME_KEYS]
            if None in got:
                continue
            if not got[0] <= got[1] <= got[2]:
                problems.append(f"times.answers.{tok}: shown, locked and done must come in that order")
            at[tok] = tuple(got)
    if len(at) < len(tokens):
        return  # the order is read only on complete times
    before = started
    for _, step in steps:
        if before is not None and at[step[0]][0] < before:
            problems.append(f"times.answers.{step[0]}: shown before the sitting started or the step before it was done")
        for first, then in zip(step, step[1:]):
            if at[then][0] < at[first][1]:
                problems.append(f"times.answers.{then}: shown before {first}, the answer before it, was locked")
        before = max(at[tok][2] for tok in step)
    if finished is not None and before is not None and finished < before:
        problems.append("times.finished: earlier than the last answer done")


def check_export(export: object, payload: Mapping, sitting: int) -> None:
    """Refuse, listing every problem, an export that isn't what the sheet's script writes for a finished sitting
    `sitting` (1 or 2) of the sheet `payload` builds: the module's docstring lists what that means."""
    where = f"sitting {sitting}'s export"
    problems: list[str] = []
    if not _exact(export, EXPORT_KEYS, "top level", problems):
        _refuse(where, problems, _EXPORT_FIX)
    if export["format"] != EXPORT_FORMAT:
        problems.append(f"format: not {EXPORT_FORMAT}: this isn't a grading sheet's export")
    elif export["payload_sha256"] != sheet.payload_sha256(payload):
        problems.append("payload_sha256: the export was made on another grading sheet than this one")
    elif not (type(export["sitting"]) is int and export["sitting"] == sitting):
        problems.append(f"sitting: this is sitting {export['sitting']!r}'s export, not sitting {sitting}'s")
    _refuse(where, problems, _EXPORT_FIX)  # nothing more is worth reading in another sheet's or sitting's export
    steps = _steps(payload, sitting)
    for block in ("practice", "answers"):
        shown_only = {tok for b, step in steps if b == block for tok in step if not _gradable(payload, tok)}
        tokens = [tok for b, step in steps if b == block for tok in step if tok not in shown_only]
        got = export[block]
        if isinstance(got, dict):
            problems += [f"{block}.{tok}: the sheet shows it by its status ({payload['answers'][tok]['status']}) "
                         "only, with nothing to grade, so it takes no labels" for tok in got if tok in shown_only]
            got = {tok: labels for tok, labels in got.items() if tok not in shown_only}
        _exact(got, tokens, block, problems)
        for tok in tokens if isinstance(got, dict) else ():
            if tok not in got:
                continue
            shown = payload["answers"][tok]
            if sitting == 1:
                _support_problems(got[tok], shown, f"{block}.{tok}", problems)
            else:
                _correctness_problems(got[tok], payload["questions"][shown["question"]], f"{block}.{tok}", problems)
    asked = [step["question"] for step in payload["sittings"]["2"]["answers"]] if sitting == 2 else []
    keys = export["keys"]
    _exact(keys, asked, "keys", problems)
    for q in asked if isinstance(keys, dict) else ():
        if q in keys and _exact(keys[q], ("right",), f"keys.{q}", problems):
            _boolean(keys[q]["right"], f"keys.{q}.right", problems)
    _time_problems(export["times"], steps, problems)
    _refuse(where, problems, _EXPORT_FIX)


def read_export(path: Path) -> tuple[dict, str]:
    """An export as the browser saved it, and the SHA-256 of its bytes (what the merged files record)."""
    data, parsed = _read_json(path, "the sitting's export from the sheet")
    if not isinstance(parsed, dict):
        raise GradesError(f"{path.name} isn't a grading sheet's export: export the sitting again from the sheet")
    return parsed, _sha256(data)


# ---------------------------------------------------------------------------------------------------- time


def _at(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def _span(export: Mapping, tokens: Iterable[str]) -> float:
    """Wall-time minutes from the first of these answers shown to the last done, breaks included."""
    times = [export["times"]["answers"][tok] for tok in tokens]
    if not times:
        raise GradesError("the export holds no graded answer, so it gives no time")
    first = min(_at(t["shown"]) for t in times)
    last = max(_at(t["done"]) for t in times)
    return (last - first).total_seconds() / 60


def minutes(export: Mapping) -> float:
    """A checked export's sitting length in minutes: from the first answer shown to the last done."""
    return _rounded(_span(export, export["times"]["answers"]))


def pace(export: Mapping) -> float:
    """Minutes per question in a checked sitting-2 export (PLAN.md, "Time"): from the first answer shown to the last
    done over the questions graded, divided by how many there were (one key verdict each). A golden sheet's practice
    re-grade (every answer of it labelled) is left out; the dry run's sheet is all questions graded."""
    if not (type(export.get("sitting")) is int and export["sitting"] == 2):
        raise GradesError("the pace is sitting 2's: pass sitting 2's export")
    questions = len(export["keys"])
    drawn = [tok for tok in export["times"]["answers"] if tok not in export["practice"]]
    span = _span(export, drawn) if questions else 0.0
    if span <= 0:
        raise GradesError("sitting 2's export gives no time per question (no question graded, or no time passed): "
                          "time the sitting again on the sheet")
    return _rounded(span / questions)


def sitting_one_size(pace_minutes: float) -> int:
    """N, the number of questions sitting 1 grades: what sitting 2's hour, less its practice re-grade, fits at the
    dry run's pace, at least 8 and at most 12 (human.sitting_one_size)."""
    return human.sitting_one_size(pace_minutes, SITTING_MINUTES)


# ---------------------------------------------------------------------------------------------------- scoring


def support_verdict(labels: Mapping | None, answer: Answer) -> SupportVerdict | None:
    """The grader's sitting-1 labels as F's verdict, by check_support's code rules: a heading is never a claim, a
    non-claim is n/a, a claim without citations is uncited, and a cited claim can't be uncited or n/a. The grader
    gives no quotes, so quotes_held = quotes_failed = 0 until `quotes_off`. None for null labels (an answer with
    nothing to grade), which judge.outcome scores 0."""
    if labels is None:
        return None
    units = labels["units"]
    expected = [u.id for u in answer.units]
    if sorted(units) != sorted(expected):
        raise GradesError(f"the labels name units {sorted(units)}, but the answer has {expected}: they were made for "
                          "another answer")
    verdicts, warnings = [], []
    for unit in answer.units:
        claim, support = bool(units[unit.id]["claim"]), units[unit.id]["support"]
        if support not in SUPPORT_LEVELS:
            raise GradesError(f"{unit.id}: unknown support level {support!r}")
        if claim and is_heading(unit.text):
            warnings.append(f"{unit.id}: a heading line marked a claim; headings are framing")
            claim = False
        if not claim:
            support = "n/a"
        elif not unit.citations:
            if support != "uncited":
                warnings.append(f"{unit.id}: marked {support} but has no citations; counted as uncited")
            support = "uncited"
        elif support in ("uncited", "n/a"):
            raise GradesError(f"{unit.id}: a cited claim marked {support}")
        verdicts.append(UnitVerdict(unit.id, claim, support, 0, 0, ""))
    return SupportVerdict(tuple(verdicts), tuple(warnings))


def correctness_verdict(labels: Mapping | None, key: Sequence[Nugget]) -> CorrectnessVerdict | None:
    """The grader's sitting-2 labels as C's verdict, by check_correctness's checks. The grader's contradiction is
    taken as given, with no quote to check: contradiction = contradiction_claimed. None for null labels."""
    if labels is None:
        return None
    nuggets = labels["nuggets"]
    expected = [n.id for n in key]
    if sorted(nuggets) != sorted(expected):
        raise GradesError(f"the labels name nuggets {sorted(nuggets)}, but the key has {expected}: they were made for "
                          "another question")
    for nid in expected:
        if nuggets[nid] not in sheet.CONVEYED:
            raise GradesError(f"{nid}: unknown value {nuggets[nid]!r}")
    if labels["abstention"] not in sheet.ABSTENTION:
        raise GradesError(f"unknown abstention {labels['abstention']!r}")
    if labels["resolves"] not in sheet.RESOLVES:
        raise GradesError(f"unknown resolves {labels['resolves']!r}")
    if not isinstance(labels["contradiction"], bool):
        raise GradesError("contradiction must be true or false")
    stated = labels["contradiction"]
    return CorrectnessVerdict({nid: nuggets[nid] for nid in expected}, tuple(n.id for n in key if n.essential), stated,
                              stated, labels["abstention"], labels["resolves"], ())


def quotes_off(support: SupportVerdict | None, correctness: CorrectnessVerdict | None
               ) -> tuple[SupportVerdict | None, CorrectnessVerdict | None]:
    """Both verdicts with the quote requirement off (PLAN.md, "The instrument check", part 3: "as the grader gives
    no quotes"): a claim marked supported holds at least one quote, and C's contradiction is the one stated, whether
    or not its quote holds. Applied alike to the grader's verdicts and to the judges' run-1 verdicts; None passes
    through (unjudged, or nothing to grade)."""
    if support is not None:
        support = replace(support, units=tuple(
            replace(u, quotes_held=max(1, u.quotes_held)) if u.claim and u.support == "supported" else u
            for u in support.units))
    if correctness is not None:
        correctness = replace(correctness, contradiction=correctness.contradiction_claimed)
    return support, correctness


# ---------------------------------------------------------------------------------------------------- merging


def _tokens(rows: Iterable[Drawn]) -> dict[str, Drawn]:
    """Rows by their sheet token; a custom_id listed twice is refused."""
    out: dict[str, Drawn] = {}
    for row in rows:
        tok = sheet.token(row.custom_id)
        if tok in out:
            raise GradesError(f"{row.custom_id} is listed twice (or shares its sheet token with "
                              f"{out[tok].custom_id}): each answer is graded once")
        out[tok] = row
    return out


def _block_tokens(payload: Mapping, sitting: int, block: str) -> set[str]:
    return {tok for b, step in _steps(payload, sitting) if b == block for tok in step}


def _on_sheet(payload: Mapping, block: str, rows: Mapping[str, Drawn], what: str) -> None:
    """Both sittings' `block` show exactly these rows' answers, each under its own question, and ask for labels on
    exactly the rows with something to grade: the sheet shows the others by their status only."""
    if not _block_tokens(payload, 1, block) == _block_tokens(payload, 2, block) == set(rows):
        raise GradesError(f"the sheet's {block} aren't {what}: it was built from other answers")
    for tok, row in rows.items():
        if payload["answers"][tok]["question"] != sheet.question_token(row.question):
            raise GradesError(f"{row.custom_id} is on the sheet under another question than {row.question}")
        if _gradable(payload, tok) != row.gradable:
            shown = (f"by its status ({payload['answers'][tok]['status']}) only" if row.gradable
                     else "for labels")
            held = "an answer to grade" if row.gradable else "nothing to grade (refused, empty, truncated or errored)"
            raise GradesError(f"the sheet shows {row.custom_id} {shown}, but its run-1 answer holds {held}: the "
                              "sheet was built from other answers")


def _in_order(e1: Mapping, e2: Mapping) -> None:
    """Sitting 2, which shows the key and the reference, started only once sitting 1 was finished (both exports
    checked): sitting 1 is graded with neither (PLAN.md, "Sitting 1, support"), and the pace times sitting 2 alone."""
    finished, started = e1["times"]["finished"], e2["times"]["started"]
    if _at(started) < _at(finished):
        raise GradesError(f"sitting 2 was started at {started}, before sitting 1 was finished at {finished}: sitting 1 "
                          "is graded with no reference and no key (PLAN.md, \"Sitting 1, support\"), and the pace "
                          "times sitting 2 alone. Grade sitting 1 to its end before opening sitting 2 (the sheet opens "
                          "it only then): a dry run is graded again; for the golden sittings it is a deviation, logged "
                          "in the README first")


def _exports_sha256(exports_sha256: Mapping[str, str]) -> dict[str, str]:
    if set(exports_sha256) != {"1", "2"} or not all(_SHA.fullmatch(s) for s in exports_sha256.values()):
        raise GradesError("both sittings' exports are hashed, under \"1\" and \"2\"")
    return {"1": exports_sha256["1"], "2": exports_sha256["2"]}


def merge_dry_run(e1: Mapping, e2: Mapping, payload: Mapping, rows: Sequence[Drawn], *, sheet_sha256: str,
                  exports_sha256: Mapping[str, str]) -> dict:
    """human/dry-run.json (PLAN.md, "Dry run"): the practice answers in grading order with their questions, both
    forms' labels by custom_id, the key verdicts, each sitting's minutes, the pace and N. `rows` are the practice
    draw's answers; the payload is the practice sheet built from them. No arm is written: the grader commits the
    file, and each golden sitting re-grades these answers, guess included, without seeing the first grades."""
    if payload.get("kind") != "practice":
        raise GradesError("the dry run is graded on the practice sheet (`human practice`), not on a golden one")
    check_export(e1, payload, 1)
    check_export(e2, payload, 2)
    _in_order(e1, e2)
    if not rows or not all(r.gradable for r in rows):
        raise GradesError("the practice answers are the draw's gradable run-1 answers: the draw leaves out the rest")
    by_token = _tokens(rows)
    _on_sheet(payload, "answers", by_token, "the practice answers")
    _on_sheet(payload, "practice", {}, "empty, as on every practice sheet")
    p = pace(e2)
    return {
        "format": DRY_RUN_FORMAT,
        "sheet_sha256": sheet_sha256,
        "payload_sha256": sheet.payload_sha256(payload),
        "exports_sha256": _exports_sha256(exports_sha256),
        # Sorted by custom_id: the draw lists each question's arms in a fixed order, which would name them.
        "practice": [{"custom_id": r.custom_id, "question": r.question}
                     for r in sorted(rows, key=lambda r: r.custom_id)],
        "labels": {r.custom_id: {"support": e1["answers"][tok], "correctness": e2["answers"][tok]}
                   for tok, r in by_token.items()},
        "keys": {r.question: e2["keys"][sheet.question_token(r.question)] for r in rows},
        "minutes": {"1": minutes(e1), "2": minutes(e2)},
        "pace_minutes_per_question": p,
        "n_sitting_one": sitting_one_size(p),
    }


def _drawn_questions(draw: Mapping, dry_run: Mapping, payload: Mapping, sheet_sha256: str) -> list[str]:
    """The questions graded, the first N of the draw, after checking the draw names this sheet and the dry run's N."""
    if payload.get("kind") != "golden":
        raise GradesError("the golden grades are graded on the golden sheet (`human draw`), not on the practice one")
    if draw["payload_sha256"] != sheet.payload_sha256(payload) or draw["sheet_sha256"] != sheet_sha256:
        raise GradesError("human/draw.json records another sheet: grade on the sheet `human draw` wrote, whose SHA-256 "
                          "freeze point 3 holds")
    n = draw["n_sitting_one"]
    if n != dry_run["n_sitting_one"]:
        raise GradesError(f"human/draw.json grades {n} questions, but the dry run's pace gives "
                          f"{dry_run['n_sitting_one']}: the draw takes N from human/dry-run.json")
    questions = list(draw["order"][:n])
    shown = [step["question"] for step in payload["sittings"]["2"]["answers"]]
    if payload["n_questions"] != n or shown != [sheet.question_token(q) for q in questions]:
        raise GradesError("the sheet's questions aren't the first N of the draw's order: grade on the sheet "
                          "`human draw` wrote")
    return questions


def merge_grades(e1: Mapping, e2: Mapping, payload: Mapping, rows: Sequence[Drawn], *, draw: Mapping,
                 dry_run: Mapping, draw_sha256: str, sheet_sha256: str, exports_sha256: Mapping[str, str]) -> dict:
    """human/grades.json (PLAN.md, "The hand-graded check"): every run-1 answer the draw grades among its first N
    questions, by custom_id, with its question, arm, place among its question's graded answers in sitting 2 and
    both sittings' labels (null, with no place, for an answer the sheet showed by its status only); the key
    verdicts; each sitting's practice re-grade by custom_id; the minutes. `rows` are those answers, made again
    from the draw's inputs, never read off the sheet, which must show exactly them; `draw` and `dry_run` are
    human/draw.json and human/dry-run.json as loaded."""
    questions = _drawn_questions(draw, dry_run, payload, sheet_sha256)
    check_export(e1, payload, 1)
    check_export(e2, payload, 2)
    _in_order(e1, e2)
    drawn = _tokens(rows)  # no answer twice, gradable or not
    for q in questions:
        arms = [r.arm for r in rows if r.question == q]
        if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(sheet.ARMS):
            raise GradesError(f"{q}: the draw grades {arms}; it grades each of {', '.join(sheet.ARMS)} at most once, "
                              "and at least one")
    if {r.question for r in rows} - set(questions):
        raise GradesError("an answer to a question outside the draw's first N was passed: only those are graded")
    _on_sheet(payload, "answers", drawn, "the drawn answers")
    practice = _tokens(Drawn(p["custom_id"], p["question"], None) for p in dry_run["practice"])
    _on_sheet(payload, "practice", practice, "the dry run's practice answers")
    position = {tok: i for step in payload["sittings"]["2"]["answers"]
                for i, tok in enumerate([t for t in step["answers"] if _gradable(payload, t)], 1)}
    answers = {}
    for tok, r in drawn.items():
        graded = r.gradable
        answers[r.custom_id] = {"question": r.question, "arm": r.arm, "position": position[tok] if graded else None,
                                "support": e1["answers"][tok] if graded else None,
                                "correctness": e2["answers"][tok] if graded else None}
    return {
        "format": GRADES_FORMAT,
        "draw_sha256": draw_sha256,
        "sheet_sha256": sheet_sha256,
        "payload_sha256": sheet.payload_sha256(payload),
        "exports_sha256": _exports_sha256(exports_sha256),
        "n_sitting_one": len(questions),
        "questions": questions,
        "answers": answers,
        "keys": {q: e2["keys"][sheet.question_token(q)] for q in questions},
        "practice": {"1": {r.custom_id: {"support": e1["practice"][tok]} for tok, r in practice.items()},
                     "2": {r.custom_id: {"correctness": e2["practice"][tok]} for tok, r in practice.items()}},
        "minutes": {"1": minutes(e1), "2": minutes(e2)},
    }


def p_form(obj: object) -> bytes:
    """A committed JSON file's bytes: indent 1, sorted keys, UTF-8 as is, no NaN, a final newline."""
    return (json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def write_bytes(path: Path, data: bytes) -> None:
    """Write through <name>.tmp and os.replace, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------- reading


def _read_json(path: Path, what: str) -> tuple[bytes, object]:
    if not path.is_file():
        raise GradesError(f"{path} doesn't exist: it should hold {what}")
    data = path.read_bytes()
    try:
        return data, strict_json(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as e:  # bad JSON and a repeated key are ValueErrors
        raise GradesError(f"{path.name} isn't JSON with unique keys ({e}): it should hold {what}") from e


def _sha_problem(value: object, where: str, problems: list[str]) -> None:
    if not (isinstance(value, str) and _SHA.fullmatch(value)):
        problems.append(f"{where}: must be a SHA-256 (64 lowercase hex digits)")


def _minutes_problems(value: object, where: str, problems: list[str]) -> None:
    if _exact(value, ("1", "2"), where, problems):
        for n in ("1", "2"):
            x = value[n]
            if not (isinstance(x, (int, float)) and not isinstance(x, bool) and x >= 0 and round(x, 6) == x):
                problems.append(f"{where}.{n}: must be minutes, 0 or more, rounded to 6 places")


def _support_shape(labels: object, where: str, problems: list[str]) -> None:
    """Sitting-1 labels read without the sheet: units by id, each claim and level, and the guess. An answer with no
    unit (a reply with no letter or digit) has none to label, and judge.outcome scores it 0: it holds no claim."""
    if not _exact(labels, SUPPORT_KEYS, where, problems):
        return
    _one_of(labels["guess"], GUESSES, f"{where}.guess", problems)
    units = labels["units"]
    if not (isinstance(units, dict) and all(_UNIT.fullmatch(u) for u in units)):
        problems.append(f"{where}.units: must map unit ids (U1, ...) to labels")
        return
    for uid, label in units.items():
        if _exact(label, UNIT_KEYS, f"{where}.units.{uid}", problems):
            _boolean(label["claim"], f"{where}.units.{uid}.claim", problems)
            _one_of(label["support"], SUPPORT_LEVELS, f"{where}.units.{uid}.support", problems)


def _correctness_shape(labels: object, where: str, problems: list[str]) -> None:
    """Sitting-2 labels read without the sheet: nuggets by id, and C's three enums."""
    if not _exact(labels, CORRECTNESS_KEYS, where, problems):
        return
    nuggets = labels["nuggets"]
    if not (isinstance(nuggets, dict) and nuggets and all(re.fullmatch(r"N\d+", n) for n in nuggets)):
        problems.append(f"{where}.nuggets: must map nugget ids (N1, ...) to yes, partly or no")
    else:
        for nid, value in nuggets.items():
            _one_of(value, sheet.CONVEYED, f"{where}.nuggets.{nid}", problems)
    _boolean(labels["contradiction"], f"{where}.contradiction", problems)
    _one_of(labels["abstention"], sheet.ABSTENTION, f"{where}.abstention", problems)
    _one_of(labels["resolves"], sheet.RESOLVES, f"{where}.resolves", problems)


def _key_verdicts(keys: object, questions: Sequence[str], problems: list[str]) -> None:
    _exact(keys, questions, "keys", problems)
    for q in questions if isinstance(keys, dict) else ():
        if q in keys and _exact(keys[q], ("right",), f"keys.{q}", problems):
            _boolean(keys[q]["right"], f"keys.{q}.right", problems)


def _practice_rows(practice: object, problems: list[str]) -> list[str]:
    """The dry run's practice list: distinct custom_ids, each with its question and no arm."""
    if not isinstance(practice, list) or not practice:
        problems.append("practice: must list the practice answers")
        return []
    cids = []
    for i, row in enumerate(practice):
        if _exact(row, ("custom_id", "question"), f"practice[{i}]", problems):
            if not (isinstance(row["custom_id"], str) and _CUSTOM_ID.fullmatch(row["custom_id"])):
                problems.append(f"practice[{i}].custom_id: must be a custom_id")
            if not (isinstance(row["question"], str) and row["question"]):
                problems.append(f"practice[{i}].question: must be a question id")
            cids.append(row["custom_id"])
    if len(set(map(str, cids))) != len(cids):
        problems.append("practice: an answer is listed twice")
    return [c for c in cids if isinstance(c, str)]


def load_dry_run(path: Path = DRY_RUN) -> dict:
    """human/dry-run.json, refused whole unless it is in its format: what `human draw` takes N and the practice
    answers from, and what the practice re-grades are compared with."""
    _, data = _read_json(path, "the dry run's grades (`human import --dry-run`)")
    problems: list[str] = []
    if not _exact(data, DRY_RUN_KEYS, "top level", problems):
        _refuse(path.name, problems, _FILE_FIX)
    if data["format"] != DRY_RUN_FORMAT:
        problems.append(f"format: must be {DRY_RUN_FORMAT}")
    for field in ("sheet_sha256", "payload_sha256"):
        _sha_problem(data[field], field, problems)
    if _exact(data["exports_sha256"], ("1", "2"), "exports_sha256", problems):
        for n in ("1", "2"):
            _sha_problem(data["exports_sha256"][n], f"exports_sha256.{n}", problems)
    cids = _practice_rows(data["practice"], problems)
    labels = data["labels"]
    if _exact(labels, cids, "labels", problems):
        for cid in cids:
            if _exact(labels[cid], ("support", "correctness"), f"labels.{cid}", problems):
                _support_shape(labels[cid]["support"], f"labels.{cid}.support", problems)
                _correctness_shape(labels[cid]["correctness"], f"labels.{cid}.correctness", problems)
    rows = data["practice"] if isinstance(data["practice"], list) else []
    questions = list(dict.fromkeys(r["question"] for r in rows
                                   if isinstance(r, dict) and isinstance(r.get("question"), str)))
    _key_verdicts(data["keys"], questions, problems)
    _minutes_problems(data["minutes"], "minutes", problems)
    p, n = data["pace_minutes_per_question"], data["n_sitting_one"]
    if not (isinstance(p, (int, float)) and not isinstance(p, bool) and p > 0 and round(p, 6) == p):
        problems.append("pace_minutes_per_question: must be minutes above 0, rounded to 6 places")
    elif type(n) is not int or n != sitting_one_size(p):
        problems.append(f"n_sitting_one: must be {sitting_one_size(p)}, what the pace gives")
    _refuse(path.name, problems, _FILE_FIX)
    return data


def read_draw(path: Path = DRAW) -> tuple[dict, str]:
    """human/draw.json (freeze point 3) and its SHA-256: the questions in grading order, N, and the sheet's and its
    payload's SHA-256s. Only what the import reads is checked; `human draw` writes the file."""
    raw, data = _read_json(path, "the hand-grading draw (`human draw`, freeze point 3)")
    problems: list[str] = []
    if not isinstance(data, dict):
        _refuse(path.name, ["the top level must be an object"], "Run `human draw` again")
    for field in ("format", "order", "n_sitting_one", "sheet_sha256", "payload_sha256"):
        if field not in data:
            problems.append(f"top level: missing {field!r}")
    _refuse(path.name, problems, "Run `human draw` again")
    if data["format"] != DRAW_FORMAT:
        problems.append(f"format: must be {DRAW_FORMAT}")
    order, n = data["order"], data["n_sitting_one"]
    distinct = isinstance(order, list) and all(isinstance(q, str) for q in order) and len(set(order)) == len(order)
    if not (distinct and order):
        problems.append("order: must list distinct question ids")
    elif not (type(n) is int and 1 <= n <= len(order)):
        problems.append("n_sitting_one: must be a whole number from 1 to the number of questions drawn")
    for field in ("sheet_sha256", "payload_sha256"):
        _sha_problem(data[field], field, problems)
    _refuse(path.name, problems, "Run `human draw` again")
    return data, _sha256(raw)


def load(path: Path = GRADES) -> dict:
    """human/grades.json, refused whole unless it is in its format. Labels keep the sheet's enums; scoring reads
    them through `support_verdict`, `correctness_verdict` and `quotes_off`."""
    _, data = _read_json(path, "the grades (`human import`)")
    problems: list[str] = []
    if not _exact(data, GRADES_KEYS, "top level", problems):
        _refuse(path.name, problems, _FILE_FIX)
    if data["format"] != GRADES_FORMAT:
        problems.append(f"format: must be {GRADES_FORMAT}")
    for field in ("draw_sha256", "sheet_sha256", "payload_sha256"):
        _sha_problem(data[field], field, problems)
    if _exact(data["exports_sha256"], ("1", "2"), "exports_sha256", problems):
        for n in ("1", "2"):
            _sha_problem(data["exports_sha256"][n], f"exports_sha256.{n}", problems)
    questions = data["questions"]
    if not (isinstance(questions, list) and questions and all(isinstance(q, str) for q in questions)
            and len(set(questions)) == len(questions)):
        problems.append("questions: must list distinct question ids")
        questions = []
    if type(data["n_sitting_one"]) is not int or data["n_sitting_one"] != len(questions):
        problems.append("n_sitting_one: must be the number of questions graded")
    _graded_problems(data["answers"], questions, problems)
    _key_verdicts(data["keys"], questions, problems)
    _regrade_problems(data["practice"], problems)
    _minutes_problems(data["minutes"], "minutes", problems)
    _refuse(path.name, problems, _FILE_FIX)
    return data


def _regrade_problems(practice: object, problems: list[str]) -> None:
    """grades.json's practice re-grades: the same practice answers in both sittings, by custom_id."""
    if not _exact(practice, ("1", "2"), "practice", problems):
        return
    one, two = practice["1"], practice["2"]
    if not (isinstance(one, dict) and isinstance(two, dict) and one and set(one) == set(two)
            and all(_CUSTOM_ID.fullmatch(cid) for cid in one)):
        problems.append("practice: must hold the same practice answers, by custom_id, in both sittings")
        return
    for n, name, shape in (("1", "support", _support_shape), ("2", "correctness", _correctness_shape)):
        for cid, labels in practice[n].items():
            if _exact(labels, (name,), f"practice.{n}.{cid}", problems):
                shape(labels[name], f"practice.{n}.{cid}.{name}", problems)


def _graded_problems(answers: object, questions: Sequence[str], problems: list[str]) -> None:
    """grades.json's answers: each with its question, arm and place, and labels from both sittings or neither."""
    if not isinstance(answers, dict) or not answers:
        problems.append("answers: must map the graded answers' custom_ids to their grades")
        return
    seen: set[tuple[str, str]] = set()
    for cid, entry in answers.items():
        where = f"answers.{cid}"
        if not _CUSTOM_ID.fullmatch(cid):
            problems.append(f"{where}: not a custom_id")
        if not _exact(entry, GRADED_KEYS, where, problems):
            continue
        if not (isinstance(entry["question"], str) and entry["question"] in questions):
            problems.append(f"{where}.question: not one of the questions graded")
        elif isinstance(entry["arm"], str):
            if (entry["question"], entry["arm"]) in seen:
                problems.append(f"{where}: {entry['question']}'s {entry['arm']} answer is graded twice")
            seen.add((entry["question"], entry["arm"]))
        _one_of(entry["arm"], sheet.ARMS, f"{where}.arm", problems)
        if entry["support"] is None and entry["correctness"] is None:
            if entry["position"] is not None:
                problems.append(f"{where}.position: an answer with nothing to grade has no place in sitting 2")
            continue
        if not (type(entry["position"]) is int and entry["position"] >= 1):
            problems.append(f"{where}.position: must be its place in sitting 2, 1 or more")
        _support_shape(entry["support"], f"{where}.support", problems)
        _correctness_shape(entry["correctness"], f"{where}.correctness", problems)
    graded = {question for question, _arm in seen}
    problems += [f"answers: nothing graded for {q}" for q in questions if q not in graded]


def graded_answers(grades: Mapping) -> list[str]:
    """The answers the grader actually graded, sorted: what the judges re-judge for self-agreement (PLAN.md, "Checks
    on the judges"). An answer with nothing to grade (null labels) isn't one."""
    return sorted(cid for cid, entry in grades["answers"].items() if entry["support"] is not None)
