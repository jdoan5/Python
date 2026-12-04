"""The grading sheet: one self-contained HTML file the developer grades in (PLAN.md, "The hand-graded check").

The sheet shows answers and the excerpts they cite, which quote the FastAPI
docs, so it is written outside the project and never committed: only the
SHA-256s of its payload and of the file go into the repository
(human/dry-run.json, then human/draw.json at freeze point 3). It is built
deterministically, so the same answers give the same bytes, and it runs
offline: its content security policy blocks every request, and its one script
and one style block are pinned by hash. It autosaves to the browser and
exports JSON.

What the grader sees:
- sitting 1, support: the question, the whole answer as plain text, then each
  unit with its own excerpts, as F sees them (judge.render_support). No
  reference, no key, no titles. The grader marks claim or not and the support
  level on F's scale; code fixes a heading as not a claim, an uncited claim as
  uncited and a non-claim as n/a. Each answer ends with "which pipeline do you
  think produced this?": hhr, baseline or can't tell (the blinding index needs
  the don't-know option);
- sitting 2, correctness: the question, the key and the reference stay on
  screen, as C sees them (judge.render_correctness), and the answers come one
  at a time as plain text, without citations. Each nugget yes, partly or no;
  contradiction; abstention; whether the answer resolves the question. An
  answer's labels lock before the next appears; once every answer of a
  question is locked comes "is this key right?";
- a drawn run-1 answer with nothing to grade (refused, empty, truncated, or a
  request that errored and has no answer) keeps its place in both sittings
  but shows only its status, and the grader just goes on: it takes no labels,
  so human/grades.json holds null labels for it and judge.outcome scores it 0.
  The draw leaves out only a code-flagged abstention (PLAN.md, "The draw").
The rubrics are F's and C's prompts word for word, less what only a judge
returns: quotes, reasons and the structured output.

Blinding: the payload holds no arm, custom_id, condition, model or verdict.
Answers and questions are opaque tokens (`token`, `question_token`), shown as
"Answer 1", "Answer 2"; the arm words appear only as the guess's options, the
same for every answer. The order never depends on the arm:
- sitting 1: every answer by sha256("sitting1:" + custom_id);
- sitting 2: questions in the draw's order; within a question, its answers by
  custom_id, reversed when sha256("sitting2:" + question id) is odd.
A golden sheet opens each sitting with the practice answers' re-grade, then
the first N questions of the draw, N baked in; a practice sheet (the dry run)
holds only the practice answers, graded through both full forms. Sitting 2
opens only once sitting 1 is finished: sitting 1 never sees a key or a
reference, and the importer refuses a sitting 2 started earlier.

The page exports `raglab-grades/1`, which the importer (raglab/grades.py) reads:
  {"format": "raglab-grades/1", "payload_sha256": ..., "sitting": 1 | 2,
   "practice": {token: labels}, "answers": {token: labels},
   "keys": {question token: {"right": bool}},          (sitting 2; {} in sitting 1)
   "times": {"started": t, "finished": t, "answers": {token: {"shown": t, "locked": t, "done": t}}}}
- labels for every answer shown with something to grade, none for one shown
  by its status; times for every answer;
- sitting-1 labels: {"units": {"U1": {"claim": bool, "support": level}}, "guess": arm | "cant-tell"};
- sitting-2 labels: {"nuggets": {"N1": "yes" | "partly" | "no"}, "contradiction": bool,
  "abstention": "none" | "partial" | "full", "resolves": "yes" | "partly" | "no"};
- times are UTC to the second ("2026-12-20T14:03:11Z"), null until reached: an
  answer is shown when it first appears and locked when its labels lock (or,
  shown by its status, when the grader goes on); it is done when the grader
  moves past it, which in sitting 2 is when its question's last step (the key
  verdict, outside the practice re-grade) is given.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from raglab.blocks import WindowDoc
from raglab.human import Candidate, draw
from raglab.judge import SUPPORT_LEVELS, Nugget, ReferenceSection, excerpts, is_heading
from raglab.store import canonical
from raglab.units import Answer

STAGE = Path(__file__).resolve().parents[1]
PROJECT = STAGE.parent
PROMPTS = STAGE / "prompts"
TEMPLATE = Path(__file__).with_name("sheet.html")

FORMAT = "raglab-sheet/1"
EXPORT_FORMAT = "raglab-grades/1"
KINDS = ("practice", "golden")
ARMS = ("hhr-4.8k-med", "base-4.8k-med")  # link 1's arms: the grader grades each one's run 1 (sample 0)
PRACTICE_QUESTIONS = 2                     # the dry run's 4 practice answers: 2 questions x 2 arms (PLAN.md, "Dry run")
OK = "ok"          # an answer with something to grade (units.Answer.status)
ERRORED = "error"  # the status of a request that errored and has no answer: the generation seal's "errored" lines

# What the grader picks. Code sets "uncited" and "n/a" (judge.check_support's rules); C's enums are the schema's.
SUPPORT_CHOICES = tuple(s for s in SUPPORT_LEVELS if s not in ("uncited", "n/a"))
GUESSES = ((ARMS[0], "hhr"), (ARMS[1], "baseline"), ("cant-tell", "can't tell"))
CONVEYED = ("yes", "partly", "no")
ABSTENTION = ("none", "partial", "full")
RESOLVES = ("yes", "partly", "no")

RUBRICS = {"F": "judge-F-v1.md", "C": "judge-C-v1.md"}
# The parts of each rubric only a judge acts on: its quotes, its reason and the structured output. Each prefix must
# start exactly one line of its prompt; a contradiction keeps its first sentence, the rest is about quotes.
_CUT = {"F": ("- quotes:", "- reason:", "Judge every unit"),
        "C": ("  With it, the answer's words", "- reason:", "Judge every nugget")}
_FIRST_SENTENCE = {"F": (), "C": ("- contradiction:",)}
_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")
_PAYLOAD_BLOCK = re.compile(r'<script type="application/json" id="payload">(.*?)</script>', re.S)


class SheetError(ValueError):
    """A sheet that can't be built or written as the plan says; the message says what to do instead."""


# ---------------------------------------------------------------------------------------------------- tokens and order


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def token(custom_id: str) -> str:
    """An answer's id on the sheet and in its exports: neither its arm nor its custom_id can be read from it."""
    return "A" + _sha(f"sheet:{custom_id}")[:10]


def question_token(question: str) -> str:
    return "Q" + _sha(f"sheet:{question}")[:10]


def sitting_one_order(custom_ids: Iterable[str]) -> list[str]:
    """Sitting 1 shows answers in sha256 order of "sitting1:" + custom_id, so a question's two answers rarely sit
    side by side."""
    return sorted(custom_ids, key=lambda cid: _sha(f"sitting1:{cid}"))


def sitting_two_order(question: str, custom_ids: Iterable[str]) -> list[str]:
    """Sitting 2 shows a question's answers one at a time: by custom_id, reversed when sha256 of "sitting2:" +
    question id is odd. Neither rule reads the arm."""
    ordered = sorted(custom_ids)
    return ordered[::-1] if int(_sha(f"sitting2:{question}"), 16) % 2 else ordered


# ---------------------------------------------------------------------------------------------------- what is shown


@dataclass(frozen=True)
class SheetQuestion:
    """A question as the sheet shows it, with the answers drawn on it: custom_id -> (answer, its documents). The
    answer is None for a request that errored, which has no answer."""

    id: str
    text: str
    key: tuple[Nugget, ...]
    reference: tuple[ReferenceSection, ...]
    answers: Mapping[str, tuple[Answer | None, tuple[WindowDoc, ...]]]


def sheet_question(question, graded, stored: Mapping, custom_ids: Iterable[str]) -> SheetQuestion:
    """A SheetQuestion from the judges' world: an AskedQuestion, its judgeplan.Graded and the drawn answers' stored
    replies (judgeplan.Stored, of which only the answer and its documents are kept). A drawn request with no stored
    answer errored: the sheet shows its status only."""
    if graded.key is None or graded.reference is None:
        raise SheetError(f"{question.id} has no key or reference, so sitting 2 can't grade it: draw keyed questions "
                         "only")
    return SheetQuestion(question.id, question.text, tuple(graded.key), tuple(graded.reference),
                         {cid: (stored[cid].answer, tuple(stored[cid].docs)) if cid in stored else (None, ())
                          for cid in custom_ids})


def status_of(answer: Answer | None) -> str:
    """An answer's status as the sheet shows it: units.Answer.status, or "error" for a request with no answer."""
    return ERRORED if answer is None else answer.status


def rubric_text(judge: str, prompts: Path = PROMPTS) -> str:
    """F's or C's rubric word for word, less the parts only a judge returns (quotes, reason, structured output)."""
    name = RUBRICS[judge]
    lines = (prompts / name).read_text(encoding="utf-8").splitlines()
    for prefix in _CUT[judge] + _FIRST_SENTENCE[judge]:
        found = sum(line.startswith(prefix) for line in lines)
        if found != 1:
            raise SheetError(f"prompts/{name}: {found} lines start {prefix!r}, not 1. The rubric changed, so the "
                             "sheet's cut (raglab/sheet.py, _CUT) must be checked against it again")
    kept = []
    for line in lines:
        if line.startswith(_CUT[judge]):
            continue
        if _FIRST_SENTENCE[judge] and line.startswith(_FIRST_SENTENCE[judge]):
            line = line.split(". ", 1)[0].rstrip(".") + "."
        kept.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip() + "\n"


def rubrics(prompts: Path = PROMPTS) -> dict[str, str]:
    return {judge: rubric_text(judge, prompts) for judge in RUBRICS}


def choices() -> dict:
    return {"support": list(SUPPORT_CHOICES),
            "guess": [{"value": value, "label": label} for value, label in GUESSES],
            "conveyed": list(CONVEYED), "abstention": list(ABSTENTION), "resolves": list(RESOLVES)}


def _shown_question(q: SheetQuestion) -> dict:
    return {"text": q.text,
            "key": [{"id": n.id, "text": n.text, "essential": n.essential, "alternatives": list(n.alternatives)}
                    for n in q.key],
            "reference": [{"id": f"R{i}", "heading": s.heading, "text": s.text}
                          for i, s in enumerate(q.reference, start=1)]}


def _shown_answer(question: str, answer: Answer | None, docs: Sequence[WindowDoc]) -> dict:
    """An answer as the sheet shows it; one with nothing to grade shows its status only, with no text or unit."""
    if status_of(answer) != OK:
        return {"question": question, "status": status_of(answer), "text": "", "units": []}
    ex = excerpts(answer, docs)
    return {"question": question, "status": OK, "text": answer.text,
            "units": [{"id": u.id, "text": u.text, "heading": is_heading(u.text),
                       "excerpts": [{"id": k, "text": ex[k]} for k in ex if k.startswith(u.id + ".")]}
                      for u in answer.units]}


def _check(q: SheetQuestion, practice: bool) -> None:
    """A question the draw keeps, with the arms it keeps: none a code-flagged abstention. Every practice answer has
    something to grade, since the dry run's draw leaves the rest out (practice_draw)."""
    if not q.key or not q.reference:
        raise SheetError(f"{q.id} has no key or reference, so sitting 2 can't grade it: draw keyed questions only")
    if not q.answers:
        raise SheetError(f"{q.id} has no answer on the sheet: the draw keeps a question only with at least one arm "
                         "whose run-1 answer isn't a code-flagged abstention, and shows each arm it keeps")
    for cid, (answer, _) in q.answers.items():
        if answer is not None and answer.abstained:
            raise SheetError(f"{q.id}: answer {token(cid)} is a code-flagged abstention, which the draw leaves out "
                             "(PLAN.md, \"The draw\"): pass only the arms human.Draw.grade keeps")
        if practice and status_of(answer) != OK:
            raise SheetError(f"{q.id}: practice answer {token(cid)} is {status_of(answer)}, with nothing to grade: "
                             "the dry run's draw leaves such an answer out (practice_draw)")


def build_payload(kind: str, questions: Sequence[SheetQuestion], practice: Sequence[SheetQuestion] = (),
                  rubric: Mapping[str, str] | None = None) -> dict:
    """Everything the sheet shows, in the order it shows it.

    `questions` are the questions graded, in the draw's order: for a golden
    sheet, the first N of the draw, each with the arms human.Draw.grade keeps
    (an answer with nothing to grade among them, shown by its status); for a
    practice sheet, the practice questions. `practice` is the golden sheet's
    re-grade at the start of each sitting (the dry run's practice questions); a
    practice sheet has none.
    """
    if kind not in KINDS:
        raise SheetError(f"kind must be one of {KINDS}")
    if kind == "practice" and practice:
        raise SheetError("a practice sheet holds only the practice answers: pass them as its questions")
    if kind == "golden" and not practice:
        raise SheetError("each golden sitting starts by re-grading the dry run's practice answers (PLAN.md, "
                         "\"Consistency\"): pass them as `practice`")
    if not questions:
        raise SheetError("a sheet needs at least one question to grade")
    shown_q: dict[str, dict] = {}
    shown_a: dict[str, dict] = {}
    for qs, practising in ((practice, True), (questions, kind == "practice")):
        for q in qs:
            _check(q, practising)
            qt = question_token(q.id)
            if qt in shown_q:
                raise SheetError(f"{q.id} is on the sheet twice (or its token collides): a question is graded once")
            shown_q[qt] = _shown_question(q)
            for cid, (answer, docs) in q.answers.items():
                at = token(cid)
                if at in shown_a:
                    raise SheetError(f"answer {at} is on the sheet twice (or its token collides)")
                shown_a[at] = _shown_answer(qt, answer, docs)

    def sitting_one(qs: Sequence[SheetQuestion]) -> list[str]:
        return [token(cid) for cid in sitting_one_order(cid for q in qs for cid in q.answers)]

    def sitting_two(qs: Sequence[SheetQuestion]) -> list[dict]:
        return [{"question": question_token(q.id),
                 "answers": [token(cid) for cid in sitting_two_order(q.id, q.answers)]} for q in qs]

    return {
        "format": FORMAT,
        "kind": kind,
        "n_questions": len(questions),
        "rubric": dict(rubric if rubric is not None else rubrics()),
        "choices": choices(),
        "questions": shown_q,
        "answers": shown_a,
        "sittings": {"1": {"practice": sitting_one(practice), "answers": sitting_one(questions)},
                     "2": {"practice": sitting_two(practice), "answers": sitting_two(questions)}},
    }


def payload_sha256(payload: Mapping) -> str:
    return hashlib.sha256(canonical(payload)).hexdigest()


# ---------------------------------------------------------------------------------------------------- the HTML file


def _block(html: str, tag: str) -> str:
    """The text of the template's one bare <script> or <style> element: exactly what its CSP hash covers."""
    opening = f"<{tag}>"
    if html.count(opening) != 1:
        raise SheetError(f"the sheet template needs exactly one bare {opening}")
    start = html.index(opening) + len(opening)
    return html[start:html.index(f"</{tag}>", start)]


def _csp_source(text: str) -> str:
    return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode("utf-8")).digest()).decode("ascii") + "'"


def _json_in_html(obj: object) -> str:
    """Canonical JSON that can't end its <script> element: <, > and & are written as JSON escapes."""
    text = canonical(obj).decode("utf-8")
    return text.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


def csp(template: str) -> str:
    """No request of any kind; only the template's own script and style run (pinned by SHA-256)."""
    return "; ".join(("default-src 'none'", f"script-src {_csp_source(_block(template, 'script'))}",
                      f"style-src {_csp_source(_block(template, 'style'))}", "connect-src 'none'",
                      "form-action 'none'", "base-uri 'none'", "require-trusted-types-for 'script'"))


def render(payload: Mapping) -> bytes:
    """The sheet's bytes: the template with its policy, the payload and the payload's SHA-256. No clock, no path."""
    if payload.get("format") != FORMAT:
        raise SheetError(f"not a {FORMAT} payload: build it with build_payload")
    template = TEMPLATE.read_text(encoding="utf-8")
    values = {"csp": csp(template), "payload": _json_in_html(payload),
              "meta": _json_in_html({"payload_sha256": payload_sha256(payload)})}
    if sorted(_PLACEHOLDER.findall(template)) != sorted(values):
        raise SheetError("raglab/sheet.html must hold each of {{csp}}, {{payload}} and {{meta}} once, and nothing "
                         "else in double braces")
    return _PLACEHOLDER.sub(lambda m: values[m.group(1)], template).encode("utf-8")


def sheet_sha256(payload: Mapping) -> str:
    """The SHA-256 of the file `write_sheet` writes for this payload."""
    return hashlib.sha256(render(payload)).hexdigest()


def payload_from_html(html: bytes) -> dict:
    """The payload a sheet carries, read back from its bytes."""
    m = _PAYLOAD_BLOCK.search(html.decode("utf-8"))
    if m is None:
        raise SheetError("not a grading sheet: it holds no payload")
    return json.loads(m.group(1))


def _work_tree(start: Path) -> Path | None:
    for folder in (start, *start.parents):
        if (folder / ".git").exists():
            return folder
    return None


def _same_folder(a: Path, b: Path) -> bool:
    """Whether two paths name one folder: by the disk when both exist, so that on a case-insensitive disk (the macOS
    default) another spelling of the project still names it; otherwise by text."""
    return a == b or (a.exists() and b.exists() and os.path.samefile(a, b))


def outside_project(out: Path) -> Path:
    """`out`, resolved, if it is outside the project and the git work tree that holds it."""
    out = out.expanduser().resolve()
    for root in filter(None, (PROJECT.resolve(), _work_tree(STAGE.resolve()))):
        if any(_same_folder(folder, root) for folder in (out, *out.parents)):
            raise SheetError(f"the sheet holds documentation text, which is never committed: write it to a folder "
                             f"outside {root}, not {out}")
    return out


def write_sheet(out_dir: Path, payload: Mapping) -> tuple[Path, str]:
    """Write `<kind>-sheet.html` into a folder outside the project; return its path and SHA-256."""
    folder = outside_project(out_dir)
    html = render(payload)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{payload['kind']}-sheet.html"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(html)
    os.replace(tmp, path)
    return path, hashlib.sha256(html).hexdigest()


# ---------------------------------------------------------------------------------------------------- the draws


def nothing_to_grade(answer: Answer | None) -> bool:
    """The dry run's rule only (practice_draw): a run-1 answer that is missing (errored), not status ok (refused,
    empty, truncated) or a code-flagged abstention gives nothing to practise on, so the practice draw treats it as
    abstained. The golden draw's `abstained` is the code flag alone (golden_draw): its other answers stay drawn."""
    return answer is None or answer.status != OK or answer.abstained


def _candidate(q, s_hhr: Mapping[str, str | None], source: str) -> Candidate:
    """A question's stratum: its style, and whether S says hhr's window answers it (yes or partly)."""
    verdict = s_hhr.get(q.id)
    if verdict not in ("yes", "partly", "no"):
        raise SheetError(f"{q.id}: S on {ARMS[0]}'s window is {verdict!r}, not yes, partly or no; check {source}")
    return Candidate(q.id, q.style, verdict in ("yes", "partly"))


def run_one(stored: Mapping, question: str, arm: str) -> str | None:
    """The custom_id of an arm's run-1 answer (sample 0) to a question, if one is stored."""
    found = [cid for cid, s in stored.items()
             if s.line.condition == arm and s.line.question == question and s.line.sample == 0]
    if len(found) > 1:
        raise SheetError(f"{question}: {len(found)} stored run-1 answers for {arm}; the store holds duplicates")
    return found[0] if found else None


def practice_draw(questions: Sequence, keyed: Iterable[str], s_hhr: Mapping[str, str | None],
                  stored: Mapping) -> list[tuple[str, dict[str, str]]]:
    """The dry run's practice answers (PLAN.md, "Dry run"): the frozen hand-grading draw
    (human.draw) with n = 2 over the keyed pilot questions, strata from the pilot's S on hhr's window, and each
    drawn question's run-1 answers of hhr and the baseline. An arm with nothing to grade is left out, since it
    gives nothing to practise on (nothing_to_grade; unlike the golden draw, which keeps it). Returns
    [(question id, {arm: custom_id})] in grading order."""
    keyed = set(keyed)
    candidates, abstained, run1 = [], {}, {}
    for q in questions:
        if q.id not in keyed:
            continue
        candidates.append(_candidate(q, s_hhr, "pilot/sufficiency.json"))
        for arm in ARMS:
            cid = run_one(stored, q.id, arm)
            run1[(q.id, arm)] = cid
            if nothing_to_grade(stored[cid].answer if cid else None):
                abstained.setdefault(q.id, []).append(arm)
    if not any(run1.values()):
        raise SheetError("no stored run-1 answer for any keyed pilot question: the pilot store isn't the one the "
                         "pilot was collected into (data/api/store/pilot.jsonl)")
    picked = draw(candidates, abstained, ARMS, n=PRACTICE_QUESTIONS)
    if not picked.order:
        raise SheetError("every keyed pilot question's run-1 answers abstained: there is nothing to practise on")
    return [(qid, {arm: run1[(qid, arm)] for arm in picked.grade[qid]}) for qid in picked.order]


def run_one_requests(lines: Iterable) -> dict[tuple[str, str], str]:
    """(question, arm) -> the custom_id of that arm's run-1 request (sample 0) in a request list (plan4.PlanLine),
    for link 1's two arms. Whether or not the store holds its answer: a request that errored is drawn too."""
    found: dict[tuple[str, str], str] = {}
    for line in lines:
        if line.role == "answer" and line.sample == 0 and line.condition in ARMS:
            if (line.question, line.condition) in found:
                raise SheetError(f"{line.question}: two run-1 requests for {line.condition}; the request list holds "
                                 "duplicates")
            found[(line.question, line.condition)] = line.custom_id
    return found


def golden_draw(questions: Sequence, s_hhr: Mapping[str, str | None], requests: Mapping[tuple[str, str], str],
                stored: Mapping) -> list[tuple[str, dict[str, str]]]:
    """The hand-grading draw over the golden set (PLAN.md, "The draw"), as `human draw` makes it at freeze point 3
    and `human import` makes it again from the same inputs: the frozen draw (human.draw) of 12 questions, strata
    from S on hhr's window crossed with the v3 styles, and each kept question's run-1 requests of hhr and the
    baseline (`requests`, from run_one_requests).

    `abstained` is the code flag alone, the registered rule: a question loses an arm only when that arm's run-1
    answer is a code-flagged abstention, and is replaced when both are. A refused, empty, truncated or errored
    run-1 answer (a request with no answer in `stored`) stays drawn: the sheet shows its status only, its labels
    are null and judge.outcome scores it 0. Returns [(question id, {arm: custom_id})] in grading order.
    """
    candidates, abstained = [], {}
    for q in questions:
        candidates.append(_candidate(q, s_hhr, "../golden/v3-sufficiency.json"))
        for arm in ARMS:
            cid = requests.get((q.id, arm))
            if cid is None:
                raise SheetError(f"{q.id}: no run-1 request for {arm}: pass freeze point 2's plan/requests.jsonl")
            if cid in stored and stored[cid].answer.abstained:
                abstained.setdefault(q.id, []).append(arm)
    picked = draw(candidates, abstained, ARMS)
    return [(qid, {arm: requests[(qid, arm)] for arm in picked.grade[qid]}) for qid in picked.order]
