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

For sealing (raglab/sealing.py): `toy_generation()` runs golden generation over
three toy questions into a temporary data/api (ledger, stores, authorization
records with invented HMACs) beside a stage folder holding freeze point 2's
files with invented content, `FakeOrigin` plays origin/main and git's history
(each authorization record is given at one of its commits, for the toy
PLAN.md and the request list that commit holds), and `toy_judging()` judges
the sealed answers and returns the JudgingWorld the judging seal takes;
`recounted()` and `with_timing()` change its judge list as another `judge
plan` would. The messages cover every shape a response takes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator, Mapping, Sequence

from raglab import cli4, params
from raglab.authorize import LEDGER_PHASE, record_sha256
from raglab.blocks import window_documents
from raglab.freeze import FREEZE_POINTS, FreezeError
from raglab.generate import generation_body
from raglab.judge import check_correctness, check_support, excerpts
from raglab.judgeplan import graded_questions, stored_answers
from raglab.judging import JudgeLine, judge_requests, write_judge_list
from raglab.ledger import Ledger, Planned, Pricing, default_mirror
from raglab.llm import fake_message
from raglab.plan4 import PlanLine, counted, line_for, write_plan
from raglab.sealing import AUTHORIZED_LISTS, JudgingWorld, read_store, sealed_records
from raglab.sections import SectionIndex
from raglab.sets import AskedQuestion
from raglab.sheet import (
    ARMS, EXPORT_FORMAT, OK, build_payload, golden_draw, payload_sha256, run_one_requests, sheet_question, sheet_sha256,
)
from raglab.store import Record, Store
from raglab.verdicts import groups, resolve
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


# ---------------------------------------------------------------------------------------------------- sealing

JUDGE_MODEL = "claude-opus-5-5"
FINGERPRINT = "toy-corpus-fingerprint"
SPLITTER_FIX = {"rule": 7, "change": "a toy splitter fix"}
REPORT = {"stop": False, "answer_prompt": "answer-v2.md", "rule7_splitter_fix": SPLITTER_FIX, "fp1_commit": "1" * 40}
FREEZE_FILES = {  # every other file a freeze point names, with invented content
    "PLAN.md": "# A toy plan\n", "pilot/REPORT.md": "# A toy pilot report\n",
    "prompts/answer-v2.md": "Answer from the documents.\n", "../golden/v3.yaml": "questions: []\n",
    "../golden/v3-sufficiency.json": "{}\n", "../golden/v3-keys.json": "{}\n", "../golden/v3-provenance.json": "{}\n",
    "human/draw.json": "{}\n", "human/grades.json": "{}\n", "plan/scope.json": "{}\n",
    "../golden/v3-cited.yaml": "cited: []\n", "../golden/v3-checks.json": "{}\n", "../golden/v3-rekeys.json": "{}\n",
}
STAGE_FILES = {  # what a results manifest records beside them (sealing.manifest_inputs), with invented content
    "prompts/answer-closed-v1.md": "Answer without documents.\n", "prompts/judge-F-v1.md": "Judge each claim.\n",
    "prompts/judge-F-v1.schema.json": "{\"type\": \"object\"}\n", "pricing.json": "{\"as_of\": \"toy\"}\n",
    "requirements-lock.txt": "toy==1.0\n", "../golden/prompts/v3-keys.md": "Write the key.\n",
    "../golden/prompts/v2-pool-judge.md": "Judge the pool (Stage 3).\n",
}
# Corpus phrases no sealed file may hold (none is in a toy answer's own text).
CORPUS_PHRASES = ("raise the wick", "must sit flat", "gauge reads full", "dry cupboard", "Lanterns >")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FakeOrigin:
    """origin/main as the SHA-256s of pushed files, with sealing.Origin's methods: `push` records a file's bytes
    here, `require` checks every file of a freeze point is pushed with the bytes it has here (freeze.require).
    `commit` records the stage's files as a commit holds them, for `show` and `is_ancestor`; `stale` makes
    check_remote refuse, as a local origin/main behind GitHub's does."""

    def __init__(self, stage: Path, files: Mapping[int, Sequence[str]] = FREEZE_POINTS) -> None:
        self.stage, self.files, self.pushed = stage, files, {}
        self.commits: dict[str, dict[str, bytes]] = {}
        self.on_main: set[str] = set()
        self.stale = False

    def points(self) -> Mapping[int, Sequence[str]]:
        return self.files

    def push(self, *rels: str) -> None:
        for rel in rels:
            self.pushed[rel] = file_sha256(self.stage / rel)

    def push_point(self, fp: int) -> None:
        self.push(*self.files[fp])

    def require(self, fp: int, what: str) -> None:
        missing = [rel for rel in self.files[fp]
                   if not (self.stage / rel).is_file() or file_sha256(self.stage / rel) != self.pushed.get(rel)]
        if missing:
            raise FreezeError(f"{what} needs freeze point {fp} on origin/main; not there yet (or changed since): "
                              + ", ".join(missing))

    def sha256(self, rel: str) -> str | None:
        return self.pushed.get(rel)

    def check_remote(self) -> None:
        if self.stale:
            raise FreezeError("the local origin/main isn't what GitHub holds: fetch first (GitHub Desktop: Fetch "
                              "origin)")

    def commit(self, pushed: bool = True) -> str:
        """A commit of every file under the stage folder as it is now, on origin/main unless `pushed` is False."""
        commit = hashlib.sha1(f"toy commit {len(self.commits)}".encode("utf-8")).hexdigest()
        self.commits[commit] = {p.relative_to(self.stage).as_posix(): p.read_bytes()
                                for p in sorted(self.stage.rglob("*")) if p.is_file()}
        if pushed:
            self.on_main.add(commit)
        return commit

    def show(self, commit: str, rel: str) -> bytes | None:
        return self.commits.get(commit, {}).get(rel)

    def is_ancestor(self, commit: str) -> bool:
        return commit in self.on_main


# -- messages


def cite(docs, d: int, start: int, end: int, text: str | None = None) -> dict:
    """A citation as the API returns it: the cited blocks' texts joined, the document's title, no file."""
    if text is None:
        text = "".join(b.text for b in docs[d].blocks[start:end])
    return {"type": "content_block_location", "cited_text": text, "document_index": d,
            "document_title": docs[d].title if 0 <= d < len(docs) else None, "start_block_index": start,
            "end_block_index": end, "file_id": None}


def rich_reply(docs) -> dict:
    """Thinking, redacted thinking, and citations of every kind: blocks joined as the API joins them, joined with
    other whitespace, cited text that isn't the blocks', and blocks past a document's end."""
    spaced = "\n\n".join(b.text for b in docs[0].blocks[1:3])
    return fake_message(content=[
        {"type": "thinking", "thinking": "The key comes first, then the chimney.", "signature": "toy-signature"},
        {"type": "redacted_thinking", "data": "toy-redacted-data"},
        {"type": "text", "text": "Turn the key twice, then light it.", "citations": [cite(docs, 0, 0, 2)]},
        {"type": "text", "text": " Seat the glass level.", "citations": [cite(docs, 0, 1, 3, spaced)]},
        {"type": "text", "text": " Refill it through the top.",
         "citations": [cite(docs, 1, 0, 1, "Refill it with water.")]},
        {"type": "text", "text": " Keep it in the attic.", "citations": [cite(docs, 2, 0, 3, "Store a cold lantern")]},
    ])


def refusal() -> dict:
    return fake_message("I can't help with that.", stop_reason="refusal",
                        stop_details={"type": "refusal", "category": "general_harms", "explanation": "A toy reason."})


def empty() -> dict:
    return fake_message(content=[])


def gen_replies(docs) -> dict[str, dict | None]:
    """What the API gave each toy generation request (None: an API error, twice)."""
    return {"t01-hhr-s0": reply(docs, "t01", ARMS[0]), "t01-hhr-s1": rich_reply(docs),
            "t01-base-s0": reply(docs, "t01", ARMS[1]), "t02-hhr-s0": refusal(), "t02-hhr-s1": truncated(),
            "t02-base-s0": empty(), "t03-hhr-s0": None, "t03-hhr-s1": reply(docs, "t03", ARMS[0]),
            "t03-base-s0": abstention()}


def judge_reply(output: object, stop_reason: str = "end_turn", thinking: bool = False) -> dict:
    """A judge's response: its output as text (JSON unless it's a string), after a thinking block if asked."""
    content = [{"type": "text", "text": output if isinstance(output, str) else json.dumps(output)}]
    if thinking:
        content.insert(0, {"type": "thinking", "thinking": "", "signature": "toy-judge-signature"})
    return fake_message(content=content, model=JUDGE_MODEL, stop_reason=stop_reason)


def f_unit(uid: str, support: str, *quotes: tuple[str, str], claim: bool = True) -> dict:
    return {"id": uid, "claim": claim, "support": support, "reason": "toy",
            "quotes": [{"excerpt": e, "quote": q} for e, q in quotes]}


# F on hhr's run-1 answer: a heading, a quote with other whitespace, an uncited unit, a quote of over 300 characters
# that holds once its whitespace is collapsed.
F_HHR = {"units": [f_unit("U1", "n/a", claim=False),
                   f_unit("U2", "supported", ("U2.E1", "Turn the brass key\n   twice to raise the wick")),
                   f_unit("U3", "uncited"),
                   f_unit("U4", "supported", ("U4.E1", "key: twice" + " " * 300 + "wick: raised"))]}
F_PLANTED = {"units": [f_unit("U1", "n/a", claim=False), f_unit("U2", "supported", ("U2.E1", "Store a cold lantern")),
                       f_unit("U3", "uncited"), f_unit("U4", "supported", ("U4.E1", "key: twice"))]}
F_BASE_INVALID = {"units": [f_unit("U1", "supported", ("U1.E9", "Pour lamp oil")),
                            f_unit("U2", "supported", ("U2.E1", "upright"))]}
F_BASE = {"units": [f_unit("U1", "supported", ("U1.E1", "Pour the oil in slowly")),
                    f_unit("U2", "partial", ("U2.E1", "upright in a dry cupboard"))]}


def c_output(n1: str, reference_quote: str | None, resolves: str = "yes") -> dict:
    return {"nuggets": [{"id": "N1", "conveyed": n1, "answer_quote": "turn the brass key twice"},
                        {"id": "N2", "conveyed": "no", "answer_quote": ""}],
            "contradiction": {"present": reference_quote is not None, "reference_quote": reference_quote or "",
                              "answer_quote": "It catches within a minute." if reference_quote else ""},
            "abstention": "none", "resolves": resolves, "reason": "toy"}


C_HHR = c_output("yes", "The glass chimney must sit flat,\nor the flame smokes.", "partly")  # holds
C_BASE = c_output("no", "Never refill a hot lantern.", "no")  # claimed, but doesn't hold
PLANTED = {"swap": {"U2": ["Store a cold lantern upright in a dry cupboard."]}}
JUDGE_MAX_TOKENS = {"support": 3000, "correctness": 3000}
JUDGE_TOKENS = 4000  # what `judge plan` counts for a toy judge request
RUN2_TOKENS = 12_000_000  # run 2's: each of its requests is bound at more than the whole cap, which refuses it


# -- the stage and data/api


@dataclass
class Toy:
    """A toy Stage 4: its folder (beside golden/), data/api, origin/main and the golden requests rebuilt."""

    stage: Path
    api: Path
    origin: FakeOrigin
    built: dict[str, tuple[PlanLine, Mapping, Sequence]]  # custom_id -> (plan line, body, documents)
    ids: dict[str, str]                                   # "t01-hhr-s0" -> custom_id
    authorizations: list[dict]
    world: JudgingWorld | None = None
    judge_lines: list[JudgeLine] = field(default_factory=list)

    def line(self, name: str) -> PlanLine:
        return self.built[self.ids[name]][0]


def open_ledger(api: Path) -> Ledger:
    """data/api's ledger as cli4.open_ledger opens it (the tests' environment moves its mirror)."""
    return Ledger(api / "ledger.jsonl", Pricing.load(cli4.STAGE / "pricing.json"), cli4.caps(), mirror=default_mirror())


def authorization(phase: str, n: int, requests: str = "requests.jsonl") -> dict:
    """A record shaped like `budget authorize`'s, every value invented."""
    return {"phase": phase, "ledger_phase": LEDGER_PHASE[phase], "cap": "3.00", "plan_sha256": f"{n:064x}",
            "requests": requests, "requests_sha256": f"{n + 100:064x}", "commit": f"{n:040x}",
            "at": f"2026-12-0{n}T09:00:00+00:00", "hmac": f"{n + 200:064x}"}


def authorized(stage: Path, origin: FakeOrigin, phase: str, n: int, commit: str) -> dict:
    """A record as `budget authorize` gives it for the toy stage at `commit`: for its PLAN.md and the request list
    that commit holds. Its time and HMAC are invented."""
    listed = AUTHORIZED_LISTS[phase]
    return {**authorization(phase, n, Path(listed).name), "plan_sha256": file_sha256(stage / "PLAN.md"),
            "requests_sha256": hashlib.sha256(origin.show(commit, listed)).hexdigest(), "commit": commit}


def write_authorizations(api: Path, records: Sequence[Mapping]) -> None:
    api.mkdir(parents=True, exist_ok=True)
    (api / "authorization.json").write_text(json.dumps(list(records), indent=1) + "\n", encoding="utf-8")


def planned(line: PlanLine) -> Planned:
    """A line's reservation: its counted input once `judge plan` counted it (generation lines aren't counted)."""
    return Planned(line.custom_id, line.model, 4000 if line.input_tokens is None else line.input_tokens,
                   line.max_tokens, False)


def stored(line: PlanLine, phase: str, message: Mapping, group: str, batch_id: str | None = None,
           timing: Mapping | None = None) -> Record:
    return Record(line.custom_id, line.request_key, line.condition, line.body_sha256, phase, "succeeded", message,
                  None, batch_id, f"req_toy_{group}", "2026-12-10T12:00:00+00:00", group, timing)


def send(ledger: Ledger, store: Store, phase: str, sent: Sequence[tuple[PlanLine, Mapping | None]],
         authorized: Mapping, mode: str = "batch", request_id: str | None = None, timing: Mapping | None = None) -> str:
    """Reserve, send and settle one group: a message is stored and settled as succeeded, None as an API error."""
    group = ledger.reserve(phase, mode, [planned(line) for line, _ in sent], record_sha256(dict(authorized)))
    batch_id = f"msgbatch_toy_{group}" if mode == "batch" else None
    ledger.mark_sent(group, batch_id=batch_id, request_id=request_id)
    for line, message in sent:
        if message is None:
            ledger.settle(group, line.custom_id, "errored", None, None)
            continue
        store.add(stored(line, phase, message, group, batch_id, timing))
        ledger.settle(group, line.custom_id, "succeeded", message.get("model"), message.get("usage"))
    return group


def write_stage(stage: Path, lines: Sequence[PlanLine], report: Mapping = REPORT) -> None:
    for rel, text in (FREEZE_FILES | STAGE_FILES).items():
        (stage / rel).parent.mkdir(parents=True, exist_ok=True)
        (stage / rel).write_text(text, encoding="utf-8")
    (stage / "pilot" / "REPORT.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (stage / "pilot" / "splitter-fix.json").write_text(json.dumps(report["rule7_splitter_fix"], indent=1) + "\n",
                                                       encoding="utf-8")
    write_plan(stage / "plan" / "requests.jsonl", lines)


def toy_generation(root: Path, api: Path, questions: Sequence[AskedQuestion] = QUESTIONS[:3]) -> Toy:
    """Golden generation over three toy questions, every run answered as gen_replies() says, after a pilot spent
    under its own authorization (one standard call, whose request id the ledger keeps). t03's first hhr run errors
    twice; its second is answered on a second attempt, after a first one marked unknown and cleared, whose response
    turned up later as a duplicate. authorization.json also holds a generation record no reservation names."""
    stage = root / "Stage 4"
    by_id, index = corpus()
    docs = window(by_id, index)
    built, ids = {}, {}
    for q in questions:
        for arm, sample in RUNS:
            body = generation_body(CONDITIONS[arm], q.text, docs, 1000, "answer", "closed")
            line = line_for(arm, q.id, sample, body)
            built[line.custom_id] = (line, body, docs)
            ids[f"{q.id}-{arm.split('-')[0]}-s{sample}"] = line.custom_id
    write_stage(stage, [line for line, _, _ in built.values()])
    pilot_body = generation_body(CONDITIONS[ARMS[0]], "A toy pilot question?", docs, 1000, "answer", "closed")
    pilot_lines = [line_for(ARMS[0], "p01", 0, pilot_body), line_for(ARMS[0], "p01", 1, pilot_body, mode="standard")]
    write_plan(stage / "pilot" / "requests.jsonl", pilot_lines)
    origin = FakeOrigin(stage)
    origin.push("PLAN.md")
    pilot_at = origin.commit()
    origin.push_point(2)
    generation_at = origin.commit()
    records = [authorized(stage, origin, "pilot", 1, pilot_at),
               authorized(stage, origin, "generation", 2, generation_at),
               authorized(stage, origin, "generation", 3, generation_at)]
    write_authorizations(api, records)
    toy = Toy(stage, api, origin, built, ids, records)
    replies = gen_replies(docs)
    pilot = Store(api / "store" / "pilot.jsonl")
    store = Store(api / "store" / "generation.jsonl")
    late = ids["t03-hhr-s1"]
    with open_ledger(api) as ledger:
        send(ledger, pilot, "pilot", [(pilot_lines[0], reply(docs, "p01", ARMS[0]))], records[0])
        send(ledger, pilot, "pilot", [(pilot_lines[1], reply(docs, "p01", ARMS[0]))], records[0], mode="standard",
             request_id="req_toy_pilot_call")
        send(ledger, store, "generation", [(toy.line(n), replies[n]) for n in ids if ids[n] != late], records[2])
        lost = ledger.reserve("generation", "standard", [planned(toy.line("t03-hhr-s1"))], record_sha256(records[2]))
        ledger.mark_sent(lost, request_id="req_toy_lost_call")
        ledger.mark_unknown(lost, late, "orphaned: its process ended before a response was stored")
        ledger.resend(lost, late, "toy: checked")
        send(ledger, store, "generation",
             [(toy.line("t03-hhr-s0"), None), (toy.line("t03-hhr-s1"), replies["t03-hhr-s1"])], records[2])
    store.add_duplicate(stored(toy.line("t03-hhr-s1"), "generation", fake_message("A second, different answer."), lost))
    return toy


# -- judging


def judging_world(lines: Sequence[JudgeLine], pairs: Sequence[tuple[JudgeLine, Mapping]], answers: Mapping,
                  graded: Mapping, docs) -> JudgingWorld:
    """The golden judging world over the toy: what each line's output is checked against, its validator, and the
    judgments still to send (the seal takes them as budget-refused only when the cap refuses them)."""

    def source(jl: JudgeLine):
        if jl.judge == "timing":
            return docs
        s = answers[jl.answered]
        if jl.judge == "F":
            return excerpts(s.answer, s.docs, PLANTED.get(jl.planted))
        return "\n\n".join(r.text for r in graded[s.line.question].reference)

    def validator(jl: JudgeLine):
        s = answers[jl.answered]
        if jl.judge == "F":
            return lambda out: check_support(out, s.answer, s.docs, PLANTED.get(jl.planted))
        g = graded[s.line.question]
        return lambda out: check_correctness(out, g.key, g.reference)

    def budget_refused(store, failures):
        judged = [jl for jl in lines if jl.judge in ("F", "C")]
        return [key for key, roles in groups(judged).items()
                if resolve(roles, store, failures, validator(roles["primary"])).state == "send"]

    return JudgingWorld({jl.line.custom_id: body for jl, body in pairs}, source, validator, budget_refused)


def toy_judging(toy: Toy) -> Toy:
    """Judging once the generation store is sealed: the judge list over hhr's and the baseline's run-1 answers to
    t01 (core), a planted item on hhr's, and hhr's run-2 answer (run 2, never sent: each of its requests is bound at
    more than the cap leaves, so it is budget-refused), plus one timing request, every line counted as `judge plan`
    counts it. The core's F and C on hhr's answer are valid; F on the baseline's is invalid and its retry valid; C
    on the baseline's is refused and its retry valid; the plant stops at max_tokens and its re-run is valid."""
    by_id, index = corpus()
    docs = window(by_id, index)
    _, rows = read_store(toy.stage, "generation")
    answers = stored_answers(sealed_records(rows, toy.built), toy.built)
    graded = graded_questions(list(QUESTIONS), KEYS, by_id, index)
    text = {q.id: q.text for q in QUESTIONS}
    pairs: list[tuple[JudgeLine, Mapping]] = []
    for name, item, plant in (("t01-hhr-s0", "core", None), ("t01-base-s0", "core", None),
                              ("t01-hhr-s0", "plants", "swap"), ("t01-hhr-s1", "run2", None)):
        s = answers[toy.ids[name]]
        g = graded[s.line.question]
        pairs += judge_requests(toy.ids[name], s.line.question, text[s.line.question], s.answer, s.docs, g.key,
                                g.reference, item, JUDGE_MAX_TOKENS, planted=plant, planted_excerpts=PLANTED.get(plant))
    body = generation_body(CONDITIONS["hhr-4.8k-low"], text["t02"], docs, 1000, "answer", "closed")
    timing = line_for("timing:hhr-4.8k-low", "t02", 0, body, mode="stream", role="timing")
    pairs.append((JudgeLine(timing, "timing", timing.custom_id, "primary", "timing"), body))
    pricing = Pricing.load(cli4.STAGE / "pricing.json")
    pairs = [(replace(jl, line=counted(jl.line, RUN2_TOKENS if jl.item == "run2" else JUDGE_TOKENS, pricing)), body)
             for jl, body in pairs]
    lines = [jl for jl, _ in pairs]
    write_judge_list(toy.stage / "plan" / "judge-requests.jsonl", lines)
    toy.origin.push_point(3)
    toy.origin.push_point(4)
    judging = authorized(toy.stage, toy.origin, "judging", 4, toy.origin.commit())
    toy.authorizations = [*toy.authorizations, judging]
    write_authorizations(toy.api, toy.authorizations)

    def line(judge: str, name: str, item: str, role: str) -> PlanLine:
        return next(jl.line for jl in lines
                    if (jl.judge, jl.answered, jl.item, jl.role) == (judge, toy.ids[name], item, role))

    store = Store(toy.api / "store" / "judging.jsonl")
    timed = reply(docs, "t02", ARMS[0])
    timed["content"].insert(0, {"type": "thinking", "thinking": "", "signature": "toy-timing-signature"})
    with open_ledger(toy.api) as ledger:
        send(ledger, store, "judging", [
            (line("F", "t01-hhr-s0", "core", "primary"), judge_reply(F_HHR, thinking=True)),
            (line("C", "t01-hhr-s0", "core", "primary"), judge_reply(C_HHR)),
            (line("F", "t01-base-s0", "core", "primary"), judge_reply(F_BASE_INVALID)),
            (line("C", "t01-base-s0", "core", "primary"), judge_reply("", stop_reason="refusal")),
            (line("F", "t01-hhr-s0", "plants", "primary"), judge_reply('{"units": [{"id": "U1"', "max_tokens")),
        ], judging)
        send(ledger, store, "judging", [
            (line("F", "t01-base-s0", "core", "retry"), judge_reply(F_BASE)),
            (line("C", "t01-base-s0", "core", "retry"), judge_reply(C_BASE)),
            (line("F", "t01-hhr-s0", "plants", "truncation"), judge_reply(F_PLANTED)),
        ], judging)
        send(ledger, store, "judging", [(timing, timed)], judging, mode="standard", request_id="req_toy_timing_call",
             timing={"first_text_s": 1.25, "total_s": 3.5})
    toy.world = judging_world(lines, pairs, answers, graded, docs)
    toy.judge_lines = lines
    return toy


def unsent_line(toy: Toy) -> PlanLine:
    """A judge request the toy never sends and the cap would still take: the retry of the core F on hhr's run-1
    answer, whose primary was valid."""
    return next(jl.line for jl in toy.judge_lines
                if (jl.judge, jl.answered, jl.item, jl.role) == ("F", toy.ids["t01-hhr-s0"], "core", "retry"))


def run2_line(toy: Toy, judge: str) -> PlanLine:
    """The primary request of F or C on hhr's run-2 answer, as the judge list holds it now."""
    return next(jl.line for jl in toy.judge_lines if (jl.judge, jl.item, jl.role) == (judge, "run2", "primary"))


def rewrite_judge_list(toy: Toy, lines: Sequence[JudgeLine]) -> None:
    """plan/judge-requests.jsonl as another `judge plan` would give it, pushed with freeze point 4."""
    write_judge_list(toy.stage / "plan" / "judge-requests.jsonl", lines)
    toy.origin.push_point(4)
    toy.judge_lines = list(lines)


def recounted(toy: Toy, item: str, tokens: int) -> None:
    """The judge list with `item`'s requests counted at `tokens`: other bounds, the same requests."""
    pricing = Pricing.load(cli4.STAGE / "pricing.json")
    rewrite_judge_list(toy, [replace(jl, line=counted(jl.line, tokens, pricing)) if jl.item == item else jl
                             for jl in toy.judge_lines])


def with_timing(toy: Toy, question: str = "t03") -> PlanLine:
    """One more timing request on the judge list, never sent unless a test sends it; the world rebuilds its body."""
    by_id, index = corpus()
    text = {q.id: q.text for q in QUESTIONS}
    body = generation_body(CONDITIONS["hhr-4.8k-low"], text[question], window(by_id, index), 1000, "answer",
                           "closed")
    line = counted(line_for("timing:hhr-4.8k-low", question, 0, body, mode="stream", role="timing"), JUDGE_TOKENS,
                   Pricing.load(cli4.STAGE / "pricing.json"))
    rewrite_judge_list(toy, [*toy.judge_lines, JudgeLine(line, "timing", line.custom_id, "primary", "timing")])
    toy.world = replace(toy.world, bodies={**toy.world.bodies, line.custom_id: body})
    return line
