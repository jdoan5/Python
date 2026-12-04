"""Stage 4's hand-graded commands (PLAN.md, "The hand-graded check"). Registered by cli.py. None calls the API.

  human practice --out DIR                               the dry run's grading sheet, written outside the project
  human import --dry-run S1.json S2.json --sheet PATH    the dry run's two exports -> human/dry-run.json
  human import S1.json S2.json --sheet PATH              the golden sittings' two exports -> human/grades.json

The dry run (PLAN.md, "Dry run"): once the sheet is pushed, the developer
grades 4 practice answers through both sittings' forms, timed. They are the
frozen hand-grading draw (raglab/human.py) with n = 2 over the keyed pilot
questions, strata from the pilot's S on hhr's window, and each drawn
question's run-1 answers of hhr and the baseline (sheet.practice_draw). The
pilot is read the way the judge commands read it (cli4_judge.pilot_world).

`human import` reads both sittings' exports, never one alone, and writes a
file that names each answer's arm, so it runs only once both sittings are
graded (raglab/grades.py checks and merges them):
- with --dry-run, human/dry-run.json: the practice sheet is rebuilt from the
  pilot, and --sheet, the file the dry run was graded on, must be that
  sheet. The file lists the practice answers without their arms: it is
  committed before the golden sittings re-grade them. It refuses once
  human/draw.json, which records the dry run's SHA-256, exists here or on
  origin/main;
- without, human/grades.json, after freeze point 3: the sheet given by
  --sheet must be the one human/draw.json records. The answers graded are
  never read off the sheet: the draw is made again from its inputs
  (sheet.golden_draw over the golden world and the run-1 requests of
  plan/requests.jsonl) and must give human/draw.json's order; each arm it
  keeps among the first N questions is graded, and one whose run-1 answer
  holds nothing to grade (refused, empty, truncated or errored) gets null
  labels. The sheet must show exactly those answers. The golden world comes
  with `human draw`; until then this import refuses. It also refuses once the
  judging phase has been authorized, since the grades decide what the judges
  are sent.
Either refuses to replace a file that is on origin/main with other bytes.

The commands print only question ids, counts and SHA-256s: which arm wrote
which answer stays off the screen.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

import typer
from rich.markup import escape

from raglab import cli4

human_app = typer.Typer(help="The hand-graded check: the grading sheet, its dry run and the grades (no API).",
                        no_args_is_help=True)

PILOT = cli4.STAGE / "pilot"
DRY_RUN, DRAW, GRADES = "human/dry-run.json", "human/draw.json", "human/grades.json"  # as origin/main names them


def practice_world():
    """(questions, stored answers, keys and references, S on hhr's window): the pilot as the judge commands read it,
    with each question's S verdict on hhr-4.8k-med from pilot/sufficiency.json."""
    from raglab.cli4_judge import pilot_world
    from raglab.sheet import ARMS

    questions, _, _, stored, graded, _ = pilot_world()
    windows = json.loads((PILOT / "sufficiency.json").read_text(encoding="utf-8"))["windows"]
    s_hhr = {q: (w.get(ARMS[0]) or {}).get("answers") for q, w in windows.items()}
    return questions, stored, graded, s_hhr


def practice_payload(world=None) -> tuple[dict, list[tuple[str, str, str]]]:
    """The dry run's sheet payload, and its answers as (custom_id, question, arm) in grading order: what
    human/dry-run.json records once both sittings are graded."""
    from raglab.sheet import build_payload, practice_draw, sheet_question

    questions, stored, graded, s_hhr = world if world is not None else practice_world()
    keyed = [q.id for q in questions if graded[q.id].key is not None]
    picked = practice_draw(questions, keyed, s_hhr, stored)
    by_id = {q.id: q for q in questions}
    shown = [sheet_question(by_id[qid], graded[qid], stored, arms.values()) for qid, arms in picked]
    return build_payload("practice", shown), [(cid, qid, arm) for qid, arms in picked for arm, cid in arms.items()]


@human_app.command("practice")
def human_practice(out: Path = typer.Option(..., "--out", help="a folder outside the project: the sheet holds "
                                                                "documentation text")) -> None:
    """Write the dry run's grading sheet (4 practice answers from the pilot) outside the project. No API key."""
    from raglab.ledger import LedgerError
    from raglab.models import ModelError
    from raglab.retrieval import RetrievalError
    from raglab.sheet import payload_sha256, write_sheet
    from raglab.store import StoreError

    try:
        payload, picked = practice_payload()
        path, sha = write_sheet(out, payload)
    except (ValueError, OSError, KeyError, LedgerError, StoreError, ModelError, RetrievalError) as e:
        cli4._fail(str(e))
    questions = list(dict.fromkeys(qid for _, qid, _ in picked))
    cli4.console.print(f"practice questions {', '.join(questions)}: {len(picked)} answers to grade in each sitting")
    cli4.console.print(f"wrote {escape(str(path))}")
    cli4.console.print(f"sheet sha256 {sha}")
    cli4.console.print(f"payload sha256 {payload_sha256(payload)}")


# ---------------------------------------------------------------------------------------------------- human import


def human_dir() -> Path:
    """The stage's human/ folder, where the merged grades are written."""
    return cli4.STAGE / "human"


def pushed_sha256(rel: str) -> str | None:
    """The SHA-256 of `rel` (relative to the stage folder) on origin/main, None if it isn't there, after checking
    the local origin/main is what GitHub holds."""
    from raglab import freeze

    freeze.check_remote(cli4.STAGE)
    return freeze.origin_sha256(cli4.STAGE, rel)


def require_freeze_point(fp: int, what: str) -> None:
    from raglab import freeze

    freeze.require(fp, what, cli4.STAGE)


def judging_authorized() -> str | None:
    """The commit the judging phase was first authorized at, or None: from then on the grades are frozen."""
    from raglab.authorize import _load

    given = [r for r in _load(cli4.api_dir() / "authorization.json") if r["phase"] == "judging"]
    return given[0]["commit"] if given else None


def golden_world():
    """(questions, stored answers, keys and references, S on hhr's window), shaped like practice_world(): the golden
    set as `human draw` draws from it at freeze point 3, from v3's questions and styles, the sealed generation
    store's answers (a request that errored has none) and S from ../golden/v3-sufficiency.json. `human draw` brings
    the code that reads it; until then the golden import refuses here."""
    from raglab.grades import GradesError

    raise GradesError("the golden import needs the golden world that `human draw` brings (the next milestone): "
                      "import the golden sittings with the code that has `human draw`, which wrote human/draw.json")


def golden_rows(draw: Mapping) -> list:
    """The answers the golden sheet grades, as grades.Drawn, made again from the draw's inputs rather than read off
    the sheet: sheet.golden_draw over the golden world and the run-1 requests of plan/requests.jsonl (freeze point
    2) must give human/draw.json's order. Each arm it keeps (human.Draw.grade) among the first N questions is a row,
    with something to grade when its stored answer is status ok; a refused, empty, truncated or errored one is a
    row with nothing to grade, which gets null labels."""
    from raglab.grades import Drawn, GradesError
    from raglab.plan4 import read_plan
    from raglab.sheet import OK, golden_draw, run_one_requests, status_of

    questions, stored, _, s_hhr = golden_world()
    picked = golden_draw(questions, s_hhr, run_one_requests(read_plan(cli4.REQUEST_LISTS["generation"])), stored)
    if [qid for qid, _ in picked] != list(draw["order"]):
        raise GradesError("human/draw.json's order isn't the draw its inputs give now: restore ../golden/v3.yaml, "
                          "../golden/v3-sufficiency.json, plan/requests.jsonl and store/generation/ as freeze points 2 "
                          "and 3 pushed them")
    return [Drawn(cid, qid, arm, status_of(stored[cid].answer if cid in stored else None) == OK)
            for qid, arms in picked[:draw["n_sitting_one"]] for arm, cid in arms.items()]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(rel: str, data: dict) -> str:
    """Write a merged file (human/<name>) in P form, unless origin/main holds other bytes under its name; return its
    SHA-256."""
    from raglab import grades

    body = grades.p_form(data)
    pushed = pushed_sha256(rel)
    if pushed is not None and pushed != _sha256(body):
        raise grades.GradesError(f"{rel} is on origin/main with other bytes: it is pushed, so a change now is a "
                                 "deviation, logged in the README first")
    grades.write_bytes(human_dir() / Path(rel).name, body)
    return _sha256(body)


def import_dry_run(sitting_one: Path, sitting_two: Path, sheet_path: Path | None) -> dict:
    """human/dry-run.json from the dry run's exports, on the practice sheet they were graded on, which must be the
    one the pilot gives now: dry-run.json records the SHA-256 of the file graded."""
    from raglab import grades
    from raglab.sheet import render

    if (human_dir() / "draw.json").exists() or pushed_sha256(DRAW) is not None:
        raise grades.GradesError(f"{DRY_RUN} is pinned: human/draw.json (freeze point 3) records its SHA-256 and "
                                 "takes N from it. A change now is a deviation, logged in the README first")
    if sheet_path is None:
        raise grades.GradesError("pass --sheet: the practice sheet file the dry run was graded on (`human practice` "
                                 "wrote it)")
    e1, sha1 = grades.read_export(sitting_one)
    e2, sha2 = grades.read_export(sitting_two)
    payload, picked = practice_payload()
    html = render(payload)
    if sheet_path.read_bytes() != html:
        raise grades.GradesError(f"{sheet_path.name} isn't the practice sheet the pilot gives now (`human practice` "
                                 "writes it): grade the dry run on that sheet")
    data = grades.merge_dry_run(e1, e2, payload, [grades.Drawn(cid, qid, arm) for cid, qid, arm in picked],
                                sheet_sha256=_sha256(html), exports_sha256={"1": sha1, "2": sha2})
    _write(DRY_RUN, data)
    return data


def import_grades(sitting_one: Path, sitting_two: Path, sheet_path: Path | None) -> dict:
    """human/grades.json from the golden sittings' exports, on the sheet human/draw.json records."""
    from raglab import grades
    from raglab.sheet import payload_from_html

    commit = judging_authorized()
    if commit:
        raise grades.GradesError(f"{GRADES} is frozen: phase 'judging' was authorized at commit {commit[:8]}, and the "
                                 "grades decide what the judges are sent. A change now is a deviation, logged in the "
                                 "README first")
    require_freeze_point(3, "importing the grades")  # the draw and the sheet's SHA-256 are public before any grade
    draw, draw_sha = grades.read_draw(human_dir() / "draw.json")
    dry_run = grades.load_dry_run(human_dir() / "dry-run.json")
    recorded = (draw.get("inputs") or {}).get(DRY_RUN)
    if recorded is not None and recorded != _sha256((human_dir() / "dry-run.json").read_bytes()):
        raise grades.GradesError(f"{DRY_RUN} isn't the one human/draw.json was drawn from: restore it from "
                                 "origin/main")
    if sheet_path is None:
        raise grades.GradesError("pass --sheet: the golden sheet `human draw` wrote, whose SHA-256 human/draw.json "
                                 "holds")
    html = sheet_path.read_bytes()
    if _sha256(html) != draw["sheet_sha256"]:
        raise grades.GradesError(f"{sheet_path.name} isn't the sheet human/draw.json records: pass the file the "
                                 "sittings were graded on")
    payload = payload_from_html(html)
    e1, sha1 = grades.read_export(sitting_one)
    e2, sha2 = grades.read_export(sitting_two)
    data = grades.merge_grades(e1, e2, payload, golden_rows(draw), draw=draw, dry_run=dry_run,
                               draw_sha256=draw_sha, sheet_sha256=_sha256(html),
                               exports_sha256={"1": sha1, "2": sha2})
    _write(GRADES, data)
    return data


@human_app.command("import")
def human_import(sitting_one: Path = typer.Argument(..., help="sitting 1's export, as the sheet saved it"),
                 sitting_two: Path = typer.Argument(..., help="sitting 2's export, as the sheet saved it"),
                 dry_run: bool = typer.Option(False, "--dry-run", help="the dry run's exports, from the practice "
                                                                        "sheet: write human/dry-run.json"),
                 sheet_path: Path | None = typer.Option(None, "--sheet", help="the sheet file the exports were made "
                                                        "on (required)")) -> None:
    """Check and merge both sittings' exports into human/grades.json, or human/dry-run.json with --dry-run. Run it
    only once both sittings are graded: what it writes names each answer's arm. No API key."""
    from raglab.freeze import FreezeError
    from raglab.ledger import LedgerError
    from raglab.models import ModelError
    from raglab.retrieval import RetrievalError
    from raglab.store import StoreError

    try:
        data = (import_dry_run if dry_run else import_grades)(sitting_one, sitting_two, sheet_path)
    except (ValueError, OSError, KeyError, FreezeError, LedgerError, StoreError, ModelError, RetrievalError) as e:
        cli4._fail(str(e))
    minutes = f"sitting 1 took {data['minutes']['1']:g} min, sitting 2 {data['minutes']['2']:g} min"
    if dry_run:
        cli4.console.print(f"wrote {DRY_RUN}: {len(data['practice'])} practice answers; {minutes}")
        cli4.console.print(f"pace {data['pace_minutes_per_question']:g} min per question: sitting 1 grades "
                           f"{data['n_sitting_one']} questions")
        cli4.console.print(f"commit {DRY_RUN} before freeze point 2 is pushed, without opening it or its diff: each "
                           "golden sitting re-grades these answers without seeing the first grades")
        return
    graded = sum(1 for a in data["answers"].values() if a["support"] is not None)
    wrong = [q for q, k in data["keys"].items() if not k["right"]]
    cli4.console.print(f"wrote {GRADES}: {len(data['questions'])} questions, {graded} answers graded"
                       + (f", {len(data['answers']) - graded} with nothing to grade" if graded < len(data["answers"])
                          else ""))
    cli4.console.print(f"keys judged wrong: {', '.join(wrong) if wrong else 'none'}; {minutes}")
    cli4.console.print("commit it with freeze point 4's files, before `budget authorize --phase judging`")
