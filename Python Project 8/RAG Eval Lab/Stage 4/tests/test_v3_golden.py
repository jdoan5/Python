"""The golden set's pre-generation annotations. The section labels (PLAN.md, "Section labels"): the pool, its blind
worksheets, the checker of returned worksheets, and the merge into golden/v3.yaml, round after round until the pool
closes. Then S, the sufficiency audit, on the closed pool's labels (PLAN.md, "S"): its windows, repeats and blind
worksheets, the golden checker, and the merge into golden/v3-sufficiency.json. Then, once S is merged, the keys
(PLAN.md, "Keys and references"): each reference by the pilot's rule and the cap's list, the blind key worksheets
and their trims, the checker, and the merge into golden/v3-keys.json. Last, `annotate verify` (PLAN.md:433): the
whole toy world passes it, each of its checks fails on a corruption aimed at it, and freeze point 4's files are
checked once they exist.

Everything runs on a toy: one invented page about gardening, three questions, and fixed rankings for each
pipeline, so every window is known in advance. Files go to tmp folders; the real golden set and pilot files are
never read.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))

import v3_annotations as v3  # noqa: E402
from raglab import annotations4, judgeplan  # noqa: E402
from raglab.blocks import window_documents  # noqa: E402
from raglab.corpus import CorpusLock  # noqa: E402
from raglab.golden import Question, dump_golden, load_golden, merge_judgments  # noqa: E402
from raglab.judge import Nugget  # noqa: E402
from raglab.metrics import coverage_fractions  # noqa: E402
from raglab.sections import SectionIndex  # noqa: E402
from raglab.sets import AskedQuestion  # noqa: E402
from raglab.windows import CONDITIONS, PIPELINES, Windows  # noqa: E402
from tests.conftest import make_doc  # noqa: E402

DOC_ID = "guide/garden"
SECTIONS = (  # (title, anchor, body); invented text
    ("Seeds", "seeds", "Sow each seed twice as deep as it is wide, then firm the soil over it."),
    ("Soil", "soil", "Loose soil drains well and warms early in spring."),
    ("Watering", "watering", "Water each plant at the root early in the morning, so the leaves dry by noon."),
    ("Pests", "pests", "Aphids gather under the leaves; rinse them off with a jet of water."),
    ("Frost", "frost", "Cover tender plants with a sheet on nights when frost is forecast."),
    ("Mulch", "mulch", "A layer of mulch keeps roots cool and holds water in the soil."),
    ("Pruning", "pruning", "Cut just above an outward bud so the shrub grows open. " * 36),
    ("Compost", "compost", "Turn the heap every week and keep it as damp as a wrung sponge. " * 47),
    ("Tools", "tools", "Clean and oil the blades of your shears after each use."),
    ("Harvest", "harvest", "Pick beans while they are young and tender."),
    ("Rows", "rows", "Row markers keep the beds tidy and the paths clear. " * 320),
)
PAGE = "# Garden { #garden }\n\nA small garden needs sun, water and patience.\n\n" + "".join(
    f"## {title} {{ #{anchor} }}\n\n{body.strip()}\n\n" for title, anchor, body in SECTIONS)
GARDEN, SEEDS, SOIL, WATERING, PESTS, FROST, MULCH, PRUNING, COMPOST, TOOLS, HARVEST, ROWS = (
    f"{DOC_ID}#{a}" for a in ("garden", *(s[1] for s in SECTIONS)))
FINGERPRINT = hashlib.sha256(PAGE.encode("utf-8")).hexdigest()
QUESTIONS = (
    {"id": "q001", "question": "How deep should a seed go?", "style": "keyword", "target": SEEDS,
     "judgments": {SEEDS: 2, SOIL: 1, GARDEN: 0, ROWS: 0}},
    {"id": "q002", "question": "When is the best time to give plants a drink?", "style": "paraphrase",
     "target": WATERING, "judgments": {WATERING: 2, ROWS: 0}},
    {"id": "q003", "question": "My shrub has grown into a tangle. Where do I cut?", "style": "scenario",
     "target": PRUNING, "judgments": {PRUNING: 2, ROWS: 0}},
)
TEXT = {q["id"]: q["question"] for q in QUESTIONS}
POOL_SHEET_WORDS = ("hhr", "bm25", "hybrid", "masked", "oracle", "base", "4.8k", "2.4k", "9.6k", "round",
                    "window", "rank", "pipeline")


class Ranker:
    """A pipeline whose ranking for each question is fixed in advance."""

    def __init__(self, by_question: dict[str, list[tuple[str, int, int]]]) -> None:
        self.by_question = by_question
        self.chunks = [s for spans in by_question.values() for s in spans]

    def search(self, query: str, k: int):
        return [SimpleNamespace(chunk=SimpleNamespace(doc_id=d, start=s, end=e))
                for d, s, e in self.by_question.get(query, [])][:k]


def rankings(index: SectionIndex) -> dict[str, dict[str, list[tuple[str, int, int]]]]:
    """Each pipeline's ranking per question, laid out so every window's content is known (see each comment)."""

    def sec(loc: str) -> tuple[str, int, int]:  # a chunk holding one section's body
        ref = index.get(loc)
        return (DOC_ID, ref.start, ref.end)

    def size(*locs: str) -> int:
        return sum(index.get(loc).length for loc in locs)

    rows = index.get(ROWS)

    def filler(n: int) -> tuple[str, int, int]:  # a chunk of n characters from Rows, judged 0 for every question
        assert n <= rows.length
        return (DOC_ID, rows.start, rows.start + n)

    big = filler(9_700)  # fits no window: everything after it is outside every window
    # q001: nothing answers in hhr's ranking, so no masked window and an empty oracle one. 2.4k holds Mulch;
    # 4.8k adds Frost; 9.6k adds Harvest. bm25 brings Tools (Soil is judged); hybrid brings Pests; the baseline
    # brings Watering, which is never pooled.
    cut_24 = filler(2_400 - size(MULCH) + 1)
    cut_48 = filler(4_800 - size(MULCH, FROST) - cut_24[2] + cut_24[1] + 1)
    # q002: hhr delivers Watering and Pests; masked delivers Pests. The chunk over Pests and Frost lies past the
    # big filler, so only the oracle window can reach it, once Pests answers.
    pests_frost = (DOC_ID, index.get(PESTS).start, index.get(FROST).end)
    # q003: Pruning (2.4k and 4.8k) and Compost (9.6k; masked) are long. Once Compost answers, the masked window
    # drops it, and Tools, after a filler that kept it out of every hhr window, fits.
    cut_q3 = filler(4_800 - size(TOOLS) - 50)
    hhr = {TEXT["q001"]: [sec(MULCH), cut_24, sec(FROST), cut_48, sec(HARVEST), big],
           TEXT["q002"]: [sec(WATERING), sec(PESTS), big, pests_frost],
           TEXT["q003"]: [sec(PRUNING), sec(COMPOST), cut_q3, sec(TOOLS), big]}
    bm25 = {TEXT["q001"]: [sec(SOIL), sec(TOOLS), big], TEXT["q002"]: [sec(WATERING), big],
            TEXT["q003"]: [sec(PRUNING), big]}
    hybrid = {TEXT["q001"]: [sec(PESTS), big], TEXT["q002"]: [sec(WATERING), big], TEXT["q003"]: [sec(PRUNING), big]}
    base = {TEXT["q001"]: [sec(WATERING), big], TEXT["q002"]: [sec(SEEDS), big], TEXT["q003"]: [sec(HARVEST), big]}
    return {"hhr": hhr, "bm25": bm25, "hybrid": hybrid, "base": base}


def v2_doc() -> dict:
    return {"version": 2, "corpus": {"ref": "toy-1.0", "fingerprint": FINGERPRINT},
            "questions": [dict(q, judgments=dict(q["judgments"])) for q in QUESTIONS]}


def toy_corpus() -> v3.PoolCorpus:
    doc = make_doc(PAGE, DOC_ID)
    index = SectionIndex([doc])
    ranked = rankings(index)
    windows = Windows([doc], index, retrievers={PIPELINES[p].name: Ranker(r) for p, r in ranked.items()})
    lock = CorpusLock("toy/garden", "toy-1.0", "0" * 40, FINGERPRINT)
    return v3.PoolCorpus(lock, {doc.doc_id: doc}, index, windows)


PILOT_S_DOC = {"provenance": {"judge_model": "claude-opus-5-5"},  # the pilot's S, as freeze point 1 left it (a toy)
               "windows": {"p01": {"hhr-4.8k-med": {"answers": "yes", "quote": "Loose soil drains well"}}}}


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A golden folder holding only the toy v2.yaml, a toy pilot S, the toy corpus, and freeze point 3 not begun."""
    golden = tmp_path / "golden"
    golden.mkdir()
    dump_golden(v2_doc(), golden / "v2.yaml")
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    (pilot / "sufficiency.json").write_text(json.dumps(PILOT_S_DOC, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    monkeypatch.setattr(v3, "PILOT", pilot)
    forbids: list[int] = []

    def forbid(fp, what, stage=None, files=None):
        forbids.append(fp)

    from raglab import freeze

    monkeypatch.setattr(freeze, "forbid", forbid)
    return SimpleNamespace(golden=golden, corpus=toy_corpus(), tmp=tmp_path, forbids=forbids,
                           v2_bytes=(golden / "v2.yaml").read_bytes(), pilot=pilot)


def build(world, name: str) -> tuple[dict, Path]:
    out = world.tmp / name
    manifest = v3.cmd_golden_pool(out, golden=world.golden, corpus=world.corpus)
    return manifest, out / "pool-manifest.json"


def graded(sheet: str, grades: dict[tuple[str, str], int], default: int = 0) -> list[dict]:
    """What an agent returns for a worksheet: every candidate graded once."""
    entries = json.loads(Path(sheet).read_text(encoding="utf-8"))
    return [{"question": e["id"], "location": c["location"], "grade": grades.get((e["id"], c["location"]), default)}
            for e in entries for c in e["candidates"]]


def runs(manifest: dict, grades: dict[tuple[str, str], int] | None = None, **changes) -> list[dict]:
    return [{"label": s["label"], "agent_id": f"agent-{s['label']}", "model": v3.JUDGE_MODEL,
             "prompt_sha256": manifest["prompt"]["sha256"], "graded": graded(s["path"], grades or {})} | changes
            for s in manifest["worksheets"]]


def save(world, name: str, obj) -> Path:
    path = world.tmp / name
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def merge(world, manifest_path: Path, returned: list | None, rejudged: tuple = ()) -> dict:
    graded_path = None if returned is None else save(world, f"runs-{len(list(world.tmp.iterdir()))}.json", returned)
    again = [save(world, f"again-{n}-{len(list(world.tmp.iterdir()))}.json", r) for n, r in enumerate(rejudged)]
    return v3.cmd_golden_merge_pool(manifest_path, graded_path, again, golden=world.golden)


def labels_of(path: Path) -> dict[str, dict[str, int]]:
    return {q.id: dict(q.judgments) for q in load_golden(path).questions}


V2_LABELS = {q["id"]: dict(q["judgments"]) for q in QUESTIONS}
ROUND_1 = [
    {"question": "q001", "location": FROST, "windows": ["hhr-4.8k-med", "hhr-9.6k-med"]},
    {"question": "q001", "location": HARVEST, "windows": ["hhr-9.6k-med"]},
    {"question": "q001", "location": MULCH, "windows": ["hhr-4.8k-med", "hhr-2.4k-med", "hhr-9.6k-med"]},
    {"question": "q001", "location": PESTS, "windows": ["hybrid-4.8k-med"]},
    {"question": "q001", "location": TOOLS, "windows": ["bm25-4.8k-med"]},
    {"question": "q002", "location": PESTS, "windows": ["hhr-4.8k-med", "hhr-2.4k-med", "hhr-9.6k-med",
                                                        "masked-4.8k-med"]},
    {"question": "q003", "location": COMPOST, "windows": ["hhr-9.6k-med", "masked-4.8k-med"]},
]
ROUND_1_GRADES = {("q001", MULCH): 1, ("q002", PESTS): 2, ("q003", COMPOST): 2}  # every other one: 0
ROUND_2 = [{"question": "q002", "location": FROST, "windows": ["oracle-4.8k-med"]},
           {"question": "q003", "location": TOOLS, "windows": ["masked-4.8k-med"]}]


# ---------------------------------------------------------------------------------------------------- the pool


def test_the_toy_windows_are_laid_out_as_described() -> None:
    corpus = toy_corpus()
    w, index = corpus.windows, corpus.index

    def delivered(name, qid, answering=frozenset(), target=None):
        spans = w.window(CONDITIONS[name], TEXT[qid], answering, target)
        return None if spans is None else {r.location for s in spans for r, _ in index.retrieved_by(*s)} - {ROWS}

    assert delivered("hhr-2.4k-med", "q001") == {MULCH}
    assert delivered("hhr-4.8k-med", "q001") == {MULCH, FROST}
    assert delivered("hhr-9.6k-med", "q001") == {MULCH, FROST, HARVEST}
    assert delivered("masked-4.8k-med", "q001", frozenset({SEEDS}), SEEDS) is None
    assert delivered("hhr-9.6k-med", "q002") == {WATERING, PESTS}
    assert delivered("oracle-4.8k-med", "q002", frozenset({WATERING}), WATERING) == {WATERING}
    assert delivered("oracle-4.8k-med", "q002", frozenset({WATERING, PESTS}), WATERING) == {WATERING, PESTS, FROST}
    assert delivered("hhr-9.6k-med", "q003") == {PRUNING, COMPOST}
    assert delivered("masked-4.8k-med", "q003", frozenset({PRUNING}), PRUNING) == {COMPOST}
    assert delivered("masked-4.8k-med", "q003", frozenset({PRUNING, COMPOST}), PRUNING) == {TOOLS}


def test_the_pool_is_every_section_the_seven_windows_deliver_that_v2_left_unjudged(world) -> None:
    assert v3.POOL_CONDITIONS == ("hhr-4.8k-med", "bm25-4.8k-med", "hybrid-4.8k-med", "hhr-2.4k-med",
                                  "hhr-9.6k-med", "masked-4.8k-med", "oracle-4.8k-med")
    v2 = load_golden(world.golden / "v2.yaml")
    items = v3.golden_pool(v2.questions, V2_LABELS, world.corpus.windows, world.corpus.index)
    assert items == ROUND_1
    pooled = {(i["question"], i["location"]) for i in items}
    assert ("q001", WATERING) not in pooled  # only the baseline's window holds it: S decides the baseline's
    assert ("q001", SOIL) not in pooled and ("q001", ROWS) not in pooled  # judged in v2 (1 and 0)
    assert not any(loc == q["target"] for q in QUESTIONS for qid, loc in pooled if qid == q["id"])


def test_only_grade_2_sections_shape_the_masked_and_oracle_pool_windows(world) -> None:
    questions = load_golden(world.golden / "v2.yaml").questions

    def pooled(grade: int) -> set[tuple[str, str]]:
        labels = V2_LABELS | {"q002": V2_LABELS["q002"] | {PESTS: grade},
                              "q003": V2_LABELS["q003"] | {COMPOST: grade}}
        return {(i["question"], i["location"])
                for i in v3.golden_pool(questions, labels, world.corpus.windows, world.corpus.index)}

    assert {("q002", FROST), ("q003", TOOLS)} <= pooled(2)  # ROUND_2: oracle and masked windows on grade-2 sections
    assert not {("q002", FROST), ("q003", TOOLS)} & pooled(1)  # a grade-1 section is neither masked nor the oracle's


def test_the_pool_and_its_worksheets_are_the_same_every_time(world) -> None:
    first, _ = build(world, "a")
    world.corpus = toy_corpus()  # fresh rankings and windows
    second, _ = build(world, "b")
    assert first["items"] == second["items"] == ROUND_1
    assert first["base_labels_sha256"] == second["base_labels_sha256"] == v3.labels_sha256(V2_LABELS)
    for a, b in zip(first["worksheets"], second["worksheets"], strict=True):
        assert Path(a["path"]).read_bytes() == Path(b["path"]).read_bytes() and a["sha256"] == b["sha256"]
        entries = json.loads(Path(a["path"]).read_text(encoding="utf-8"))
        assert v3.worksheet_sha256(entries) == a["sha256"] == v3.sha256_of(Path(a["path"]))
    assert v3.labels_sha256({"q2": {"b": 1, "a": 2}, "q1": {}}) == v3.labels_sha256({"q1": {}, "q2": {"a": 2, "b": 1}})


def test_a_pool_worksheet_is_blind_and_carries_what_v2s_did(world) -> None:
    manifest, _ = build(world, "r1")
    (sheet,) = manifest["worksheets"]
    folder = Path(sheet["path"]).parent
    assert sheet["label"] == folder.name == "pool-01" and [p.name for p in folder.iterdir()] == ["worksheet.json"]
    text = Path(sheet["path"]).read_text(encoding="utf-8")
    assert not [w for w in POOL_SHEET_WORDS if w in text.lower()]  # no arm, window, rank or round
    entries = json.loads(text)
    assert [e["id"] for e in entries] == ["q001", "q002", "q003"] == sheet["questions"]  # whole questions, id order
    index, by_id = world.corpus.index, world.corpus.by_id
    for e in entries:
        q = next(q for q in QUESTIONS if q["id"] == e["id"])
        assert set(e) == {"id", "question", "answers", "candidates"} and e["question"] == q["question"]
        # Every section already confirmed to answer, in full (v2's way), only to show what the question asks.
        assert e["answers"] == {loc: v3.section_text(by_id, index, loc)
                                for loc in sorted(loc for loc, g in q["judgments"].items() if g == 2)}
        assert [c["location"] for c in e["candidates"]] == sorted(
            i["location"] for i in ROUND_1 if i["question"] == e["id"])
        for c in e["candidates"]:
            assert set(c) == {"location", "heading_path", "text"}
            assert c["text"] == v3.section_text(by_id, index, c["location"])  # the full body
            assert c["heading_path"] == " > ".join(index.get(c["location"]).heading_path)
    assert sheet["entries"] == 3 and sheet["items"] == len(ROUND_1)


def test_each_run_gets_the_frozen_pool_prompt_word_for_word(world) -> None:
    manifest, _ = build(world, "r1")
    prompt = (v3.PROMPTS / "v2-pool-judge.md").read_text(encoding="utf-8")
    assert manifest["prompt"] == {"name": "v2-pool-judge.md", "sha256": v3.sha256_of(v3.PROMPTS / "v2-pool-judge.md")}
    assert manifest["judge_model"] == "claude-opus-5-5"
    for s in manifest["worksheets"]:
        assert s["instruction"] == prompt.replace("{input}", s["path"])
        assert s["instruction"].startswith(prompt.split("{input}")[0]) and "{input}" not in s["instruction"]


def test_batches_hold_whole_questions_in_id_order_and_close_at_the_item_threshold(monkeypatch) -> None:
    assert v3.POOL_BATCH_ITEMS == 60  # v2's rule
    sizes = (("q003", 1), ("q001", 5), ("q002", 1))
    items = [{"question": q, "location": f"p#{n}"} for q, k in sizes for n in range(k)]
    assert v3.pool_batches(items) == [["q001", "q002", "q003"]]
    monkeypatch.setattr(v3, "POOL_BATCH_ITEMS", 3)
    assert v3.pool_batches(items) == [["q001"], ["q002", "q003"]]  # q001 alone reaches 3; the rest close the round
    monkeypatch.setattr(v3, "POOL_BATCH_ITEMS", 5)
    assert v3.pool_batches(items) == [["q001"], ["q002", "q003"]]  # landing exactly on the threshold closes a batch
    monkeypatch.setattr(v3, "POOL_BATCH_ITEMS", 6)
    assert v3.pool_batches(items) == [["q001", "q002"], ["q003"]]
    assert v3.pool_batches([]) == []


def test_worksheets_go_into_an_empty_folder_outside_the_project(world) -> None:
    with pytest.raises(v3.AnnotationError, match="outside the project"):
        v3.cmd_golden_pool(v3.STAGE / "pool-sheets", golden=world.golden, corpus=world.corpus)
    used = world.tmp / "used"
    used.mkdir()
    (used / "old.json").write_text("[]")
    with pytest.raises(v3.AnnotationError, match="isn't an empty folder"):
        v3.cmd_golden_pool(used, golden=world.golden, corpus=world.corpus)


def test_the_pool_refuses_a_golden_set_labelled_on_another_corpus(world) -> None:
    world.corpus = v3.PoolCorpus(CorpusLock("toy/garden", "toy-1.0", "0" * 40, "f" * 64), world.corpus.by_id,
                                 world.corpus.index, world.corpus.windows)
    with pytest.raises(v3.AnnotationError, match="doesn't match the pinned corpus"):
        build(world, "r1")


# ---------------------------------------------------------------------------------------------------- the checker


def good_run(world) -> tuple[dict, dict, set]:
    manifest, _ = build(world, "r1")
    (run,) = runs(manifest, ROUND_1_GRADES)
    expected = {(i["question"], i["location"]) for i in manifest["items"]}
    return manifest, run, expected


@pytest.mark.parametrize("change, problem", [
    (lambda r: "not a run", "not a run"),
    (lambda r: {k: v for k, v in r.items() if k != "model"}, "exactly the keys"),
    (lambda r: r | {"note": "x"}, "exactly the keys"),
    (lambda r: r | {"agent_id": " "}, "no agent id"),
    (lambda r: r | {"agent_id": None}, "no agent id"),
    (lambda r: r | {"model": "claude-haiku-5-5"}, "not claude-opus-5-5"),
    (lambda r: r | {"prompt_sha256": "0" * 64}, "wasn't built from the frozen v2-pool-judge.md"),
    (lambda r: r | {"graded": {"q001": 2}}, "graded must be a list"),
    (lambda r: r | {"graded": r["graded"] + ["q001"]}, "grade #8 isn't"),
    (lambda r: r | {"graded": r["graded"] + [{"question": ["q001"], "location": SOIL, "grade": 1}]}, "grade #8 isn't"),
    (lambda r: r | {"graded": [dict(r["graded"][0], note="An invented note")] + r["graded"][1:]}, "grade #1 isn't"),
    (lambda r: r | {"graded": [{"question": "q001", "location": FROST}] + r["graded"][1:]}, "grade #1 isn't"),
    (lambda r: r | {"graded": r["graded"] + [{"question": "q001", "location": SOIL, "grade": 1}]}, "unexpected item"),
    (lambda r: r | {"graded": r["graded"] + [{"question": "q004", "location": MULCH, "grade": 1}]}, "unexpected item"),
    (lambda r: r | {"graded": r["graded"] + r["graded"][:1]}, "graded twice"),
    (lambda r: r | {"graded": r["graded"][1:]}, "missing ('q001'"),
    *[(lambda r, g=g: r | {"graded": [dict(r["graded"][0], grade=g)] + r["graded"][1:]}, "bad grade")
      for g in (True, False, 2.0, 3, -1, "2", None)],
])
def test_the_checker_refuses_a_run_that_breaks_a_rule(world, change, problem) -> None:
    manifest, run, expected = good_run(world)
    assert v3.check_pool_run(run, expected, manifest["prompt"]["sha256"]) == []
    problems = v3.check_pool_run(change(run), expected, manifest["prompt"]["sha256"])
    assert any(problem in p for p in problems), problems


def test_runs_are_settled_per_worksheet_and_only_a_failed_batch_is_judged_again(world) -> None:
    manifest, run, expected = good_run(world)
    sha = manifest["prompt"]["sha256"]
    want = {"pool-01": expected}
    assert v3.settle_pool_runs(want, [run], [], sha) == ({"pool-01": run}, [], [])
    _, _, problems = v3.settle_pool_runs(want, [run, run, dict(run, label="pool-09")], [], sha)
    assert "pool-01: returned twice" in problems and any("no worksheet of this round: 'pool-09'" in p for p in problems)
    assert v3.settle_pool_runs(want, [], [], sha)[2] == ["pool-01: no run returned"]
    _, _, problems = v3.settle_pool_runs(want, [run], [[run]], sha)
    assert problems == ["pool-01: passed validation; only a batch that failed is judged again"]
    _, _, problems = v3.settle_pool_runs(want, [], [[run]], sha)
    assert problems[0] == "pool-01: judged again but has no first run; put its first run in --graded"
    broken = dict(run, graded=run["graded"][:1])
    settled, log, problems = v3.settle_pool_runs(want, [broken], [[run]], sha)
    assert problems == [] and settled == {"pool-01": run}
    # The first output is logged whole (PLAN.md: "logged with the first output"), beside its SHA-256 and problems.
    assert log == [{"batch": "pool-01", "first_run": broken, "first_run_sha256": v3._run_sha256(broken),
                    "first_run_problems": v3.check_pool_run(broken, expected, sha)[:5] + ["... and 1 more"]}]
    # A re-judge that fails again can be judged again; the chain is logged in order, each with the run it replaced.
    other = dict(run, model="other")
    settled, log, problems = v3.settle_pool_runs(want, [broken], [[other], [run]], sha)
    assert problems == [] and [entry["batch"] for entry in log] == ["pool-01", "pool-01"]
    assert [entry["first_run"] for entry in log] == [broken, other] and settled == {"pool-01": run}
    assert log[1]["first_run_problems"] == ["judged by 'other', not claude-opus-5-5"]


def test_no_agent_judges_two_worksheets_of_one_merge() -> None:
    def run(label: str, agent: object) -> dict:
        return {"label": label, "agent_id": agent}

    def check(label: str, r: object) -> list[str]:
        return [] if r["agent_id"] else ["no agent id"]

    labels = ["w-1", "w-2", "w-3", "w-4"]
    first = [run("w-1", "x"), run("w-2", "y"), run("w-3", " x "), run("w-4", None)]
    _, log, problems = v3.settle_runs(labels, first, [], check, "this test", "--first")
    # The later worksheet is the one that fails; each worksheet gets its own agent.
    assert problems == ["w-3: judged by the agent that judged w-1; each worksheet gets its own agent",
                        "w-4: no agent id"]
    # Judged again by its own agent, it settles; the reused agent's run is logged as the first output.
    settled, log, problems = v3.settle_runs(labels, first, [[run("w-3", "z"), run("w-4", "w")]], check, "this test",
                                            "--first")
    assert problems == [] and [r["agent_id"] for r in settled.values()] == ["x", "y", "z", "w"]
    assert log[0] == {"batch": "w-3", "first_run": first[2], "first_run_sha256": v3._run_sha256(first[2]),
                      "first_run_problems": ["judged by the agent that judged w-1; each worksheet gets its own agent"]}
    # The earlier worksheet passed validation, so it can't be the one judged again.
    _, _, problems = v3.settle_runs(labels, first[:3], [[run("w-1", "z")]], check, "this test", "--first")
    assert "w-1: passed validation; only a batch that failed is judged again" in problems
    # A re-judge by an agent that judged another worksheet fails in its turn.
    _, _, problems = v3.settle_runs(labels[:3], first[:3], [[run("w-3", "y")]], check, "this test", "--first")
    assert problems == ["w-3: judged by the agent that judged w-2; each worksheet gets its own agent"]


def test_no_agent_judges_a_worksheet_after_a_first_run_judged_again_or_another_merges_worksheet() -> None:
    def run(label: str, agent: str, ok: bool = True, aside: bool = False) -> dict:
        return {"label": label, "agent_id": agent, "ok": ok, "aside": aside}

    def check(label: str, r: dict) -> list[str]:
        return [] if r["ok"] else ["broken"]

    def strict(label: str, r: dict) -> list[str]:
        return check(label, r) + (["set aside"] if r["aside"] else [])

    labels = ["w-1", "w-2"]
    # w-1's first run, by x, failed and was judged again by y; x then judged w-2, which fails.
    after = "judged by the agent whose first run of w-1 was judged again; each worksheet gets its own agent"
    _, _, problems = v3.settle_runs(labels, [run("w-1", "x", ok=False), run("w-2", " x ")], [[run("w-1", "y")]],
                                    check, "this test", "--first")
    assert problems == [f"w-2: {after}"]
    # Worksheets count as judged in order: x judged w-1 before the first run of w-2, which was judged again.
    _, log, problems = v3.settle_runs(labels, [run("w-1", "x"), run("w-2", "x", ok=False)], [[run("w-2", "y")]],
                                      check, "this test", "--first")
    assert problems == [] and [r["first_run"]["agent_id"] for r in log] == ["x"]
    # A re-judge comes after every first run of its merge, as it answers one that failed: z, whose first run of the
    # later w-2 failed, had seen w-2 before it judged w-1 again.
    _, _, problems = v3.settle_runs(labels, [run("w-1", "x", ok=False), run("w-2", "z", ok=False)],
                                    [[run("w-2", "y"), run("w-1", "z")]], check, "this test", "--first")
    assert problems == ["w-1: judged by the agent whose first run of w-2 was judged again; each worksheet gets its "
                        "own agent"]
    # A batch's own agent may judge it again: it saw no other worksheet.
    _, _, problems = v3.settle_runs(["w-1"], [run("w-1", "x", ok=False)], [[run("w-1", " x ")]], check, "this test",
                                    "--first")
    assert problems == []
    # Every worksheet another merge recorded comes first: no agent of `taken` judges one of these.
    taken = {"t": "judged by the agent that judged pool-01"}
    _, _, problems = v3.settle_runs(labels, [run("w-1", "t"), run("w-2", "z")], [], check, "this test", "--first",
                                    taken=taken)
    assert problems == ["w-1: judged by the agent that judged pool-01; each worksheet gets its own agent"]
    provenance = {"worksheets": [{"label": "pool-01", "agent_id": "a"}, {"label": "keys-01", "agent_id": "b"}],
                  "rejudged": [{"batch": "pool-01", "first_run": {"agent_id": " c "}},
                               {"batch": "keys-01", "first_run": {"agent_id": "d"}},
                               {"batch": "pool-01", "first_run": "not a run"}]}
    assert v3.agents_taken(provenance, {"keys-01"}) == {
        "a": "judged by the agent that judged pool-01", "c": "judged by the agent whose first run of pool-01 was "
                                                             "judged again"}
    # A run failing only `strict`'s rules (a key the trim sets aside) is judged again once per batch, not again and
    # again; a run failing `check` may always be.
    once = [[run("w-1", "q", aside=True)], [run("w-1", "r")]]
    _, _, problems = v3.settle_runs(["w-1"], [run("w-1", "p", aside=True)], once, check, "this test", "--first",
                                    strict=strict)
    assert problems == ["w-1: passed validation; only a batch that failed is judged again"]
    settled, log, problems = v3.settle_runs(["w-1"], [run("w-1", "p", ok=False)], once, check, "this test",
                                            "--first", strict=strict)
    assert problems == [] and settled["w-1"]["agent_id"] == "r"
    assert [r["first_run_problems"] for r in log] == [["broken"], ["set aside"]]


def test_of_two_runs_by_one_agent_the_one_judged_later_fails_first_runs_before_re_judges() -> None:
    def run(label: str, agent: str, ok: bool = True) -> dict:
        return {"label": label, "agent_id": agent, "ok": ok}

    def check(label: str, r: dict) -> list[str]:
        return [] if r["ok"] else ["broken"]

    def settled(first: list[dict], *again: list[dict]) -> tuple[dict, list[dict], list[str]]:
        return v3.settle_runs(["w-1", "w-2"], first, list(again), check, "this test", "--first")

    def agents(kept: dict) -> dict:
        return {label: r["agent_id"] for label, r in kept.items()}

    # First runs count in their worksheets' order, whatever order they are returned in.
    assert settled([run("w-2", "x"), run("w-1", "x")])[2] == [
        "w-2: judged by the agent that judged w-1; each worksheet gets its own agent"]
    # z judged w-2, whose run passes, then w-1 again once w-1's first run failed: a re-judge comes after every first
    # run of its merge, so the re-judge is the run z judged second, and the one that fails.
    first = [run("w-1", "x", ok=False), run("w-2", "z")]
    assert settled(first, [run("w-1", "z")])[2] == [
        "w-1: judged by the agent that judged w-2; each worksheet gets its own agent"]
    # w-1 judged again by an agent of its own settles it, whether z's re-judge passed its check or not; w-2 keeps its
    # first run, which no other worksheet's run came before.
    for z_run in (run("w-1", "z"), run("w-1", "z", ok=False)):
        kept, log, problems = settled(first, [z_run], [run("w-1", "y")])
        assert problems == [] and agents(kept) == {"w-1": "y", "w-2": "z"}
        assert [(r["batch"], r["first_run"]["agent_id"]) for r in log] == [("w-1", "x"), ("w-1", "z")]
    # Re-judges count in the order they are applied, across re-judge files and within one: z judged w-1 again, then
    # w-2, so w-2's re-judge fails, and once it is judged again in turn the merge goes through.
    first = [run("w-1", "x", ok=False), run("w-2", "y", ok=False)]
    shared = "judged by the agent that judged w-1; each worksheet gets its own agent"
    assert settled(first, [run("w-1", "z")], [run("w-2", "z")])[2] == [f"w-2: {shared}"]
    assert settled(first, [run("w-1", "z"), run("w-2", "z")])[2] == [f"w-2: {shared}"]
    kept, log, problems = settled(first, [run("w-1", "z")], [run("w-2", "z")], [run("w-2", "v")])
    assert problems == [] and agents(kept) == {"w-1": "z", "w-2": "v"}
    assert [r["first_run_problems"] for r in log] == [["broken"], ["broken"], [shared]]
    # A run stands where it was judged, not where it was replaced: y judged w-1, then w-2, so only w-2's first run
    # carries what y saw, though w-2 was judged again before w-1 was.
    first = [run("w-1", "y", ok=False), run("w-2", "y", ok=False)]
    kept, log, problems = settled(first, [run("w-2", "u")], [run("w-1", "t")])
    assert problems == [] and [r["first_run_problems"] for r in log] == [
        ["broken", "judged by the agent that judged w-1; each worksheet gets its own agent"], ["broken"]]


@pytest.mark.parametrize("found, shared", [(1, False), (0, True), (1, True), (4, True), (5, False), (5, True),
                                           (6, False), (9, True)])
def test_verify_takes_a_first_runs_problems_as_settle_runs_logs_them_and_nothing_else(found, shared) -> None:
    problems = [f"problem {n} (invented)" for n in range(1, found + 1)]
    first = {"label": "w-2", "agent_id": "x" if shared else "y", "broken": True}
    _, log, bad = v3.settle_runs(["w-1", "w-2"], [{"label": "w-1", "agent_id": "x"}, first],
                                 [[{"label": "w-2", "agent_id": "z"}]],
                                 lambda label, run: problems if run.get("broken") else [], "the toy", "--runs")
    logged = log[0]["first_run_problems"]
    # The check's first five problems, how many more, then the one with the run's agent, which is never cut.
    shown = problems[:5] + [f"... and {found - 5} more"] * (found > 5)
    agent = "judged by the agent that judged w-1; each worksheet gets its own agent"
    assert bad == [] and logged == shown + [agent] * shared
    assert v3._as_logged(problems, logged)
    assert v3._as_logged(problems, shown + ["judged by the agent whose first run of w-1 was judged again; each "
                                            "worksheet gets its own agent"])
    assert not v3._as_logged(problems, ["An invented problem"])
    assert not v3._as_logged(problems, logged + ["An invented problem"])
    assert not v3._as_logged(problems, shown + ["An invented reason; each worksheet gets its own agent"])
    assert not v3._as_logged(problems, shown + ["An invented problem", agent])
    assert not found or not v3._as_logged(problems, [agent, *shown])  # the agent's problem comes last
    # and after how many more, so it is never taken for one problem more
    assert not v3._as_logged([*problems, "another problem (invented)"], logged)
    assert not v3._as_logged(problems, problems + ["An invented problem"])
    assert not v3._as_logged(problems, "problem 1 (invented)")
    if found >= 2:  # in the order the check lists them
        assert not v3._as_logged(problems, [logged[1], logged[0], *logged[2:]])


def test_worksheets_past_99_are_taken_in_the_order_of_their_numbers() -> None:
    # Trims' key worksheets are numbered after the batches, past keys-99 with 98 questions. keys-99's first run came
    # before keys-100's, which failed on keys-99's agent and was judged again: verify takes what settle_runs writes.
    def run(label: str, agent: str) -> dict:
        return {"label": label, "agent_id": agent, "prompt_sha256": "p" * 64}

    labels = ["keys-99", "keys-100"]
    kept, log, problems = v3.settle_runs(labels, [run("keys-99", "agent-a"), run("keys-100", "agent-a")],
                                         [[run("keys-100", "agent-b")]], lambda label, r: [], "the toy", "--nuggets")
    assert problems == [] and [r["batch"] for r in log] == ["keys-100"]
    sheets = [{"label": label, "sha256": "s" * 64, "entries": 1} for label in labels]
    worksheets, rejudged = v3.runs_recorded({}, (), sheets, kept, log, "p" * 64)
    rule = v3.SheetRule("s" * 64, 1, lambda r, every: [])
    found, _, _ = v3._verify_provenance({"worksheets": worksheets, "rejudged": rejudged},
                                        {"keys": dict.fromkeys(labels, rule)}, SimpleNamespace(fingerprint="f"))
    assert [p for p in found if "agent" in p] == []


def test_two_batches_judged_again_by_crossing_agents_settle_in_no_order() -> None:
    # w-1 is judged again by c, which fails, then by a; w-2 by a, which fails, then by c. Each run kept by a or c must
    # come after its own batch's failed re-judge and before the other batch's by its agent, so in whatever order the
    # four re-judges are applied, one kept run follows the other worksheet's run by its agent, and fails.
    def run(label: str, agent: str, ok: bool = True) -> dict:
        return {"label": label, "agent_id": agent, "ok": ok}

    first = [run("w-1", "x", ok=False), run("w-2", "y", ok=False)]
    for ones in itertools.combinations(range(4), 2):  # where w-1's two re-judges fall among the four
        w1, w2 = iter([run("w-1", "c", ok=False), run("w-1", "a")]), iter([run("w-2", "a", ok=False), run("w-2", "c")])
        files = [[next(w1) if n in ones else next(w2)] for n in range(4)]
        _, _, problems = v3.settle_runs(["w-1", "w-2"], first, files, lambda label, r: [] if r["ok"] else ["broken"],
                                        "this test", "--first")
        assert problems and all(p.endswith("; each worksheet gets its own agent") for p in problems)


# ---------------------------------------------------------------------------------------------------- the merge


def test_the_merge_writes_v2_plus_the_grades_at_version_3(world) -> None:
    manifest, path = build(world, "r1")
    returned = runs(manifest, ROUND_1_GRADES)
    summary = merge(world, path, returned)
    assert summary == {"round": 1, "added": 7, "grades": {0: 4, 1: 1, 2: 2}, "rejudged": []}
    v3_path = world.golden / "v3.yaml"
    loaded = load_golden(v3_path)
    assert loaded.version == 3 and (world.golden / "v2.yaml").read_bytes() == world.v2_bytes
    additions = {}
    for g in returned[0]["graded"]:
        additions.setdefault(g["question"], {})[g["location"]] = g["grade"]
    for q in loaded.questions:  # every v2 label unchanged; the rest is exactly the round's grades
        assert {loc: g for loc, g in q.judgments.items() if loc in V2_LABELS[q.id]} == V2_LABELS[q.id]
        assert {loc: g for loc, g in q.judgments.items() if loc not in V2_LABELS[q.id]} == additions.get(q.id, {})
    # The writer is golden.merge_judgments(v2.raw, additions) at version 3, then golden.dump_golden.
    data, _, _ = merge_judgments(load_golden(world.golden / "v2.yaml").raw, additions)
    data["version"] = 3
    dump_golden(data, world.tmp / "expected.yaml")
    assert v3_path.read_bytes() == (world.tmp / "expected.yaml").read_bytes()
    assert world.forbids == [3]  # freeze point 3 checked before writing


def test_the_merge_records_the_round_in_v3_provenance(world) -> None:
    manifest, path = build(world, "r1")
    (run,) = runs(manifest, ROUND_1_GRADES)
    merge(world, path, [run])
    raw = (world.golden / "v3-provenance.json").read_text(encoding="utf-8")
    prov = json.loads(raw)
    assert raw == json.dumps(prov, indent=1, sort_keys=True, ensure_ascii=False) + "\n"  # the P form
    assert prov["pool"] == {"rounds": [{"round": 1, "items": ROUND_1, "worksheets": ["pool-01"]}]}
    sheet = manifest["worksheets"][0]
    assert prov["worksheets"] == [{"label": "pool-01", "sha256": sheet["sha256"], "entries": 3,
                                   "prompt_sha256": manifest["prompt"]["sha256"], "agent_id": "agent-pool-01",
                                   "run_sha256": v3._run_sha256(run), "run": run}]  # whole, as a first run is logged
    assert prov["rejudged"] == [] and prov["prompts"] == {"v2-pool-judge.md": manifest["prompt"]["sha256"]}
    assert prov["judge_model"] == "claude-opus-5-5" and prov["corpus_fingerprint"] == FINGERPRINT
    assert prov["plan_sha256"] == v3.sha256_of(v3.STAGE / "PLAN.md")
    assert prov["annotations_sha256"] == v3.sha256_of(Path(v3.__file__).resolve())
    assert not list(world.golden.glob("*.tmp"))


def test_the_merge_keeps_the_provenance_parts_other_merges_wrote(world) -> None:
    taken = {"label": "sufficiency-01", "agent_id": "s1", "model": "claude-opus-5-5", "prompt_sha256": "a" * 64,
             "verdicts": []}
    other = {"sufficiency": {"items": {}, "repeats": {}, "worksheets": {},
                             "pilot": {"pilot/sufficiency.json": "d" * 64}},
             "prompts": {"v3-sufficiency.md": "a" * 64},
             "worksheets": [{"label": "sufficiency-01", "sha256": "b" * 64, "entries": 8, "prompt_sha256": "a" * 64,
                             "agent_id": "s1", "run_sha256": v3._run_sha256(taken), "run": taken}],
             "rejudged": [{"batch": "sufficiency-01", "first_run": {"label": "sufficiency-01", "verdicts": []},
                           "first_run_sha256": "c" * 64, "first_run_problems": ["x"]}]}
    v3.write_pretty(world.golden / "v3-provenance.json", other)
    manifest, path = build(world, "r1")
    merge(world, path, runs(manifest, ROUND_1_GRADES))
    prov = json.loads((world.golden / "v3-provenance.json").read_text(encoding="utf-8"))
    assert prov["sufficiency"] == other["sufficiency"] and prov["rejudged"] == other["rejudged"]
    assert [w["label"] for w in prov["worksheets"]] == ["pool-01", "sufficiency-01"]
    assert prov["worksheets"][1] == other["worksheets"][0]
    assert set(prov["prompts"]) == {"v2-pool-judge.md", "v3-sufficiency.md"}


def test_a_failed_batch_is_merged_only_once_judged_again_whole_and_the_first_run_is_logged(world) -> None:
    manifest, path = build(world, "r1")
    (good,) = runs(manifest, ROUND_1_GRADES)
    bad = dict(good, graded=[dict(g, grade=True) if g["location"] == MULCH else g for g in good["graded"]])
    with pytest.raises(v3.AnnotationError, match="judge these batches again") as e:
        merge(world, path, [bad])
    assert "bad grade" in str(e.value) and not (world.golden / "v3.yaml").exists()
    with pytest.raises(v3.AnnotationError, match="only a batch that failed is judged again"):
        merge(world, path, [good], rejudged=([good],))
    summary = merge(world, path, [bad], rejudged=([good],))
    assert summary["rejudged"] == ["pool-01"]
    prov = json.loads((world.golden / "v3-provenance.json").read_text(encoding="utf-8"))
    assert prov["rejudged"] == [{"batch": "pool-01", "first_run": bad, "first_run_sha256": v3._run_sha256(bad),
                                 "first_run_problems": [f"bad grade for ('q001', '{MULCH}'): True"]}]
    # The first output is in the committed record itself, not only its hash: the run files stay outside the project.
    assert v3._run_sha256(prov["rejudged"][0]["first_run"]) == prov["rejudged"][0]["first_run_sha256"]
    assert labels_of(world.golden / "v3.yaml")["q001"][MULCH] == 1  # the re-judged run's grade is merged


def test_each_pool_worksheet_is_judged_by_its_own_agent(world, monkeypatch) -> None:
    monkeypatch.setattr(v3, "POOL_BATCH_ITEMS", 3)
    manifest, path = build(world, "r1")
    assert [s["questions"] for s in manifest["worksheets"]] == [["q001"], ["q002", "q003"]]
    good = runs(manifest, ROUND_1_GRADES)
    reused = [good[0], dict(good[1], agent_id=good[0]["agent_id"])]
    shared = "judged by the agent that judged pool-01; each worksheet gets its own agent"
    with pytest.raises(v3.AnnotationError, match=f"judge these batches again .*\n  pool-02: {shared}"):
        merge(world, path, reused)
    assert not (world.golden / "v3.yaml").exists()
    summary = merge(world, path, reused, rejudged=([good[1]],))  # pool-02 judged again, by its own agent
    assert summary["rejudged"] == ["pool-02"]
    prov = json.loads((world.golden / "v3-provenance.json").read_text(encoding="utf-8"))
    assert prov["rejudged"] == [{"batch": "pool-02", "first_run": reused[1],
                                 "first_run_sha256": v3._run_sha256(reused[1]), "first_run_problems": [shared]}]
    assert [w["agent_id"] for w in prov["worksheets"]] == ["agent-pool-01", "agent-pool-02"]


def test_no_pool_worksheet_is_judged_by_an_agent_an_earlier_round_recorded(world) -> None:
    first, path = build(world, "r1")
    merge(world, path, runs(first, ROUND_1_GRADES))
    second, path2 = build(world, "r2")
    with pytest.raises(v3.AnnotationError, match="\n  pool-02: judged by the agent that judged pool-01; each "
                                                 "worksheet gets its own agent$"):
        merge(world, path2, runs(second, {("q002", FROST): 1}, agent_id="agent-pool-01"))
    merge(world, path2, runs(second, {("q002", FROST): 1}))
    merge(world, path2, runs(second, {("q002", FROST): 1}))  # merged again: the round's own agents don't count


def test_runs_holding_nan_infinity_or_a_lone_surrogate_are_refused_before_anything_is_written(world) -> None:
    manifest, path = build(world, "r1")
    (good,) = runs(manifest, ROUND_1_GRADES)
    nan = dict(good, graded=[dict(g, grade=float("nan")) if g["location"] == MULCH else g for g in good["graded"]])
    infinite = dict(good, graded=[dict(g, grade=float("inf")) for g in good["graded"]])
    lone = dict(good, agent_id="agent-\ud800")  # valid JSON text, but no UTF-8 file can hold it
    # A failed first run is logged whole in v3-provenance.json, which holds only UTF-8 JSON: such a run is refused
    # on reading, so the merge never stops between its two writes.
    with pytest.raises(v3.AnnotationError, match=r"the returned runs .* holds NaN, Infinity or a lone surrogate "
                                                 r"\(\\ud800-\\udfff\), which UTF-8 JSON can't hold: save"):
        merge(world, path, [nan], rejudged=([good],))
    with pytest.raises(v3.AnnotationError, match="the re-judged runs .* holds NaN, Infinity or a lone surrogate"):
        merge(world, path, [good], rejudged=([infinite],))
    with pytest.raises(v3.AnnotationError, match="the returned runs .* holds NaN, Infinity or a lone surrogate"):
        merge(world, path, [lone], rejudged=([good],))
    assert not (world.golden / "v3.yaml").exists() and not (world.golden / "v3-provenance.json").exists()


def test_json_nested_too_deep_is_refused_as_invalid(world) -> None:
    _, path = build(world, "r1")
    deep = world.tmp / "deep.json"
    deep.write_text("[" * 1_000_000 + "]" * 1_000_000, encoding="utf-8")
    with pytest.raises(v3.AnnotationError, match="the returned runs .*deep.json isn't valid JSON"):
        v3.cmd_golden_merge_pool(path, deep, [], golden=world.golden)


@pytest.mark.parametrize("obj", [{"a": float("nan")}, {"a": "\ud800"}])
def test_a_write_that_fails_leaves_no_tmp_file_and_the_old_file_in_place(tmp_path, obj) -> None:
    target = tmp_path / "v3-keys.json"
    target.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError):  # NaN, or a lone surrogate UTF-8 can't encode (a UnicodeEncodeError)
        v3.write_pretty(target, obj)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["v3-keys.json"]
    assert target.read_text(encoding="utf-8") == "{}\n"


def test_no_v2_label_is_ever_graded_again_or_changed(world) -> None:
    manifest, path = build(world, "r1")
    (run,) = runs(manifest, ROUND_1_GRADES)
    regraded = dict(run, graded=run["graded"] + [{"question": "q001", "location": SOIL, "grade": 2}])
    with pytest.raises(v3.AnnotationError, match="unexpected item"):
        merge(world, path, [regraded])
    merge(world, path, [run])
    # A v2 label changed in v3.yaml by hand is found before the next round is drawn.
    data = load_golden(world.golden / "v3.yaml").raw
    edited = json.loads(json.dumps(data))
    edited["questions"][0]["judgments"][SOIL] = 2
    dump_golden(edited, world.golden / "v3.yaml")
    with pytest.raises(v3.AnnotationError, match=f"v2's label on {SOIL} changed"):
        build(world, "r2")


def test_v3_must_be_v2_plus_the_recorded_rounds_before_a_round_is_drawn(world) -> None:
    dump_golden(dict(v2_doc(), version=3), world.golden / "v3.yaml")
    with pytest.raises(v3.AnnotationError, match="records no pool round"):
        build(world, "r1")
    (world.golden / "v3.yaml").unlink()
    manifest, path = build(world, "r1")
    merge(world, path, runs(manifest, ROUND_1_GRADES))
    data, _, _ = merge_judgments(load_golden(world.golden / "v3.yaml").raw, {"q003": {HARVEST: 0}})
    dump_golden(data, world.golden / "v3.yaml")
    with pytest.raises(v3.AnnotationError, match=f"q003: {HARVEST} is graded but no recorded round pooled it"):
        build(world, "r2")


def test_a_pooled_section_whose_grade_v3_lost_stops_the_next_round(world) -> None:
    manifest, path = build(world, "r1")
    merge(world, path, runs(manifest, ROUND_1_GRADES))
    data = json.loads(json.dumps(load_golden(world.golden / "v3.yaml").raw))
    del next(q for q in data["questions"] if q["id"] == "q001")["judgments"][MULCH]
    dump_golden(data, world.golden / "v3.yaml")
    with pytest.raises(v3.AnnotationError, match=f"q001: {MULCH} was pooled but isn't graded\nMerge the last round "
                                                 r"again \(golden-merge-pool\)"):
        build(world, "r2")  # never pooled again: its grade is restored, not judged anew
    assert not (world.tmp / "r2").exists()


@pytest.mark.parametrize("edit", [lambda data: data.update(version=2),
                                  lambda data: data["questions"][1].update(question="When do plants need water?")],
                         ids=["version 2", "a question reworded"])
def test_v3_must_be_version_3_of_v2s_questions_before_a_round_is_drawn(world, edit) -> None:
    manifest, path = build(world, "r1")
    merge(world, path, runs(manifest, ROUND_1_GRADES))
    data = json.loads(json.dumps(load_golden(world.golden / "v3.yaml").raw))
    edit(data)
    dump_golden(data, world.golden / "v3.yaml")
    with pytest.raises(v3.AnnotationError, match="v3.yaml isn't v2 plus the recorded pool rounds' grades:\n  it "
                                                 "isn't version 3 of v2's questions"):
        build(world, "r2")


def test_pool_rounds_must_be_recorded_in_order(world) -> None:
    manifest, path = build(world, "r1")
    merge(world, path, runs(manifest, ROUND_1_GRADES))
    prov = json.loads((world.golden / "v3-provenance.json").read_text(encoding="utf-8"))
    (first,) = prov["pool"]["rounds"]
    for rounds in ([dict(first, round=2)], [first, dict(first, round=1)], [dict(first, round=True)]):
        v3.write_pretty(world.golden / "v3-provenance.json", prov | {"pool": {"rounds": rounds}})
        with pytest.raises(v3.AnnotationError, match="v3-provenance.json's pool rounds are malformed: restore it "
                                                     "from origin/main"):
            build(world, "r2")


WHOLE_RECORD = {"label": "pool-01", "sha256": "b" * 64, "entries": 1, "prompt_sha256": "a" * 64, "agent_id": "p1",
                "run_sha256": "c" * 64, "run": {"label": "pool-01"}}  # a worksheet's record, its seven keys


@pytest.mark.parametrize("provenance", [[], {"prompts": []}, {"worksheets": {}}, {"worksheets": [{"label": 1}]},
                                        {"rejudged": [{"first_run": {}}]},
                                        {"worksheets": [{k: v for k, v in WHOLE_RECORD.items() if k != "run"}]},
                                        {"worksheets": [dict(WHOLE_RECORD, notes="An invented note")]},
                                        {"worksheets": [dict(WHOLE_RECORD, label=1)]}],
                         ids=["a list", "prompts a list", "worksheets an object", "a label not text", "no batch",
                              "a record without its run", "a record with another key", "a whole record's label"])
def test_a_malformed_provenance_file_is_refused(world, provenance) -> None:
    v3.write_pretty(world.golden / "v3-provenance.json", provenance)
    with pytest.raises(v3.AnnotationError, match="v3-provenance.json is malformed: restore it from origin/main"):
        build(world, "r1")


PRETTY_PROVENANCE = {"worksheets": [WHOLE_RECORD], "rejudged": []}  # a provenance its reader takes (a toy)


@pytest.mark.parametrize("text", [
    json.dumps(PRETTY_PROVENANCE, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    json.dumps(PRETTY_PROVENANCE, indent=1, ensure_ascii=False) + "\n",
    v3.pretty(PRETTY_PROVENANCE).replace("\n", "\r\n"),
    v3.pretty(PRETTY_PROVENANCE)[:-1],
    json.dumps({"worksheets": [dict(WHOLE_RECORD, run={"label": "pool-01", "grade": float("nan")})], "rejudged": []},
               indent=1, sort_keys=True, ensure_ascii=False) + "\n",
    json.dumps({"worksheets": [dict(WHOLE_RECORD, run={"label": "pool-01", "grade": float("inf")})], "rejudged": []},
               indent=1, sort_keys=True, ensure_ascii=False) + "\n",
    json.dumps({"worksheets": [dict(WHOLE_RECORD, agent_id="\ud800")], "rejudged": []},
               indent=1, sort_keys=True) + "\n",
], ids=["another indent", "keys unsorted", "crlf line ends", "no final newline", "nan", "infinity", "lone surrogate"])
def test_a_provenance_file_not_in_the_form_every_merge_writes_is_refused(world, text) -> None:
    v3.write_pretty(world.golden / "v3-provenance.json", PRETTY_PROVENANCE)
    assert v3.read_provenance(world.golden) == PRETTY_PROVENANCE  # the merges' form is taken
    (world.golden / "v3-provenance.json").write_bytes(text.encode("utf-8"))
    with pytest.raises(v3.AnnotationError, match="^v3-provenance.json is malformed: restore it from origin/main$"):
        v3.read_provenance(world.golden)
    with pytest.raises(v3.AnnotationError, match="v3-provenance.json is malformed: restore it from origin/main"):
        build(world, "r1")


def test_a_pool_grade_with_a_field_the_prompt_doesnt_ask_for_is_refused(world) -> None:
    manifest, path = build(world, "r1")
    (run,) = runs(manifest, ROUND_1_GRADES)
    noted = dict(run, graded=[dict(run["graded"][0], note="An invented note")] + run["graded"][1:])
    with pytest.raises(v3.AnnotationError, match=r"pool-01: grade #1 isn't \{question, location, grade\}"):
        merge(world, path, [noted])
    assert not (world.golden / "v3.yaml").exists()
    merge(world, path, [noted], rejudged=([run],))  # judged again, whole
    assert provenance_of(world)["rejudged"][0]["first_run"] == noted


def test_closure_rounds_run_on_the_merged_labels_until_one_finds_nothing_new(world) -> None:
    manifest, path = build(world, "r1")
    merge(world, path, runs(manifest, ROUND_1_GRADES))
    # Pests now answers q002, so the oracle window reaches Frost; Compost answers q003, so the masked window drops
    # it and Tools fits. Nothing else is new: hhr, bm25 and hybrid don't depend on the labels.
    second, path2 = build(world, "r2")
    assert second["round"] == 2 and second["items"] == ROUND_2
    assert [s["label"] for s in second["worksheets"]] == ["pool-02"]  # labels go on from round 1's
    entries = json.loads(Path(second["worksheets"][0]["path"]).read_text(encoding="utf-8"))
    assert list(entries[0]["answers"]) == sorted([WATERING, PESTS])  # the merged answers are shown
    merge(world, path2, runs(second, {("q002", FROST): 1}))
    third, path3 = build(world, "r3")
    assert third["round"] == 3 and third["items"] == [] and third["worksheets"] == []
    summary = merge(world, path3, None)  # nothing to judge: recording the round closes the pool
    assert summary == {"round": 3, "added": 9, "grades": {0: 0, 1: 0, 2: 0}, "rejudged": []}
    with pytest.raises(v3.AnnotationError, match="the pool is closed: round 3 found nothing new"):
        build(world, "r4")
    prov = json.loads((world.golden / "v3-provenance.json").read_text(encoding="utf-8"))
    assert [(r["round"], len(r["items"]), r["worksheets"]) for r in prov["pool"]["rounds"]] == \
        [(1, 7, ["pool-01"]), (2, 2, ["pool-02"]), (3, 0, [])]
    labels = labels_of(world.golden / "v3.yaml")
    assert labels["q002"] == {**V2_LABELS["q002"], PESTS: 2, FROST: 1}
    assert labels["q003"] == {**V2_LABELS["q003"], COMPOST: 2, TOOLS: 0}
    assert labels["q001"] == {**V2_LABELS["q001"], MULCH: 1, FROST: 0, HARVEST: 0, PESTS: 0, TOOLS: 0}


def test_rounds_merge_in_order_and_only_the_last_one_again(world) -> None:
    manifest, path = build(world, "r1")
    returned = runs(manifest, ROUND_1_GRADES)
    merge(world, path, returned)
    files = {n: (world.golden / n).read_bytes() for n in ("v3.yaml", "v3-provenance.json")}
    merge(world, path, returned)  # merged again with the same runs: the same files
    assert {n: (world.golden / n).read_bytes() for n in files} == files
    second, path2 = build(world, "r2")
    # Round 1 merged again with another grade for Pests: round 2's worksheets were drawn on other labels.
    merge(world, path, runs(manifest, {**ROUND_1_GRADES, ("q002", PESTS): 1}))
    with pytest.raises(v3.AnnotationError, match="drawn on other labels"):
        merge(world, path2, runs(second))
    merge(world, path, returned)
    merge(world, path2, runs(second))
    with pytest.raises(v3.AnnotationError, match="Rounds merge in order"):
        merge(world, path, returned)
    third, path3 = build(world, "r3")
    third_manifest = json.loads(path3.read_text(encoding="utf-8"))
    path5 = save(world, "round-5.json", dict(third_manifest, round=5))
    with pytest.raises(v3.AnnotationError, match="round 5's manifest, but 2 rounds are merged"):
        merge(world, path5, None)


def test_no_round_follows_the_one_that_closed_the_pool(world) -> None:
    close_pool(world)  # round 3 found nothing new
    files = {n: (world.golden / n).read_bytes() for n in ("v3.yaml", "v3-provenance.json")}
    last = json.loads((world.tmp / "pool-3" / "pool-manifest.json").read_text(encoding="utf-8"))
    with pytest.raises(v3.AnnotationError, match="the pool closed at round 3, which found nothing new; nothing "
                                                 "follows it"):
        merge(world, save(world, "round-4.json", dict(last, round=4)), None)
    assert {n: (world.golden / n).read_bytes() for n in files} == files
    merge(world, world.tmp / "pool-3" / "pool-manifest.json", None)  # the closing round itself may be merged again
    assert {n: (world.golden / n).read_bytes() for n in files} == files


def test_a_merge_stopped_between_its_two_writes_is_finished_by_merging_the_round_again(world, monkeypatch) -> None:
    manifest, path = build(world, "r1")
    merge(world, path, runs(manifest, ROUND_1_GRADES))
    second, path2 = build(world, "r2")
    returned = runs(second, {("q002", FROST): 1})

    def stop(path, obj):
        raise OSError("stopped")

    with monkeypatch.context() as m:
        m.setattr(v3, "write_pretty", stop)
        with pytest.raises(OSError, match="stopped"):
            merge(world, path2, returned)
    assert labels_of(world.golden / "v3.yaml")["q002"][FROST] == 1  # v3.yaml was written; the provenance wasn't
    with pytest.raises(v3.AnnotationError, match=f"q002: {FROST} is graded but no recorded round pooled it"):
        build(world, "r3")
    merge(world, path2, returned)
    prov = json.loads((world.golden / "v3-provenance.json").read_text(encoding="utf-8"))
    assert [r["round"] for r in prov["pool"]["rounds"]] == [1, 2]
    assert build(world, "r3")[0]["items"] == []
    # An earlier round's grade lost from v3.yaml is refused, never judged again.
    data = json.loads(json.dumps(load_golden(world.golden / "v3.yaml").raw))
    del next(q for q in data["questions"] if q["id"] == "q001")["judgments"][MULCH]
    dump_golden(data, world.golden / "v3.yaml")
    with pytest.raises(v3.AnnotationError, match="lacks grades of the rounds v3-provenance.json records"):
        merge(world, path2, returned)


def test_a_round_1_merge_stopped_between_its_two_writes_is_finished_by_merging_round_1_again(world,
                                                                                           monkeypatch) -> None:
    manifest, path = build(world, "r1")
    returned = runs(manifest, ROUND_1_GRADES)

    def stop(path, obj):
        raise OSError("stopped")

    with monkeypatch.context() as m:
        m.setattr(v3, "write_pretty", stop)
        with pytest.raises(OSError, match="stopped"):
            merge(world, path, returned)
    written = (world.golden / "v3.yaml").read_bytes()  # v3.yaml was written; the provenance wasn't
    assert not (world.golden / "v3-provenance.json").exists()
    with pytest.raises(v3.AnnotationError, match=r"golden/v3.yaml exists but v3-provenance.json records no pool round; "
                                                 r"they are written together, so a merge of round 1 stopped between "
                                                 r"them: merge round 1 again \(golden-merge-pool with its manifest "
                                                 r"and runs\), or restore both from origin/main \(delete v3.yaml if "
                                                 r"origin/main has none\)$"):
        build(world, "r2")
    assert not (world.tmp / "r2").exists()
    merge(world, path, returned)  # what the message says: round 1 again, with its manifest and runs
    assert (world.golden / "v3.yaml").read_bytes() == written
    assert [r["round"] for r in provenance_of(world)["pool"]["rounds"]] == [1]
    build(world, "r2")


def test_the_merge_refuses_a_worksheet_changed_or_lost_after_it_was_written(world) -> None:
    manifest, path = build(world, "r1")
    returned = runs(manifest, ROUND_1_GRADES)
    sheet = Path(manifest["worksheets"][0]["path"])
    sheet.write_text(sheet.read_text(encoding="utf-8").replace("Mulch", "Mulching"), encoding="utf-8")
    with pytest.raises(v3.AnnotationError, match="pool-01: the worksheet is missing or changed"):
        merge(world, path, returned)
    sheet.unlink()
    with pytest.raises(v3.AnnotationError, match="pool-01: the worksheet is missing or changed"):
        merge(world, path, returned)


def test_the_merge_refuses_a_manifest_it_did_not_build(world) -> None:
    manifest, path = build(world, "r1")
    returned = runs(manifest, ROUND_1_GRADES)
    (sheet,) = manifest["worksheets"]
    split = [dict(sheet, questions=["q001"]), dict(sheet, questions=["q002", "q003"])]  # one label on two worksheets
    for broken, message in (({"round": 1}, "isn't a pool manifest"),
                            (dict(manifest, worksheets=split), "not merged: a worksheet label is used twice$"),
                            (dict(manifest, items=manifest["items"] + manifest["items"][:1]), "listed twice"),
                            (dict(manifest, corpus_fingerprint="0" * 64), "another corpus"),
                            (dict(manifest, prompt={"name": "v2-pool-judge.md", "sha256": "0" * 64}), "frozen"),
                            (dict(manifest, judge_model="claude-haiku-5-5"), "frozen"),
                            (dict(manifest, items=manifest["items"] + [
                                {"question": "q004", "location": MULCH, "windows": []}]), "each item's question"),
                            (dict(manifest, items=[dict(manifest["items"][0], windows="hhr-4.8k-med")]),
                             "items must be"),
                            (dict(manifest, worksheets=[dict(manifest["worksheets"][0], questions=[["q001"]])]),
                             "worksheets must be")):
        with pytest.raises(v3.AnnotationError, match=message):
            merge(world, save(world, "broken.json", broken), returned)
    judged = dict(manifest, items=[dict(manifest["items"][0], location=SOIL)] + manifest["items"][1:])
    with pytest.raises(v3.AnnotationError, match="already judged"):
        merge(world, save(world, "judged.json", judged), returned)
    assert not (world.golden / "v3.yaml").exists()


# ---------------------------------------------------------------------------------------------------- the guards


def test_nothing_is_merged_or_drawn_once_generation_is_authorized(world) -> None:
    from raglab import cli4

    manifest, path = build(world, "r1")
    record = cli4.api_dir() / "authorization.json"  # a temp folder in tests
    record.write_text(json.dumps([{"phase": "pilot", "commit": "a" * 40}]))
    merge(world, path, runs(manifest, ROUND_1_GRADES))  # the pilot's authorization doesn't freeze v3
    files = {n: (world.golden / n).read_bytes() for n in ("v3.yaml", "v3-provenance.json")}
    record.write_text(json.dumps([{"phase": "pilot", "commit": "a" * 40}, {"phase": "generation", "commit": "c" * 40}]))
    with pytest.raises(v3.AnnotationError, match="frozen: phase 'generation' was authorized at commit cccccccc"):
        merge(world, path, runs(manifest, {**ROUND_1_GRADES, ("q001", MULCH): 2}))
    assert {n: (world.golden / n).read_bytes() for n in files} == files
    with pytest.raises(v3.AnnotationError, match="frozen: phase 'generation'"):
        build(world, "r2")
    record.unlink()


def test_nothing_is_merged_once_freeze_point_3_has_begun(world, monkeypatch) -> None:
    from raglab import freeze

    def begun(fp, what, stage=None, files=None):
        raise freeze.FreezeError(f"{what} is closed: freeze point {fp} has begun (human/draw.json exists here)")

    manifest, path = build(world, "r1")
    monkeypatch.setattr(freeze, "forbid", begun)
    with pytest.raises(v3.AnnotationError, match="freeze point 3 has begun"):
        merge(world, path, runs(manifest, ROUND_1_GRADES))
    assert not (world.golden / "v3.yaml").exists() and not (world.golden / "v3-provenance.json").exists()


# ---------------------------------------------------------------------------------------------------- the command line


def test_the_golden_commands_run_from_the_command_line(world, monkeypatch, capsys) -> None:
    monkeypatch.setattr(v3, "GOLDEN", world.golden)
    monkeypatch.setattr(v3, "pool_corpus", lambda: world.corpus)
    out = world.tmp / "cli-r1"
    monkeypatch.setattr(sys, "argv", ["v3_annotations.py", "golden-pool", "--out", str(out)])
    v3.main()
    assert "round 1: 7 section(s) for 3 question(s) in 1 worksheet(s)" in capsys.readouterr().out
    manifest = json.loads((out / "pool-manifest.json").read_text(encoding="utf-8"))
    returned = save(world, "cli-runs.json", runs(manifest, ROUND_1_GRADES))
    monkeypatch.setattr(sys, "argv", ["v3_annotations.py", "golden-merge-pool", "--manifest",
                                      str(out / "pool-manifest.json"), "--graded", str(returned)])
    v3.main()
    assert "round 1 merged: 7 section(s) graded (2 answer, 1 related, 4 not relevant)" in capsys.readouterr().out
    assert load_golden(world.golden / "v3.yaml").version == 3
    monkeypatch.setattr(sys, "argv", ["v3_annotations.py", "golden-merge-pool", "--manifest", str(returned)])
    with pytest.raises(SystemExit, match="Error: not merged: .* isn't a pool manifest"):
        v3.main()


def test_the_pilot_commands_still_dispatch_as_before(monkeypatch, tmp_path) -> None:
    called = []
    monkeypatch.setattr(v3, "cmd_pilot_merge_swaps", lambda manifest, answers: called.append((manifest, answers)))
    monkeypatch.setattr(sys, "argv", ["v3_annotations.py", "pilot-merge-swaps", "--manifest", "m.json",
                                      "--answers", "a.json"])
    v3.main()
    assert called == [(Path("m.json"), Path("a.json"))]


# ---------------------------------------------------------------------------------------------------- S: the windows


S_CONDITIONS, MASKED = annotations4.S_CONDITIONS, annotations4.MASKED
FINAL_LABELS = {"q001": {**V2_LABELS["q001"], MULCH: 1, FROST: 0, HARVEST: 0, PESTS: 0, TOOLS: 0},
                "q002": {**V2_LABELS["q002"], PESTS: 2, FROST: 1},
                "q003": {**V2_LABELS["q003"], COMPOST: 2, TOOLS: 0}}  # v3's labels once the toy's pool closes
S_PAIRS = [(q["id"], c) for q in QUESTIONS for c in S_CONDITIONS if (q["id"], c) != ("q001", MASKED)]
S_PROMPT_SHA = v3.sha256_of(v3.PROMPTS / "v3-sufficiency.md")
PRUNING_BODY = next(body for title, _, body in SECTIONS if title == "Pruning").strip()  # one block of 1,979 characters
ANSWER_LINES = {"q001": "Sow each seed twice as deep as it is wide",
                "q002": "Water each plant at the root early in the morning",
                "q003": "Cut just above an outward bud"}
# What toy_judge finds in each window: the line that answers, or (partly) q001's related line in bm25's window.
TOY_S = {"q001": {c: "partly" if c == "bm25-4.8k-med" else "no" for c in S_CONDITIONS if c != MASKED},
         "q002": {c: "no" if c in ("base-4.8k-med", MASKED) else "yes" for c in S_CONDITIONS},
         "q003": {c: "no" if c in ("base-4.8k-med", MASKED) else "yes" for c in S_CONDITIONS}}


def toy_judge(entry: dict) -> dict:
    """A judge for the toy: yes when the window holds the line that answers, partly for q001's line on soil."""
    text = "\n\n".join(d["text"] for d in entry["documents"])
    qid = next(q["id"] for q in QUESTIONS if q["question"] == entry["question"])
    if ANSWER_LINES[qid] in text:
        return {"answers": "yes", "quote": ANSWER_LINES[qid]}
    if qid == "q001" and "Loose soil drains well" in text:
        return {"answers": "partly", "quote": "Loose soil drains well"}
    return {"answers": "no", "quote": ""}


def close_pool(world) -> None:
    """The toy's pool, run until it closes: rounds 1 and 2, then round 3, which finds nothing new."""
    first, path = build(world, "pool-1")
    merge(world, path, runs(first, ROUND_1_GRADES))
    second, path2 = build(world, "pool-2")
    merge(world, path2, runs(second, {("q002", FROST): 1}))
    _, path3 = build(world, "pool-3")
    merge(world, path3, None)


@pytest.fixture
def closed(world) -> SimpleNamespace:
    """The toy world once its pool has closed: golden/v3.yaml holds the final labels."""
    close_pool(world)
    return world


@pytest.fixture(scope="module")
def toy_s() -> list[dict]:
    """S's windows on the toy's final labels, as s_windows lists them."""
    corpus = toy_corpus()
    questions = [Question(q["id"], q["question"], q["style"], q["target"], FINAL_LABELS[q["id"]]) for q in QUESTIONS]
    return v3.s_windows(questions, FINAL_LABELS, corpus.windows, corpus.by_id, corpus.index)


def build_s(world, name: str) -> tuple[dict, Path]:
    out = world.tmp / name
    manifest = v3.cmd_golden_sufficiency(out, golden=world.golden, corpus=world.corpus)
    return manifest, out / "sufficiency-manifest.json"


def sheet_entries(sheet: dict) -> list[dict]:
    return json.loads(Path(sheet["path"]).read_text(encoding="utf-8"))


def s_runs(manifest: dict, judge=toy_judge, **changes) -> list[dict]:
    """What the agents return: one run per worksheet, every window in it judged once by `judge`."""
    return [{"label": s["label"], "agent_id": f"agent-{s['label']}", "model": v3.JUDGE_MODEL,
             "prompt_sha256": manifest["prompt"]["sha256"],
             "verdicts": [{"id": e["id"], **judge(e)} for e in sheet_entries(s)]} | changes
            for s in manifest["worksheets"]]


def merge_s(world, manifest_path: Path, returned, rejudged: tuple = ()) -> dict:
    verdicts = save(world, f"verdicts-{len(list(world.tmp.iterdir()))}.json", returned)
    again = [save(world, f"again-s-{n}-{len(list(world.tmp.iterdir()))}.json", r) for n, r in enumerate(rejudged)]
    return v3.cmd_golden_merge_sufficiency(manifest_path, verdicts, again, golden=world.golden)


def test_s_is_built_on_the_labels_the_closed_pool_leaves(world) -> None:
    with pytest.raises(v3.AnnotationError, match="the pool isn't closed"):
        build_s(world, "s-early")  # no round merged yet
    first, path = build(world, "pool-1")
    merge(world, path, runs(first, ROUND_1_GRADES))
    with pytest.raises(v3.AnnotationError, match="the pool isn't closed: run golden-pool and golden-merge-pool"):
        build_s(world, "s-early")  # the masked and oracle windows still change: round 2 finds new sections
    assert not (world.tmp / "s-early").exists()
    second, path2 = build(world, "pool-2")
    merge(world, path2, runs(second, {("q002", FROST): 1}))
    _, path3 = build(world, "pool-3")
    merge(world, path3, None)
    assert labels_of(world.golden / "v3.yaml") == FINAL_LABELS
    manifest, _ = build_s(world, "s")
    assert manifest["base_labels_sha256"] == v3.labels_sha256(FINAL_LABELS)
    assert manifest["corpus_fingerprint"] == FINGERPRINT and manifest["judge_model"] == "claude-opus-5-5"


def test_s_judges_every_kind_of_window_generation_sends_as_generation_builds_it(toy_s) -> None:
    assert [(w["question"], w["condition"]) for w in toy_s] == S_PAIRS  # no masked window for q001: nothing to mask
    corpus = toy_corpus()
    for w in toy_s:
        q = next(q for q in QUESTIONS if q["id"] == w["question"])
        answering = frozenset(loc for loc, g in FINAL_LABELS[q["id"]].items() if g == 2)
        # As cli4.generation_requests builds it: the window on v3's labels, as the documents a request carries.
        spans = corpus.windows.window(CONDITIONS[w["condition"]], q["question"], answering, q["target"])
        wdocs = window_documents(spans, corpus.by_id, corpus.index)
        assert w["entry"] == {"id": w["id"], "question": q["question"], "documents": [
            {"title": d.title, "text": "\n\n".join(b.text for b in d.blocks)} for d in wdocs]}
        assert w["blocks"] == v3.evidence_blocks(wdocs)
        assert w["id"] == "s" + hashlib.sha256(f"s-window:{q['id']}:{w['condition']}".encode()).hexdigest()[:10]
        assert re.fullmatch(r"s[0-9a-f]{10}", w["id"]) and w["id"] == v3.s_window_id(q["id"], w["condition"])
    s = {(w["question"], w["condition"]): w for w in toy_s}
    assert s[("q001", "oracle-4.8k-med")]["entry"]["documents"] == []  # nothing in hhr's ranking answers: still judged
    assert s[("q002", MASKED)]["entry"]["documents"] == []  # masking Watering and Pests leaves nothing that fits
    oracle = s[("q002", "oracle-4.8k-med")]
    titles = [d["title"] for d in oracle["entry"]["documents"]]
    assert titles == ["Garden > Watering", "Garden > Pests", "Garden > Pests"]
    assert "## Frost" in oracle["entry"]["documents"][2]["text"]  # the judge sees the heading line ...
    assert not [b for b in oracle["blocks"] if "## Frost" in b]  # ... which is never evidence
    same = [s[("q003", c)] for c in S_CONDITIONS if c not in ("base-4.8k-med", "hhr-9.6k-med", MASKED)]
    assert all(w["entry"]["documents"] == same[0]["entry"]["documents"] for w in same)  # identical windows ...
    assert len({w["id"] for w in toy_s}) == len(toy_s)  # ... are each judged on their own
    assert {w["condition"] for w in toy_s} == set(S_CONDITIONS)  # the other arms share these windows (S_SHARED)


def test_twenty_windows_are_drawn_by_sha256_and_judged_again_under_fresh_ids_in_other_worksheets(closed) -> None:
    assert v3.S_REPEATS == 20
    manifest, _ = build_s(closed, "s")
    ids = list(manifest["items"])
    assert len(ids) == len(S_PAIRS) == 23
    # PLAN.md:487 sets no draw; s_repeat_draw's rule takes the first 20 window ids by sha256("s-repeat:" + id).
    drawn = sorted(ids, key=lambda i: hashlib.sha256(f"s-repeat:{i}".encode()).hexdigest())[:20]
    assert sorted(manifest["repeats"].values()) == sorted(drawn) == sorted(v3.s_repeat_draw(ids))
    sheet_of, shown = {}, {}
    for s in manifest["worksheets"]:
        for e in sheet_entries(s):
            sheet_of[e["id"]], shown[e["id"]] = s["label"], e
    for fresh, first in manifest["repeats"].items():
        assert fresh == "s" + hashlib.sha256(f"s-again:{first}".encode()).hexdigest()[:10] and fresh not in ids
        assert sheet_of[fresh] != sheet_of[first]  # never in the worksheet that judges the window first
        assert dict(shown[fresh], id=first) == shown[first]  # the same window, shown the same way
    assert sorted(sheet_of) == sorted(ids + list(manifest["repeats"]))  # every window and every repeat, once

    def order(i: str) -> str:
        return hashlib.sha256(f"s-order:{i}".encode()).hexdigest()

    for s in manifest["worksheets"]:
        assert s["items"] == sorted(s["items"], key=order) and len(s["items"]) <= v3.WINDOW_BATCH == 8
    flat = [i for s in manifest["worksheets"] for i in s["items"]]
    assert flat != sorted(flat, key=order)  # in the toy, ids waited for the next worksheet: their twin was in this one


def test_a_window_and_its_repeat_never_share_a_worksheet_and_each_worksheet_stays_in_sha256_order(monkeypatch) -> None:
    ids = [f"x{n}" for n in range(7)]
    a, b, c, d, e, f, g = sorted(ids, key=lambda i: v3.rank("s-order", i))
    monkeypatch.setattr(v3, "WINDOW_BATCH", 3)
    assert v3.s_batches(ids, {}) == [[a, b, c], [d, e, f], [g]]
    # b repeats a: it waits, then opens the next worksheet, still in sha256 order.
    assert v3.s_batches(ids, {a: b, b: a}) == [[a, c, d], [b, e, f], [g]]
    assert v3.s_batches(ids, {a: b, b: a, c: d, d: c}) == [[a, c, e], [b, d, f], [g]]
    assert v3.s_batches(ids, {e: f, f: e}) == [[a, b, c], [d, e, g], [f]]
    # What still waits at the end gets a worksheet of its own.
    assert v3.s_batches([a, b, c, d, e, f], {e: f, f: e}) == [[a, b, c], [d, e], [f]]
    assert v3.s_batches([], {}) == []


def test_the_shared_toy_files_lay_out_s_as_golden_sufficiency_does() -> None:
    from tests import golden_toy

    part = golden_toy.provenance_doc()["sufficiency"]
    items, repeats = part["items"], part["repeats"]
    assert all(i == v3.s_window_id(w["question"], w["condition"]) for i, w in items.items())
    assert all(r == v3.s_again_id(o) for r, o in repeats.items())
    twin = repeats | {o: r for r, o in repeats.items()}
    built = v3.s_batches(list(items) + list(repeats), twin)
    assert part["worksheets"] == {f"sufficiency-{k:03d}": batch for k, batch in enumerate(built, start=1)}
    assert built != v3.s_batches(list(items) + list(repeats), {})  # in the toy, a repeat waits for the next sheet
    manifest = {"base_labels_sha256": "0" * 64, "corpus_fingerprint": golden_toy.FINGERPRINT,
                "judge_model": v3.JUDGE_MODEL, "prompt": {"name": v3.S_PROMPT, "sha256": "0" * 64}, "items": items,
                "repeats": repeats, "blocks_of": {i: [] for i in items},
                "worksheets": [{"label": label, "path": label, "sha256": golden_toy.fake_sha(label),
                                "entries": len(ids), "items": ids} for label, ids in part["worksheets"].items()]}
    assert v3._check_s_manifest(manifest, Path("toy")) == []  # the layout the real merge checks
    # The toy's S file and its records are what golden-merge-sufficiency writes from the toy's runs.
    runs = {label: run for label, run in golden_toy.runs().items() if label.startswith("sufficiency-")}
    prompt = golden_toy.fake_sha("v3-sufficiency.md")
    data = v3.sufficiency_data(manifest, runs, prompt)
    expected = golden_toy.sufficiency_doc()
    plan_sha = data["provenance"]["plan_sha256"]  # the real PLAN.md's; the toy's is invented
    assert data == dict(expected, provenance=dict(expected["provenance"], plan_sha256=plan_sha))
    prov = v3.sufficiency_provenance({}, manifest, runs, [], prompt, part["pilot"])
    assert prov["worksheets"] == [w for w in golden_toy.provenance_doc()["worksheets"]
                                  if w["label"].startswith("sufficiency-")]


def test_the_shared_toy_files_record_each_run_whole_and_pool_v3_from_them(tmp_path) -> None:
    from tests import golden_toy

    prov = golden_toy.provenance_doc()
    assert {w["label"] for w in prov["worksheets"]} == set(golden_toy.runs())
    for w in prov["worksheets"]:  # each record holds its run, as the merges record it
        assert set(w) == set(v3._SHEET_RECORD_KEYS) and w["run_sha256"] == v3._run_sha256(w["run"])
        assert [w["run"][key] for key in ("label", "agent_id", "prompt_sha256", "model")] == [
            w["label"], w["agent_id"], w["prompt_sha256"], v3.JUDGE_MODEL]
    additions: dict[str, dict[str, int]] = {}
    for g in golden_toy.runs()["pool-01"]["graded"]:
        additions.setdefault(g["question"], {})[g["location"]] = g["grade"]
    data, added = v3.pooled(SimpleNamespace(raw=golden_toy.v2_doc()), additions)
    assert data == golden_toy.v3_doc() and added == 5
    paths = golden_toy.write_all(tmp_path / "golden", later=False)
    assert paths["v3.yaml"].read_text(encoding="utf-8") == v3.golden_text(data)  # dump_golden's text, in memory


def test_s_worksheets_are_blind_alone_in_their_folders_and_the_same_every_time(closed) -> None:
    manifest, _ = build_s(closed, "s")
    closed.corpus = toy_corpus()  # fresh rankings and windows
    again, _ = build_s(closed, "s-again")
    assert [s["label"] for s in manifest["worksheets"]] == [f"sufficiency-{k:03d}" for k in range(1, 7)]
    for s, t in zip(manifest["worksheets"], again["worksheets"], strict=True):
        assert Path(s["path"]).read_bytes() == Path(t["path"]).read_bytes() and s["sha256"] == t["sha256"]
        folder = Path(s["path"]).parent
        assert folder.name == s["label"] and [p.name for p in folder.iterdir()] == ["worksheet.json"]
        text = Path(s["path"]).read_text(encoding="utf-8")
        assert not [w for w in POOL_SHEET_WORDS + ("repeat", "condition") if w in text.lower()]  # no arm or draw
        entries = json.loads(text)
        assert [e["id"] for e in entries] == s["items"] and s["entries"] == len(entries)
        assert all(list(e) == ["id", "question", "documents"] for e in entries)  # what the prompt describes
        assert all(list(d) == ["title", "text"] for e in entries for d in e["documents"])
        assert v3.worksheet_sha256(entries) == s["sha256"]
    assert {k: v for k, v in again.items() if k != "worksheets"} == \
        {k: v for k, v in manifest.items() if k != "worksheets"}


def test_each_s_run_gets_the_frozen_s_prompt_word_for_word(closed) -> None:
    manifest, _ = build_s(closed, "s")
    prompt = (v3.PROMPTS / "v3-sufficiency.md").read_text(encoding="utf-8")
    assert manifest["prompt"] == {"name": "v3-sufficiency.md", "sha256": S_PROMPT_SHA}
    for s in manifest["worksheets"]:
        assert s["instruction"] == prompt.replace("{input}", s["path"]) and "{input}" not in s["instruction"]


def test_s_worksheets_go_into_an_empty_folder_outside_the_project_on_the_pinned_corpus(closed) -> None:
    with pytest.raises(v3.AnnotationError, match="outside the project"):
        v3.cmd_golden_sufficiency(v3.STAGE / "s-sheets", golden=closed.golden, corpus=closed.corpus)
    used = closed.tmp / "used"
    used.mkdir()
    (used / "old.json").write_text("[]")
    with pytest.raises(v3.AnnotationError, match="isn't an empty folder"):
        v3.cmd_golden_sufficiency(used, golden=closed.golden, corpus=closed.corpus)
    closed.corpus = v3.PoolCorpus(CorpusLock("toy/garden", "toy-1.0", "0" * 40, "f" * 64), closed.corpus.by_id,
                                  closed.corpus.index, closed.corpus.windows)
    with pytest.raises(v3.AnnotationError, match="v3.yaml doesn't match the pinned corpus"):
        build_s(closed, "s")


def test_two_windows_under_one_opaque_id_stop_the_s_build(closed, monkeypatch) -> None:
    monkeypatch.setattr(v3, "s_window_id", lambda question, condition: "s0000000000")
    with pytest.raises(v3.AnnotationError, match="two windows got the same opaque id: lengthen the hash prefix"):
        build_s(closed, "s")
    assert not (closed.tmp / "s").exists()  # refused before anything is written


# ---------------------------------------------------------------------------------------------------- S: the checker


def s_check(toy_s) -> tuple[dict, list[str], dict[str, list[str]]]:
    """A good run of three windows: q002's oracle window (a heading line inside it), q003's 4.8k window (one long
    block) and q001's empty oracle window. Returns (run, expected ids, evidence blocks)."""
    s = {(w["question"], w["condition"]): w for w in toy_s}
    picked = [s[("q002", "oracle-4.8k-med")], s[("q003", "hhr-4.8k-med")], s[("q001", "oracle-4.8k-med")]]
    run = {"label": "sufficiency-001", "agent_id": "agent-1", "model": v3.JUDGE_MODEL, "prompt_sha256": S_PROMPT_SHA,
           "verdicts": [{"id": picked[0]["id"], "answers": "yes", "quote": "Water each plant at the root\n early"},
                        {"id": picked[1]["id"], "answers": "partly", "quote": PRUNING_BODY[:300]},
                        {"id": picked[2]["id"], "answers": "no", "quote": ""}]}
    return run, [w["id"] for w in picked], {w["id"]: w["blocks"] for w in picked}


# Quotes the judge sees in q002's oracle window that no one block holds: across a heading line, across two documents.
ACROSS_BLOCKS = ("a jet of water.\n\n## Frost\n\nCover tender plants", "dry by noon. Aphids gather")


def verdict(run: dict, n: int, **changes) -> dict:
    """The run with its n-th verdict changed."""
    verdicts = [dict(v) for v in run["verdicts"]]
    verdicts[n] |= changes
    return run | {"verdicts": verdicts}


@pytest.mark.parametrize("change, problem", [
    (lambda r: ["not", "a", "run"], "not a run"),
    (lambda r: {k: v for k, v in r.items() if k != "agent_id"}, "exactly the keys"),
    (lambda r: r | {"graded": []}, "exactly the keys"),
    (lambda r: r | {"agent_id": ""}, "no agent id"),
    (lambda r: r | {"model": "claude-haiku-5-5"}, "not claude-opus-5-5"),
    (lambda r: r | {"prompt_sha256": "0" * 64}, "wasn't built from the frozen v3-sufficiency.md"),
    (lambda r: r | {"verdicts": {"s0123456789": "yes"}}, "verdicts must be a list"),
    (lambda r: r | {"verdicts": r["verdicts"] + ["yes"]}, "verdict #4 isn't"),
    (lambda r: verdict(r, 0, reason="it says so"), "verdict #1 isn't"),
    (lambda r: verdict(r, 2, quote=None), "verdict #3 isn't"),
    (lambda r: r | {"verdicts": [*r["verdicts"][:2], {"id": r["verdicts"][2]["id"], "answers": "no"}]}, "#3 isn't"),
    (lambda r: verdict(r, 0, id=7), "verdict #1 isn't"),
    (lambda r: verdict(r, 0, id="s0123456789"), "unexpected item s0123456789"),
    (lambda r: r | {"verdicts": r["verdicts"] + r["verdicts"][2:]}, "judged twice"),
    (lambda r: r | {"verdicts": r["verdicts"][1:]}, "missing s"),
    *[(lambda r, a=a: verdict(r, 0, answers=a), "bad verdict") for a in ("Yes", "maybe", True, None, ["yes"])],
    # The two rules of the frozen prompt that the pilot's check lets through (golden/prompts/v3-sufficiency.md:10).
    (lambda r: verdict(r, 2, quote="Row markers keep the beds tidy"), "a 'no' with a quote"),
    (lambda r: verdict(r, 2, quote=" "), "a 'no' with a quote"),
    (lambda r: verdict(r, 1, quote=PRUNING_BODY[:301]), "the quote runs to 301 characters; the limit is 300"),
    # A quote holds inside one block of its window: never a heading line, a title or two blocks.
    (lambda r: verdict(r, 0, quote="## Frost"), "isn't inside one block"),
    (lambda r: verdict(r, 0, quote="Garden > Pests"), "isn't inside one block"),
    (lambda r: verdict(r, 0, quote=ACROSS_BLOCKS[0]), "isn't inside one block"),
    (lambda r: verdict(r, 0, quote=ACROSS_BLOCKS[1]), "isn't inside one block"),
    (lambda r: verdict(r, 0, quote="Water each plant at noon"), "isn't inside one block"),
    (lambda r: verdict(r, 1, quote=""), "isn't inside one block"),
    (lambda r: verdict(r, 2, answers="yes", quote="Water each plant at the root"), "isn't inside one block"),
])
def test_the_s_checker_refuses_a_run_that_breaks_a_rule(toy_s, change, problem) -> None:
    run, expected, blocks = s_check(toy_s)
    assert v3.check_s_run(run, expected, blocks, S_PROMPT_SHA) == []  # whitespace aside, and 300 characters exactly
    problems = v3.check_s_run(change(run), expected, blocks, S_PROMPT_SHA)
    assert any(problem in p for p in problems), problems


def test_a_quote_the_judge_saw_counts_only_inside_one_block(toy_s) -> None:
    run, expected, blocks = s_check(toy_s)
    shown = "\n\n".join(d["text"] for w in toy_s if w["id"] == expected[0] for d in w["entry"]["documents"])
    for quote in (*ACROSS_BLOCKS, "## Frost"):
        assert v3.quote_holds(quote, shown)  # in the documents the judge saw ...
        assert v3.check_s_run(verdict(run, 0, quote=quote), expected, blocks, S_PROMPT_SHA)  # ... but in no one block


def test_the_frozen_pilot_check_stays_as_it_was_and_lets_through_what_the_golden_check_refuses(toy_s) -> None:
    run, expected, blocks = s_check(toy_s)
    for gap in (verdict(run, 2, quote="Row markers keep the beds tidy"), verdict(run, 1, quote=PRUNING_BODY[:301])):
        assert v3.check_s_batch(expected, gap["verdicts"], blocks) == []  # freeze point 1's rule, unchanged
        assert len(v3.check_s_run(gap, expected, blocks, S_PROMPT_SHA)) == 1


# ---------------------------------------------------------------------------------------------------- S: the merge


def second_look(manifest: dict):
    """The toy judge, except that a repeat's second look says partly where the first said yes."""
    fresh = set(manifest["repeats"])

    def judge(entry: dict) -> dict:
        v = toy_judge(entry)
        return dict(v, answers="partly") if entry["id"] in fresh and v["answers"] == "yes" else v

    return judge


def test_the_s_merge_writes_v3_sufficiency_with_the_first_verdict_of_every_window(closed) -> None:
    manifest, path = build_s(closed, "s")
    summary = merge_s(closed, path, s_runs(manifest, second_look(manifest)))
    raw = (closed.golden / "v3-sufficiency.json").read_text(encoding="utf-8")
    data = json.loads(raw)
    assert raw == json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n"  # the P form
    assert annotations4.load_sufficiency(closed.golden / "v3-sufficiency.json") == data  # its reader takes it
    assert data["provenance"] == {"judge_model": "claude-opus-5-5", "plan_sha256": v3.sha256_of(v3.STAGE / "PLAN.md"),
                                  "prompt": S_PROMPT_SHA}
    assert {q: {c: v["answers"] for c, v in by.items()} for q, by in data["windows"].items()} == TOY_S
    assert data["windows"]["q002"]["hhr-4.8k-med"] == {"answers": "yes", "quote": ANSWER_LINES["q002"]}
    assert data["windows"]["q001"]["bm25-4.8k-med"] == {"answers": "partly", "quote": "Loose soil drains well"}
    assert data["windows"]["q003"][MASKED] == {"answers": "no", "quote": ""}
    # The first verdict counts; a repeat's second appears only beside it, in `repeats`.
    items = manifest["items"]
    firsts = sorted((items[o]["question"], items[o]["condition"]) for o in manifest["repeats"].values())
    assert data["repeats"] == [{"question": q, "condition": c, "first": TOY_S[q][c],
                                "second": "partly" if TOY_S[q][c] == "yes" else TOY_S[q][c]} for q, c in firsts]
    agree = sum(1 for r in data["repeats"] if r["first"] == r["second"])
    assert data["consistency"] == {"n": 20, "agree": agree} and 0 < agree < 20
    assert summary == {"windows": 23, "verdicts": {"yes": 12, "partly": 1, "no": 10},
                       "consistency": data["consistency"], "rejudged": []}
    assert closed.forbids == [3, 3, 3, 3]  # freeze point 3 checked by every merge, this one too
    # Each arm takes its window's S (annotations4.S_SHARED); closed-book has none, and q001 no masked window.
    assert annotations4.s_verdict(data, "q002", "hhr-4.8k-xhigh") == "yes"
    assert annotations4.s_verdict(data, "q003", "base-4.8k-med-notitle") == "no"
    assert annotations4.s_verdict(data, "q001", MASKED) is None
    assert annotations4.s_verdict(data, "q001", "closed-med") is None


def test_the_s_merge_records_which_window_each_id_is_in_v3_provenance_and_keeps_the_pool_s_part(closed) -> None:
    before = json.loads((closed.golden / "v3-provenance.json").read_text(encoding="utf-8"))
    manifest, path = build_s(closed, "s")
    returned = s_runs(manifest)
    merge_s(closed, path, returned)
    raw = (closed.golden / "v3-provenance.json").read_text(encoding="utf-8")
    prov = json.loads(raw)
    assert raw == json.dumps(prov, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    # The pilot's windows are in S's scope: neither judged again nor copied, but named by their file's SHA-256.
    pilot = {"pilot/sufficiency.json": hashlib.sha256((closed.pilot / "sufficiency.json").read_bytes()).hexdigest()}
    assert prov["sufficiency"] == {"items": manifest["items"], "repeats": manifest["repeats"],
                                   "worksheets": {s["label"]: s["items"] for s in manifest["worksheets"]},
                                   "pilot": pilot}
    assert set(json.loads((closed.golden / "v3-sufficiency.json").read_text(encoding="utf-8"))["windows"]) == set(TEXT)
    assert all(set(v) == {"question", "condition"} for v in prov["sufficiency"]["items"].values())
    assert prov["pool"] == before["pool"]
    assert prov["worksheets"] == sorted(before["worksheets"] + [
        {"label": s["label"], "sha256": s["sha256"], "entries": s["entries"], "prompt_sha256": S_PROMPT_SHA,
         "agent_id": f"agent-{s['label']}", "run_sha256": v3._run_sha256(r), "run": r}
        for s, r in zip(manifest["worksheets"], returned, strict=True)], key=lambda w: w["label"])
    assert prov["prompts"] == {"v2-pool-judge.md": before["prompts"]["v2-pool-judge.md"],
                               "v3-sufficiency.md": S_PROMPT_SHA}
    assert prov["rejudged"] == [] and prov["corpus_fingerprint"] == FINGERPRINT
    assert prov["annotations_sha256"] == v3.sha256_of(Path(v3.__file__).resolve())
    assert set(prov) == {"plan_sha256", "annotations_sha256", "corpus_fingerprint", "judge_model", "prompts", "pool",
                         "sufficiency", "worksheets", "rejudged"}
    assert not list(closed.golden.glob("*.tmp"))


def test_a_failed_s_batch_is_merged_only_once_judged_again_whole_and_its_first_run_is_logged(closed) -> None:
    manifest, path = build_s(closed, "s")
    good = s_runs(manifest)
    n = next(k for k, v in enumerate(good[0]["verdicts"]) if v["id"] in manifest["items"])  # a first judgment
    first = good[0]["verdicts"][n]
    bad = verdict(good[0], n, answers="no", quote="Row markers keep the beds tidy")
    with pytest.raises(v3.AnnotationError, match="judge these batches again") as e:
        merge_s(closed, path, [bad, *good[1:]])
    assert "a 'no' with a quote" in str(e.value) and not (closed.golden / "v3-sufficiency.json").exists()
    with pytest.raises(v3.AnnotationError, match="only a batch that failed is judged again"):
        merge_s(closed, path, good, rejudged=([good[0]],))
    with pytest.raises(v3.AnnotationError, match="a run for no worksheet of this manifest: 'sufficiency-999'"):
        merge_s(closed, path, [*good, dict(good[0], label="sufficiency-999")])
    with pytest.raises(v3.AnnotationError, match=r"each \{label, agent_id, model, prompt_sha256, verdicts\}"):
        merge_s(closed, path, {"sufficiency-001": good[0]["verdicts"]})
    summary = merge_s(closed, path, [bad, *good[1:]], rejudged=([good[0]],))
    assert summary["rejudged"] == ["sufficiency-001"]
    prov = json.loads((closed.golden / "v3-provenance.json").read_text(encoding="utf-8"))
    assert prov["rejudged"] == [{"batch": "sufficiency-001", "first_run": bad, "first_run_sha256": v3._run_sha256(bad),
                                 "first_run_problems": [f"{first['id']}: a 'no' with a quote; with no, quote is an "
                                                        "empty string"]}]
    data = json.loads((closed.golden / "v3-sufficiency.json").read_text(encoding="utf-8"))
    window = manifest["items"][first["id"]]  # the re-judged run's verdict is the one merged
    assert data["windows"][window["question"]][window["condition"]] == {"answers": first["answers"],
                                                                        "quote": first["quote"]}


def test_each_s_worksheet_is_judged_by_its_own_agent(closed) -> None:
    manifest, path = build_s(closed, "s")
    good = s_runs(manifest)
    reused = [*good[:3], dict(good[3], agent_id=good[1]["agent_id"]), *good[4:]]
    shared = "judged by the agent that judged sufficiency-002; each worksheet gets its own agent"
    # A window and its repeat judged by one agent would not measure consistency between independent judgments.
    with pytest.raises(v3.AnnotationError, match=f"judge these batches again .*\n  sufficiency-004: {shared}$"):
        merge_s(closed, path, reused)
    assert not (closed.golden / "v3-sufficiency.json").exists()
    summary = merge_s(closed, path, reused, rejudged=([good[3]],))  # judged again, by its own agent
    assert summary["rejudged"] == ["sufficiency-004"]
    prov = json.loads((closed.golden / "v3-provenance.json").read_text(encoding="utf-8"))
    assert prov["rejudged"] == [{"batch": "sufficiency-004", "first_run": reused[3],
                                 "first_run_sha256": v3._run_sha256(reused[3]), "first_run_problems": [shared]}]
    agents = [w["agent_id"] for w in prov["worksheets"] if w["label"].startswith("sufficiency-")]
    assert len(agents) == len(set(agents)) == len(manifest["worksheets"])


def test_no_s_worksheet_is_judged_again_by_the_agent_of_a_later_worksheets_failed_first_run(closed) -> None:
    manifest, path = build_s(closed, "s")
    good = s_runs(manifest)
    # Both first runs fail; agent-c, which judged sufficiency-002 first, judges sufficiency-001 again. A re-judge
    # comes after every first run of its merge, so agent-c had seen sufficiency-002 by then.
    first = [dict(good[0], agent_id="agent-a", model="another-model"),
             dict(good[1], agent_id="agent-c", model="another-model"), *good[2:]]
    again = [dict(good[1], agent_id="agent-d"), dict(good[0], agent_id="agent-c")]
    with pytest.raises(v3.AnnotationError, match="\n  sufficiency-001: judged by the agent whose first run of "
                                                 "sufficiency-002 was judged again; each worksheet gets its own "
                                                 "agent$"):
        merge_s(closed, path, first, rejudged=(again,))
    assert not (closed.golden / "v3-sufficiency.json").exists()
    summary = merge_s(closed, path, first, rejudged=([again[0], dict(good[0], agent_id="agent-e")],))
    assert summary["rejudged"] == ["sufficiency-002", "sufficiency-001"]


def s_merged_again(world, first: dict[int, dict], *again: list[tuple[int, str]]) -> dict:
    """S merged again from the worksheets in s/: each worksheet's toy run, the n-th changed as `first[n]` gives, then
    each re-judge file, a list of (n, agent): the n-th worksheet's toy run, returned by that agent."""
    path = world.tmp / "s" / "sufficiency-manifest.json"
    good = s_runs(json.loads(path.read_text(encoding="utf-8")))
    return merge_s(world, path, [r | first.get(n, {}) for n, r in enumerate(good)],
                   rejudged=tuple([good[n] | {"agent_id": agent} for n, agent in batch] for batch in again))


def test_an_s_batch_judged_again_by_the_agent_of_a_later_worksheets_passing_run_is_the_one_that_fails(s_merged):
    # agent-b judged sufficiency-002, whose run passes, then sufficiency-001 again once its first run failed: that
    # re-judge came after every first run of the merge, so it carries what agent-b saw, and it is the run that fails.
    first = {0: {"agent_id": "agent-a", "model": "another-model"}, 1: {"agent_id": "agent-b"}}
    with pytest.raises(v3.AnnotationError, match="\n  sufficiency-001: judged by the agent that judged "
                                                 "sufficiency-002; each worksheet gets its own agent$"):
        s_merged_again(s_merged, first, [(0, "agent-b")])
    # Judged again by an agent of its own, sufficiency-001 settles; sufficiency-002 keeps its first run.
    assert s_merged_again(s_merged, first, [(0, "agent-b")], [(0, "agent-c")])["rejudged"] == [
        "sufficiency-001", "sufficiency-001"]
    assert record(provenance_of(s_merged), "sufficiency-002")["agent_id"] == "agent-b"


def test_of_two_s_batches_judged_again_by_one_agent_only_the_later_re_judge_fails(s_merged) -> None:
    failing = {"model": "another-model"}
    # agent-z judged sufficiency-001 again, then sufficiency-002: only the second re-judge carries what it saw.
    with pytest.raises(v3.AnnotationError, match="\n  sufficiency-002: judged by the agent that judged "
                                                 "sufficiency-001; each worksheet gets its own agent$"):
        s_merged_again(s_merged, {0: failing, 1: failing}, [(0, "agent-z")], [(1, "agent-z")])
    summary = s_merged_again(s_merged, {0: failing, 1: failing}, [(0, "agent-z")], [(1, "agent-z")], [(1, "agent-v")])
    assert summary["rejudged"] == ["sufficiency-001", "sufficiency-002", "sufficiency-002"]
    assert record(provenance_of(s_merged), "sufficiency-001")["agent_id"] == "agent-z"


def test_the_s_merge_refuses_a_manifest_it_did_not_build(closed) -> None:
    manifest, path = build_s(closed, "s")
    returned = s_runs(manifest)
    items, sheets = manifest["items"], manifest["worksheets"]
    fresh, first = next(iter(manifest["repeats"].items()))
    one, two = list(items)[:2]
    home = next(s for s in sheets if first in s["items"])
    moved = [dict(s, items=[*s["items"], fresh], entries=s["entries"] + 1) if s is home
             else dict(s, items=[i for i in s["items"] if i != fresh], entries=s["entries"] - (fresh in s["items"]))
             for s in sheets]
    swapped = [dict(sheets[0], items=sheets[1]["items"]), dict(sheets[1], items=sheets[0]["items"]), *sheets[2:]]
    short = [dict(sheets[0], items=sheets[0]["items"][1:], entries=sheets[0]["entries"] - 1), *sheets[1:]]
    doubled = [*sheets[:-1], dict(sheets[-1], items=[*sheets[-1]["items"], sheets[0]["items"][0]],
                                  entries=sheets[-1]["entries"] + 1)]
    relabelled = [sheets[0], dict(sheets[1], label=sheets[0]["label"]), *sheets[2:]]
    for broken, message in (
            ({"items": {}}, "isn't an S manifest"),
            (dict(manifest, items=items | {one: {"question": "q001", "condition": "hhr-4.8k-off"}}), "items must be"),
            (dict(manifest, repeats={fresh: "s0000000000"}), "repeats must map"),
            # a window's id given as a repeat's:
            (dict(manifest, repeats=manifest["repeats"] | {one: two}), "repeats must map"),
            (dict(manifest, blocks_of={k: v for k, v in manifest["blocks_of"].items() if k != one}), "blocks_of must"),
            (dict(manifest, worksheets=[dict(sheets[0], items="s0000000000")]), "worksheets must be"),
            (dict(manifest, items=items | {one: dict(items[two])}), "a window is listed twice"),
            (dict(manifest, repeats=manifest["repeats"] | {"s0000000000": first}), "repeated twice"),
            (dict(manifest, worksheets=short), "each window and each repeat must sit in exactly one worksheet"),
            (dict(manifest, worksheets=doubled), "each window and each repeat must sit in exactly one worksheet"),
            (dict(manifest, worksheets=relabelled), "a worksheet label is used twice"),
            (dict(manifest, worksheets=moved), f"{home['label']} holds a window and its repeat"),
            (dict(manifest, worksheets=[dict(sheets[0], entries=99), *sheets[1:]]), "entries must count its items"),
            (dict(manifest, items=items | {one: dict(items[one], question="q009")}), "q009: not a golden question"),
            (dict(manifest, corpus_fingerprint="0" * 64), "another corpus"),
            (dict(manifest, prompt={"name": "v3-sufficiency.md", "sha256": "0" * 64}), "frozen v3-sufficiency.md"),
            (dict(manifest, judge_model="claude-haiku-5-5"), "weren't built for claude-opus-5-5"),
            (dict(manifest, base_labels_sha256="0" * 64), "built on other labels"),
            (dict(manifest, worksheets=swapped), "sufficiency-001: its entries aren't the manifest's windows")):
        with pytest.raises(v3.AnnotationError, match=message):
            merge_s(closed, save(closed, "broken.json", broken), returned)
    assert not (closed.golden / "v3-sufficiency.json").exists()


def test_the_s_merge_refuses_a_manifest_missing_a_window(closed) -> None:
    manifest, _ = build_s(closed, "s")
    returned = s_runs(manifest)
    repeated = set(manifest["repeats"].values())
    gone = next(i for i, w in manifest["items"].items() if w["condition"] != MASKED and i not in repeated)
    window = manifest["items"][gone]
    sheets = [dict(s, items=[i for i in s["items"] if i != gone], entries=s["entries"] - (gone in s["items"]))
              for s in manifest["worksheets"]]
    broken = dict(manifest, items={i: w for i, w in manifest["items"].items() if i != gone},
                  blocks_of={i: b for i, b in manifest["blocks_of"].items() if i != gone}, worksheets=sheets)
    # Every question has a window in every S condition but the masked one, which exists only where there is
    # something to mask (q001 has none).
    with pytest.raises(v3.AnnotationError, match=f"the manifest doesn't hold S's windows; build the S worksheets "
                                                 f"again with golden-sufficiency:\n  {window['question']}: no "
                                                 f"{window['condition']} window$"):
        merge_s(closed, save(closed, "missing.json", broken), returned)
    assert not (closed.golden / "v3-sufficiency.json").exists()


def test_the_s_merge_refuses_worksheets_changed_or_lost_after_they_were_written(closed) -> None:
    manifest, path = build_s(closed, "s")
    returned = s_runs(manifest)
    sheet = Path(manifest["worksheets"][0]["path"])
    original = sheet.read_bytes()
    sheet.write_bytes(original.replace(b"\n", b"\r\n", 1))
    with pytest.raises(v3.AnnotationError, match="sufficiency-001: the worksheet is missing or changed"):
        merge_s(closed, path, returned)
    sheet.unlink()
    with pytest.raises(v3.AnnotationError, match="sufficiency-001: the worksheet is missing or changed"):
        merge_s(closed, path, returned)
    sheet.write_bytes(original)

    def rewritten(target: str, **changes) -> Path:
        """A manifest that matches a worksheet whose entry `target` was changed after it was built."""
        s = next(s for s in manifest["worksheets"] if target in s["items"])
        entries = [dict(e, **changes) if e["id"] == target else e for e in sheet_entries(s)]
        copy = closed.tmp / f"edited-{target}"
        copy.mkdir()
        (copy / "worksheet.json").write_text(json.dumps(entries, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        edited = [dict(x, path=str(copy / "worksheet.json"), sha256=v3.sha256_of(copy / "worksheet.json")) if x is s
                  else x for x in manifest["worksheets"]]
        return save(closed, f"edited-{target}.json", dict(manifest, worksheets=edited))

    fresh, first = next(iter(manifest["repeats"].items()))
    elsewhere = [{"title": "Garden > Rows", "text": "Row markers keep the beds tidy and the paths clear."}]
    with pytest.raises(v3.AnnotationError, match=f"{fresh}: a repeat must show its window exactly as the first time"):
        merge_s(closed, rewritten(fresh, documents=elsewhere), returned)
    with pytest.raises(v3.AnnotationError, match=f"{first}: the worksheet asks another question than its window's"):
        merge_s(closed, rewritten(first, question="Which tools need oiling?"), returned)
    assert not (closed.golden / "v3-sufficiency.json").exists()


def test_the_s_merge_refuses_a_malformed_s_part_of_the_provenance(closed) -> None:
    manifest, path = build_s(closed, "s")
    prov = json.loads((closed.golden / "v3-provenance.json").read_text(encoding="utf-8"))
    for part in ([], {"items": {}}, {"items": [], "repeats": {}, "worksheets": {}, "pilot": {}},
                 {"items": {}, "repeats": {}, "worksheets": {}}):  # the last: the pilot's S isn't named
        v3.write_pretty(closed.golden / "v3-provenance.json", prov | {"sufficiency": part})
        with pytest.raises(v3.AnnotationError, match="sufficiency part is malformed: restore it from origin/main"):
            merge_s(closed, path, s_runs(manifest))
    assert not (closed.golden / "v3-sufficiency.json").exists()


def test_merging_s_again_replaces_its_file_and_its_part_of_the_provenance(closed, monkeypatch) -> None:
    manifest, path = build_s(closed, "s")
    returned = s_runs(manifest)
    # An earlier S merge's worksheets and re-judges go; the pool's stay.
    prov = json.loads((closed.golden / "v3-provenance.json").read_text(encoding="utf-8"))
    stale_run = {"label": "sufficiency-099", "agent_id": "x", "model": "claude-opus-5-5", "prompt_sha256": S_PROMPT_SHA,
                 "verdicts": []}
    stale = {"label": "sufficiency-099", "sha256": "b" * 64, "entries": 1, "prompt_sha256": S_PROMPT_SHA,
             "agent_id": "x", "run_sha256": v3._run_sha256(stale_run), "run": stale_run}
    v3.write_pretty(closed.golden / "v3-provenance.json", prov | {
        "sufficiency": {"items": {}, "repeats": {}, "worksheets": {"sufficiency-099": []},
                        "pilot": {"pilot/sufficiency.json": "d" * 64}},
        "worksheets": [*prov["worksheets"], stale],
        "rejudged": [{"batch": "sufficiency-099", "first_run": {"label": "sufficiency-099", "verdicts": []},
                      "first_run_sha256": "c" * 64, "first_run_problems": ["x"]}]})
    merge_s(closed, path, returned)
    prov = json.loads((closed.golden / "v3-provenance.json").read_text(encoding="utf-8"))
    assert "sufficiency-099" not in [w["label"] for w in prov["worksheets"]] and prov["rejudged"] == []
    assert [w["label"] for w in prov["worksheets"]][:2] == ["pool-01", "pool-02"]
    assert prov["sufficiency"]["pilot"] == {"pilot/sufficiency.json": v3.sha256_of(closed.pilot / "sufficiency.json")}
    names = ("v3-sufficiency.json", "v3-provenance.json")
    files = {n: (closed.golden / n).read_bytes() for n in names}
    merge_s(closed, path, returned)
    assert {n: (closed.golden / n).read_bytes() for n in names} == files  # the same runs: the same files
    other_agents = [dict(r, agent_id=f"agent-b-{r['label']}") for r in returned]
    merge_s(closed, path, other_agents)  # judged again by other agents: replaced, not added
    prov = json.loads((closed.golden / "v3-provenance.json").read_text(encoding="utf-8"))
    labels = {s["label"] for s in manifest["worksheets"]}
    agents = [w["agent_id"] for w in prov["worksheets"] if w["label"] in labels]
    assert agents == [f"agent-b-{x}" for x in sorted(labels)]
    assert len(prov["worksheets"]) == 2 + len(labels)  # the pool's two worksheets, and S's
    # A merge stopped between its two writes is finished by merging again: it reads nothing it wrote.
    real = v3.write_pretty

    def stop(target: Path, obj, check=None) -> None:
        if target.name == "v3-provenance.json":
            raise OSError("stopped")
        real(target, obj, check)

    with monkeypatch.context() as m:
        m.setattr(v3, "write_pretty", stop)
        with pytest.raises(OSError, match="stopped"):
            merge_s(closed, path, returned)
    assert (closed.golden / "v3-sufficiency.json").read_bytes() == files["v3-sufficiency.json"]
    merge_s(closed, path, returned)
    assert {n: (closed.golden / n).read_bytes() for n in names} == files


def test_the_s_merge_never_puts_a_file_its_reader_refuses_in_place(closed, monkeypatch) -> None:
    manifest, path = build_s(closed, "s")
    real = v3.sufficiency_data
    monkeypatch.setattr(v3, "sufficiency_data", lambda *a: real(*a) | {"consistency": {"n": 0, "agree": 0}})
    with pytest.raises(v3.AnnotationError, match="v3-sufficiency.json not written: its reader refuses") as e:
        merge_s(closed, path, s_runs(manifest))
    assert "consistency.n is 0, but repeats holds 20" in str(e.value)
    assert not list(closed.golden.glob("v3-sufficiency.json*"))


# ---------------------------------------------------------------------------------------------------- S: guards and CLI


def test_s_is_merged_only_while_the_pool_stays_closed(closed) -> None:
    manifest, path = build_s(closed, "s")
    prov = json.loads((closed.golden / "v3-provenance.json").read_text(encoding="utf-8"))
    v3.write_pretty(closed.golden / "v3-provenance.json", prov | {"pool": {"rounds": prov["pool"]["rounds"][:-1]}})
    with pytest.raises(v3.AnnotationError, match="the pool isn't closed"):
        merge_s(closed, path, s_runs(manifest))
    assert not (closed.golden / "v3-sufficiency.json").exists()


def test_s_is_not_merged_without_the_pilot_s_it_names(closed) -> None:
    manifest, path = build_s(closed, "s")
    provenance = (closed.golden / "v3-provenance.json").read_bytes()
    (closed.pilot / "sufficiency.json").unlink()
    with pytest.raises(v3.AnnotationError, match="pilot/sufficiency.json is missing: S names the pilot's windows by "
                                                 "it .* Restore it from origin/main"):
        merge_s(closed, path, s_runs(manifest))
    assert not (closed.golden / "v3-sufficiency.json").exists()
    assert (closed.golden / "v3-provenance.json").read_bytes() == provenance


def test_s_is_neither_built_nor_merged_once_generation_is_authorized(closed) -> None:
    from raglab import cli4

    manifest, path = build_s(closed, "s")
    provenance = (closed.golden / "v3-provenance.json").read_bytes()
    record = cli4.api_dir() / "authorization.json"  # a temp folder in tests
    record.write_text(json.dumps([{"phase": "pilot", "commit": "a" * 40}, {"phase": "generation", "commit": "c" * 40}]))
    with pytest.raises(v3.AnnotationError, match="frozen: phase 'generation' was authorized at commit cccccccc"):
        merge_s(closed, path, s_runs(manifest))
    with pytest.raises(v3.AnnotationError, match="v3-sufficiency.json is frozen: phase 'generation'"):
        build_s(closed, "s2")
    assert not (closed.golden / "v3-sufficiency.json").exists()
    assert (closed.golden / "v3-provenance.json").read_bytes() == provenance
    record.unlink()


def test_s_is_not_merged_once_freeze_point_3_has_begun(closed, monkeypatch) -> None:
    from raglab import freeze

    manifest, path = build_s(closed, "s")
    provenance = (closed.golden / "v3-provenance.json").read_bytes()

    def begun(fp, what, stage=None, files=None):
        raise freeze.FreezeError(f"{what} is closed: freeze point {fp} has begun (human/draw.json exists here)")

    monkeypatch.setattr(freeze, "forbid", begun)
    with pytest.raises(v3.AnnotationError, match="freeze point 3 has begun") as e:
        merge_s(closed, path, s_runs(manifest))
    assert "merging ../golden/v3-sufficiency.json, ../golden/v3-provenance.json" in str(e.value)
    assert not (closed.golden / "v3-sufficiency.json").exists()
    assert (closed.golden / "v3-provenance.json").read_bytes() == provenance


def test_the_s_commands_run_from_the_command_line(closed, monkeypatch, capsys) -> None:
    monkeypatch.setattr(v3, "GOLDEN", closed.golden)
    monkeypatch.setattr(v3, "pool_corpus", lambda: closed.corpus)
    out = closed.tmp / "cli-s"
    monkeypatch.setattr(sys, "argv", ["v3_annotations.py", "golden-sufficiency", "--out", str(out)])
    v3.main()
    assert "S: 23 window(s) (2 masked) and 20 repeat(s) in 6 worksheet(s)" in capsys.readouterr().out
    manifest_path = out / "sufficiency-manifest.json"
    returned = save(closed, "cli-verdicts.json", s_runs(json.loads(manifest_path.read_text(encoding="utf-8"))))
    monkeypatch.setattr(sys, "argv", ["v3_annotations.py", "golden-merge-sufficiency", "--manifest", str(manifest_path),
                                      "--verdicts", str(returned)])
    v3.main()
    assert ("S merged: 23 window(s) judged (12 yes, 1 partly, 10 no); 20 of 20 repeat(s) agree"
            in capsys.readouterr().out)
    assert annotations4.load_sufficiency(closed.golden / "v3-sufficiency.json")["consistency"] == {"n": 20, "agree": 20}
    monkeypatch.setattr(sys, "argv", ["v3_annotations.py", "golden-merge-sufficiency", "--manifest", str(returned),
                                      "--verdicts", str(returned)])
    with pytest.raises(SystemExit, match="Error: not merged: .* isn't an S manifest"):
        v3.main()


# ---------------------------------------------------------------------------------------------------- keys: references


KEY_PROMPT_SHA = v3.sha256_of(v3.PROMPTS / "v3-keys.md")
REFERENCES = {"q001": [SEEDS], "q002": [WATERING, PESTS], "q003": [PRUNING, COMPOST]}  # the final grade-2 sections
EVERY_SECTION = (SEEDS, SOIL, WATERING, PESTS, FROST, MULCH, PRUNING, COMPOST, TOOLS, HARVEST, ROWS)  # page order
KEY_SHEET_WORDS = POOL_SHEET_WORDS + ("target", "trim", "cap", "share", "removed", "priority")


def test_a_reference_keeps_the_target_then_the_chains_sections_by_share_and_count_under_the_cap(monkeypatch) -> None:
    corpus = toy_corpus()
    # Shown in document order, so a section's position says nothing about whether it is the target.
    late = Question("q009", TEXT["q003"], "scenario", COMPOST, {})
    kept, record = v3.golden_reference(late, {COMPOST: 2, SOIL: 2}, {}, corpus.by_id, corpus.index)
    assert record == {"kept": [SOIL, COMPOST], "removed_by_cap": [], "trim_dropped": []}
    assert [s["location"] for s in kept] == [SOIL, COMPOST]
    q = Question("q001", TEXT["q001"], "keyword", SEEDS, {})
    labels = {**{loc: 2 for loc in (SEEDS, SOIL, WATERING, MULCH, PRUNING, COMPOST, HARVEST, ROWS)}, PESTS: 1, FROST: 0}
    shares = {ROWS: (2, 0.5), PRUNING: (1, 0.5), COMPOST: (1, 0.123456789), WATERING: (1, 1e-9)}  # no window: the rest
    monkeypatch.setattr(v3.params, "REFERENCE_CAP_CHARS", 150)
    kept, record = v3.golden_reference(q, labels, shares, corpus.by_id, corpus.index)
    # The target always; then by the largest share a chain window holds, then by how many deliver it; then the rest
    # in document order; each while it fits: Watering (90 characters) doesn't, and Soil (58) after it does.
    assert record["kept"] == [s["location"] for s in kept] == [SEEDS, SOIL]
    assert kept[0] == {"location": SEEDS, "heading": "Garden > Seeds", "text": "## Seeds\n\n" + SECTIONS[0][2]}
    assert record["removed_by_cap"] == [
        {"location": ROWS, "windows": 2, "largest_share": 0.5},  # two windows put it ahead of Pruning ...
        {"location": PRUNING, "windows": 1, "largest_share": 0.5},  # ... which comes first in the document
        {"location": COMPOST, "windows": 1, "largest_share": 0.123457},  # rounded to 6 places
        {"location": WATERING, "windows": 1, "largest_share": 0.000001},  # delivered: never shown as 0.0
        {"location": MULCH, "windows": 0, "largest_share": 0.0},  # no window delivers these: they come last, in
        {"location": HARVEST, "windows": 0, "largest_share": 0.0}]  # document order, as the rule takes them
    assert record["trim_dropped"] == [] and v3.shown_share(0, 0.0) == 0.0 and v3.shown_share(3, 1.0) == 1.0
    # The trim fallback drops the last kept sections in priority order, never the target; the cap's list stays.
    _, trimmed = v3.golden_reference(q, labels, shares, corpus.by_id, corpus.index, trim=1)
    assert trimmed == dict(record, kept=[SEEDS], trim_dropped=[SOIL])
    with pytest.raises(v3.AnnotationError, match="^q001: can't trim 2 sections: only 1 besides the target$"):
        v3.golden_reference(q, labels, shares, corpus.by_id, corpus.index, trim=2)


def test_the_cap_lists_every_section_it_removes_with_what_the_chains_windows_deliver(monkeypatch) -> None:
    corpus = toy_corpus()
    q = Question("q001", TEXT["q001"], "keyword", SEEDS, {})
    labels = {loc: 2 for loc in EVERY_SECTION}  # every section answers, to fill the reference
    shares = v3.chain_shares(q, labels, corpus.windows, corpus.index)
    # hhr's 4.8k window holds Frost, Mulch and the start of Rows; the baseline's, Watering; heading+bm25's, Soil and
    # Tools. A share is Stage 3's coverage_fractions, the measure delivered_shares takes.
    assert v3.CHAIN_WINDOWS == ("hhr-4.8k-med", "base-4.8k-med", "bm25-4.8k-med")
    hhr = corpus.windows.window(CONDITIONS["hhr-4.8k-med"], TEXT["q001"])
    part = coverage_fractions(hhr, [corpus.index.get(ROWS)], corpus.index)[0]
    assert shares == {**{loc: (0, 0.0) for loc in EVERY_SECTION}, FROST: (1, 1.0), MULCH: (1, 1.0),
                      WATERING: (1, 1.0), SOIL: (1, 1.0), TOOLS: (1, 1.0), ROWS: (1, part)} and part == 0.140625
    # Under 20,000 characters, Rows (16,648) fits after what the chain delivers; Compost, which no window delivers,
    # doesn't, and is listed at 0 and 0.0; Harvest, after it in the document, still fits.
    _, record = v3.golden_reference(q, labels, shares, corpus.by_id, corpus.index)
    assert record["removed_by_cap"] == [{"location": COMPOST, "windows": 0, "largest_share": 0.0}]
    assert record["kept"] == [loc for loc in EVERY_SECTION if loc != COMPOST]
    monkeypatch.setattr(v3.params, "REFERENCE_CAP_CHARS", 10_000)
    _, record = v3.golden_reference(q, labels, shares, corpus.by_id, corpus.index, trim=2)
    assert record["removed_by_cap"] == [{"location": ROWS, "windows": 1, "largest_share": 0.140625}]
    assert record["trim_dropped"] == [COMPOST, HARVEST]  # the last two kept, in priority order


@pytest.fixture
def s_merged(closed) -> SimpleNamespace:
    """The toy world once S is merged on the closed pool's labels: the keys come next."""
    manifest, path = build_s(closed, "s")
    merge_s(closed, path, s_runs(manifest))
    return closed


def build_keys(world, name: str, trims: dict[str, int] | None = None) -> tuple[dict, Path]:
    out = world.tmp / name
    manifest = v3.cmd_golden_keys(out, trims, golden=world.golden, corpus=world.corpus)
    return manifest, out / "keys-manifest.json"


def test_keys_are_built_once_the_pool_is_closed_and_s_is_merged(world) -> None:
    with pytest.raises(v3.AnnotationError, match="the pool isn't closed"):
        build_keys(world, "k-early")  # no round merged yet
    close_pool(world)
    with pytest.raises(v3.AnnotationError, match=r"the keys come after S, in the plan's order: build and merge S "
                                                 r"first \(golden-sufficiency, then golden-merge-sufficiency\)$"):
        build_keys(world, "k-early")
    assert not (world.tmp / "k-early").exists()
    manifest, path = build_s(world, "s")
    merge_s(world, path, s_runs(manifest))
    keys, _ = build_keys(world, "k")
    assert keys["base_labels_sha256"] == v3.labels_sha256(FINAL_LABELS) and keys["corpus_fingerprint"] == FINGERPRINT
    assert keys["judge_model"] == "claude-opus-5-5"
    assert keys["prompt"] == {"name": "v3-keys.md", "sha256": KEY_PROMPT_SHA}
    assert keys["trims"] == {} and keys["references"] == {
        qid: {"kept": locs, "removed_by_cap": [], "trim_dropped": []} for qid, locs in REFERENCES.items()}


def test_key_worksheets_are_blind_alone_in_their_folders_and_the_same_every_time(s_merged) -> None:
    manifest, _ = build_keys(s_merged, "k")
    s_merged.corpus = toy_corpus()  # fresh rankings and windows
    again, _ = build_keys(s_merged, "k-again")
    assert [(s["label"], s["questions"], s["trim"], s["entries"]) for s in manifest["worksheets"]] == [
        ("keys-01", ["q001", "q002", "q003"], 0, 3)]
    corpus = s_merged.corpus
    for s, t in zip(manifest["worksheets"], again["worksheets"], strict=True):
        assert Path(s["path"]).read_bytes() == Path(t["path"]).read_bytes() and s["sha256"] == t["sha256"]
        folder = Path(s["path"]).parent
        assert folder.name == s["label"] and [p.name for p in folder.iterdir()] == ["worksheet.json"]
        text = Path(s["path"]).read_text(encoding="utf-8")
        assert not [w for w in KEY_SHEET_WORDS if w in text.lower()]  # nothing names a window, the target or a trim
        entries = json.loads(text)
        assert [e["id"] for e in entries] == s["questions"] and v3.worksheet_sha256(entries) == s["sha256"]
        for e in entries:  # what the prompt describes: the id, the question and the reference sections R1, R2, ...
            assert list(e) == ["id", "question", "reference"] and e["question"] == TEXT[e["id"]]
            assert [list(r) for r in e["reference"]] == [["id", "heading", "text"]] * len(e["reference"])
            assert [r["id"] for r in e["reference"]] == [f"R{i}" for i in range(1, len(e["reference"]) + 1)]
            # Each section whole, in document order, exactly as the correctness judge will see the reference.
            seen = judgeplan.reference_sections(REFERENCES[e["id"]], corpus.by_id, corpus.index)
            assert [(r["heading"], r["text"]) for r in e["reference"]] == [(x.heading, x.text) for x in seen]
    assert {k: v for k, v in again.items() if k != "worksheets"} == \
        {k: v for k, v in manifest.items() if k != "worksheets"}


def test_each_key_run_gets_the_frozen_key_prompt_word_for_word(s_merged) -> None:
    manifest, _ = build_keys(s_merged, "k", {"q003": 1})
    prompt = (v3.PROMPTS / "v3-keys.md").read_text(encoding="utf-8")
    assert manifest["prompt"] == {"name": "v3-keys.md", "sha256": KEY_PROMPT_SHA} and len(manifest["worksheets"]) == 2
    for s in manifest["worksheets"]:
        assert s["instruction"] == prompt.replace("{input}", s["path"]) and "{input}" not in s["instruction"]


def test_key_batches_hold_whole_questions_in_id_order_and_a_trim_sits_alone_after_them(monkeypatch) -> None:
    corpus = toy_corpus()
    questions = [Question(q["id"], q["question"], q["style"], q["target"], FINAL_LABELS[q["id"]]) for q in QUESTIONS]
    labels = dict(FINAL_LABELS, q001={**FINAL_LABELS["q001"], SOIL: 2, MULCH: 2})  # q001: three sections to trim from
    assert v3.KEY_BATCH_CHARS == 60_000

    def layout(close_at: int, trims: dict[str, int] | None = None) -> list[tuple]:
        monkeypatch.setattr(v3, "KEY_BATCH_CHARS", close_at)
        sheets, _ = v3.key_sheets(questions, labels, corpus.windows, corpus.by_id, corpus.index, trims or {})
        return [(s["label"], s["questions"], s["trim"], [len(e["reference"]) for e in s["entries"]]) for s in sheets]

    sheets, _ = v3.key_sheets(questions, labels, corpus.windows, corpus.by_id, corpus.index, {})
    sizes = {e["id"]: sum(len(r["text"]) for r in e["reference"]) for s in sheets for e in s["entries"]}
    assert sizes == {"q001": 210, "q002": 167, "q003": 5_010}  # characters of reference
    assert layout(60_000) == [("keys-01", ["q001", "q002", "q003"], 0, [3, 2, 2])]
    assert layout(167) == [("keys-01", ["q001"], 0, [3]), ("keys-02", ["q002"], 0, [2]), ("keys-03", ["q003"], 0, [2])]
    assert layout(377) == [("keys-01", ["q001", "q002"], 0, [3, 2]), ("keys-02", ["q003"], 0, [2])]
    assert layout(378) == [("keys-01", ["q001", "q002", "q003"], 0, [3, 2, 2])]
    # A trimmed question also sits alone at each trim from 1 to its own: after the batches, by trim, then question,
    # the n-th question's worksheet at trim t numbered B + (t - 1) * Q + n (B batches, Q questions), so a later --trim
    # leaves every other worksheet's label as it was.
    assert layout(377, {"q003": 1}) == [
        ("keys-01", ["q001", "q002"], 0, [3, 2]), ("keys-02", ["q003"], 0, [2]), ("keys-05", ["q003"], 1, [1])]
    assert layout(377, {"q003": 1, "q001": 2}) == [
        ("keys-01", ["q001", "q002"], 0, [3, 2]), ("keys-02", ["q003"], 0, [2]), ("keys-03", ["q001"], 1, [2]),
        ("keys-05", ["q003"], 1, [1]), ("keys-06", ["q001"], 2, [1])]
    assert layout(60_000, {"q002": 1}) == [("keys-01", ["q001", "q002", "q003"], 0, [3, 2, 2]),
                                           ("keys-03", ["q002"], 1, [1])]


def test_key_worksheets_go_into_an_empty_folder_outside_the_project_on_the_pinned_corpus(s_merged) -> None:
    with pytest.raises(v3.AnnotationError, match="outside the project"):
        v3.cmd_golden_keys(v3.STAGE / "key-sheets", golden=s_merged.golden, corpus=s_merged.corpus)
    used = s_merged.tmp / "used"
    used.mkdir()
    (used / "old.json").write_text("[]")
    with pytest.raises(v3.AnnotationError, match="isn't an empty folder"):
        v3.cmd_golden_keys(used, golden=s_merged.golden, corpus=s_merged.corpus)
    for trims, given in (({"q009": 1}, "q009=1"), ({"q001": 0}, "q001=0"), ({"q002": True}, "q002=True")):
        with pytest.raises(v3.AnnotationError, match=f"--trim takes a golden question and a trim of 1 or more, not "
                                                     f"{given}$"):
            build_keys(s_merged, "k", trims)
    with pytest.raises(v3.AnnotationError, match="q001: can't trim 1 sections: only 0 besides the target"):
        build_keys(s_merged, "k", {"q001": 1})  # q001's reference is its target alone
    assert not (s_merged.tmp / "k").exists()  # refused before anything is written
    s_merged.corpus = v3.PoolCorpus(CorpusLock("toy/garden", "toy-1.0", "0" * 40, "f" * 64), s_merged.corpus.by_id,
                                    s_merged.corpus.index, s_merged.corpus.windows)
    with pytest.raises(v3.AnnotationError, match="v3.yaml doesn't match the pinned corpus"):
        build_keys(s_merged, "k")


def test_a_trim_is_given_once_per_question_as_qid_equals_n() -> None:
    assert v3.parse_trims([]) == {} and v3.parse_trims(["q017=1", "q036=12"]) == {"q017": 1, "q036": 12}
    for bad in ("q017", "q017=", "q017=0", "q017=-1", "q017=1.5", "q017=one", "q017=²", "q017=1=2"):
        with pytest.raises(v3.AnnotationError, match="--trim takes QID=N with N 1 or more, such as q017=1, not "):
            v3.parse_trims([bad])
    with pytest.raises(v3.AnnotationError, match="--trim gives q017 twice: give each question its trim once"):
        v3.parse_trims(["q017=1", "q017=2"])


# ---------------------------------------------------------------------------------------------------- keys: the checker


@pytest.fixture(scope="module")
def toy_keys() -> list[dict]:
    """The key worksheet's entries on the toy's final labels, as key_sheets lays them out: one batch of the three."""
    corpus = toy_corpus()
    questions = [Question(q["id"], q["question"], q["style"], q["target"], FINAL_LABELS[q["id"]]) for q in QUESTIONS]
    (sheet,), _ = v3.key_sheets(questions, FINAL_LABELS, corpus.windows, corpus.by_id, corpus.index, {})
    return sheet["entries"]


def toy_key(entry: dict) -> dict:
    """What a key agent returns for an entry: an essential nugget stated in every section (each further section's
    words as an alternative) and a supporting nugget from R1 alone."""
    opening = {s["id"]: s["text"].split("\n\n", 1)[1][:30] for s in entry["reference"]}  # each body's first words
    return {"id": entry["id"], "nuggets": [
        {"text": opening["R1"].strip(), "essential": True,
         "alternatives": [words.strip() for sid, words in opening.items() if sid != "R1"],
         "quotes": [{"section": sid, "quote": words} for sid, words in opening.items()]},
        {"text": "A detail of the first section", "essential": False, "alternatives": [],
         "quotes": [{"section": "R1", "quote": entry["reference"][0]["text"][-20:]}]}]}


def no_common_fact(entry: dict) -> dict:
    """A key whose sections state no fact in common: the essential nugget is quoted from R1 alone."""
    key = toy_key(entry)
    essential = key["nuggets"][0]
    return dict(key, nuggets=[dict(essential, alternatives=[], quotes=essential["quotes"][:1]), *key["nuggets"][1:]])


def q003_unshared(entry: dict) -> dict:
    """A key writer for whom q003's two sections state no fact in common; every other key passes."""
    return no_common_fact(entry) if entry["id"] == "q003" else toy_key(entry)


def q001_detailed(entry: dict) -> dict:
    """toy_key, with q001's supporting nugget worded two ways: an alternative on a nugget that isn't essential."""
    key = toy_key(entry)
    if entry["id"] == "q001":
        key["nuggets"][1]["alternatives"] = ["A detail of the only section"]
    return key


def key_run(entries: list[dict], writer=toy_key) -> dict:
    return {"label": "keys-01", "agent_id": "agent-1", "model": v3.JUDGE_MODEL, "prompt_sha256": KEY_PROMPT_SHA,
            "nuggets": [writer(e) for e in entries]}


def shown_by(entries: list[dict]) -> dict[str, list[dict]]:
    return {e["id"]: e["reference"] for e in entries}


def edited(run: dict, qid: str, n: int | None = None, **changes) -> dict:
    """The run with qid's key changed: its nugget n (from 1) when n is given, else the key itself."""
    run = copy.deepcopy(run)
    key = next(k for k in run["nuggets"] if k["id"] == qid)
    (key["nuggets"][n - 1] if n else key).update(changes)
    return run


def nuggets_of(run: dict, qid: str) -> list[dict]:
    return next(k for k in run["nuggets"] if k["id"] == qid)["nuggets"]


@pytest.mark.parametrize("change, problem", [
    (lambda r: "not a run", "not a run"),
    (lambda r: {k: v for k, v in r.items() if k != "agent_id"}, "exactly the keys"),
    (lambda r: r | {"verdicts": []}, "exactly the keys"),
    (lambda r: r | {"agent_id": " "}, "no agent id"),
    (lambda r: r | {"model": "claude-sonnet-5-5"}, "not claude-opus-5-5"),
    (lambda r: r | {"prompt_sha256": "0" * 64}, "wasn't built from the frozen v3-keys.md"),
    (lambda r: r | {"nuggets": {"q001": []}}, "nuggets must be a list of keys, each {id, nuggets}"),
    (lambda r: r | {"nuggets": [*r["nuggets"], "q001"]}, "key #4 isn't {id, nuggets} with text for id"),
    (lambda r: edited(r, "q001", note="x"), "key #1 isn't {id, nuggets}"),
    (lambda r: edited(r, "q002", id=2), "key #2 isn't {id, nuggets}"),
    (lambda r: edited(r, "q002", id="q009"), "unexpected key q009"),
    (lambda r: r | {"nuggets": [*r["nuggets"], r["nuggets"][0]]}, "two keys for q001"),
    (lambda r: r | {"nuggets": r["nuggets"][1:]}, "q001: no key"),
    # The prompt's form (golden/prompts/v3-keys.md:9), which check_key reads.
    (lambda r: edited(r, "q001", nuggets={"N1": "x"}), "q001: nuggets must be a list of {text, essential, alterna"),
    (lambda r: edited(r, "q001", nuggets=["Sow deep", "Firm it"]), "q001: nugget 1 isn't {text, essential, altern"),
    (lambda r: edited(r, "q001", 1, id="N1"), "q001: nugget 1 isn't {text, essential, alternatives, quotes}"),
    (lambda r: edited(r, "q001", 2, text=" "), "q001: nugget 2: its text must be non-empty text"),
    (lambda r: edited(r, "q001", 1, essential="true"), "q001: nugget 1: essential must be true or false"),
    (lambda r: edited(r, "q001", 1, essential=1), "q001: nugget 1: essential must be true or false"),
    (lambda r: edited(r, "q001", 1, alternatives="Sow deep"), "q001: nugget 1: alternatives must be a list of non"),
    (lambda r: edited(r, "q001", 1, alternatives=[""]), "q001: nugget 1: alternatives must be a list of non-empty"),
    (lambda r: edited(r, "q001", 1, quotes={"R1": "Sow"}), "q001: nugget 1: quotes must be a list of {section, quot"),
    (lambda r: edited(r, "q001", 1, quotes=[{"section": "R1"}]), "q001: nugget 1: quotes must be a list"),
    (lambda r: edited(r, "q001", 1, quotes=[{"section": 1, "quote": "Sow"}]), "q001: nugget 1: quotes must be a list"),
    (lambda r: edited(r, "q001", 1, quotes=[{"section": "R1", "quote": "Sow", "note": ""}]), "quotes must be a list"),
    # The pilot's key rules (check_key, params.KEYS).
    (lambda r: edited(r, "q001", nuggets=nuggets_of(r, "q001")[:1]), "q001: 1 nuggets, not 2-5"),
    (lambda r: edited(r, "q001", nuggets=nuggets_of(r, "q001") * 3), "q001: 6 nuggets, not 2-5"),
    (lambda r: edited(r, "q001", 1, essential=False), "q001: 0 essential nuggets, not 1-3"),
    (lambda r: edited(r, "q001", nuggets=nuggets_of(r, "q001")[:1] * 4), "q001: 4 essential nuggets, not 1-3"),
    (lambda r: edited(r, "q001", 2, quotes=[{"section": "R2", "quote": "Sow"}]), "q001: nugget 2: quote names unknown "
                                                                                 "section 'R2'"),
    (lambda r: edited(r, "q001", 2, quotes=[{"section": "R1", "quote": "Sow it deep"}]), "q001: nugget 2: a quote "
                                                                                         "isn't in R1"),
    (lambda r: edited(r, "q001", 2, quotes=[{"section": "R1", "quote": " "}]), "q001: nugget 2: a quote isn't in R1"),
    (lambda r: edited(r, "q001", 2, quotes=[]), "q001: nugget 2: no quote that holds"),
    (lambda r: edited(r, "q002", 1, quotes=nuggets_of(r, "q002")[0]["quotes"][:1]), "q002: essential nugget 1 isn't "
                                                                                    "quoted from every section: miss"),
    # 2-5 nuggets are 2-5 facts: no two alike, whitespace and case aside (PLAN.md:519).
    (lambda r: edited(r, "q001", nuggets=[*nuggets_of(r, "q001"), dict(nuggets_of(r, "q001")[1],
                                                                       text=" A  DETAIL of the first\nsection")]),
     "q001: nugget 3: the same text as nugget 2"),
])
def test_the_key_checker_refuses_a_run_that_breaks_a_rule(toy_keys, change, problem) -> None:
    run, shown = key_run(toy_keys), shown_by(toy_keys)
    assert v3.check_key_run(run, shown, 0, set(), KEY_PROMPT_SHA) == []
    problems = v3.check_key_run(change(run), shown, 0, set(), KEY_PROMPT_SHA)
    assert any(problem in p for p in problems), problems


def test_a_key_quote_holds_whitespace_aside_and_runs_to_any_length(toy_keys) -> None:
    shown = shown_by(toy_keys)
    run = edited(key_run(toy_keys), "q003", 2, quotes=[{"section": "R1", "quote": PRUNING_BODY[:300]}])
    run = edited(run, "q001", 2, quotes=[{"section": "R1", "quote": "firm  the\n soil over it"}])
    assert v3.check_key_run(run, shown, 0, set(), KEY_PROMPT_SHA) == []
    # Key quotes aren't capped: the golden check, like the frozen pilot check, takes the whole section's body.
    longer = edited(run, "q003", 2, quotes=[{"section": "R1", "quote": PRUNING_BODY}])
    assert v3.check_key({"nuggets": nuggets_of(longer, "q003")}, shown["q003"]) == []
    assert v3.check_key_run(longer, shown, 0, set(), KEY_PROMPT_SHA) == []


def test_a_key_set_aside_for_a_trim_is_let_off_only_the_rule_the_trim_answers(toy_keys) -> None:
    shown = shown_by(toy_keys)
    gap = "q003: essential nugget 1 isn't quoted from every section: missing R2"
    run = key_run(toy_keys, q003_unshared)
    assert v3.check_key_run(run, shown, 0, set(), KEY_PROMPT_SHA) == [gap]
    # A later worksheet holds q003 at trim 1: this key is set aside, and no fact holds in both its sections.
    assert v3.check_key_run(run, shown, 0, {"q003"}, KEY_PROMPT_SHA) == []
    assert v3.check_key_run(run, shown, 0, {"q003"}, KEY_PROMPT_SHA, every=True) == [gap]  # the run in full
    # Every other rule still holds for it.
    assert v3.check_key_run(edited(run, "q003", 1, essential=False), shown, 0, {"q003"}, KEY_PROMPT_SHA) == [
        "q003: 0 essential nuggets, not 1-3"]
    six = edited(run, "q003", nuggets=[dict(n, text=f"{n['text']} ({k})")  # six nuggets, no two alike
                                       for k in range(3) for n in nuggets_of(run, "q003")])
    assert v3.check_key_run(six, shown, 0, {"q003"}, KEY_PROMPT_SHA) == ["q003: 6 nuggets, not 2-5"]
    # A fact in every section, essential or not, means the reference needed no trim.
    needless = ("q003: nugget {} holds in every section, so this reference needs no trim: build the key worksheets "
                "again {}")
    good = key_run(toy_keys)
    assert v3.check_key_run(good, shown, 0, {"q003"}, KEY_PROMPT_SHA) == [needless.format(1, "without --trim q003")]
    assert v3.check_key_run(good, shown, 1, {"q003"}, KEY_PROMPT_SHA) == [needless.format(1, "with --trim q003=1")]
    supporting = edited(run, "q003", 2, quotes=nuggets_of(good, "q003")[0]["quotes"])
    assert v3.check_key_run(supporting, shown, 0, {"q003"}, KEY_PROMPT_SHA) == [needless.format(2, "without --trim "
                                                                                                    "q003")]
    assert v3.check_key_run(supporting, shown, 0, {"q003"}, KEY_PROMPT_SHA, every=True) == [
        gap, needless.format(2, "without --trim q003")]
    # A quote that doesn't hold says nothing of the section it names.
    unheld = edited(run, "q003", 2, quotes=[*nuggets_of(run, "q003")[1]["quotes"],
                                            {"section": "R2", "quote": "Water each plant at noon"}])
    assert v3.check_key_run(unheld, shown, 0, {"q003"}, KEY_PROMPT_SHA) == ["q003: nugget 2: a quote isn't in R2"]


# ---------------------------------------------------------------------------------------------------- keys: the merge


def key_runs(manifest: dict, writer=toy_key, **changes) -> list[dict]:
    """What the agents return: one run per worksheet, a key for each of its entries written by `writer`."""
    return [{"label": s["label"], "agent_id": f"agent-{s['label']}", "model": v3.JUDGE_MODEL,
             "prompt_sha256": manifest["prompt"]["sha256"], "nuggets": [writer(e) for e in sheet_entries(s)]} | changes
            for s in manifest["worksheets"]]


def merge_keys(world, manifest_path: Path, returned, rejudged: tuple = ()) -> dict:
    nuggets = save(world, f"nuggets-{len(list(world.tmp.iterdir()))}.json", returned)
    again = [save(world, f"again-k-{n}-{len(list(world.tmp.iterdir()))}.json", r) for n, r in enumerate(rejudged)]
    return v3.cmd_golden_merge_keys(manifest_path, nuggets, again, golden=world.golden)


def written(entry: dict, writer=toy_key) -> list[dict]:
    """The nuggets v3-keys.json holds for an entry whose key `writer` wrote: numbered N1, N2, ... in order."""
    return [dict(n, id=f"N{i}") for i, n in enumerate(writer(entry)["nuggets"], start=1)]


def provenance_of(world) -> dict:
    return json.loads((world.golden / "v3-provenance.json").read_text(encoding="utf-8"))


def test_the_key_merge_writes_v3_keys_that_its_readers_take(s_merged) -> None:
    manifest, path = build_keys(s_merged, "k")
    summary = merge_keys(s_merged, path, key_runs(manifest, q001_detailed))
    raw = (s_merged.golden / "v3-keys.json").read_text(encoding="utf-8")
    data = json.loads(raw)
    assert raw == json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n"  # the P form
    assert annotations4.load_keys(s_merged.golden / "v3-keys.json") == data  # its reader takes it
    assert data["provenance"] == {"judge_model": "claude-opus-5-5", "plan_sha256": v3.sha256_of(v3.STAGE / "PLAN.md"),
                                  "prompt": KEY_PROMPT_SHA, "worksheets": ["keys-01"], "trims": {}}
    entries = sheet_entries(manifest["worksheets"][0])
    assert data["keys"] == {e["id"]: {"nuggets": written(e, q001_detailed), "reference": REFERENCES[e["id"]],
                                      "trimmed": 0, "removed_by_cap": []}
                            for e in entries}  # every golden question has a key
    # Only an essential nugget's alternatives count (PLAN.md:536-537): q001's is on a supporting nugget.
    assert data["rest_on_alternatives"] == ["q002", "q003"] and data["trimmed"] == []
    assert summary == {"keys": 3, "rest_on_alternatives": ["q002", "q003"], "trimmed": [], "rejudged": []}
    assert s_merged.forbids == [3, 3, 3, 3, 3]  # freeze point 3 checked by every merge, this one too
    # Judge plan reads it as C will: each key with the reference its writer saw, whole and in document order.
    corpus = s_merged.corpus
    asked = [AskedQuestion(q["id"], q["question"], q["style"], q["target"], frozenset(REFERENCES[q["id"]]))
             for q in QUESTIONS]
    graded = judgeplan.graded_questions(asked, annotations4.keys_for_judging(data), corpus.by_id, corpus.index)
    for e in entries:
        assert [(r.heading, r.text) for r in graded[e["id"]].reference] == \
            [(r["heading"], r["text"]) for r in e["reference"]]
        assert graded[e["id"]].key == tuple(Nugget(n["id"], n["text"], n["essential"], tuple(n["alternatives"]))
                                            for n in written(e, q001_detailed))


def test_the_key_merge_records_its_part_in_v3_provenance_and_keeps_the_other_parts(s_merged) -> None:
    before = provenance_of(s_merged)
    logged = [{"batch": "sufficiency-002", "first_run": {"label": "sufficiency-002", "verdicts": []},
               "first_run_sha256": "c" * 64, "first_run_problems": ["x"]}]
    v3.write_pretty(s_merged.golden / "v3-provenance.json", before | {"rejudged": logged})
    manifest, path = build_keys(s_merged, "k")
    (run,) = key_runs(manifest)
    merge_keys(s_merged, path, [run])
    raw = (s_merged.golden / "v3-provenance.json").read_text(encoding="utf-8")
    prov = json.loads(raw)
    assert raw == json.dumps(prov, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    assert prov["keys"] == {"worksheets": {"keys-01": ["q001", "q002", "q003"]},
                            "references": {qid: {"kept": locs, "removed": [], "trim_dropped": []}
                                           for qid, locs in REFERENCES.items()},
                            "trims": {}}
    assert prov["pool"] == before["pool"] and prov["sufficiency"] == before["sufficiency"]
    assert prov["rejudged"] == logged
    (sheet,) = manifest["worksheets"]
    assert prov["worksheets"] == sorted(before["worksheets"] + [
        {"label": "keys-01", "sha256": sheet["sha256"], "entries": 3, "prompt_sha256": KEY_PROMPT_SHA,
         "agent_id": "agent-keys-01", "run_sha256": v3._run_sha256(run), "run": run}], key=lambda w: w["label"])
    assert prov["prompts"] == {**before["prompts"], "v3-keys.md": KEY_PROMPT_SHA}
    assert prov["annotations_sha256"] == v3.sha256_of(Path(v3.__file__).resolve())
    assert prov["corpus_fingerprint"] == FINGERPRINT and prov["judge_model"] == "claude-opus-5-5"
    assert set(prov) == {"plan_sha256", "annotations_sha256", "corpus_fingerprint", "judge_model", "prompts", "pool",
                         "sufficiency", "keys", "worksheets", "rejudged"}
    assert not list(s_merged.golden.glob("*.tmp"))


def test_a_key_still_failing_once_judged_again_is_trimmed_in_a_worksheet_of_its_own(s_merged) -> None:
    first, path = build_keys(s_merged, "k")
    failed = key_runs(first, q003_unshared)
    gap = "keys-01: q003: essential nugget 1 isn't quoted from every section: missing R2"
    with pytest.raises(v3.AnnotationError, match=f"judge these batches again .*\n  {gap}$"):
        merge_keys(s_merged, path, failed)
    again = key_runs(first, q003_unshared, agent_id="agent-keys-01-b")  # judged again, whole: still no common fact
    with pytest.raises(v3.AnnotationError, match=f"\n  {gap}$"):
        merge_keys(s_merged, path, failed, rejudged=(again,))
    # The fallback: q003 alone at trim 1, its reference cut from the end of its priority order, never the target.
    trimmed, path = build_keys(s_merged, "k-trim", {"q003": 1})
    assert [(s["label"], s["questions"], s["trim"]) for s in trimmed["worksheets"]] == [
        ("keys-01", ["q001", "q002", "q003"], 0), ("keys-04", ["q003"], 1)]
    assert trimmed["worksheets"][0]["sha256"] == first["worksheets"][0]["sha256"]  # the batch is the same worksheet
    (entry,) = sheet_entries(trimmed["worksheets"][1])
    assert [r["heading"] for r in entry["reference"]] == ["Garden > Pruning"]  # Compost, which no window delivers, goes
    assert trimmed["references"]["q003"] == {"kept": [PRUNING], "removed_by_cap": [], "trim_dropped": [COMPOST]}
    fresh = key_runs(trimmed)[1]
    summary = merge_keys(s_merged, path, [failed[0], fresh], rejudged=(again,))
    assert summary == {"keys": 3, "rest_on_alternatives": ["q002"], "trimmed": ["q003"], "rejudged": ["keys-01"]}
    data = annotations4.load_keys(s_merged.golden / "v3-keys.json")
    assert data["keys"]["q003"] == {"nuggets": written(entry), "reference": [PRUNING], "trimmed": 1,
                                    "removed_by_cap": []}
    assert data["provenance"]["trims"] == {"q003": 1} and data["provenance"]["worksheets"] == ["keys-01", "keys-04"]
    batch = sheet_entries(trimmed["worksheets"][0])
    assert [data["keys"][e["id"]]["nuggets"] for e in batch[:2]] == [written(e) for e in batch[:2]]  # batch-mates keep
    prov = provenance_of(s_merged)
    assert prov["keys"]["worksheets"] == {"keys-01": ["q001", "q002", "q003"], "keys-04": ["q003"]}
    assert prov["keys"]["references"]["q003"] == {"kept": [PRUNING], "removed": [], "trim_dropped": [COMPOST]}
    assert prov["keys"]["trims"] == {"q003": 1}
    # The batch judged again is logged with its first run, whose problems include the key the trim set aside.
    assert prov["rejudged"] == [{"batch": "keys-01", "first_run": failed[0],
                                 "first_run_sha256": v3._run_sha256(failed[0]), "first_run_problems": [gap[9:]]}]


def test_a_later_trim_leaves_the_trimmed_worksheets_and_the_runs_judged_for_them_as_they_were(s_merged) -> None:
    # q003's batch judged again still finds no fact in every section of q003's or q002's reference; q003 is trimmed
    # first and its worksheet judged, then q002 too: q003's worksheet keeps its label and its file, so the run judged
    # for it merges as it is.
    def unshared(entry: dict) -> dict:
        return no_common_fact(entry) if entry["id"] in ("q002", "q003") else toy_key(entry)

    first, _ = build_keys(s_merged, "k")
    failed, again = key_runs(first, unshared), key_runs(first, unshared, agent_id="agent-keys-01-b")
    q003, _ = build_keys(s_merged, "k-q003", {"q003": 1})
    judged = key_runs(q003)[1]
    both, path = build_keys(s_merged, "k-both", {"q002": 1, "q003": 1})
    assert [(s["label"], s["questions"], s["trim"]) for s in both["worksheets"]] == [
        ("keys-01", ["q001", "q002", "q003"], 0), ("keys-03", ["q002"], 1), ("keys-04", ["q003"], 1)]
    assert both["worksheets"][2] | {"path": None, "instruction": None} == q003["worksheets"][1] | {
        "path": None, "instruction": None}
    summary = merge_keys(s_merged, path, [failed[0], key_runs(both)[1], judged], rejudged=(again,))
    assert summary["trimmed"] == ["q002", "q003"] and summary["rejudged"] == ["keys-01"]
    assert [w["run"] for w in provenance_of(s_merged)["worksheets"] if w["label"] == "keys-04"] == [judged]


def test_a_trim_is_refused_where_a_fact_holds_in_every_section_at_the_lower_trim(s_merged) -> None:
    manifest, path = build_keys(s_merged, "k", {"q003": 1})
    with pytest.raises(v3.AnnotationError, match="\n  keys-01: q003: nugget 1 holds in every section, so this "
                                                 "reference needs no trim: build the key worksheets again without "
                                                 "--trim q003$"):
        merge_keys(s_merged, path, key_runs(manifest))
    assert not (s_merged.golden / "v3-keys.json").exists()


def test_a_trim_comes_only_after_its_batch_was_judged_again_and_a_batch_is_not_judged_again_and_again(s_merged) -> None:
    first, _ = build_keys(s_merged, "k")
    trimmed, path = build_keys(s_merged, "k-trim", {"q003": 1})
    failed = key_runs(first, q003_unshared)[0]  # q003's sections share no fact
    fresh = key_runs(trimmed)[1]
    untried = "\n  " + re.escape("q003 is trimmed, but keys-01 wasn't judged again (whole) after a run whose key for "
                                  "q003 found no fact in every section: judge it again once, pass it with --rejudged, "
                                  "and trim only a key that still finds none") + "$"
    with pytest.raises(v3.AnnotationError, match=untried):
        merge_keys(s_merged, path, [failed, fresh])  # trimmed before its batch was judged again
    # A first run judged again for another key's fault, whose q003 holds a fact in both sections, shows no gap.
    other = edited(key_runs(first)[0], "q002", 2, quotes=[{"section": "R1", "quote": "Water each plant at noon"}])
    again = [dict(failed, agent_id=f"agent-keys-01-{n}") for n in "bcd"]  # q003 still finds no common fact
    with pytest.raises(v3.AnnotationError, match=untried):
        merge_keys(s_merged, path, [other, fresh], rejudged=([again[0]],))
    # Judged again once more, still without a common fact for q003: the trim is merged, both first runs logged.
    summary = merge_keys(s_merged, path, [other, fresh], rejudged=([again[0]], [again[1]]))
    assert summary["rejudged"] == ["keys-01", "keys-01"]
    assert [r["first_run"] for r in provenance_of(s_merged)["rejudged"]] == [other, again[0]]
    # A run failing only on the key the trim sets aside is judged again once per batch, not again and again.
    once = "\n  keys-01: passed validation; only a batch that failed is judged again$"
    with pytest.raises(v3.AnnotationError, match=once):
        merge_keys(s_merged, path, [other, fresh], rejudged=([again[0]], [again[1]], [again[2]]))
    with pytest.raises(v3.AnnotationError, match=once):
        merge_keys(s_merged, path, [failed, fresh], rejudged=([again[0]], [again[1]]))


def test_a_failed_key_batch_is_merged_only_once_judged_again_whole_and_its_first_run_is_logged(s_merged) -> None:
    manifest, path = build_keys(s_merged, "k")
    good = key_runs(manifest)
    bad = edited(good[0], "q002", 2, quotes=[{"section": "R1", "quote": "Water each plant at noon"}])
    with pytest.raises(v3.AnnotationError, match="judge these batches again") as e:
        merge_keys(s_merged, path, [bad])
    assert "keys-01: q002: nugget 2: a quote isn't in R1" in str(e.value)
    assert not (s_merged.golden / "v3-keys.json").exists()
    with pytest.raises(v3.AnnotationError,
                       match="keys-01: passed validation; only a batch that failed is judged again"):
        merge_keys(s_merged, path, good, rejudged=(good,))
    with pytest.raises(v3.AnnotationError, match="a run for no worksheet of this manifest: 'keys-09'"):
        merge_keys(s_merged, path, [*good, dict(good[0], label="keys-09")])
    with pytest.raises(v3.AnnotationError, match=r"each \{label, agent_id, model, prompt_sha256, nuggets\}"):
        merge_keys(s_merged, path, {"keys-01": good[0]["nuggets"]})
    summary = merge_keys(s_merged, path, [bad], rejudged=(good,))
    assert summary["rejudged"] == ["keys-01"]
    prov = provenance_of(s_merged)
    assert prov["rejudged"] == [{"batch": "keys-01", "first_run": bad, "first_run_sha256": v3._run_sha256(bad),
                                 "first_run_problems": ["q002: nugget 2: a quote isn't in R1",
                                                        "q002: nugget 2: no quote that holds"]}]
    data = json.loads((s_merged.golden / "v3-keys.json").read_text(encoding="utf-8"))
    assert data["keys"]["q002"]["nuggets"] == written(sheet_entries(manifest["worksheets"][0])[1])  # the re-judge's


def test_each_key_worksheet_is_judged_by_its_own_agent(s_merged, monkeypatch) -> None:
    monkeypatch.setattr(v3, "KEY_BATCH_CHARS", 167)
    manifest, path = build_keys(s_merged, "k")
    assert [s["questions"] for s in manifest["worksheets"]] == [["q001", "q002"], ["q003"]]
    good = key_runs(manifest)
    reused = [good[0], dict(good[1], agent_id=good[0]["agent_id"])]
    shared = "judged by the agent that judged keys-01; each worksheet gets its own agent"
    with pytest.raises(v3.AnnotationError, match=f"judge these batches again .*\n  keys-02: {shared}$"):
        merge_keys(s_merged, path, reused)
    assert not (s_merged.golden / "v3-keys.json").exists()
    summary = merge_keys(s_merged, path, reused, rejudged=([good[1]],))  # judged again, by its own agent
    assert summary["rejudged"] == ["keys-02"]
    prov = provenance_of(s_merged)
    assert prov["rejudged"] == [{"batch": "keys-02", "first_run": reused[1],
                                 "first_run_sha256": v3._run_sha256(reused[1]), "first_run_problems": [shared]}]
    assert [w["agent_id"] for w in prov["worksheets"] if w["label"].startswith("keys-")] == ["agent-keys-01",
                                                                                            "agent-keys-02"]


def test_no_key_worksheet_is_judged_by_the_agent_of_a_first_run_judged_again(s_merged, monkeypatch) -> None:
    monkeypatch.setattr(v3, "KEY_BATCH_CHARS", 167)
    manifest, path = build_keys(s_merged, "k")
    good = key_runs(manifest)
    broken = edited(dict(good[0], agent_id="agent-x"), "q002", 2,
                    quotes=[{"section": "R1", "quote": "Water each plant at noon"}])
    reused = dict(good[1], agent_id="agent-x")  # agent-x judged keys-01 first, then keys-02
    after = "judged by the agent whose first run of keys-01 was judged again; each worksheet gets its own agent"
    with pytest.raises(v3.AnnotationError, match=f"judge these batches again .*\n  keys-02: {after}$"):
        merge_keys(s_merged, path, [broken, reused], rejudged=([good[0]],))
    summary = merge_keys(s_merged, path, [broken, reused], rejudged=([good[0]], [good[1]]))
    assert summary["rejudged"] == ["keys-01", "keys-02"]
    assert provenance_of(s_merged)["rejudged"][1]["first_run_problems"] == [after]


def test_no_key_worksheet_is_judged_again_by_the_agent_of_a_later_worksheets_failed_first_run(s_merged,
                                                                                            monkeypatch) -> None:
    monkeypatch.setattr(v3, "KEY_BATCH_CHARS", 167)
    manifest, path = build_keys(s_merged, "k")
    good = key_runs(manifest)

    def broken(run: dict, qid: str) -> dict:
        return edited(run, qid, 2, quotes=[{"section": "R1", "quote": "Sing to each plant at dawn"}])

    # Both first runs fail; agent-c, which judged keys-02 first, then judges keys-01 again: a re-judge comes after
    # every first run of its merge, so agent-c had seen keys-02.
    first = [broken(dict(good[0], agent_id="agent-a"), "q001"), broken(dict(good[1], agent_id="agent-c"), "q003")]
    again = [dict(good[1], agent_id="agent-d"), dict(good[0], agent_id="agent-c")]
    with pytest.raises(v3.AnnotationError, match="\n  keys-01: judged by the agent whose first run of keys-02 was "
                                                 "judged again; each worksheet gets its own agent$"):
        merge_keys(s_merged, path, first, rejudged=(again,))
    assert not (s_merged.golden / "v3-keys.json").exists()
    summary = merge_keys(s_merged, path, first, rejudged=([again[0], dict(good[0], agent_id="agent-e")],))
    assert summary["rejudged"] == ["keys-02", "keys-01"]


def test_no_key_worksheet_is_judged_by_an_agent_an_earlier_merge_recorded(s_merged) -> None:
    manifest, path = build_keys(s_merged, "k")
    (good,) = key_runs(manifest)
    with pytest.raises(v3.AnnotationError, match="\n  keys-01: judged by the agent that judged sufficiency-001; "
                                                 "each worksheet gets its own agent$"):
        merge_keys(s_merged, path, [dict(good, agent_id="agent-sufficiency-001")])
    prov = provenance_of(s_merged)
    first = {"label": "sufficiency-002", "agent_id": "agent-s-first", "verdicts": []}
    v3.write_pretty(s_merged.golden / "v3-provenance.json", prov | {"rejudged": [
        {"batch": "sufficiency-002", "first_run": first, "first_run_sha256": v3._run_sha256(first),
         "first_run_problems": ["missing an invented id"]}]})
    with pytest.raises(v3.AnnotationError, match="\n  keys-01: judged by the agent whose first run of sufficiency-002 "
                                                 "was judged again; each worksheet gets its own agent$"):
        merge_keys(s_merged, path, [dict(good, agent_id=" agent-s-first ")])
    merge_keys(s_merged, path, [dict(good, agent_id="agent-s-first")], rejudged=([good],))  # judged again
    merge_keys(s_merged, path, [good])  # merged again: the keys' own agents and re-judges don't count
    assert [r["batch"] for r in provenance_of(s_merged)["rejudged"]] == ["sufficiency-002"]


def test_the_key_merge_refuses_a_manifest_it_did_not_build(s_merged) -> None:
    manifest, path = build_keys(s_merged, "k", {"q003": 1})
    returned = key_runs(manifest, q003_unshared)
    refs = manifest["references"]
    batch, alone = manifest["worksheets"]
    q003 = refs["q003"]
    for broken, message in (
            ({"worksheets": []}, "isn't a key manifest; build the key worksheets with golden-keys"),
            (dict(manifest, trims={"q003": 0}), "trims must map questions to a trim of 1 or more"),
            (dict(manifest, references=refs | {"q001": dict(refs["q001"], kept=[])}), "references must be"),
            (dict(manifest, references=refs | {"q003": dict(q003, removed_by_cap=[
                {"location": COMPOST, "windows": 1, "largest_share": 0.0}])}), "references must be"),
            (dict(manifest, references=refs | {"q003": dict(q003, removed_by_cap=[
                {"location": COMPOST, "windows": 1, "largest_share": 0.1234567}])}), "references must be"),
            (dict(manifest, references=refs | {"q003": dict(q003, removed_by_cap=[
                {"location": COMPOST, "windows": 4, "largest_share": 0.5}])}), "references must be"),
            (dict(manifest, worksheets=[dict(batch, trim=-1), alone]), "worksheets must be"),
            (dict(manifest, worksheets=[dict(batch, questions="q001"), alone]), "worksheets must be"),
            (dict(manifest, trims={"q003": 1, "q009": 1}), "trims names a question with no reference"),
            (dict(manifest, trims={}), "q003: trim_dropped must list the 0 section"),
            (dict(manifest, worksheets=[batch]), "each question must sit in one worksheet at trim 0, and a trimmed"),
            (dict(manifest, worksheets=[batch, alone, dict(alone, label="keys-03")]), "each question must sit in one"),
            (dict(manifest, trims={"q002": 1, "q003": 1}, worksheets=[batch, dict(alone, questions=["q002", "q003"],
                                                                                   entries=2)]),
             "keys-04: a trim worksheet holds one question alone"),
            (dict(manifest, worksheets=[batch, dict(alone, label="keys-01")]), "a worksheet label is used twice"),
            (dict(manifest, worksheets=[dict(batch, entries=2), alone]), "keys-01: entries must count its questions"),
            (dict(manifest, references={k: v for k, v in refs.items() if k != "q002"},
                  worksheets=[dict(batch, questions=["q001", "q003"], entries=2), alone]), "q002: no reference"),
            (dict(manifest, references=refs | {"q009": refs["q001"]},
                  worksheets=[dict(batch, questions=[*batch["questions"], "q009"], entries=4), alone]),
             "q009: not a golden question"),
            (dict(manifest, references=refs | {"q003": dict(q003, kept=[COMPOST], trim_dropped=[PRUNING])}),
             f"q003: the reference must keep the target, {PRUNING}"),
            (dict(manifest, references=refs | {"q002": dict(refs["q002"], kept=[WATERING])}),
             "q002: kept, removed_by_cap and trim_dropped must part its grade-2 sections, each once"),
            (dict(manifest, references=refs | {"q002": dict(refs["q002"], kept=[WATERING, PESTS, PESTS])}),
             "q002: kept, removed_by_cap and trim_dropped must part"),
            (dict(manifest, corpus_fingerprint="0" * 64), "another corpus"),
            (dict(manifest, prompt={"name": "v3-keys.md", "sha256": "0" * 64}), "the frozen v3-keys.md"),
            (dict(manifest, judge_model="claude-haiku-5-5"), "weren't built for claude-opus-5-5"),
            (dict(manifest, base_labels_sha256="0" * 64), "built on other labels"),
            (dict(manifest, worksheets=[dict(batch, path=alone["path"], sha256=alone["sha256"]), alone]),
             "keys-01: its entries aren't the manifest's questions")):
        with pytest.raises(v3.AnnotationError, match=re.escape(message) if "{" in message else message):
            merge_keys(s_merged, save(s_merged, "broken.json", broken), returned)
    assert not (s_merged.golden / "v3-keys.json").exists()
    again = dict(returned[0], agent_id="agent-keys-01-b")  # keys-01 judged again, whole, before the trim
    merge_keys(s_merged, path, returned, rejudged=([again],))  # the manifest as built merges


def test_the_key_merge_refuses_worksheets_changed_or_lost_after_they_were_written(s_merged) -> None:
    manifest, path = build_keys(s_merged, "k", {"q003": 1})
    returned = key_runs(manifest, q003_unshared)
    sheet = Path(manifest["worksheets"][1]["path"])
    original = sheet.read_bytes()
    sheet.write_bytes(original.replace(b"\n", b"\r\n", 1))
    with pytest.raises(v3.AnnotationError, match="keys-04: the worksheet is missing or changed after it was written"):
        merge_keys(s_merged, path, returned)
    sheet.unlink()
    with pytest.raises(v3.AnnotationError, match="keys-04: the worksheet is missing or changed after it was written"):
        merge_keys(s_merged, path, returned)
    sheet.write_bytes(original)

    def rewritten(label: str, change) -> Path:
        """A manifest that matches worksheet `label` written again with its entries changed by `change`."""
        s = next(s for s in manifest["worksheets"] if s["label"] == label)
        folder = s_merged.tmp / f"edited-{len(list(s_merged.tmp.iterdir()))}" / label
        folder.mkdir(parents=True)
        (folder / "worksheet.json").write_text(json.dumps(change(sheet_entries(s)), indent=1, ensure_ascii=False)
                                               + "\n", encoding="utf-8")
        sheets = [dict(x, path=str(folder / "worksheet.json"), sha256=v3.sha256_of(folder / "worksheet.json"))
                  if x is s else x for x in manifest["worksheets"]]
        return save(s_merged, f"edited-{label}.json", dict(manifest, worksheets=sheets))

    untrimmed = next(e for e in sheet_entries(manifest["worksheets"][0]) if e["id"] == "q003")
    for label, change, message in (
            ("keys-01", lambda es: [dict(e, question="Which tools need oiling?") if e["id"] == "q002" else e
                                    for e in es], "keys-01: q002 asks another question than golden/v3.yaml's"),
            ("keys-04", lambda es: [untrimmed], r"keys-04: q003's reference isn't the 1 section\(s\) its trim leaves"),
            ("keys-01", lambda es: es[::-1], "keys-01: its entries aren't the manifest's questions"),
            ("keys-01", lambda es: [dict(e, reference=[dict(r, id=r["id"].lower()) for r in e["reference"]])
                                    for e in es], "keys-01: its entries aren't the manifest's questions"),
            ("keys-04", lambda es: [dict(es[0], target=PRUNING)], "keys-04: its entries aren't the manifest's")):
        with pytest.raises(v3.AnnotationError, match=message):
            merge_keys(s_merged, rewritten(label, change), returned)
    assert not (s_merged.golden / "v3-keys.json").exists()


def test_the_key_merge_refuses_a_malformed_keys_part_of_the_provenance(s_merged) -> None:
    manifest, path = build_keys(s_merged, "k")
    prov = provenance_of(s_merged)
    for part in ([], {"worksheets": {}}, {"worksheets": [], "references": {}, "trims": {}}):
        v3.write_pretty(s_merged.golden / "v3-provenance.json", prov | {"keys": part})
        with pytest.raises(v3.AnnotationError, match="keys part is malformed: restore it from origin/main"):
            merge_keys(s_merged, path, key_runs(manifest))
    assert not (s_merged.golden / "v3-keys.json").exists()


def test_merging_the_keys_again_replaces_their_file_and_their_part_of_the_provenance(s_merged, monkeypatch) -> None:
    with monkeypatch.context() as m:  # an earlier merge, on two worksheets, one of them judged again
        m.setattr(v3, "KEY_BATCH_CHARS", 167)
        split, split_path = build_keys(s_merged, "k-split")
    good = key_runs(split)
    merge_keys(s_merged, split_path, [good[0], edited(good[1], "q003", 1, essential=False)], rejudged=([good[1]],))
    prov = provenance_of(s_merged)
    assert [w["label"] for w in prov["worksheets"] if w["label"].startswith("keys-")] == ["keys-01", "keys-02"]
    assert [r["batch"] for r in prov["rejudged"]] == ["keys-02"]
    manifest, path = build_keys(s_merged, "k")
    returned = key_runs(manifest)
    merge_keys(s_merged, path, returned)
    prov = provenance_of(s_merged)  # the earlier merge's worksheets and re-judges go; the pool's and S's stay
    assert prov["keys"]["worksheets"] == {"keys-01": ["q001", "q002", "q003"]} and prov["rejudged"] == []
    assert [w["label"] for w in prov["worksheets"] if w["label"].startswith("keys-")] == ["keys-01"]
    assert len(prov["worksheets"]) == 2 + 6 + 1  # the pool's two worksheets, S's six and the keys' one
    names = ("v3-keys.json", "v3-provenance.json")
    files = {n: (s_merged.golden / n).read_bytes() for n in names}
    merge_keys(s_merged, path, returned)
    assert {n: (s_merged.golden / n).read_bytes() for n in names} == files  # the same runs: the same files
    merge_keys(s_merged, path, [dict(r, agent_id=f"agent-b-{r['label']}") for r in returned])  # other agents
    assert [w["agent_id"] for w in provenance_of(s_merged)["worksheets"] if w["label"] == "keys-01"] == [
        "agent-b-keys-01"]
    # A merge stopped between its two writes is finished by merging again: it reads nothing it wrote.
    real = v3.write_pretty

    def stop(target: Path, obj, check=None) -> None:
        if target.name == "v3-provenance.json":
            raise OSError("stopped")
        real(target, obj, check)

    with monkeypatch.context() as m:
        m.setattr(v3, "write_pretty", stop)
        with pytest.raises(OSError, match="stopped"):
            merge_keys(s_merged, path, returned)
    assert (s_merged.golden / "v3-keys.json").read_bytes() == files["v3-keys.json"]
    merge_keys(s_merged, path, returned)
    assert {n: (s_merged.golden / n).read_bytes() for n in names} == files


def test_the_key_merge_never_puts_a_file_its_reader_refuses_in_place(s_merged, monkeypatch) -> None:
    manifest, path = build_keys(s_merged, "k")
    real = v3.keys_data
    monkeypatch.setattr(v3, "keys_data", lambda *a: real(*a) | {"trimmed": ["q001"]})
    with pytest.raises(v3.AnnotationError, match="v3-keys.json not written: its reader refuses") as e:
        merge_keys(s_merged, path, key_runs(manifest))
    assert "trimmed: must list exactly the questions whose key has trimmed > 0" in str(e.value)
    assert not list(s_merged.golden.glob("v3-keys.json*"))


# ---------------------------------------------------------------------------------------------------- keys: guards, CLI


S_STOPPED = (r"golden/v3-sufficiency.json is written but v3-provenance.json records no S: the S merge stopped "
             r"between its two writes\. Merge S again \(golden-merge-sufficiency with the same manifest and runs\); "
             r"its worksheets need no new run$")


def test_the_keys_are_merged_only_while_the_pool_stays_closed_and_s_stays_merged(s_merged) -> None:
    manifest, path = build_keys(s_merged, "k")
    prov = provenance_of(s_merged)
    v3.write_pretty(s_merged.golden / "v3-provenance.json", {k: v for k, v in prov.items() if k != "sufficiency"})
    with pytest.raises(v3.AnnotationError, match=S_STOPPED):
        merge_keys(s_merged, path, key_runs(manifest))
    with pytest.raises(v3.AnnotationError, match=S_STOPPED):
        build_keys(s_merged, "k-again")
    (s_merged.golden / "v3-sufficiency.json").unlink()
    with pytest.raises(v3.AnnotationError, match="the keys come after S, in the plan's order"):
        merge_keys(s_merged, path, key_runs(manifest))
    with pytest.raises(v3.AnnotationError, match="the keys come after S, in the plan's order"):
        build_keys(s_merged, "k-again")
    v3.write_pretty(s_merged.golden / "v3-provenance.json", prov | {"pool": {"rounds": prov["pool"]["rounds"][:-1]}})
    with pytest.raises(v3.AnnotationError, match="the pool isn't closed"):
        merge_keys(s_merged, path, key_runs(manifest))
    with pytest.raises(v3.AnnotationError, match="the pool isn't closed"):
        build_keys(s_merged, "k-again")
    assert not (s_merged.golden / "v3-keys.json").exists() and not (s_merged.tmp / "k-again").exists()


def test_a_first_s_merge_stopped_between_its_two_writes_holds_the_keys_until_s_is_merged_again(closed,
                                                                                                monkeypatch) -> None:
    manifest, path = build_s(closed, "s")
    returned = s_runs(manifest)
    real = v3.write_pretty

    def stop(target: Path, obj, check=None) -> None:
        if target.name == "v3-provenance.json":
            raise OSError("stopped")
        real(target, obj, check)

    with monkeypatch.context() as m:
        m.setattr(v3, "write_pretty", stop)
        with pytest.raises(OSError, match="stopped"):
            merge_s(closed, path, returned)
    written = (closed.golden / "v3-sufficiency.json").read_bytes()
    assert "sufficiency" not in provenance_of(closed)
    with pytest.raises(v3.AnnotationError, match=S_STOPPED):
        build_keys(closed, "k-early")
    assert not (closed.tmp / "k-early").exists()
    merge_s(closed, path, returned)  # what the message says: the same manifest and runs, no new run
    assert (closed.golden / "v3-sufficiency.json").read_bytes() == written
    manifest, path = build_keys(closed, "k")
    merge_keys(closed, path, key_runs(manifest))


def test_the_keys_are_neither_built_nor_merged_once_generation_is_authorized(s_merged) -> None:
    from raglab import cli4

    manifest, path = build_keys(s_merged, "k")
    provenance = (s_merged.golden / "v3-provenance.json").read_bytes()
    record = cli4.api_dir() / "authorization.json"  # a temp folder in tests
    record.write_text(json.dumps([{"phase": "pilot", "commit": "a" * 40}, {"phase": "generation", "commit": "c" * 40}]))
    with pytest.raises(v3.AnnotationError, match="frozen: phase 'generation' was authorized at commit cccccccc"):
        merge_keys(s_merged, path, key_runs(manifest))
    with pytest.raises(v3.AnnotationError, match="v3-keys.json is frozen: phase 'generation'"):
        build_keys(s_merged, "k2")
    assert not (s_merged.golden / "v3-keys.json").exists() and not (s_merged.tmp / "k2").exists()
    assert (s_merged.golden / "v3-provenance.json").read_bytes() == provenance
    record.unlink()


def test_the_keys_are_not_merged_once_freeze_point_3_has_begun(s_merged, monkeypatch) -> None:
    from raglab import freeze

    manifest, path = build_keys(s_merged, "k")
    provenance = (s_merged.golden / "v3-provenance.json").read_bytes()

    def begun(fp, what, stage=None, files=None):
        raise freeze.FreezeError(f"{what} is closed: freeze point {fp} has begun (human/draw.json exists here)")

    monkeypatch.setattr(freeze, "forbid", begun)
    with pytest.raises(v3.AnnotationError, match="freeze point 3 has begun") as e:
        merge_keys(s_merged, path, key_runs(manifest))
    assert "merging ../golden/v3-keys.json, ../golden/v3-provenance.json" in str(e.value)
    assert not (s_merged.golden / "v3-keys.json").exists()
    assert (s_merged.golden / "v3-provenance.json").read_bytes() == provenance


def test_the_key_commands_run_from_the_command_line(s_merged, monkeypatch, capsys) -> None:
    monkeypatch.setattr(v3, "GOLDEN", s_merged.golden)
    monkeypatch.setattr(v3, "pool_corpus", lambda: s_merged.corpus)
    out = s_merged.tmp / "cli-keys"
    monkeypatch.setattr(sys, "argv", ["v3_annotations.py", "golden-keys", "--out", str(out), "--trim", "q003=1"])
    v3.main()
    assert "keys: 3 question(s) (0 cut by the cap, 1 trimmed) in 2 worksheet(s)" in capsys.readouterr().out
    manifest_path = out / "keys-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    returned = save(s_merged, "cli-nuggets.json", key_runs(manifest, q003_unshared))
    again = save(s_merged, "cli-again.json", key_runs(manifest, q003_unshared, agent_id="agent-keys-01-b")[:1])
    monkeypatch.setattr(sys, "argv", ["v3_annotations.py", "golden-merge-keys", "--manifest", str(manifest_path),
                                      "--nuggets", str(returned), "--rejudged", str(again)])
    v3.main()
    assert ("keys merged: 3 question(s), 1 resting on alternatives, 1 trimmed and 0 cut by the cap"
            in capsys.readouterr().out)
    assert annotations4.load_keys(s_merged.golden / "v3-keys.json")["trimmed"] == ["q003"]
    for argv, message in ((["golden-keys", "--out", str(s_merged.tmp / "cli-2"), "--trim", "q003"], "--trim takes QID"),
                          (["golden-merge-keys", "--manifest", str(returned), "--nuggets", str(returned)],
                           "not merged: .* isn't a key manifest")):
        monkeypatch.setattr(sys, "argv", ["v3_annotations.py", *argv])
        with pytest.raises(SystemExit, match=f"Error: {message}"):
            v3.main()


def test_the_shared_toy_files_lay_out_the_keys_as_golden_merge_keys_writes_them(monkeypatch) -> None:
    from tests import golden_toy as toy

    _, by_id, index = toy.corpus()
    asked = {q["id"]: Question(q["id"], q["question"], q["style"], q["target"], q["judgments"])
             for q in toy.v3_doc()["questions"]}
    # The toy declares its shares, as no window is built there; a cap that holds only Tails and Bridles cuts q002's
    # reference as the toy says.
    shares = {"q001": {}, "q002": {toy.TAILS: (3, 1.0), toy.BRIDLES: (2, 1.0), toy.SPARS: (1, 0.4375)}, "q003": {}}
    references, sizes = {}, {}
    for qid, key in toy.KEYS.items():
        q = asked[qid]
        with monkeypatch.context() as m:
            if qid == "q002":
                whole = v3.golden_reference(q, q.judgments, {}, by_id, index)[0]
                m.setattr(v3.params, "REFERENCE_CAP_CHARS", sum(len(s["text"]) for s in whole[:2]))
            kept, _ = v3.golden_reference(q, q.judgments, shares[qid], by_id, index)
            sizes[qid] = sum(len(s["text"]) for s in kept)
            _, references[qid] = v3.golden_reference(q, q.judgments, shares[qid], by_id, index, key["trimmed"])
    assert references == {qid: {"kept": k["reference"], "removed_by_cap": k["removed_by_cap"],
                                "trim_dropped": toy.TRIM_DROPPED.get(qid, [])} for qid, k in toy.KEYS.items()}
    # One batch of the three, then q003 alone at trim 1, worksheet 1 + 3 as the third question; the key the trim set
    # aside isn't merged.
    assert v3.whole_batches(sizes, v3.KEY_BATCH_CHARS) == [["q001", "q002", "q003"]]
    sheets = [{"label": "keys-01", "questions": ["q001", "q002", "q003"], "trim": 0, "entries": 3},
              {"label": "keys-04", "questions": ["q003"], "trim": 1, "entries": 1}]
    manifest = {"corpus_fingerprint": toy.FINGERPRINT, "trims": {"q003": 1}, "references": references,
                "worksheets": [dict(s, sha256=toy.fake_sha(s["label"])) for s in sheets]}

    runs = {label: run for label, run in toy.runs().items() if label.startswith("keys-")}
    prompt = toy.fake_sha("v3-keys.md")
    data = v3.keys_data(manifest, runs, prompt)
    expected = toy.keys_doc()
    plan_sha = data["provenance"]["plan_sha256"]  # the real PLAN.md's; the toy's is invented
    assert data == dict(expected, provenance=dict(expected["provenance"], plan_sha256=plan_sha))
    prov = v3.keys_provenance({}, manifest, runs, [], prompt)
    assert prov["keys"] == toy.provenance_doc()["keys"]
    assert prov["worksheets"] == [w for w in toy.provenance_doc()["worksheets"] if w["label"].startswith("keys-")]


def test_a_refusal_names_a_merge_command_that_exists(monkeypatch, capsys) -> None:
    """The pool's messages and the readers of S and the keys (raglab/annotations4.py) name the command that merges a
    file again."""
    for command in ("golden-merge-pool", annotations4._MERGED_BY["v3-sufficiency.json"],
                    annotations4._MERGED_BY["v3-keys.json"]):
        monkeypatch.setattr(sys, "argv", ["v3_annotations.py", command, "--help"])
        with pytest.raises(SystemExit) as e:
            v3.main()
        assert e.value.code == 0 and f"v3_annotations.py {command} " in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------------- annotate verify


FP1 = "f" * 40  # freeze point 1's commit, as the toy pilot report records it (invented)
TOY_PILOT = {"questions.yaml": "questions: []\n", "labels.json": "{}\n", "keys.json": "{}\n"}  # invented stand-ins
POOL_PROMPT_SHA = v3.sha256_of(v3.PROMPTS / "v2-pool-judge.md")
TOP_UP = {"q001": {WATERING: 0}, "q002": {SOIL: 2}}  # the toy's top-up labels, on sections v3 hasn't judged


def toy_git(trees: dict[str, dict[str, bytes]], down: str = "", commits: dict[str, str] | None = None,
            history: dict[str, list[str]] | None = None) -> v3.GitFiles:
    """git for the toy: each ref's files under the paths verify names them by; `commits`, the last commit on
    origin/main to change each path; `history`, every commit on origin/main that changed it, the last first; `down`,
    why origin/main can't be read."""
    from raglab import freeze

    def origin_sha256(rel: str) -> str | None:
        if down:
            raise freeze.FreezeError(down)
        data = trees["origin/main"].get(rel)
        return None if data is None else hashlib.sha256(data).hexdigest()

    return v3.GitFiles(origin_sha256, lambda ref, rel: trees.get(ref, {}).get(rel),
                       lambda rel: (commits or {}).get(rel), lambda rel: list((history or {}).get(rel, [])))


def push_pilot(world) -> None:
    """The toy pilot's annotation files and report as freeze point 1 left them, which git holds on origin/main and
    at that commit, and v2.yaml on origin/main."""
    for name, text in TOY_PILOT.items():
        (world.pilot / name).write_text(text, encoding="utf-8")
    (world.pilot / "REPORT.json").write_text(json.dumps({"fp1_commit": FP1}) + "\n", encoding="utf-8")
    pushed = {f"pilot/{name}": (world.pilot / name).read_bytes() for name in (*TOY_PILOT, "sufficiency.json")}
    world.trees = {"origin/main": {**pushed, "../golden/v2.yaml": world.v2_bytes}, FP1: dict(pushed)}
    world.commits, world.history = {}, {}
    world.git = toy_git(world.trees, commits=world.commits, history=world.history)


@pytest.fixture
def verified(s_merged) -> SimpleNamespace:
    """The whole toy world as freeze point 2 pushes it: the pool closed, S merged, and the keys merged once keys-01
    was judged again and q003 trimmed by 1; the toy pilot as freeze point 1 left it."""
    first, _ = build_keys(s_merged, "k")
    failed = key_runs(first, q003_unshared)
    again = key_runs(first, q003_unshared, agent_id="agent-keys-01-b")
    trimmed, path = build_keys(s_merged, "k-trim", {"q003": 1})
    merge_keys(s_merged, path, [failed[0], key_runs(trimmed)[1]], rejudged=(again,))
    push_pilot(s_merged)
    return s_merged


def verify(world) -> dict:
    return v3.cmd_verify(world.golden, world.corpus, world.git)


def refused(world) -> str:
    """verify's refusal: NOT OK, then each problem on a line of its own."""
    with pytest.raises(v3.AnnotationError) as e:
        verify(world)
    return str(e.value)


def files_under(folder: Path) -> dict[Path, bytes]:
    return {p: p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def edit_json(world, name: str, change: Callable[[object], object]) -> None:
    """golden/<name> edited by hand: `change` alters its data in place."""
    path = world.golden / name
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    v3.write_pretty(path, data)


def in_provenance(change: Callable[[dict], object]) -> Callable[[SimpleNamespace], None]:
    return lambda world: edit_json(world, "v3-provenance.json", change)


def provenance_rewritten(change: Callable[[dict], object], **dump) -> Callable[[SimpleNamespace], None]:
    """v3-provenance.json changed by `change` and written by json.dumps(**dump), not in the form every merge writes
    (pretty)."""
    def corrupt(world) -> None:
        path = world.golden / "v3-provenance.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        change(data)
        path.write_text(json.dumps(data, **dump) + "\n", encoding="utf-8")

    return corrupt


def nan_logged(provenance: dict) -> None:
    """keys-01's logged first run holding NaN, its SHA-256 made to match: a run that fails as before."""
    entry = provenance["rejudged"][0]
    entry["first_run"]["nuggets"][0]["nuggets"][0]["essential"] = float("nan")
    entry["first_run_sha256"] = v3._run_sha256(entry["first_run"])


def infinity_recorded(provenance: dict) -> None:
    """pool-01's recorded run holding Infinity, its SHA-256 made to match."""
    w = record(provenance, "pool-01")
    w["run"]["graded"][0]["grade"] = float("inf")
    w["run_sha256"] = v3._run_sha256(w["run"])


def in_s(change: Callable[[dict], object]) -> Callable[[SimpleNamespace], None]:
    return lambda world: edit_json(world, "v3-sufficiency.json", change)


def in_keys(change: Callable[[dict], object]) -> Callable[[SimpleNamespace], None]:
    return lambda world: edit_json(world, "v3-keys.json", change)


def in_v3(change: Callable[[dict], object]) -> Callable[[SimpleNamespace], None]:
    """golden/v3.yaml edited by hand, in the form dump_golden writes."""
    def corrupt(world) -> None:
        data = copy.deepcopy(load_golden(world.golden / "v3.yaml").raw)
        change(data)
        dump_golden(data, world.golden / "v3.yaml")

    return corrupt


def question_of(data: dict, qid: str) -> dict:
    return next(q for q in data["questions"] if q["id"] == qid)


def record(provenance: dict, label: str) -> dict:
    """A worksheet's record in v3-provenance.json."""
    return next(w for w in provenance["worksheets"] if w["label"] == label)


def pilot_file(name: str, text: str | None) -> Callable[[SimpleNamespace], None]:
    """The toy pilot's file `name` rewritten with `text`, or removed (None)."""
    def corrupt(world) -> None:
        path = world.pilot / name
        path.unlink() if text is None else path.write_text(text, encoding="utf-8")

    return corrupt


def removed(name: str) -> Callable[[SimpleNamespace], None]:
    return lambda world: (world.golden / name).unlink()


def verdict_dropped(qid: str, condition: str | None = None) -> Callable[[dict], None]:
    """S's file without the verdict on qid's window in `condition` (None: every window of qid), nor its repeat:
    nothing its reader can see."""
    def change(suff: dict) -> None:
        dropped = {(qid, c) for c in suff["windows"][qid] if condition in (None, c)}
        if condition is None:
            del suff["windows"][qid]
        else:
            del suff["windows"][qid][condition]
        suff["repeats"] = [r for r in suff["repeats"] if (r["question"], r["condition"]) not in dropped]
        suff["consistency"] = {"n": len(suff["repeats"]),
                               "agree": sum(1 for r in suff["repeats"] if r["first"] == r["second"])}

    return change


def one_repeat_fewer(suff: dict) -> None:
    suff["repeats"].pop()
    suff["consistency"] = {"n": 19, "agree": 19}


def two_ids_swapped(provenance: dict) -> None:
    items = provenance["sufficiency"]["items"]
    a, b = sorted(items)[:2]
    items[a], items[b] = items[b], items[a]


def an_id_moved(provenance: dict) -> None:
    sheets = provenance["sufficiency"]["worksheets"]
    sheets["sufficiency-002"].append(sheets["sufficiency-001"].pop())


def trimmed_twice(keys: dict) -> None:
    keys["keys"]["q003"]["trimmed"] = keys["provenance"]["trims"]["q003"] = 2


def logged_for_another_batch(provenance: dict) -> None:
    """keys-01's logged first run labelled keys-04, its SHA-256 made to match: the log lacks keys-01's first run."""
    entry = provenance["rejudged"][0]
    entry["first_run"]["label"] = "keys-04"
    entry["first_run_sha256"] = v3._run_sha256(entry["first_run"])


def round_1_runs(manifest: dict) -> list[dict]:
    return runs(manifest, ROUND_1_GRADES)


def round_2_runs(manifest: dict) -> list[dict]:
    return runs(manifest, {("q002", FROST): 1})


ANOTHER_MODEL = "judged by 'another-model', not claude-opus-5-5"  # a run's problem once judged by another model


def a_logged_first_run(batch: str, manifest: str, runs_of: Callable[[dict], list[dict]], problems: list[str],
                       **changes) -> Callable[[SimpleNamespace], None]:
    """`batch`'s run as `runs_of` returns it for the worksheets of `manifest` (under the world's tmp folder), by an
    agent of its own unless `changes` names one, logged first in v3-provenance.json's re-judge log as a first run
    that failed on `problems`."""
    def corrupt(world) -> None:
        built = json.loads((world.tmp / manifest).read_text(encoding="utf-8"))
        first = next(r for r in runs_of(built) if r["label"] == batch) | {"agent_id": f"agent-{batch}-first"} | changes
        in_provenance(lambda p: p["rejudged"].insert(0, {
            "batch": batch, "first_run": first, "first_run_sha256": v3._run_sha256(first),
            "first_run_problems": problems}))(world)

    return corrupt


def run_edited(label: str, change: Callable[[dict], object]) -> Callable[[SimpleNamespace], None]:
    """`label`'s recorded run changed by `change`, its run_sha256 made to match."""
    def edit(provenance: dict) -> None:
        w = record(provenance, label)
        change(w["run"])
        w["run_sha256"] = v3._run_sha256(w["run"])

    return in_provenance(edit)


def judged_by(label: str, agent: str) -> Callable[[SimpleNamespace], None]:
    """`label`'s record and its run both naming `agent`, the run's SHA-256 made to match."""
    def edit(provenance: dict) -> None:
        w = record(provenance, label)
        w["agent_id"] = w["run"]["agent_id"] = agent
        w["run_sha256"] = v3._run_sha256(w["run"])

    return in_provenance(edit)


def in_turn(*corruptions: Callable[[SimpleNamespace], None]) -> Callable[[SimpleNamespace], None]:
    return lambda world: [corrupt(world) for corrupt in corruptions]


def nugget_text_changed(keys: dict) -> None:
    keys["keys"]["q001"]["nuggets"][0]["text"] = "Plant the seed at any depth you like"


def supporting_made_essential(keys: dict) -> None:
    """q002's supporting nugget made essential, with the essential one's quotes, so every key rule still holds."""
    n1, n2 = keys["keys"]["q002"]["nuggets"][:2]
    n2.update(essential=True, quotes=copy.deepcopy(n1["quotes"]), text="Any watering schedule is fine")


def s_yes_to_partly(suff: dict) -> None:
    """The first yes on a window judged once made a partly: its quote still holds, and no repeat changes."""
    repeated = {(r["question"], r["condition"]) for r in suff["repeats"]}
    qid, condition = next((qid, c) for qid, by_condition in suff["windows"].items() for c, v in by_condition.items()
                          if v["answers"] == "yes" and (qid, c) not in repeated)
    suff["windows"][qid][condition]["answers"] = "partly"


def a_repeat_judged_otherwise(suff: dict) -> None:
    """The first repeat's second verdict changed, and the consistency figure with it: S's reader and rules hold."""
    first = suff["repeats"][0]
    first["second"] = "no" if first["second"] != "no" else "yes"
    suff["consistency"]["agree"] = sum(1 for r in suff["repeats"] if r["first"] == r["second"])


def test_verify_passes_the_whole_toy_world_and_writes_nothing(verified, capsys) -> None:
    before = files_under(verified.tmp)
    summary = verify(verified)
    assert summary == {
        "pool": {"rounds": 3, "grades": 9},
        "sufficiency": {"windows": 23, "masked": 2, "worksheets": 6, "repeats": 20, "agree": 20},
        "keys": {"keys": 3, "capped": 0, "trimmed": ["q003"], "rest_on_alternatives": ["q002"], "worksheets": 2},
        "provenance": {"worksheets": 10, "rejudged": ["keys-01"]}, "fp1_commit": FP1, "later": []}
    assert capsys.readouterr().out == (
        "annotate verify: OK\n"
        "  golden/v3.yaml: v2 plus 9 pool grade(s) from 3 round(s), the last finding nothing new\n"
        "  S: 23 window(s) (2 masked) in 6 worksheet(s); 20 judged twice, 20 agreeing\n"
        "  keys: 3 (0 cut by the cap, 1 trimmed, 1 resting on alternatives) in 2 worksheet(s)\n"
        "  v3-provenance.json: 10 worksheet(s), each judged by its own agent; 1 batch(es) judged again\n"
        "  pilot: freeze point 1's annotation files, unchanged since ffffffff\n"
        "  freeze point 4: no golden file yet\n")
    assert files_under(verified.tmp) == before  # nothing written


CORRUPTIONS = [  # each check of verify, and a corruption only it catches (or catches first)
    # golden/v3.yaml and the pool
    pytest.param(in_v3(lambda d: question_of(d, "q001").update(notes="An invented note")),
                 "golden/v3.yaml isn't v2.yaml plus the pool's grades", id="v3-field"),
    pytest.param(in_v3(lambda d: question_of(d, "q001")["judgments"].update({SOIL: 2})),
                 "q001: v2's label on guide/garden#soil changed", id="v3-v2-label"),
    pytest.param(in_v3(lambda d: question_of(d, "q001")["judgments"].update({MULCH: 2})),
                 "no verdict on q001's masked-4.8k-med window, which exists", id="v3-pool-grade"),
    pytest.param(in_provenance(lambda p: p["pool"]["rounds"].pop()), "golden/v3.yaml: the pool isn't closed",
                 id="pool-open"),
    pytest.param(in_provenance(lambda p: p["pool"]["rounds"][1]["items"][0].update(windows=["hhr-4.8k-med"])),
                 "pool round 2 isn't the rule's draw on the labels before it", id="pool-draw"),
    pytest.param(in_provenance(lambda p: p["pool"].update(notes="An invented note")),
                 "v3-provenance.json's pool rounds are malformed", id="pool-part"),
    pytest.param(in_provenance(lambda p: record(p, "pool-01").update(sha256="0" * 64)),
                 "pool-01's SHA-256 isn't that of the worksheet rebuilt from the corpus and the labels",
                 id="pool-sheet"),
    pytest.param(in_provenance(lambda p: p["pool"]["rounds"][0]["worksheets"].append(["pool-09"])),
                 "pool round 1 names the worksheets ['pool-01', ['pool-09']], but its items fill ['pool-01']",
                 id="pool-sheet-label"),
    # S
    pytest.param(in_s(verdict_dropped("q002", MASKED)), "no verdict on q002's masked-4.8k-med window, which exists",
                 id="s-masked-missing"),
    pytest.param(in_s(lambda s: s["windows"]["q001"].update({MASKED: {"answers": "no", "quote": ""}})),
                 "a verdict on q001's masked-4.8k-med window, which doesn't exist", id="s-masked-extra"),
    pytest.param(in_s(verdict_dropped("q001")), "no verdict on q001's hybrid-4.8k-med window", id="s-question"),
    pytest.param(in_s(lambda s: s["windows"]["q002"]["hhr-4.8k-med"].update(quote="Sing to each plant at dawn")),
                 "q002 hhr-4.8k-med: the quote isn't inside one block of the window", id="s-quote"),
    pytest.param(in_s(one_repeat_fewer), "repeats must be the 20 windows drawn by sha256(\"s-repeat:\" + window id)",
                 id="s-repeats"),
    pytest.param(in_s(lambda s: s["consistency"].update(agree=19)), "consistency.agree is 19, but 20 repeats agree",
                 id="s-consistency"),
    pytest.param(in_s(lambda s: s["provenance"].update(prompt="0" * 64)),
                 "v3-sufficiency.json's provenance: prompt isn't the SHA-256 of golden/prompts/v3-sufficiency.md",
                 id="s-prompt"),
    pytest.param(in_provenance(two_ids_swapped), "S's items aren't the ones the corpus gives on v3.yaml's labels",
                 id="s-items"),
    pytest.param(in_provenance(lambda p: p["sufficiency"]["repeats"].popitem()), "S's repeats aren't the ones",
                 id="s-repeat-ids"),
    pytest.param(in_provenance(an_id_moved), "S's worksheets aren't the ones", id="s-layout"),
    pytest.param(in_provenance(lambda p: record(p, "sufficiency-003").update(sha256="0" * 64)),
                 "sufficiency-003's SHA-256 isn't that of the worksheet rebuilt", id="s-sheet"),
    pytest.param(in_provenance(lambda p: p["sufficiency"]["pilot"].update({"pilot/sufficiency.json": "0" * 64})),
                 "S doesn't name pilot/sufficiency.json by origin/main's SHA-256", id="s-pilot"),
    # the keys
    pytest.param(in_keys(lambda k: k["keys"]["q002"].update(reference=[WATERING, FROST])),
                 "v3-keys.json: q002's reference isn't the rule's on v3.yaml's labels", id="keys-reference"),
    pytest.param(in_keys(lambda k: k["keys"]["q001"]["removed_by_cap"].append(
        {"location": TOOLS, "windows": 0, "largest_share": 0.0})),
                 "v3-keys.json: q001's removed_by_cap isn't what the cap removes", id="keys-removed-by-cap"),
    pytest.param(in_keys(lambda k: k["keys"]["q001"]["nuggets"][1]["quotes"][0].update(
        quote="Sing to each plant at dawn")), "v3-keys.json: q001: nugget 2: a quote isn't in R1", id="keys-quote"),
    pytest.param(in_keys(lambda k: k["keys"]["q002"]["nuggets"][0]["quotes"][1].update(
        quote="Sing to each plant at dawn")),
                 "v3-keys.json: q002: essential nugget 1 isn't quoted from every section: missing R2",
                 id="keys-essential"),
    pytest.param(in_keys(lambda k: k["keys"].pop("q001")), "v3-keys.json: q001 has no key; every golden question "
                 "has one", id="keys-missing"),
    pytest.param(in_keys(lambda k: k["keys"].update(q999=copy.deepcopy(k["keys"]["q001"]))),
                 "v3-keys.json: q999 isn't a question of golden/v3.yaml", id="keys-extra"),
    pytest.param(in_keys(lambda k: k["keys"]["q001"]["nuggets"].append(dict(k["keys"]["q001"]["nuggets"][1],
                                                                            id="N3"))),
                 "v3-keys.json: q001: nugget 3: the same text as nugget 2", id="keys-same-nuggets"),
    pytest.param(in_keys(lambda k: k["provenance"].update(prompt="0" * 64)),
                 "v3-keys.json's provenance: prompt isn't the SHA-256 of golden/prompts/v3-keys.md", id="keys-prompt"),
    pytest.param(in_keys(lambda k: k["rest_on_alternatives"].clear()),
                 "rest_on_alternatives must list every key whose essential nugget has alternatives, ['q002']",
                 id="keys-rest"),
    pytest.param(in_keys(trimmed_twice), "v3-keys.json: q003 is trimmed by 2, but v3-provenance.json records 1",
                 id="keys-trimmed"),
    pytest.param(in_keys(lambda k: k["provenance"]["worksheets"].pop()),
                 "v3-keys.json's provenance: worksheets must be the key worksheets, ['keys-01', 'keys-04']",
                 id="keys-file-sheets"),
    pytest.param(in_provenance(lambda p: p["keys"]["trims"].update(q003=2)),
                 "a trim doesn't fit its reference: q003: can't trim 2 sections", id="keys-trims"),
    pytest.param(in_provenance(lambda p: p["keys"]["references"]["q002"].update(removed=[TOOLS])),
                 "the keys' record of q002's reference isn't the rule's", id="keys-references"),
    pytest.param(in_provenance(lambda p: p["keys"]["worksheets"].update({"keys-04": ["q002"]})),
                 "the key worksheets aren't the rule's", id="keys-layout"),
    pytest.param(in_provenance(lambda p: record(p, "keys-04").update(sha256="0" * 64)),
                 "keys-04's SHA-256 isn't that of the worksheet rebuilt", id="keys-sheet"),
    pytest.param(in_provenance(lambda p: p["rejudged"].clear()),
                 "v3-provenance.json: q003 is trimmed, but keys-01 wasn't judged again (whole) after a run whose key "
                 "for q003 found no fact in every section", id="keys-trim-untried"),
    # v3-provenance.json
    pytest.param(in_provenance(lambda p: p.update(plan_sha256="0" * 64)), "plan_sha256 isn't PLAN.md's SHA-256",
                 id="plan"),
    pytest.param(in_provenance(lambda p: p.update(annotations_sha256="0" * 64)),
                 "annotations_sha256 isn't the SHA-256 of analysis/v3_annotations.py", id="module"),
    pytest.param(in_provenance(lambda p: p.update(corpus_fingerprint="0" * 64)),
                 "corpus_fingerprint isn't the pinned corpus's", id="corpus"),
    pytest.param(in_provenance(lambda p: p.update(judge_model="another-model")),
                 "v3-provenance.json: judge_model isn't claude-opus-5-5", id="judge"),
    pytest.param(in_provenance(lambda p: p["prompts"].update({"v3-keys.md": "0" * 64})),
                 "prompts must name v2-pool-judge.md, v3-keys.md, v3-sufficiency.md", id="prompts"),
    pytest.param(in_provenance(lambda p: p.update(notes="An invented note")),
                 "v3-provenance.json: an unknown key 'notes'", id="unknown-key"),
    pytest.param(in_provenance(lambda p: p.pop("prompts")), "v3-provenance.json: no 'prompts'", id="missing-key"),
    pytest.param(in_provenance(lambda p: record(p, "pool-01").update(prompt_sha256=S_PROMPT_SHA)),
                 "pool-01's run wasn't given the frozen v2-pool-judge.md", id="sheet-prompt"),
    pytest.param(in_provenance(lambda p: record(p, "sufficiency-002").update(agent_id="agent-sufficiency-001")),
                 "sufficiency-002 was judged by the agent that judged sufficiency-001; each worksheet gets its own "
                 "agent", id="sheet-agent"),
    pytest.param(in_provenance(lambda p: record(p, "keys-04").update(
        agent_id=record(p, "sufficiency-001")["agent_id"])),
                 "keys-04 was judged by the agent that judged sufficiency-001", id="agent-across-kinds"),
    pytest.param(in_provenance(lambda p: record(p, "keys-04").update(
        agent_id=p["rejudged"][0]["first_run"]["agent_id"])),
                 "keys-04 was judged by the agent whose first run of keys-01 was judged again", id="agent-first-run"),
    pytest.param(in_turn(a_logged_first_run("sufficiency-002", "s/sufficiency-manifest.json", s_runs, [ANOTHER_MODEL],
                                            model="another-model"),
                         judged_by("keys-04", "agent-sufficiency-002-first")),
                 "keys-04 was judged by the agent whose first run of sufficiency-002 was judged again",
                 id="agent-earlier-merges-first-run"),
    # A logged run counts against a later merge's run unless its problem with its agent names that run's worksheet as
    # judged first (S merged again after the keys), and only that worksheet.
    pytest.param(in_turn(a_logged_first_run("sufficiency-002", "s/sufficiency-manifest.json", s_runs, [
        ANOTHER_MODEL, "judged by the agent that judged keys-01; each worksheet gets its own agent"],
                                            model="another-model"),
                         judged_by("keys-04", "agent-sufficiency-002-first")),
                 "keys-04 was judged by the agent whose first run of sufficiency-002 was judged again",
                 id="agent-earlier-merges-first-run-naming-another"),
    pytest.param(in_turn(a_logged_first_run("sufficiency-002", "s/sufficiency-manifest.json", s_runs, [
        ANOTHER_MODEL, "judged by the agent whose first run of keys-04 was judged again; each worksheet gets its own "
                       "agent"], model="another-model"),
                         judged_by("keys-04", "agent-sufficiency-002-first")),
                 "keys-04 was judged by the agent whose first run of sufficiency-002 was judged again",
                 id="agent-earlier-merges-first-run-naming-a-re-judge"),
    # keys-01's re-judge came after every first run of the keys' merge, so its agent had seen keys-04 first.
    pytest.param(a_logged_first_run("keys-04", "k-trim/keys-manifest.json", key_runs, [ANOTHER_MODEL],
                                    agent_id="agent-keys-01-b", model="another-model"),
                 "keys-01 was judged by the agent whose first run of keys-04 was judged again",
                 id="agent-later-first-run"),
    # A run of the same merge naming keys-01 as judged first saw keys-01's first run, which its re-judge came after.
    pytest.param(a_logged_first_run("keys-04", "k-trim/keys-manifest.json", key_runs, [
        ANOTHER_MODEL, "judged by the agent that judged keys-01; each worksheet gets its own agent"],
                                    agent_id="agent-keys-01-b", model="another-model"),
                 "keys-01 was judged by the agent whose first run of keys-04 was judged again",
                 id="agent-later-first-run-naming-it"),
    # Of two recorded runs by one agent, the one judged later is named: keys-01's re-judge came after keys-04's first
    # run, and round 1's re-judge of pool-01 before round 2's first run of pool-02.
    pytest.param(judged_by("keys-04", "agent-keys-01-b"),
                 "keys-01 was judged by the agent that judged keys-04; each worksheet gets its own agent",
                 id="agent-rejudge-after-first-run"),
    pytest.param(in_turn(a_logged_first_run("pool-01", "pool-1/pool-manifest.json", round_1_runs, [ANOTHER_MODEL],
                                            model="another-model"),
                         judged_by("pool-02", "agent-pool-01")),
                 "pool-02 was judged by the agent that judged pool-01; each worksheet gets its own agent",
                 id="agent-later-round"),
    # each worksheet's run, recorded whole: held to its record and its merge's check, and the files rebuilt from them
    pytest.param(in_provenance(lambda p: record(p, "pool-01").update(run_sha256="A" * 64)),
                 "pool-01's run_sha256 isn't the SHA-256 of the run it records, so the record changed after its merge",
                 id="sheet-run"),
    pytest.param(in_provenance(lambda p: record(p, "keys-04").update(run_sha256="0" * 64)),
                 "keys-04's run_sha256 isn't the SHA-256 of the run it records", id="run-sha-replaced"),
    pytest.param(in_provenance(lambda p: record(p, "keys-04").update(agent_id="someone-else")),
                 "keys-04's run names another agent_id than its record", id="record-agent"),
    pytest.param(run_edited("keys-04", lambda r: r.update(label="keys-01")),
                 "keys-04's run names another label than its record", id="run-label"),
    pytest.param(run_edited("pool-02", lambda r: r.update(prompt_sha256=S_PROMPT_SHA)),
                 "pool-02's run names another prompt_sha256 than its record", id="run-prompt"),
    pytest.param(run_edited("sufficiency-001", lambda r: r.update(model="another-model")),
                 "sufficiency-001's run fails its merge's check: judged by 'another-model', not claude-opus-5-5",
                 id="run-model"),
    pytest.param(run_edited("pool-01", lambda r: r["graded"][0].update(grade=3)),
                 "pool-01's run fails its merge's check: bad grade for ('q001', 'guide/garden#frost'): 3",
                 id="run-check"),
    pytest.param(run_edited("pool-01", lambda r: r["graded"][0].update(note="An invented note")),
                 "pool-01's run fails its merge's check: grade #1 isn't {question, location, grade}",
                 id="run-grade-field"),
    pytest.param(in_provenance(lambda p: record(p, "pool-02").update(run="An invented run",
                                                                       run_sha256=v3._run_sha256("An invented run"))),
                 "pool-02's run fails its merge's check: not a run: expected {label, agent_id, model, prompt_sha256, "
                 "graded}", id="run-not-a-run"),
    pytest.param(run_edited("pool-01", lambda r: r["graded"][1].update(grade=1)),
                 "golden/v3.yaml isn't what golden-merge-pool writes from the runs v3-provenance.json records: q001 "
                 "is the first question that differs", id="run-grade"),
    pytest.param(in_v3(lambda d: question_of(d, "q001")["judgments"].update({HARVEST: 1})),
                 "golden/v3.yaml isn't what golden-merge-pool writes from the runs v3-provenance.json records: q001 "
                 "is the first question that differs", id="v3-pooled-grade"),
    pytest.param(lambda world: (world.golden / "v3.yaml").write_text(
        (world.golden / "v3.yaml").read_text(encoding="utf-8") + "# an invented comment\n", encoding="utf-8"),
                 "golden/v3.yaml isn't byte for byte what golden-merge-pool writes from the runs v3-provenance.json "
                 "records, though no question's part differs", id="v3-bytes"),
    pytest.param(lambda world: (world.golden / "v3.yaml").write_bytes(
        (world.golden / "v3.yaml").read_bytes().replace(b"\n", b"\r\n")),
                 "golden/v3.yaml isn't byte for byte what golden-merge-pool writes from the runs v3-provenance.json "
                 "records, though no question's part differs", id="v3-crlf"),
    pytest.param(in_keys(nugget_text_changed),
                 "v3-keys.json isn't what golden-merge-keys writes from the runs v3-provenance.json records: q001 is "
                 "the first question that differs", id="keys-nugget-text"),
    pytest.param(in_keys(supporting_made_essential),
                 "v3-keys.json isn't what golden-merge-keys writes from the runs v3-provenance.json records: q002 is "
                 "the first question that differs", id="keys-made-essential"),
    pytest.param(in_s(s_yes_to_partly),
                 "v3-sufficiency.json isn't what golden-merge-sufficiency writes from the runs v3-provenance.json "
                 "records: q002 is the first question that differs", id="s-yes-to-partly"),
    pytest.param(in_s(a_repeat_judged_otherwise),
                 "v3-sufficiency.json isn't what golden-merge-sufficiency writes from the runs v3-provenance.json "
                 "records: q001 is the first question that differs", id="s-repeat"),
    pytest.param(in_provenance(lambda p: record(p, "pool-01").update(entries=99)),
                 "pool-01 records 99 entries; it holds 3", id="sheet-entries"),
    pytest.param(in_provenance(lambda p: record(p, "pool-01").update(entries=3.0)),
                 "pool-01 records 3.0 entries; it holds 3", id="sheet-entries-float"),
    pytest.param(in_provenance(lambda p: record(p, "keys-04").update(entries=True)),
                 "keys-04 records True entries; it holds 1", id="sheet-entries-bool"),
    pytest.param(in_provenance(lambda p: p["worksheets"].remove(record(p, "pool-02"))),
                 "no record of pool-02, a worksheet the rule rebuilds", id="sheet-missing"),
    pytest.param(in_provenance(lambda p: p["worksheets"].append(
        dict(record(p, "keys-04"), label="keys-03", agent_id="agent-keys-03"))),
                 "keys-03 isn't a worksheet the rule rebuilds", id="sheet-extra"),
    pytest.param(in_provenance(lambda p: p["worksheets"].append(  # a digit int() doesn't read
        dict(record(p, "keys-04"), label="keys-²", agent_id="agent-keys-sup"))),
                 "keys-² isn't a worksheet the rule rebuilds", id="sheet-label-digit"),
    pytest.param(in_provenance(lambda p: p["rejudged"][0]["first_run"].update(agent_id="agent-other")),
                 "re-judge #1 (keys-01): first_run_sha256 isn't the SHA-256 of the first run it logs",
                 id="rejudged-run"),
    pytest.param(in_provenance(lambda p: p["rejudged"][0].update(batch="keys-09")),
                 "re-judge #1 names 'keys-09', no worksheet it records", id="rejudged-batch"),
    pytest.param(in_provenance(lambda p: p["rejudged"][0].update(first_run_problems=[])),
                 "re-judge #1 (keys-01) lists no problem of its first run", id="rejudged-problems"),
    pytest.param(in_provenance(lambda p: p["rejudged"][0].update(first_run_problems=["An invented problem"])),
                 "v3-provenance.json: re-judge #1 (keys-01): first_run_problems aren't its first run's problems as its "
                 "merge lists them: the log changed after the merge (restore the file from origin/main), or "
                 "analysis/v3_annotations.py lists a check's problems otherwise than when keys-01 was merged (list "
                 "them as it did then)", id="rejudged-problems-invented"),
    pytest.param(in_provenance(lambda p: p["rejudged"][0].update(first_run_problems=[ANOTHER_MODEL])),
                 "re-judge #1 (keys-01): first_run_problems aren't its first run's problems",
                 id="rejudged-problems-other"),
    pytest.param(in_provenance(lambda p: p["rejudged"][0]["first_run_problems"].append("An invented problem")),
                 "re-judge #1 (keys-01): first_run_problems aren't its first run's problems",
                 id="rejudged-problems-more"),
    pytest.param(in_provenance(logged_for_another_batch), "re-judge #1 (keys-01) must log that batch's first run, "
                 "whole", id="rejudged-label"),
    pytest.param(in_provenance(lambda p: p["rejudged"].append(copy.deepcopy(p["rejudged"][0]))),
                 "re-judge #2 (keys-01): its first run passes validation; only a batch that failed is judged again",
                 id="rejudged-passing"),
    pytest.param(a_logged_first_run("sufficiency-002", "s/sufficiency-manifest.json", s_runs, ["An invented problem"]),
                 "re-judge #1 (sufficiency-002): its first run passes validation", id="rejudged-passing-s"),
    pytest.param(a_logged_first_run("pool-01", "pool-1/pool-manifest.json", round_1_runs, ["An invented problem"]),
                 "re-judge #1 (pool-01): its first run passes validation", id="rejudged-passing-pool"),
    # A logged run's problem with its agent stands for a run the record doesn't hold only when it names a worksheet of
    # the part that may be merged again after its own (the keys for S, S for the keys), which may have judged it by
    # another agent since: not one of its own part, nor of the pool, closed before S.
    pytest.param(a_logged_first_run("sufficiency-002", "s/sufficiency-manifest.json", s_runs, [
        "judged by the agent that judged sufficiency-001; each worksheet gets its own agent"]),
                 "re-judge #1 (sufficiency-002): its first run passes validation", id="rejudged-passing-own-part"),
    pytest.param(a_logged_first_run("sufficiency-002", "s/sufficiency-manifest.json", s_runs, [
        "judged by the agent that judged pool-01; each worksheet gets its own agent"]),
                 "re-judge #1 (sufficiency-002): its first run passes validation", id="rejudged-passing-naming-pool"),
    pytest.param(a_logged_first_run("pool-01", "pool-1/pool-manifest.json", round_1_runs, [
        "judged by the agent that judged keys-04; each worksheet gets its own agent"]),
                 "re-judge #1 (pool-01): its first run passes validation", id="rejudged-passing-pool-naming-keys"),
    # freeze point 1's pilot files, and origin/main
    pytest.param(pilot_file("labels.json", '{"labels": {}}\n'),
                 "pilot/labels.json changed since freeze point 1 (commit ffffffff)", id="pilot-changed"),
    pytest.param(pilot_file("keys.json", None), "pilot/keys.json is missing", id="pilot-missing"),
    pytest.param(pilot_file("REPORT.json", "{}\n"), "pilot/REPORT.json records no freeze point 1 commit",
                 id="pilot-commit"),
    pytest.param(lambda world: world.trees.pop(FP1),
                 "pilot/questions.yaml can't be read at freeze point 1's commit ffffffff", id="pilot-commit-unread"),
    pytest.param(lambda world: world.trees["origin/main"].update({"pilot/questions.yaml": b"questions: [q999]\n"}),
                 "pilot/questions.yaml isn't as on origin/main", id="pilot-origin"),
    pytest.param(lambda world: world.trees["origin/main"].update({"../golden/v2.yaml": b"version: 2\n"}),
                 "golden/v2.yaml isn't as on origin/main", id="v2-origin"),
    pytest.param(lambda world: setattr(world, "git", toy_git(world.trees, down="couldn't read main from GitHub")),
                 "origin/main can't be read, so nothing is compared with it: couldn't read main from GitHub",
                 id="github"),
    # the files themselves
    pytest.param(removed("v3-sufficiency.json"), "v3-sufficiency.json doesn't exist yet", id="s-file"),
    pytest.param(lambda world: (world.golden / "v3-keys.json").write_text("{", encoding="utf-8"),
                 "v3-keys.json is not JSON with unique keys", id="keys-file"),
    pytest.param(removed("v3-provenance.json"),
                 "v3-provenance.json doesn't exist yet: every golden merge writes its part", id="provenance-file"),
    pytest.param(provenance_rewritten(lambda p: None, indent=2, sort_keys=True, ensure_ascii=False),
                 "v3-provenance.json is malformed: restore it from origin/main", id="provenance-layout"),
    pytest.param(provenance_rewritten(nan_logged, indent=1, sort_keys=True, ensure_ascii=False),
                 "v3-provenance.json is malformed: restore it from origin/main", id="provenance-nan"),
    pytest.param(provenance_rewritten(infinity_recorded, indent=1, sort_keys=True, ensure_ascii=False),
                 "v3-provenance.json is malformed: restore it from origin/main", id="provenance-infinity"),
    pytest.param(provenance_rewritten(lambda p: record(p, "keys-04")["run"].update(agent_id="\ud800"), indent=1,
                                      sort_keys=True),
                 "v3-provenance.json is malformed: restore it from origin/main", id="provenance-surrogate"),
    pytest.param(provenance_rewritten(lambda p: p["rejudged"][0]["first_run"].update(agent_id="\udfff"), indent=1,
                                      sort_keys=True),
                 "v3-provenance.json is malformed: restore it from origin/main", id="provenance-surrogate-logged"),
]


@pytest.mark.parametrize("corrupt, problem", CORRUPTIONS)
def test_verify_fails_on_each_corruption_and_lists_the_problem(verified, corrupt, problem) -> None:
    corrupt(verified)
    message = refused(verified)
    assert message.startswith("NOT OK: ") and problem in message


def test_no_file_is_rebuilt_from_a_recorded_run_that_doesnt_hold(verified) -> None:
    # keys-01's recorded run edited after its merge: that is the one problem, not v3-keys.json as the edited run
    # would build it.
    in_provenance(lambda p: record(p, "keys-01")["run"]["nuggets"][0]["nuggets"][0].update(
        text="An invented text"))(verified)
    message = refused(verified)
    assert message.startswith("NOT OK: 1 problem(s)")
    assert message.endswith("keys-01's run_sha256 isn't the SHA-256 of the run it records, so the record changed "
                            "after its merge")


def test_no_file_is_rebuilt_from_a_run_its_merges_check_wasnt_rebuilt_for(verified) -> None:
    # Round 2 isn't the rule's draw, so pool-02's check isn't rebuilt: its run, graded otherwise since its merge, is
    # held to its record only, and v3.yaml isn't rebuilt from it.
    in_provenance(lambda p: p["pool"]["rounds"][1]["items"][0].update(windows=["hhr-4.8k-med"]))(verified)
    run_edited("pool-02", lambda r: r["graded"][0].update(grade=0))(verified)
    message = refused(verified)
    assert message.startswith("NOT OK: 1 problem(s)")
    assert "v3-provenance.json: pool round 2 isn't the rule's draw on the labels before it" in message


def test_a_file_unlike_what_its_runs_build_names_the_first_question_that_differs(verified) -> None:
    def changed(keys: dict) -> None:
        for qid in ("q003", "q002"):
            keys["keys"][qid]["nuggets"][1]["text"] = f"An invented text for {qid}"

    in_keys(changed)(verified)
    assert refused(verified).endswith("v3-keys.json isn't what golden-merge-keys writes from the runs "
                                      "v3-provenance.json records: q002 is the first question that differs")


@pytest.mark.parametrize("batch, manifest, runs_of", [("sufficiency-002", "s/sufficiency-manifest.json", s_runs),
                                                      ("pool-01", "pool-1/pool-manifest.json", round_1_runs)])
def test_a_logged_s_or_pool_first_run_that_failed_verifies(verified, batch, manifest, runs_of) -> None:
    a_logged_first_run(batch, manifest, runs_of, [ANOTHER_MODEL], model="another-model")(verified)
    assert verify(verified)["provenance"]["rejudged"] == [batch, "keys-01"]


@pytest.mark.parametrize("batch, manifest, runs_of", [("sufficiency-002", "s/sufficiency-manifest.json", s_runs),
                                                      ("pool-01", "pool-1/pool-manifest.json", round_1_runs)])
def test_a_batch_judged_again_by_the_agent_of_its_own_first_run_verifies(verified, batch, manifest, runs_of) -> None:
    # settle_runs refuses only the agent of another worksheet's first run, so verify takes the merge's runs as it does.
    agent = record(provenance_of(verified), batch)["agent_id"]
    a_logged_first_run(batch, manifest, runs_of, [ANOTHER_MODEL], agent_id=agent, model="another-model")(verified)
    assert verify(verified)["provenance"]["rejudged"] == [batch, "keys-01"]


def test_an_earlier_rounds_re_judge_agent_may_have_a_later_rounds_first_run_logged(verified) -> None:
    # Round 1's merge comes before round 2's: pool-01 was judged again by agent-pool-01, whose first run of pool-02
    # in round 2 then failed, as that agent had judged pool-01.
    a_logged_first_run("pool-02", "pool-2/pool-manifest.json", round_2_runs,
                       ["judged by the agent that judged pool-01; each worksheet gets its own agent"],
                       agent_id="agent-pool-01")(verified)
    a_logged_first_run("pool-01", "pool-1/pool-manifest.json", round_1_runs, [ANOTHER_MODEL],
                       model="another-model")(verified)
    assert verify(verified)["provenance"]["rejudged"] == ["pool-01", "pool-02", "keys-01"]


def test_an_earlier_first_run_whose_agent_then_judged_a_later_batch_judged_again_verifies(verified) -> None:
    # sufficiency-001's agent judged sufficiency-002 after it, so that first run failed and was judged again; the
    # earlier first run, which came before, stays.
    agent = record(provenance_of(verified), "sufficiency-001")["agent_id"]
    a_logged_first_run("sufficiency-002", "s/sufficiency-manifest.json", s_runs,
                       ["judged by the agent that judged sufficiency-001; each worksheet gets its own agent"],
                       agent_id=agent)(verified)
    assert verify(verified)["provenance"]["rejudged"] == ["sufficiency-002", "keys-01"]


@pytest.mark.parametrize("first, again, rejudged", [
    # sufficiency-001 judged again by the agent of sufficiency-002's passing first run, then again by its own agent
    ({0: {"agent_id": "agent-a", "model": "another-model"}, 1: {"agent_id": "agent-b"}},
     ([(0, "agent-b")], [(0, "agent-c")]), ["sufficiency-001", "sufficiency-001"]),
    # agent-z judged both batches again, sufficiency-001 first; sufficiency-002's re-judge was judged again. The log
    # doesn't keep how two batches' re-judges interleaved, so neither counts against the other's run.
    ({0: {"model": "another-model"}, 1: {"model": "another-model"}},
     ([(0, "agent-z")], [(1, "agent-z")], [(1, "agent-v")]), ["sufficiency-001", "sufficiency-002", "sufficiency-002"]),
], ids=["rejudged-by-a-later-first-runs-agent", "two-rejudges-by-one-agent"])
def test_verify_takes_every_record_the_merge_writes_once_a_shared_agents_later_run_is_judged_again(
        verified, first, again, rejudged) -> None:
    s_merged_again(verified, first, *again)
    assert verify(verified)["provenance"]["rejudged"] == ["keys-01", *rejudged]


def test_re_judges_of_one_merge_whose_agents_cross_fit_no_order_and_are_refused(verified) -> None:
    # A record no merge writes (test_two_batches_judged_again_by_crossing_agents_settle_in_no_order), each batch's
    # runs in order: sufficiency-001 kept by agent-a, which judged sufficiency-002 again and failed, and
    # sufficiency-002 kept by agent-c, which judged sufficiency-001 again and failed.
    def crossed(provenance: dict) -> None:
        for label, (failed, kept) in {"sufficiency-001": ("agent-c", "agent-a"),
                                      "sufficiency-002": ("agent-a", "agent-c")}.items():
            w = record(provenance, label)
            for agent in (f"agent-{label}-first", failed):
                run = dict(w["run"], agent_id=agent, model="another-model")
                provenance["rejudged"].append({"batch": label, "first_run": run,
                                               "first_run_sha256": v3._run_sha256(run),
                                               "first_run_problems": [ANOTHER_MODEL]})
            w["agent_id"] = w["run"]["agent_id"] = kept
            w["run_sha256"] = v3._run_sha256(w["run"])
        provenance["rejudged"].sort(key=lambda r: r["batch"])

    in_provenance(crossed)(verified)
    message = refused(verified)
    assert message.startswith("NOT OK: 1 problem(s)") and message.endswith(
        "\n  v3-provenance.json: the recorded re-judges of sufficiency-001, sufficiency-002 were each judged by the "
        "agent of a logged re-judge of the next (the last, of sufficiency-001), which no order of judging allows; "
        "each worksheet gets its own agent, so the log changed after the merge: restore the file from origin/main")


@pytest.mark.parametrize("first", [{}, {"verdicts": [0] * 6}], ids=["on-its-agent", "past-five-problems"])
def test_s_merged_again_after_the_keys_counts_their_runs_as_judged_first_and_verifies(verified, first) -> None:
    # S merged again once the keys are merged: sufficiency-001's first run, by keys-04's agent, fails on that agent
    # (and on problems of its own, past five), as the merge counts every run the keys recorded as judged first.
    # Judged again by an agent of its own, it is logged naming keys-04 last, never cut, so verify takes keys-04's
    # run, which came first.
    agent = record(provenance_of(verified), "keys-04")["agent_id"]
    shared = "judged by the agent that judged keys-04; each worksheet gets its own agent"
    with pytest.raises(v3.AnnotationError, match=f"\n  sufficiency-001: {shared}"):
        s_merged_again(verified, {0: {"agent_id": agent, **first}})
    s_merged_again(verified, {0: {"agent_id": agent, **first}}, [(0, "agent-sufficiency-001-b")])
    (logged,) = [r["first_run_problems"] for r in provenance_of(verified)["rejudged"]
                 if r["batch"] == "sufficiency-001"]
    assert logged[-1] == shared and len(logged) == (7 if first else 1)
    assert verify(verified)["provenance"]["rejudged"] == ["keys-01", "sufficiency-001"]


def test_a_first_run_failed_on_an_agent_whose_run_s_merged_again_replaced_verifies(s_merged) -> None:
    # keys-01's first run, by sufficiency-001's agent, fails on that agent and is judged again; then S is merged
    # again with sufficiency-001 judged by another agent. No run the record holds shows why keys-01's first run
    # failed; its logged problem with its agent, naming S's worksheet, does.
    manifest, path = build_keys(s_merged, "k")
    (good,) = key_runs(manifest)
    merge_keys(s_merged, path, [dict(good, agent_id="agent-sufficiency-001")], rejudged=([good],))
    s_merged_again(s_merged, {0: {"agent_id": "agent-sufficiency-001-b"}})
    push_pilot(s_merged)
    assert verify(s_merged)["provenance"]["rejudged"] == ["keys-01"]


def test_a_first_run_failed_on_an_agent_whose_run_the_keys_merged_again_replaced_verifies(verified) -> None:
    # S merged again after the keys logs sufficiency-001's first run, by keys-04's agent; then the keys are merged
    # again with keys-04 judged by another agent.
    s_merged_again(verified, {0: {"agent_id": "agent-keys-04"}}, [(0, "agent-sufficiency-001-b")])
    keys, trimmed = (json.loads((verified.tmp / name / "keys-manifest.json").read_text(encoding="utf-8"))
                     for name in ("k", "k-trim"))
    merge_keys(verified, verified.tmp / "k-trim" / "keys-manifest.json",
               [key_runs(keys, q003_unshared)[0], key_runs(trimmed, agent_id="agent-keys-04-b")[1]],
               rejudged=(key_runs(keys, q003_unshared, agent_id="agent-keys-01-b"),))
    assert record(provenance_of(verified), "keys-04")["agent_id"] == "agent-keys-04-b"
    assert verify(verified)["provenance"]["rejudged"] == ["keys-01", "sufficiency-001"]


def test_verify_takes_the_pool_merges_logs_of_first_runs_failing_on_many_grades_and_on_their_agent(world) -> None:
    # Round 1's first run fails on its seven grades, the log keeping five and how many more; round 2's on both its
    # grades and on its agent, which judged pool-01.
    def broken(returned: list[dict], **changes) -> list[dict]:
        return [dict(r, graded=[dict(g, grade=3) for g in r["graded"]]) | changes for r in returned]

    first, path = build(world, "pool-1")
    merge(world, path, broken(runs(first, ROUND_1_GRADES), agent_id="agent-pool-01-first"),
          rejudged=(runs(first, ROUND_1_GRADES),))
    second, path2 = build(world, "pool-2")
    merge(world, path2, broken(runs(second, {("q002", FROST): 1}), agent_id="agent-pool-01"),
          rejudged=(runs(second, {("q002", FROST): 1}),))
    _, path3 = build(world, "pool-3")
    merge(world, path3, None)
    manifest, path = build_s(world, "s")
    merge_s(world, path, s_runs(manifest))
    manifest, path = build_keys(world, "k")
    merge_keys(world, path, key_runs(manifest))
    push_pilot(world)
    logged = [r["first_run_problems"] for r in provenance_of(world)["rejudged"]]
    assert [len(p) for p in logged] == [6, 3] and logged[0][5] == "... and 2 more"
    assert logged[1][2] == "judged by the agent that judged pool-01; each worksheet gets its own agent"
    assert verify(world)["provenance"]["rejudged"] == ["pool-01", "pool-02"]


def test_verify_lists_every_problem_and_shows_the_first_25(verified, monkeypatch) -> None:
    invented = [f"invented problem {n}" for n in range(1, 31)]
    monkeypatch.setattr(v3, "_verify_later", lambda *args: (invented, []))
    head, *shown = refused(verified).split("\n  ")
    assert head == ("NOT OK: 30 problem(s) in the golden annotations. Each file is written by its merge: merge it "
                    "again, or restore it from origin/main; never edit one by hand:")
    assert shown == invented[:25] + ["… and 5 more"]


def test_verify_needs_golden_v3_yaml_first(world) -> None:
    push_pilot(world)
    with pytest.raises(v3.AnnotationError, match="^NOT OK: golden/v3.yaml doesn't exist yet: pool the labels first"):
        verify(world)


def test_verify_recomputes_nothing_on_another_corpus(verified) -> None:
    in_v3(lambda d: d["corpus"].update(fingerprint="0" * 64))(verified)
    assert "golden/v3.yaml doesn't match the pinned corpus" in refused(verified)


def test_verify_recomputes_each_reference_by_the_cap_rule(s_merged, monkeypatch) -> None:
    monkeypatch.setattr(v3.params, "REFERENCE_CAP_CHARS", 150)  # past each target, nothing else fits
    manifest, path = build_keys(s_merged, "k")
    merge_keys(s_merged, path, key_runs(manifest))
    push_pilot(s_merged)
    assert verify(s_merged)["keys"]["capped"] == 2
    keys = annotations4.load_keys(s_merged.golden / "v3-keys.json")["keys"]
    assert {qid: [r["location"] for r in k["removed_by_cap"]] for qid, k in keys.items()} == {
        "q001": [], "q002": [PESTS], "q003": [COMPOST]}
    with monkeypatch.context() as m:  # under the plan's cap, the rule keeps what this cap removed
        m.setattr(v3.params, "REFERENCE_CAP_CHARS", 20_000)
        assert (f"v3-keys.json: q002's reference isn't the rule's on v3.yaml's labels: it lists ['{WATERING}'], the "
                f"rule keeps ['{WATERING}', '{PESTS}']") in refused(s_merged)
    in_keys(lambda k: k["keys"]["q002"]["removed_by_cap"].clear())(s_merged)
    assert "v3-keys.json: q002's removed_by_cap isn't what the cap removes" in refused(s_merged)


def test_a_pushed_provenance_names_the_module_its_commit_holds_so_the_module_may_change_after(verified, monkeypatch,
                                                                                               tmp_path) -> None:
    module = Path(v3.__file__).resolve().read_bytes()
    pushed_at = "c" * 40
    provenance = (verified.golden / "v3-provenance.json").read_bytes()
    verified.trees["origin/main"]["../golden/v3-provenance.json"] = provenance
    verified.commits["../golden/v3-provenance.json"] = pushed_at
    verified.trees[pushed_at] = {"analysis/v3_annotations.py": module}
    later = tmp_path / "edited" / "v3_annotations.py"
    later.parent.mkdir()
    later.write_bytes(module + b"# an invented edit after the push\n")
    monkeypatch.setattr(v3, "__file__", str(later))
    assert verify(verified)["provenance"]["worksheets"] == 10  # pushed: the commit's module counts, not this one
    verified.trees[pushed_at]["analysis/v3_annotations.py"] = module + b"# another invented line\n"
    assert ("v3-provenance.json: annotations_sha256 isn't the SHA-256 of analysis/v3_annotations.py at commit "
            "cccccccc, which pushed the file, so the files were merged by code no commit holds with them") in refused(
        verified)
    del verified.trees[pushed_at]
    assert ("analysis/v3_annotations.py can't be read at the commit that last pushed v3-provenance.json (cccccccc): "
            "fetch from GitHub first") in refused(verified)
    del verified.trees["origin/main"]["../golden/v3-provenance.json"]  # a draft again: the module here counts
    assert "annotations_sha256 isn't the SHA-256 of analysis/v3_annotations.py: the files were merged by other " \
           "code" in refused(verified)


def provenance_pushed_with_another_module(world) -> bytes:
    """v3-provenance.json pushed at commit 1111…, which holds the module with an invented line more, so the module
    that merged the files isn't the one that commit holds; returns the merging module's bytes."""
    module = Path(v3.__file__).resolve().read_bytes()
    world.trees["origin/main"]["../golden/v3-provenance.json"] = (world.golden / "v3-provenance.json").read_bytes()
    world.commits["../golden/v3-provenance.json"] = "1" * 40
    world.trees["1" * 40] = {"analysis/v3_annotations.py": module + b"# the module as the push held it (invented)\n"}
    return module


def test_the_module_pushed_after_the_provenance_verifies(verified) -> None:
    # Merging again writes the same bytes, so the commit that pushed the files can't move: a later commit that
    # holds the merging module counts.
    module = provenance_pushed_with_another_module(verified)
    verified.trees["2" * 40] = {"analysis/v3_annotations.py": module}
    verified.history["analysis/v3_annotations.py"] = ["2" * 40, "1" * 40]
    assert verify(verified)["provenance"]["worksheets"] == 10


def test_the_merging_module_in_an_older_commit_than_the_modules_last_change_counts(verified) -> None:
    module = provenance_pushed_with_another_module(verified)
    verified.trees["2" * 40] = {"analysis/v3_annotations.py": module}
    verified.trees["3" * 40] = {"analysis/v3_annotations.py": module + b"# a later change (invented)\n"}
    verified.history["analysis/v3_annotations.py"] = ["3" * 40, "2" * 40, "1" * 40]
    assert verify(verified)["provenance"]["worksheets"] == 10


def test_a_draft_merged_by_a_module_origin_main_holds_verifies_once_the_module_moves_on(verified, monkeypatch,
                                                                                       tmp_path) -> None:
    # The drafts aren't pushed yet; the module that merged them is, at commit 2222…, and a later one is checked out
    # here (3333…): the drafts stand, and the first runs' logged problems are left to the module that wrote them.
    module = Path(v3.__file__).resolve().read_bytes()
    later = module + b"# a later change (invented)\n"
    verified.trees["2" * 40] = {"analysis/v3_annotations.py": module}
    verified.trees["3" * 40] = {"analysis/v3_annotations.py": later}
    verified.history["analysis/v3_annotations.py"] = ["3" * 40, "2" * 40]
    here = tmp_path / "later" / "v3_annotations.py"
    here.parent.mkdir()
    here.write_bytes(later)
    monkeypatch.setattr(v3, "__file__", str(here))
    in_provenance(lambda p: p["rejudged"][0].update(first_run_problems=["Worded otherwise (invented)"]))(verified)
    assert verify(verified)["provenance"]["worksheets"] == 10
    verified.history["analysis/v3_annotations.py"] = ["3" * 40]  # no commit on origin/main holds the merging module
    assert ("v3-provenance.json: annotations_sha256 isn't the SHA-256 of analysis/v3_annotations.py: the files were "
            "merged by other code, which neither this checkout nor any commit on origin/main holds. Merge them again, "
            "or push the module that merged them") in refused(verified)


def test_a_module_no_commit_ever_held_is_still_refused(verified) -> None:
    module = provenance_pushed_with_another_module(verified)
    verified.trees["2" * 40] = {"analysis/v3_annotations.py": module + b"# yet another invented line\n"}
    verified.history["analysis/v3_annotations.py"] = ["2" * 40, "1" * 40]
    assert ("at commit 11111111, which pushed the file, so the files were merged by code no commit holds with them: "
            "push the module that merged them") in refused(verified)
    del verified.trees["2" * 40]  # a commit git can't show holds nothing
    assert "push the module that merged them" in refused(verified)


def test_verify_runs_from_the_command_line(verified, monkeypatch, capsys) -> None:
    monkeypatch.setattr(v3, "GOLDEN", verified.golden)
    monkeypatch.setattr(v3, "pool_corpus", lambda: verified.corpus)
    monkeypatch.setattr(v3, "git_files", lambda: verified.git)
    monkeypatch.setattr(sys, "argv", ["v3_annotations.py", "verify"])
    v3.main()
    assert capsys.readouterr().out.startswith("annotate verify: OK\n")
    in_provenance(lambda p: p.update(judge_model="another-model"))(verified)
    with pytest.raises(SystemExit) as e:
        v3.main()
    assert isinstance(e.value.code, str)  # a non-zero exit, with the problems on stderr
    assert e.value.code.startswith("NOT OK: 1 problem(s) in the golden annotations.")
    assert e.value.code.endswith("\n  v3-provenance.json: judge_model isn't claude-opus-5-5, the judge of every "
                                 "annotation worksheet")


def test_the_repository_reader_checks_origin_main_against_github_once_before_reading_it(monkeypatch) -> None:
    from raglab import freeze

    calls: list = []
    monkeypatch.setattr(freeze, "check_remote", lambda stage: calls.append("ls-remote"))
    monkeypatch.setattr(freeze, "origin_sha256", lambda stage, rel: calls.append(("sha256", rel)) or "a" * 64)
    monkeypatch.setattr(freeze, "_repo_path", lambda stage, rel: f"repo:{rel}")

    def git_run(stage, *args, text=True):
        calls.append(args)
        if args[0] == "log":  # the commits that changed the file, the last first (only it with -1), or nothing
            if ":(top)repo:analysis/gone.py" in args:  # git failed: what it printed lists no commit
                return SimpleNamespace(returncode=128, stdout="e" * 40 + "\n")
            pushed = ["c" * 40, "d" * 40] if ":(top)repo:../golden/v3-keys.json" in args else []
            listed = pushed[:1] if "-1" in args else pushed + ["(not a commit)"] * bool(pushed)
            return SimpleNamespace(returncode=0, stdout="".join(f"{c}\n" for c in listed))
        return SimpleNamespace(returncode=0 if FP1 in args[1] or "origin/main" in args[1] else 128, stdout=b"bytes")

    monkeypatch.setattr(freeze, "_git", git_run)
    git = v3.git_files()
    assert git.shown(FP1, "pilot/labels.json") == b"bytes"  # a commit is read as it is
    assert git.shown("a" * 40, "pilot/labels.json") is None  # not there
    assert git.origin_sha256("pilot/labels.json") == "a" * 64
    assert git.shown("origin/main", "../golden/v3-cited.yaml") == b"bytes"
    assert git.last_commit("../golden/v3-keys.json") == "c" * 40
    assert git.last_commit("../golden/v3-rekeys.json") is None  # never pushed
    assert git.history("../golden/v3-keys.json") == ["c" * 40, "d" * 40]
    assert git.history("../golden/v3-rekeys.json") == []
    assert git.history("analysis/gone.py") == []  # git couldn't list it
    log = ("log", "--format=%H", "origin/main", "--")
    assert calls == [("show", f"{FP1}:repo:pilot/labels.json"), ("show", f"{'a' * 40}:repo:pilot/labels.json"),
                     "ls-remote", ("sha256", "pilot/labels.json"), ("show", "origin/main:repo:../golden/v3-cited.yaml"),
                     ("log", "-1", "--format=%H", "origin/main", "--", ":(top)repo:../golden/v3-keys.json"),
                     ("log", "-1", "--format=%H", "origin/main", "--", ":(top)repo:../golden/v3-rekeys.json"),
                     (*log, ":(top)repo:../golden/v3-keys.json"), (*log, ":(top)repo:../golden/v3-rekeys.json"),
                     (*log, ":(top)repo:analysis/gone.py")]
    calls.clear()  # a fresh reader checks origin/main against GitHub before it lists a file's commits too
    assert v3.git_files().history("../golden/v3-keys.json") == ["c" * 40, "d" * 40]
    assert calls == ["ls-remote", (*log, ":(top)repo:../golden/v3-keys.json")]

    def no_git(stage):
        raise FileNotFoundError("git")

    monkeypatch.setattr(freeze, "check_remote", no_git)
    with pytest.raises(freeze.FreezeError, match="^git couldn't run"):
        v3.git_files().origin_sha256("pilot/labels.json")


def test_the_repository_reader_finds_a_file_s_commits_from_stage_4_s_folder(monkeypatch, tmp_path) -> None:
    # Real git, no network: git log reads a plain pathspec from its working directory, so the root-relative path
    # _repo_path gives found nothing when run from Stage 4 (verify then said no commit had pushed v3-provenance.json).
    import subprocess

    from raglab import freeze

    def git(*args: str) -> str:
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args], cwd=tmp_path,
                              check=True, capture_output=True, text=True).stdout.strip()

    stage = tmp_path / "Project 8" / "Stage 4"
    (stage / "analysis").mkdir(parents=True)
    (tmp_path / "Project 8" / "golden").mkdir()
    git("init", "-q")
    for text in ("one", "two"):
        (tmp_path / "Project 8" / "golden" / "v3-provenance.json").write_text(text, encoding="utf-8")
        (stage / "analysis" / "v3_annotations.py").write_text(text, encoding="utf-8")
        git("add", "-A")
        git("commit", "-q", "-m", text)
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    commits = git("log", "--format=%H").split()
    monkeypatch.setattr(freeze, "check_remote", lambda stage: None)
    files = v3.git_files(stage)
    assert files.last_commit("../golden/v3-provenance.json") == commits[0]
    assert files.history("analysis/v3_annotations.py") == commits
    assert files.shown(commits[1], "analysis/v3_annotations.py") == b"one"
    assert files.last_commit("../golden/v3-keys.json") is None  # never pushed


# ---------------------------------------------------------------------------------------------------- verify: FP4


def rebuilt_key(world, qid: str, reference: list[str]) -> dict:
    """The key the reference check rebuilds for qid on `reference`, as toy_key writes one."""
    shown = judgeplan.reference_sections(reference, world.corpus.by_id, world.corpus.index)
    entry = {"id": qid, "reference": [{"id": f"R{i}", "text": s.text} for i, s in enumerate(shown, start=1)]}
    return {"nuggets": written(entry), "reference": reference, "trimmed": 0, "removed_by_cap": []}


@pytest.fixture
def later(verified) -> SimpleNamespace:
    """The verified toy world once freeze point 4's golden files exist: the top-up labels (TOP_UP), the shared toy's
    swap checks, and q002's key rebuilt, as the top-up grades Soil 2 and q002's reference lacks it."""
    from tests import golden_toy as toy

    plan = v3.sha256_of(v3.STAGE / "PLAN.md")
    toy.write_yaml(verified.golden / "v3-cited.yaml", {
        "format": annotations4.CITED_FORMAT, "labels": copy.deepcopy(TOP_UP),
        "provenance": {"judge_model": v3.JUDGE_MODEL, "plan_sha256": plan, "prompt": POOL_PROMPT_SHA,
                       "generation_sealed_sha256": "e" * 64, "worksheets": ["cited-01"], "rejudged": []}})
    checks = toy.checks_doc()
    checks["provenance"].update(plan_sha256=plan, prompt=v3.sha256_of(v3.PROMPTS / "v3-swap-check.md"))
    toy.write_json(verified.golden / "v3-checks.json", checks)
    fp2 = annotations4.load_keys(verified.golden / "v3-keys.json")["keys"]["q002"]
    toy.write_json(verified.golden / "v3-rekeys.json", [
        {"question": "q002", "triggered_by": [SOIL], "fp2_key": fp2,
         "key": rebuilt_key(verified, "q002", [SOIL, WATERING, PESTS]),
         "provenance": {"worksheet": "rekeys-01", "sha256": "d" * 64, "judge_model": v3.JUDGE_MODEL,
                        "prompt": KEY_PROMPT_SHA}}])
    return verified


def in_later(name: str, change: Callable[[object], object]) -> Callable[[SimpleNamespace], None]:
    """golden/<name>, a freeze-point-4 file, edited by hand."""
    def corrupt(world) -> None:
        from tests import golden_toy as toy

        path = world.golden / name
        if name.endswith(".yaml"):
            data = annotations4.load_cited(path)
            change(data)
            toy.write_yaml(path, data)
        else:
            edit_json(world, name, change)

    return corrupt


def on_origin(name: str, change: Callable[[object], object]) -> Callable[[SimpleNamespace], None]:
    """origin/main holding golden/<name> as `change` alters the local copy: what the local copy then lacks."""
    def corrupt(world) -> None:
        from tests import golden_toy as toy

        path = world.golden / name
        data = annotations4.load_cited(path) if name.endswith(".yaml") else json.loads(path.read_text("utf-8"))
        change(data)
        pushed = (toy.write_yaml if name.endswith(".yaml") else toy.write_json)(world.tmp / f"origin-{name}", data)
        world.trees["origin/main"][f"../golden/{name}"] = pushed.read_bytes()

    return corrupt


def another_check(checks: dict) -> None:
    """One more candidate in each of the four maps, under a unit the local copy doesn't hold."""
    for name in ("confirmed", "cross_unit", "passage_sha256", "quotes"):
        key, value = next(iter(checks[name].items()))
        checks[name][key.replace(":U", ":U9")] = value


def test_verify_checks_freeze_point_4s_files_once_they_exist(later, capsys) -> None:
    assert verify(later)["later"] == ["v3-cited.yaml", "v3-checks.json", "v3-rekeys.json"]
    assert capsys.readouterr().out.endswith("\n  freeze point 4: v3-cited.yaml, v3-checks.json, v3-rekeys.json "
                                            "checked\n")
    # Append-only: origin/main's copies hold less, or the same.
    on_origin("v3-cited.yaml", lambda c: c["labels"].pop("q002"))(later)
    on_origin("v3-checks.json", lambda c: None)(later)
    on_origin("v3-rekeys.json", lambda r: r.clear())(later)
    assert verify(later)["later"] == ["v3-cited.yaml", "v3-checks.json", "v3-rekeys.json"]


def rekeyed_on(reference: list[str]) -> Callable[[SimpleNamespace], None]:
    """v3-rekeys.json with q002's key rebuilt on `reference`, as toy_key writes one: a key the key rules pass."""
    return lambda world: edit_json(world, "v3-rekeys.json",
                                   lambda r: r[0].update(key=rebuilt_key(world, "q002", reference)))


LATER_CORRUPTIONS = [
    pytest.param(in_later("v3-cited.yaml", lambda c: c["labels"]["q001"].update({SOIL: 0})),
                 "q001: guide/garden#soil is judged 1 in v3.yaml; the top-up labels only sections v3 hasn't judged",
                 id="cited-judged"),
    pytest.param(in_later("v3-cited.yaml", lambda c: c["provenance"].update(prompt=S_PROMPT_SHA)),
                 "v3-cited.yaml's provenance: prompt isn't the SHA-256 of golden/prompts/v2-pool-judge.md",
                 id="cited-prompt"),
    pytest.param(in_later("v3-cited.yaml", lambda c: c["provenance"]["rejudged"].append(
        {"batch": "cited-01", "first_run": {"label": "cited-01", "graded": []}, "first_run_sha256": "0" * 64,
         "first_run_problems": ["an invented problem"]})),
                 "v3-cited.yaml's provenance: re-judge #1 (cited-01): first_run_sha256 isn't the SHA-256",
                 id="cited-rejudged"),
    pytest.param(in_later("v3-checks.json", lambda c: c["provenance"].update(prompt=KEY_PROMPT_SHA)),
                 "v3-checks.json's provenance: prompt isn't the SHA-256 of golden/prompts/v3-swap-check.md",
                 id="checks-prompt"),
    pytest.param(in_later("v3-rekeys.json", lambda r: r[0]["fp2_key"]["nuggets"][1].update(text="An invented detail")),
                 "v3-rekeys.json: q002's fp2_key isn't its key in v3-keys.json", id="rekeys-fp2-key"),
    pytest.param(in_later("v3-rekeys.json", lambda r: r[0]["key"]["nuggets"][1]["quotes"][0].update(
        quote="Sing to each plant at dawn")), "v3-rekeys.json: q002's rebuilt key: nugget 2: a quote isn't in R1",
                 id="rekeys-key"),
    pytest.param(rekeyed_on([SOIL, WATERING]),
                 f"v3-rekeys.json: q002's rebuilt reference isn't the rule's on v3.yaml plus the top-up labels at trim "
                 f"0: it lists ['{SOIL}', '{WATERING}'], the rule keeps ['{SOIL}', '{WATERING}', '{PESTS}']",
                 id="rekeys-reference"),
    pytest.param(in_later("v3-rekeys.json", lambda r: r[0]["key"]["removed_by_cap"].append(
        {"location": TOOLS, "windows": 0, "largest_share": 0.0})),
                 "v3-rekeys.json: q002's rebuilt removed_by_cap isn't what the cap removes",
                 id="rekeys-removed-by-cap"),
    pytest.param(in_later("v3-rekeys.json", lambda r: r[0]["key"].update(trimmed=1)),
                 "v3-rekeys.json: q002's rebuilt reference isn't the rule's on v3.yaml plus the top-up labels at "
                 "trim 1", id="rekeys-trim"),
    pytest.param(in_later("v3-rekeys.json", lambda r: r[0]["key"]["nuggets"].append(
        dict(r[0]["key"]["nuggets"][1], id="N3"))),
                 "v3-rekeys.json: q002's rebuilt key: nugget 3: the same text as nugget 2", id="rekeys-same-nuggets"),
    pytest.param(in_later("v3-rekeys.json", lambda r: r.clear()),
                 "v3-rekeys.json must rebuild exactly the questions whose top-up labels grade 2 a section their "
                 "reference lacks", id="rekeys-questions"),
    pytest.param(in_later("v3-rekeys.json", lambda r: r[0]["provenance"].update(judge_model="another-model")),
                 "v3-rekeys.json: q002's provenance must name claude-opus-5-5", id="rekeys-judge"),
    pytest.param(removed("v3-cited.yaml"), "v3-rekeys.json rests on the top-up labels, but v3-cited.yaml is missing",
                 id="rekeys-alone"),
    pytest.param(on_origin("v3-cited.yaml", lambda c: c["labels"]["q001"].update({WATERING: 1})),
                 "v3-cited.yaml: q001 guide/garden#watering changed since origin/main; the file is append-only",
                 id="cited-append-only"),
    pytest.param(on_origin("v3-checks.json", another_check), "is gone since origin/main; the file is append-only",
                 id="checks-append-only"),
    pytest.param(on_origin("v3-rekeys.json", lambda r: r[0].update(triggered_by=[SOIL, TOOLS])),
                 "v3-rekeys.json: q002 changed since origin/main; the file is append-only", id="rekeys-append-only"),
    pytest.param(lambda world: world.trees["origin/main"].update({"../golden/v3-cited.yaml": b"labels: [unclosed"}),
                 "v3-cited.yaml: origin/main's copy can't be read", id="origin-unreadable"),
]


@pytest.mark.parametrize("corrupt, problem", LATER_CORRUPTIONS)
def test_verify_fails_on_each_corruption_of_freeze_point_4s_files(later, corrupt, problem) -> None:
    corrupt(later)
    message = refused(later)
    assert message.startswith("NOT OK: ") and problem in message


def logged_first(batch: str, run: dict, problems: list[str]) -> dict:
    return {"batch": batch, "first_run": run, "first_run_sha256": v3._run_sha256(run), "first_run_problems": problems}


def kept_by(provenance: dict, label: str, agent: str) -> None:
    w = record(provenance, label)
    w["agent_id"] = w["run"]["agent_id"] = agent
    w["run_sha256"] = v3._run_sha256(w["run"])


@pytest.mark.parametrize("target", ["keys-04", "sufficiency-003"])
def test_a_pool_first_run_naming_a_later_merges_worksheet_keeps_the_order_of_merges(verified, target) -> None:
    # Every pool round is merged before S is built, so pool-01's first run by agent-p came before target's run by
    # agent-p whatever its log names.
    def change(provenance: dict) -> None:
        first = dict(record(provenance, "pool-01")["run"], agent_id="agent-p", model="another-model")
        provenance["rejudged"].insert(0, logged_first("pool-01", first, [
            ANOTHER_MODEL, f"judged by the agent that judged {target}; each worksheet gets its own agent"]))
        kept_by(provenance, target, "agent-p")

    in_provenance(change)(verified)
    assert f"{target} was judged by the agent whose first run of pool-01 was judged again" in refused(verified)


def test_a_log_putting_s_after_the_keys_and_the_keys_after_s_fits_no_order_of_merges(verified) -> None:
    # sufficiency-001's first run, by keys-04's agent, names keys-04 (S merged after the keys); keys-04's first run,
    # by sufficiency-002's agent, names sufficiency-002 (the keys merged after S).
    def change(provenance: dict) -> None:
        a, b = record(provenance, "keys-04")["agent_id"], record(provenance, "sufficiency-002")["agent_id"]
        s1 = dict(record(provenance, "sufficiency-001")["run"], agent_id=a, model="another-model")
        k4 = dict(record(provenance, "keys-04")["run"], agent_id=b, model="another-model")
        provenance["rejudged"] += [
            logged_first("sufficiency-001", s1, [ANOTHER_MODEL, "judged by the agent that judged keys-04; each "
                                                                "worksheet gets its own agent"]),
            logged_first("keys-04", k4, [ANOTHER_MODEL, "judged by the agent that judged sufficiency-002; each "
                                                        "worksheet gets its own agent"])]

    in_provenance(change)(verified)
    assert "sufficiency-002 was judged by the agent whose first run of keys-04 was judged again" in refused(verified)


def test_re_judges_of_s_and_the_keys_whose_agents_cross_fit_no_order_of_merges(verified) -> None:
    # sufficiency-001 logs a re-judge by agent-b naming keys-04 and is kept by agent-a; keys-04 logs a re-judge by
    # agent-a naming sufficiency-001 and is kept by agent-b: each kept run came before the other.
    def change(provenance: dict) -> None:
        for label, mid, kept, names in (("sufficiency-001", "agent-b", "agent-a", "keys-04"),
                                        ("keys-04", "agent-a", "agent-b", "sufficiency-001")):
            own = record(provenance, label)["run"]
            provenance["rejudged"] += [
                logged_first(label, dict(own, agent_id=f"agent-{label}-first", model="another-model"),
                             [ANOTHER_MODEL]),
                logged_first(label, dict(own, agent_id=mid, model="another-model"),
                             [ANOTHER_MODEL, f"judged by the agent that judged {names}; each worksheet gets its own "
                                             "agent"])]
            kept_by(provenance, label, kept)

    in_provenance(change)(verified)
    assert "sufficiency-001 was judged by the agent whose first run of keys-04 was judged again" in refused(verified)


def test_a_batch_judged_again_twice_by_one_agent_of_its_own_verifies(verified) -> None:
    # sufficiency-001's first run fails, agent-z's re-judge fails too, and agent-z's next re-judge passes: a batch's
    # own agent may judge it again, as it saw no other worksheet.
    path = verified.tmp / "s" / "sufficiency-manifest.json"
    good = s_runs(json.loads(path.read_text(encoding="utf-8")))
    merge_s(verified, path, [dict(good[0], model="another-model"), *good[1:]],
            rejudged=([dict(good[0], agent_id="agent-z", model="another-model")], [dict(good[0], agent_id="agent-z")]))
    assert verify(verified)["provenance"]["rejudged"] == ["keys-01", "sufficiency-001", "sufficiency-001"]


def test_a_first_run_failed_on_the_agent_of_a_logged_run_the_keys_merged_again_replaced_verifies(verified) -> None:
    # S merged again after the keys: sufficiency-001's first run, by the agent of keys-01's logged first run, fails
    # on that agent and is judged again. Then the keys are merged again, keys-01 passing on its first run, so only
    # the logged problem's name shows why sufficiency-001's first run failed.
    s_merged_again(verified, {0: {"agent_id": "agent-keys-01"}}, [(0, "agent-sufficiency-001-b")])
    keys = json.loads((verified.tmp / "k" / "keys-manifest.json").read_text(encoding="utf-8"))
    merge_keys(verified, verified.tmp / "k" / "keys-manifest.json", key_runs(keys, agent_id="agent-keys-01-c"))
    assert provenance_of(verified)["rejudged"][0]["first_run_problems"] == [
        "judged by the agent whose first run of keys-01 was judged again; each worksheet gets its own agent"]
    assert verify(verified)["provenance"]["rejudged"] == ["sufficiency-001"]


def test_an_agent_problem_logged_with_text_around_it_is_refused(verified) -> None:
    agent = record(provenance_of(verified), "sufficiency-001")["agent_id"]
    a_logged_first_run("sufficiency-002", "s/sufficiency-manifest.json", s_runs, [
        ANOTHER_MODEL, "sufficiency-002: judged by the agent that judged sufficiency-001; each worksheet gets its own "
                       "agent"], agent_id=agent, model="another-model")(verified)
    assert "re-judge #1 (sufficiency-002): first_run_problems aren't its first run's problems" in refused(verified)
