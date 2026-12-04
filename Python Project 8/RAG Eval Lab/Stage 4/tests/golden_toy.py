"""Toy golden v3 files for the tests of every module that reads them: three questions about kites, invented text only.

`write_all(folder)` writes the seven v3 files in the formats raglab/annotations4.py reads: freeze point 2's
v3.yaml (v2's labels plus a pool round, through golden.merge_judgments and golden.dump_golden, as the real
merge writes it), v3-sufficiency.json, v3-keys.json and v3-provenance.json (which records each worksheet's run
whole, as `runs()` gives them), then freeze point 4's v3-cited.yaml, v3-checks.json and v3-rekeys.json. JSON is
in the pretty form (indent 1, sorted keys, UTF-8, a final newline), the YAML in safe_dump's sorted block form.
Each `*_doc()` returns a fresh copy, so a test can break one field and write it with `write_json` or
`write_yaml`. The writers refuse any folder inside the project.

The toy world hangs together: every quote holds in the toy page (`corpus()`), q002's key rests on
alternatives and lists two sections the cap removed (one no window delivers), q003's reference was trimmed, and
the top-up grades a section q003's reference lacks, so the reference check rebuilt q003's key. The cap's
shares are declared, not computed: no window is built here. To read the files through the default paths,
point annotations4.GOLDEN_DIR at the folder (monkeypatch.setattr).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from raglab import annotations4
from raglab.golden import dump_golden, merge_judgments
from raglab.sections import SectionIndex
from raglab.sets import AskedQuestion
from tests.conftest import make_doc

PAGE = """\
# Kites { #kites }

A kite rides the wind on a single line held by the flyer.

## Launching { #launching }

Stand with your back to the wind and let out the line slowly while the kite climbs.

A helper can hold the kite up and release it on a steady gust.

## Tails { #tails }

A longer tail steadies a kite that spins in gusty wind.

## Bridles { #bridles }

Move the bridle knot toward the nose when a kite spins, and toward the tail when it stalls.

## Gusts { #gusts }

In gusty wind a kite that keeps spinning needs a longer tail or a smaller sail.

## Spars { #spars }

A bent spar pulls a kite to one side, so straighten it or replace it before the next flight.

## Repairs { #repairs }

Patch a torn sail with tape on both sides of the tear, then trim the loose edges.

## Patches { #patches }

A patch cut from spare sail cloth outlasts tape on a large tear.

## Field fixes { #field-fixes }

A small rip can be closed with tape in the field; fly gently until the sail is patched properly.

## Storing { #storing }

Wind the line onto its spool before folding the spars, and keep the sail dry.
"""
DOC_ID = "guide/kites"
KITES, LAUNCHING, TAILS, BRIDLES, GUSTS, SPARS, REPAIRS, PATCHES, FIELD_FIXES, STORING = (
    f"{DOC_ID}#{a}" for a in ("kites", "launching", "tails", "bridles", "gusts", "spars", "repairs", "patches",
                              "field-fixes", "storing"))
CORPUS_REF = "toy-1.0"
FINGERPRINT = hashlib.sha256(PAGE.encode("utf-8")).hexdigest()
JUDGE_MODEL = "claude-opus-5-5"

V2_QUESTIONS = (
    {"id": "q001", "question": "How do I get a kite into the air?", "style": "keyword", "target": LAUNCHING,
     "judgments": {LAUNCHING: 2, KITES: 1, STORING: 0}},
    {"id": "q002", "question": "Why does my kite keep spinning around?", "style": "paraphrase", "target": TAILS,
     "judgments": {TAILS: 2, BRIDLES: 2, KITES: 0}},
    {"id": "q003", "question": "The sail ripped when my kite crashed. Can I still fly it today?", "style": "scenario",
     "target": REPAIRS, "judgments": {REPAIRS: 2, PATCHES: 2, STORING: 0}},
)
POOL = {"q001": {TAILS: 0}, "q002": {GUSTS: 2, SPARS: 2, LAUNCHING: 0}, "q003": {KITES: 0}}  # the pre-generation round
WINDOWS_OF_POOL = {(q, loc): ("hhr-4.8k-med", "hybrid-4.8k-med") for q, labels in POOL.items() for loc in labels}

# S: the verdict on each question's window in each S condition. q003's hhr window holds no grade-2 section, so it
# has no masked window and no masked verdict.
S = {
    "q001": {"hhr-4.8k-med": "yes", "base-4.8k-med": "partly", "bm25-4.8k-med": "yes", "hybrid-4.8k-med": "yes",
             "hhr-2.4k-med": "partly", "hhr-9.6k-med": "yes", "oracle-4.8k-med": "yes", "masked-4.8k-med": "no"},
    "q002": {"hhr-4.8k-med": "partly", "base-4.8k-med": "no", "bm25-4.8k-med": "partly", "hybrid-4.8k-med": "yes",
             "hhr-2.4k-med": "no", "hhr-9.6k-med": "yes", "oracle-4.8k-med": "yes", "masked-4.8k-med": "partly"},
    "q003": {"hhr-4.8k-med": "no", "base-4.8k-med": "yes", "bm25-4.8k-med": "no", "hybrid-4.8k-med": "partly",
             "hhr-2.4k-med": "yes", "hhr-9.6k-med": "yes", "oracle-4.8k-med": "yes"},
}
S_QUOTES = {  # (a yes's quote, a partly's quote), each inside one paragraph of the page
    "q001": ("Stand with your back to the wind and let out the line slowly", "A helper can hold the kite up"),
    "q002": ("A longer tail steadies a kite that spins in gusty wind", "Move the bridle knot toward the nose"),
    "q003": ("Patch a torn sail with tape on both sides of the tear", "A small rip can be closed with tape"),
}
REPEATS = (("q001", "bm25-4.8k-med", "yes"), ("q002", "masked-4.8k-med", "no"), ("q003", "hhr-2.4k-med", "yes"))

KEYS = {
    "q001": {"nuggets": [
        {"id": "N1", "text": "Stand with your back to the wind and let the line out slowly", "essential": True,
         "alternatives": [], "quotes": [{"section": "R1",
                                         "quote": "Stand with your back to the wind and let out the line slowly"}]},
        {"id": "N2", "text": "A helper can release the kite on a steady gust", "essential": False, "alternatives": [],
         "quotes": [{"section": "R1", "quote": "A helper can hold the kite up and release it on a steady gust"}]}],
        "reference": [LAUNCHING], "trimmed": 0, "removed_by_cap": []},
    "q002": {"nuggets": [
        {"id": "N1", "text": "Lengthen the tail", "essential": True,
         "alternatives": ["Move the bridle knot toward the nose"],
         "quotes": [{"section": "R1", "quote": "A longer tail steadies a kite that spins"},
                    {"section": "R2", "quote": "Move the bridle knot toward the nose when a kite spins"}]},
        {"id": "N2", "text": "Move the knot toward the tail when the kite stalls", "essential": False,
         "alternatives": [], "quotes": [{"section": "R2", "quote": "toward the tail when it stalls"}]}],
        "reference": [TAILS, BRIDLES], "trimmed": 0,
        "removed_by_cap": [{"location": SPARS, "windows": 1, "largest_share": 0.4375},
                           {"location": GUSTS, "windows": 0, "largest_share": 0.0}]},
    "q003": {"nuggets": [
        {"id": "N1", "text": "Tape both sides of the tear", "essential": True, "alternatives": [],
         "quotes": [{"section": "R1", "quote": "Patch a torn sail with tape on both sides of the tear"}]},
        {"id": "N2", "text": "Trim the loose edges afterwards", "essential": False, "alternatives": [],
         "quotes": [{"section": "R1", "quote": "then trim the loose edges"}]}],
        "reference": [REPAIRS], "trimmed": 1, "removed_by_cap": []},
}
TRIM_DROPPED = {"q003": [PATCHES]}

CITED = {"q001": {BRIDLES: 0}, "q003": {FIELD_FIXES: 2}}  # the top-up: cited sections v3 hasn't judged
REKEYED = {"q003": {"nuggets": [
    {"id": "N1", "text": "Close the tear with tape", "essential": True, "alternatives": [],
     "quotes": [{"section": "R1", "quote": "Patch a torn sail with tape"},
                {"section": "R2", "quote": "A small rip can be closed with tape"}]},
    {"id": "N2", "text": "Fly gently until the sail is patched properly", "essential": False, "alternatives": [],
     "quotes": [{"section": "R2", "quote": "fly gently until the sail is patched properly"}]}],
    "reference": [REPAIRS, FIELD_FIXES], "trimmed": 1, "removed_by_cap": []}}


def fake_sha(name: str) -> str:
    """A stand-in SHA-256 for a file the toy doesn't have (PLAN.md, a prompt, a worksheet)."""
    return hashlib.sha256(f"toy:{name}".encode("utf-8")).hexdigest()


def answered(arm: str, question: str, sample: int = 0) -> str:
    """A custom_id in store.custom_id's form for a toy answer."""
    return "r" + hashlib.sha256(f"toy:{arm}:{question}".encode("utf-8")).hexdigest()[:56] + f"s{sample:02d}"


@dataclass(frozen=True)
class ToyCheck:
    """One swap or plant candidate as the swap worksheet saw it, and what it answered."""

    answered: str
    kind: str
    unit: str
    texts: tuple[str, ...]  # the passage: what the judge is shown in place of the unit's excerpts
    states: bool            # the passage states the claim
    others: bool            # another unit's excerpts state it
    quote: str              # "" when the passage doesn't state the claim

    @property
    def key(self) -> str:
        return f"{self.answered}:{self.kind}:{self.unit}"

    @property
    def confirmed(self) -> bool:
        """A swap is confirmed when its passage doesn't state the claim, a cross-section plant when it does."""
        return not self.states if self.kind.startswith("swap") else self.states


CHECKS = (
    ToyCheck(answered("hhr-4.8k-med", "q001"), "swap-topical", "U2",
             ("Wind the line onto its spool before folding the spars, and keep the sail dry.",), False, False, ""),
    ToyCheck(answered("base-4.8k-med", "q002"), "swap-lexical", "U1",
             ("Move the bridle knot toward the nose when a kite spins, and toward the tail when it stalls.",), True,
             True, "Move the bridle knot toward the nose when a kite spins"),
    ToyCheck(answered("hhr-4.8k-med", "q003"), "plant-cross", "U1",
             ("A patch cut from spare sail cloth outlasts tape on a large tear.",), True, False,
             "A patch cut from spare sail cloth"),
)


# ---------------------------------------------------------------------------------------------------- the toy world


def corpus():
    """The toy page: (docs, by_id, index)."""
    doc = make_doc(PAGE, DOC_ID)
    return [doc], {doc.doc_id: doc}, SectionIndex([doc])


def questions() -> list[AskedQuestion]:
    """v3's questions as sets.golden_questions gives them: the grade-2 sections are v3's."""
    return [AskedQuestion(q["id"], q["question"], q["style"], q["target"],
                          frozenset(loc for loc, g in q["judgments"].items() if g == 2)) for q in v3_doc()["questions"]]


# ---------------------------------------------------------------------------------------------------- the files


def v2_doc() -> dict:
    return {"version": 2, "corpus": {"ref": CORPUS_REF, "fingerprint": FINGERPRINT},
            "rubric": {2: "answers the question on its own", 1: "related, not an answer", 0: "judged and rejected"},
            "questions": copy.deepcopy(list(V2_QUESTIONS))}


def v3_doc() -> dict:
    """v2's labels plus the pool's, never overwriting one, at version 3: the real merge's steps."""
    data, _, _ = merge_judgments(v2_doc(), POOL)
    data["version"] = 3
    return data


def sufficiency_doc() -> dict:
    def entry(qid: str, verdict: str) -> dict:
        quote = {"yes": S_QUOTES[qid][0], "partly": S_QUOTES[qid][1], "no": ""}[verdict]
        return {"answers": verdict, "quote": quote}

    repeats = [{"question": q, "condition": c, "first": S[q][c], "second": second} for q, c, second in REPEATS]
    return {"provenance": {"judge_model": JUDGE_MODEL, "plan_sha256": fake_sha("PLAN.md"),
                           "prompt": fake_sha("v3-sufficiency.md")},
            "windows": {qid: {c: entry(qid, v) for c, v in by_condition.items()} for qid, by_condition in S.items()},
            "repeats": repeats,
            "consistency": {"n": len(repeats), "agree": sum(1 for r in repeats if r["first"] == r["second"])}}


def keys_doc() -> dict:
    trims = {qid: k["trimmed"] for qid, k in KEYS.items() if k["trimmed"]}
    return {"provenance": {"judge_model": JUDGE_MODEL, "plan_sha256": fake_sha("PLAN.md"),
                           "prompt": fake_sha("v3-keys.md"), "worksheets": ["keys-01", "keys-04"], "trims": trims},
            "keys": copy.deepcopy(KEYS),
            "rest_on_alternatives": sorted(qid for qid, k in KEYS.items()
                                           if any(n["essential"] and n["alternatives"] for n in k["nuggets"])),
            "trimmed": sorted(trims)}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_sha256(run: object) -> str:
    """A run's SHA-256 in the canonical JSON form (sorted keys, no spaces, UTF-8 left unescaped), as the merges
    record it."""
    return _sha256(json.dumps(run, sort_keys=True, separators=(",", ":"), ensure_ascii=False))


def _s_items() -> tuple[dict, dict, dict]:
    """S's opaque ids and worksheets, laid out by analysis/v3_annotations.py's rules (golden-sufficiency).

    A window's id is "s" and the first 10 hex digits of sha256("s-window:<question>:<condition>"), a repeat's of
    sha256("s-again:<window id>"). Every id goes in sha256("s-order:<id>") order, 8 to a worksheet labelled
    sufficiency-NNN, except that an id whose twin (its repeat, or the window it repeats) is already in the
    worksheet being filled waits for the next one. The toy repeats three windows (REPEATS); the real draw takes 20.
    """
    items = {"s" + _sha256(f"s-window:{q}:{c}")[:10]: {"question": q, "condition": c} for q in S for c in S[q]}
    original = {(v["question"], v["condition"]): k for k, v in items.items()}
    repeats = {"s" + _sha256(f"s-again:{original[(q, c)]}")[:10]: original[(q, c)] for q, c, _ in REPEATS}
    twin = repeats | {o: r for r, o in repeats.items()}
    sheets: list[list[str]] = []
    current: list[str] = []
    waiting: list[str] = []
    for i in sorted([*items, *repeats], key=lambda i: _sha256(f"s-order:{i}")):
        (waiting if twin.get(i) in current else current).append(i)
        while len(current) == 8:
            sheets.append(current)
            current, waiting = waiting[:8], waiting[8:]
    sheets += [b for b in (current, waiting) if b]
    return items, repeats, {f"sufficiency-{k:03d}": ids for k, ids in enumerate(sheets, start=1)}


def _run(label: str, prompt: str, field: str, judged: list) -> dict:
    """A worksheet's run as the launcher saves it: the worksheet, its own agent, the judge model, its prompt's
    SHA-256, and what the judge returned."""
    return {"label": label, "agent_id": "a" + fake_sha(f"agent:{label}")[:16], "model": JUDGE_MODEL,
            "prompt_sha256": fake_sha(prompt), field: judged}


def _returned(qid: str) -> dict:
    """q's key as a key worksheet's run returns it: the nuggets without their ids."""
    return {"id": qid, "nuggets": [{k: v for k, v in n.items() if k != "id"} for n in KEYS[qid]["nuggets"]]}


def runs() -> dict[str, dict]:
    """Each worksheet's run, by label, as the merges took them: the pool round's grades (POOL); each S worksheet's
    verdicts, a repeat's the second one (REPEATS); and the keys, keys-01's at trim 0, where q003's key is set aside
    (q003's reference there also holds Patches, which its essential nugget isn't quoted from), and keys-04's q003 at
    its trim (after the one batch, the trim worksheets are numbered by trim and question: q003 is the third)."""
    items, repeats, s_sheets = _s_items()
    second = {(q, c): v for q, c, v in REPEATS}

    def verdict(i: str) -> dict:
        window = items[repeats.get(i, i)]
        q, c = window["question"], window["condition"]
        answers = second[(q, c)] if i in repeats else S[q][c]
        quote = {"yes": S_QUOTES[q][0], "partly": S_QUOTES[q][1], "no": ""}[answers]
        return {"id": i, "answers": answers, "quote": quote}

    out = {"pool-01": _run("pool-01", "v2-pool-judge.md", "graded",
                           [{"question": q, "location": loc, "grade": g}
                            for q, labels in sorted(POOL.items()) for loc, g in sorted(labels.items())])}
    out |= {label: _run(label, "v3-sufficiency.md", "verdicts", [verdict(i) for i in ids])
            for label, ids in s_sheets.items()}
    out["keys-01"] = _run("keys-01", "v3-keys.md", "nuggets", [_returned(qid) for qid in sorted(KEYS)])
    out["keys-04"] = _run("keys-04", "v3-keys.md", "nuggets", [_returned("q003")])
    return out


def provenance_doc() -> dict:
    items, repeats, s_sheets = _s_items()
    keys = keys_doc()
    sheets = ([("pool-01", len(POOL), "v2-pool-judge.md")]
              + [(label, len(ids), "v3-sufficiency.md") for label, ids in s_sheets.items()]
              + [("keys-01", len(KEYS), "v3-keys.md"), ("keys-04", 1, "v3-keys.md")])
    taken = runs()
    return {
        "plan_sha256": fake_sha("PLAN.md"), "annotations_sha256": fake_sha("analysis/v3_annotations.py"),
        "corpus_fingerprint": FINGERPRINT, "judge_model": JUDGE_MODEL,
        "prompts": {name: fake_sha(name) for name in ("v2-pool-judge.md", "v3-keys.md", "v3-sufficiency.md")},
        "pool": {"rounds": [
            {"round": 1, "items": [{"question": q, "location": loc, "windows": list(WINDOWS_OF_POOL[(q, loc)])}
                                   for q, labels in sorted(POOL.items()) for loc in sorted(labels)],
             "worksheets": ["pool-01"]},
            {"round": 2, "items": [], "worksheets": []}]},  # closure: a round on v3's labels found nothing new
        "sufficiency": {"items": items, "repeats": repeats, "worksheets": s_sheets,
                        "pilot": {"pilot/sufficiency.json": fake_sha("pilot/sufficiency.json")}},
        "keys": {"worksheets": {"keys-01": sorted(KEYS), "keys-04": ["q003"]},
                 "references": {qid: {"kept": list(k["reference"]),
                                      "removed": [r["location"] for r in k["removed_by_cap"]],
                                      "trim_dropped": list(TRIM_DROPPED.get(qid, []))} for qid, k in KEYS.items()},
                 "trims": dict(keys["provenance"]["trims"])},
        "worksheets": [{"label": label, "sha256": fake_sha(label), "entries": n, "prompt_sha256": fake_sha(prompt),
                        "agent_id": taken[label]["agent_id"], "run_sha256": _canonical_sha256(taken[label]),
                        "run": taken[label]} for label, n, prompt in sheets],
        "rejudged": [],
    }


def cited_doc() -> dict:
    return {"format": annotations4.CITED_FORMAT,
            "provenance": {"judge_model": JUDGE_MODEL, "plan_sha256": fake_sha("PLAN.md"),
                           "prompt": fake_sha("v2-pool-judge.md"),
                           "generation_sealed_sha256": fake_sha("store/generation/SEALED.json"),
                           "worksheets": ["cited-01"], "rejudged": []},
            "labels": copy.deepcopy(CITED)}


def checks_doc() -> dict:
    return {"provenance": {"judge_model": JUDGE_MODEL, "plan_sha256": fake_sha("PLAN.md"),
                           "prompt": fake_sha("v3-swap-check.md"), "worksheets": ["checks-01"],
                           "candidates_sha256": fake_sha("plan/candidates.json")},
            "confirmed": {c.key: c.confirmed for c in CHECKS},
            "cross_unit": {c.key: c.others for c in CHECKS},
            "passage_sha256": {c.key: hashlib.sha256("\n\n".join(c.texts).encode("utf-8")).hexdigest() for c in CHECKS},
            "quotes": {c.key: c.quote for c in CHECKS}}


def rekeys_doc() -> list[dict]:
    return [{"question": qid, "triggered_by": sorted(loc for loc, g in CITED[qid].items() if g == 2),
             "fp2_key": copy.deepcopy(KEYS[qid]), "key": copy.deepcopy(key),
             "provenance": {"worksheet": "rekeys-01", "sha256": fake_sha("rekeys-01"), "judge_model": JUDGE_MODEL,
                            "prompt": fake_sha("v3-keys.md")}}
            for qid, key in sorted(REKEYED.items())]


# ---------------------------------------------------------------------------------------------------- writing


def _outside_project(folder: Path) -> Path:
    folder = folder.resolve()
    project = annotations4.STAGE.parent.resolve()
    if folder == project or project in folder.parents:
        raise ValueError(f"toy golden files go in a tmp folder, never inside the project: {folder}")
    return folder


def write_json(path: Path, obj: object) -> Path:
    """The pretty form every new committed .json file takes, through <name>.tmp and os.replace."""
    path = _outside_project(path.parent) / path.name
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return path


def write_yaml(path: Path, obj: object) -> Path:
    """v3-cited.yaml's form: safe_dump, sorted keys, block style, no line folding."""
    path = _outside_project(path.parent) / path.name
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(yaml.safe_dump(obj, sort_keys=True, allow_unicode=True, default_flow_style=False, width=4096),
                   encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return path


def write_all(folder: Path, *, later: bool = True) -> dict[str, Path]:
    """Freeze point 2's four files, and with `later` freeze point 4's three, into `folder`, by file name."""
    folder = _outside_project(folder)
    folder.mkdir(parents=True, exist_ok=True)
    dump_golden(v3_doc(), folder / "v3.yaml")
    out = {"v3.yaml": folder / "v3.yaml",
           "v3-sufficiency.json": write_json(folder / "v3-sufficiency.json", sufficiency_doc()),
           "v3-keys.json": write_json(folder / "v3-keys.json", keys_doc()),
           "v3-provenance.json": write_json(folder / "v3-provenance.json", provenance_doc())}
    if later:
        out["v3-cited.yaml"] = write_yaml(folder / "v3-cited.yaml", cited_doc())
        out["v3-checks.json"] = write_json(folder / "v3-checks.json", checks_doc())
        out["v3-rekeys.json"] = write_json(folder / "v3-rekeys.json", rekeys_doc())
    return out
