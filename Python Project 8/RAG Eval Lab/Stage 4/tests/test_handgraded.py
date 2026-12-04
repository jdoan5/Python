"""The hand-graded check's analysis (raglab/handgraded.py) on a toy draw worked by hand: six questions holding every
kind of answer, judgment and label the analysis distinguishes, read back through grades.py like the real files."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from raglab import agreement, grades, handgraded, params
from raglab.blocks import Citation
from raglab.evaluate4 import instrument_check, kappa_or_none
from raglab.grades import GradesError
from raglab.handgraded import ABSTAINED, BASE, CANT_TELL, GRADED, HHR, STATUS, HandGradedError
from raglab.judge import CorrectnessVerdict, Nugget, ReferenceSection, SupportVerdict, UnitVerdict, outcome
from raglab.judgeplan import Graded
from raglab.planted import SWAPS as SWAP_KINDS
from raglab.scope import CORE
from raglab.stats import RESAMPLES, SEED, bootstrap_indices, mean_ci, paired_diff_ci
from raglab.units import Answer, Unit
from raglab.verdicts import Judgment

STAGE = Path(__file__).resolve().parents[1]
ARMS = (HHR, BASE)
CANT = CANT_TELL
QUESTIONS = ("t05", "t01", "t04", "t06", "t02", "t03")  # the grading order, which every list follows
SHA = "5" * 64
SWAPS = {HHR: (10, 10), BASE: (10, 10)}
PLANTS = {"plant-cross": (10, 10), "plant-shape": (10, 10)}
SWAP = f"{SWAP_KINDS[0]}:U2"       # a planted line's name in core: planted.Candidate.name, "<kind>:<unit>"
SELF_AGREEMENT = "self-agreement"  # the params.PRIORITY item that re-judges the hand-graded answers
KEY = (Nugget("N1", "The lamp is blue.", True), Nugget("N2", "The lamp is old.", False))
REFERENCE = (ReferenceSection("lamp.md#colour", "Colour", "The lamp is blue, and old."),)
CITED = (Citation(0, 0, 1, "The lamp is blue, and old."),)


def cid(name: str) -> str:
    """An invented custom_id in the store's shape."""
    return "r" + hashlib.sha256(name.encode()).hexdigest()[:56] + "s00"


def answer_id(q: str, arm: str) -> str:
    return cid(f"{q} {arm}")


P1, P2 = cid("practice one"), cid("practice two")


def close(x, y) -> bool:
    return x is None and y is None or x is not None and y is not None and abs(x - y) < 1e-12


# ---------------------------------------------------------------------------------------------------- the toy draw


def unit(uid: str, text: str, cited: bool = True) -> Unit:
    return Unit(uid, 0, len(text), text, False, CITED if cited else ())


def answer(*units: Unit, status: str = "ok", abstained: bool = False, text: str | None = None) -> Answer:
    text = " ".join(u.text for u in units) if text is None else text
    return Answer(text, status, "invented" if status == "refused" else None, units,
                  sum(len(u.citations) for u in units), 0, abstained)


def s1(guess: str, **units: tuple[bool, str]) -> dict:
    """Sitting-1 labels: each unit's (claim, support), and the guess."""
    return {"units": {u: {"claim": c, "support": s} for u, (c, s) in units.items()}, "guess": guess}


def s2(n1: str = "yes", n2: str = "yes", contradiction: bool = False, abstention: str = "none",
       resolves: str = "yes") -> dict:
    return {"nuggets": {"N1": n1, "N2": n2}, "contradiction": contradiction, "abstention": abstention,
            "resolves": resolves}


def f(*units: tuple) -> SupportVerdict:
    """F's verdict: (unit id, claim, support, quotes held, quotes failed) per unit."""
    return SupportVerdict(tuple(UnitVerdict(u, c, s, held, failed, "invented") for u, c, s, held, failed in units), ())


def c(n1: str = "yes", n2: str = "yes", claimed: bool = False, holds: bool | None = None) -> CorrectnessVerdict:
    """C's verdict: a contradiction it claims holds unless its quote failed (holds=False)."""
    return CorrectnessVerdict({"N1": n1, "N2": n2}, ("N1",), claimed if holds is None else holds, claimed, "none",
                              "yes", ())


def world() -> dict:
    """(question, arm) -> (run-1 answer, None when the request errored; sitting-1 labels; sitting-2 labels; core's F;
    core's C), a judgment being a verdict, "unjudged", or None when the judging list holds none."""
    return {
        ("t05", HHR): (answer(unit("U1", "# Lamp", cited=False), unit("U2", "The lamp is blue."),
                              unit("U3", "It is old.")),
                       s1(HHR, U1=(False, "n/a"), U2=(True, "supported"), U3=(True, "supported")), s2(),
                       f(("U1", False, "n/a", 0, 0), ("U2", True, "supported", 1, 0), ("U3", True, "supported", 2, 0)),
                       c()),
        ("t05", BASE): (answer(unit("U1", "The lamp is red."), unit("U2", "Lamps glow.", cited=False)),
                        s1(CANT, U1=(True, "contradicted"), U2=(True, "uncited")), s2("no", "no", contradiction=True),
                        f(("U1", True, "contradicted", 1, 0), ("U2", True, "uncited", 0, 0)), c("no", "no", True)),
        # F's quote failed: supported only quotes off.
        ("t01", HHR): (answer(unit("U1", "The switch is on the left.")), s1(BASE, U1=(True, "supported")),
                       s2(n2="no"), f(("U1", True, "supported", 0, 1)), c(n2="no")),
        ("t01", BASE): (answer(status="refused", text="Not this one."), None, None, None, None),
        ("t04", HHR): (answer(unit("U1", params.ABSTENTION_SENTENCE, cited=False), abstained=True),
                       None, None, None, None),
        # C's contradiction: its quote failed, so it counts only quotes off; the grader states one.
        ("t04", BASE): (answer(unit("U1", "The lamp is blue.")), s1(BASE, U1=(True, "supported")),
                        s2(contradiction=True), f(("U1", True, "supported", 1, 0)), c(claimed=True, holds=False)),
        ("t06", HHR): (answer(unit("U1", "The cord is short.")), s1(HHR, U1=(True, "supported")), s2(),
                       "unjudged", c()),
        ("t06", BASE): (None, None, None, None, None),
        # A reply with no unit: nothing for F to judge, nothing for the grader to label in sitting 1.
        ("t02", HHR): (answer(text="..."), s1(CANT), s2("no", "no"), None, c("no", "no")),
        ("t02", BASE): (answer(unit("U1", "The lamp is blue."), unit("U2", "It runs on batteries."),
                               unit("U3", "It is old.")),
                        s1(HHR, U1=(True, "supported"), U2=(True, "unsupported"), U3=(True, "supported")), s2(),
                        f(("U1", False, "n/a", 0, 0), ("U2", True, "supported", 1, 0), ("U3", True, "partial", 0, 0)),
                        c()),
        ("t03", HHR): (answer(unit("U1", "The lamp is blue.")), s1(CANT, U1=(True, "supported")), s2(),
                       f(("U1", True, "supported", 1, 0)), "unjudged"),
        # F calls supported what the grader calls no claim.
        ("t03", BASE): (answer(unit("U1", "The lamp is green."), unit("U2", "See the lamp guide.")),
                        s1(BASE, U1=(True, "unsupported"), U2=(False, "n/a")), s2("no", "no"),
                        f(("U1", True, "unsupported", 0, 0), ("U2", True, "supported", 1, 0)), c("no", "no")),
    }


def grades_data(w: dict) -> dict:
    """human/grades.json for the toy draw: null labels for an answer with nothing to grade, no entry for the
    code-flagged abstention, and the key of t02 rejected."""
    answers, position = {}, 0
    for q in QUESTIONS:
        for arm in ARMS:
            ans, support, correctness, _, _ = w[(q, arm)]
            if ans is not None and ans.abstained:
                continue
            position += support is not None
            answers[answer_id(q, arm)] = {"question": q, "arm": arm,
                                          "position": position if support is not None else None,
                                          "support": support, "correctness": correctness}
    return {"format": grades.GRADES_FORMAT, "draw_sha256": SHA, "sheet_sha256": SHA, "payload_sha256": SHA,
            "exports_sha256": {"1": SHA, "2": SHA}, "n_sitting_one": len(QUESTIONS), "questions": list(QUESTIONS),
            "answers": answers, "keys": {q: {"right": q != "t02"} for q in QUESTIONS},
            "practice": {"1": {P1: {"support": s1(CANT, U1=(True, "supported"), U2=(True, "unsupported"))},
                               P2: {"support": s1(BASE, U1=(True, "partial"))}},
                         "2": {P1: {"correctness": s2()},
                               P2: {"correctness": s2("no", "no", abstention="partial", resolves="no")}}},
            "minutes": {"1": 39.0, "2": 52.0}}


def dry_run_data() -> dict:
    """human/dry-run.json: the practice answers' first grades."""
    return {"format": grades.DRY_RUN_FORMAT, "sheet_sha256": SHA, "payload_sha256": SHA,
            "exports_sha256": {"1": SHA, "2": SHA},
            "practice": [{"custom_id": P1, "question": "t90"}, {"custom_id": P2, "question": "t90"}],
            "labels": {P1: {"support": s1(CANT, U1=(True, "supported"), U2=(False, "n/a")),
                            "correctness": s2(n2="partly")},
                       P2: {"support": s1(HHR, U1=(True, "partial")),
                            "correctness": s2("no", "no", True, "partial", "partly")}},
            "keys": {"t90": {"right": True}}, "minutes": {"1": 30.0, "2": 36.0},
            "pace_minutes_per_question": 9.0, "n_sitting_one": 8}


def judgment(judge: str, answered: str, v, item: str = CORE, planted: str | None = None) -> Judgment:
    if v == "unjudged":
        return Judgment(judge, answered, item, planted, "unjudged")
    return Judgment(judge, answered, item, planted, "verdict", v, used=answered)


def inputs(w: dict) -> tuple[dict, dict, dict, dict]:
    """score's other inputs: the run-1 requests, the store's answers, freeze point 2's keys and every judgment."""
    requests = {(q, arm): answer_id(q, arm) for q, arm in w}
    answers = {answer_id(q, arm): spec[0] for (q, arm), spec in w.items() if spec[0] is not None}
    answers[cid("another question")] = answer(unit("U1", "Not drawn."))
    graded = {q: Graded(KEY, REFERENCE) for q in QUESTIONS}
    judgments = {}
    for (q, arm), (_, _, _, fv, cv) in w.items():
        for judge, v in (("F", fv), ("C", cv)):
            if v is not None:
                judgments[(judge, answer_id(q, arm), CORE, None, 0)] = judgment(judge, answer_id(q, arm), v)
    # Other checks' judgments of the same answer, which the analysis never reads: another judge sample, a planted
    # line (in core, under its candidate's name) and the self-agreement re-judge.
    t05 = answer_id("t05", HHR)
    nothing = f(("U1", False, "n/a", 0, 0), ("U2", True, "unsupported", 0, 0), ("U3", True, "unsupported", 0, 0))
    judgments[("F", t05, CORE, None, 1)] = judgment("F", t05, nothing)
    judgments[("F", t05, CORE, SWAP, 0)] = judgment("F", t05, nothing, CORE, SWAP)
    judgments[("F", t05, SELF_AGREEMENT, None, 2)] = judgment("F", t05, nothing, SELF_AGREEMENT)
    return requests, answers, graded, judgments


def grid_row(m1: float, e: float, gamma: float, runs: int) -> dict:
    return {"m1": m1, "e": e, "gamma": gamma, "R": runs, "delta": round(gamma / 5 + e / 10, 6),
            "resolvable": round(0.1 + e, 6), "power": round(gamma + e + m1 / 10 + runs / 100, 6)}


GRID = [grid_row(m1, e, gamma, runs) for m1 in (0.35, 0.5) for e in (0.03, 0.1, 0.15) for gamma in (0.5, 0.25)
        for runs in (1, 2)]


def shown(row: dict) -> dict:
    return {k: row[k] for k in ("gamma", "delta", "resolvable", "power")}


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """The toy draw scored, its grades and dry run read back through grades.py from the files `human import`
    writes."""
    folder = tmp_path_factory.mktemp("human")
    w = world()
    built, dry_built = grades_data(w), dry_run_data()
    (folder / "grades.json").write_bytes(grades.p_form(built))
    (folder / "dry-run.json").write_bytes(grades.p_form(dry_built))
    loaded, dry = handgraded.load_grades(folder / "grades.json"), grades.load_dry_run(folder / "dry-run.json")
    assert loaded == built == grades.load(folder / "grades.json") and dry == dry_built
    requests, answers, graded, judgments = inputs(w)
    return SimpleNamespace(w=w, grades=loaded, dry=dry, requests=requests, answers=answers, graded=graded,
                           judgments=judgments, scored=handgraded.score(loaded, requests, answers, graded, judgments))


def copies(toy) -> SimpleNamespace:
    return SimpleNamespace(grades=copy.deepcopy(toy.grades), requests=dict(toy.requests), answers=dict(toy.answers),
                           graded=dict(toy.graded), judgments=dict(toy.judgments))


def rescore(t: SimpleNamespace) -> list:
    return handgraded.score(t.grades, t.requests, t.answers, t.graded, t.judgments)


# ---------------------------------------------------------------------------------------------------- scoring

# question, arm, kind, status; the grader's SC and correct; the judges' as judged (quotes on), then quotes off; F; C
EXPECTED = [
    ("t05", HHR, GRADED, "ok", 1, 1, 1, 1, 1, 1, "verdict", "verdict"),
    ("t05", BASE, GRADED, "ok", 0, 0, 0, 0, 0, 0, "verdict", "verdict"),
    ("t01", HHR, GRADED, "ok", 1, 1, 0, 1, 1, 1, "verdict", "verdict"),
    ("t01", BASE, STATUS, "refused", 0, 0, 0, 0, 0, 0, "none", "none"),
    ("t04", HHR, ABSTAINED, "ok", 0, 0, 0, 0, 0, 0, "none", "none"),
    ("t04", BASE, GRADED, "ok", 0, 0, 1, 1, 0, 0, "verdict", "verdict"),
    ("t06", HHR, GRADED, "ok", 1, 1, 0, 1, 0, 1, "unjudged", "verdict"),
    ("t06", BASE, STATUS, "error", 0, 0, 0, 0, 0, 0, "none", "none"),
    ("t02", HHR, GRADED, "ok", 0, 0, 0, 0, 0, 0, "none", "verdict"),
    ("t02", BASE, GRADED, "ok", 0, 1, 0, 1, 0, 1, "verdict", "verdict"),
    ("t03", HHR, GRADED, "ok", 1, 1, 0, 0, 0, 0, "verdict", "unjudged"),
    ("t03", BASE, GRADED, "ok", 0, 0, 0, 0, 0, 0, "verdict", "verdict"),
]


def test_every_drawn_answer_is_scored_on_both_sides_as_worked_by_hand(toy) -> None:
    got = [(s.question, s.arm, s.kind, s.status, s.grader_sc, s.grader_correct, s.judge_sc, s.judge_correct,
            s.judge_sc_off, s.judge_correct_off, s.f, s.c) for s in toy.scored]
    assert got == EXPECTED
    assert [s.custom_id for s in toy.scored] == [answer_id(q, arm) for q, arm, *_ in EXPECTED]
    assert [s.guess for s in toy.scored] == [HHR, CANT, BASE, None, None, BASE, HHR, None, CANT, HHR, CANT, BASE]


def test_both_sides_are_judge_outcome_through_grades_adapters_and_quotes_off(toy) -> None:
    for s in toy.scored:
        a = toy.answers.get(s.custom_id)
        if s.kind != GRADED:
            zero = outcome(a, None, None) if a is not None else None
            assert (s.grader_sc, s.judge_sc, s.judge_sc_off) == (0, 0, 0) and (zero is None or zero.sc == 0)
            continue
        entry = toy.grades["answers"][s.custom_id]
        mine = outcome(a, *grades.quotes_off(grades.support_verdict(entry["support"], a),
                                             grades.correctness_verdict(entry["correctness"], KEY)))
        assert (s.grader_sc, s.grader_correct) == (mine.sc, mine.correct)
        f_v, c_v = (getattr(toy.judgments.get((j, s.custom_id, CORE, None, 0)), "verdict", None) for j in "FC")
        judged, off = outcome(a, f_v, c_v), outcome(a, *grades.quotes_off(f_v, c_v))
        assert (s.judge_sc, s.judge_correct, s.judge_sc_off, s.judge_correct_off) == (judged.sc, judged.correct,
                                                                                      off.sc, off.correct)


def test_each_unit_f_judged_pairs_the_graders_verdict_with_fs_as_judged_and_quotes_off(toy) -> None:
    by = {(s.question, s.arm): s for s in toy.scored}
    t02 = by[("t02", BASE)]
    assert [u.id for u in t02.units] == ["U1", "U2", "U3"]
    assert [(u.grader.supported, u.judges.claim, u.judges.supported) for u in t02.units] == [
        (True, False, False), (False, True, True), (True, True, False)]
    assert [(u.judges.supported, u.judges_off.supported, u.grader.supported) for u in by[("t01", HHR)].units] == [
        (False, True, True)]
    assert [u.grader.claim for u in by[("t05", HHR)].units] == [False, True, True]  # a heading is never a claim
    assert all(not s.units for s in toy.scored if s.f != "verdict")


def test_a_key_without_a_reference_lists_no_c_judgment_and_its_answers_score_0(toy) -> None:
    t = copies(toy)
    t.graded["t05"] = Graded(KEY, ())
    with pytest.raises(HandGradedError, match="a core C judgment on an answer C had nothing to judge in"):
        rescore(t)
    for arm in ARMS:
        t.judgments.pop(("C", answer_id("t05", arm), CORE, None, 0))
    t05 = [s for s in rescore(t) if s.question == "t05"]
    assert [(s.c, s.judge_sc, s.judge_correct, s.grader_sc) for s in t05] == [("none", 0, 0, 1), ("none", 0, 0, 0)]


# ---------------------------------------------------------------------------------------------------- parts 3 and 4


def test_part_3_reads_sc_quotes_off_on_the_graded_answers_and_evaluate4_gets_the_same_kappa(toy) -> None:
    given = handgraded.instrument_inputs(toy.scored)
    # t05 hhr, t05 base, t01 hhr, t04 base, t06 hhr (F unjudged: 0, kept), t02 hhr, t02 base, t03 hhr, t03 base
    assert given["judge_sc"] == [1, 0, 1, 0, 0, 0, 0, 0, 0]
    assert given["human_sc"] == [1, 0, 1, 0, 1, 0, 0, 1, 0]
    check = instrument_check(SWAPS, PLANTS, **given)
    sc = handgraded.agreements(toy.scored)["sc"]["quotes_off"]["overall"]
    assert check["kappa"] == sc["kappa"]["value"] == kappa_or_none(given["judge_sc"], given["human_sc"])
    # p_o = 7/9; the judges say 1 on 2/9, the grader on 4/9: p_e = 43/81, so κ = (63 - 43) / (81 - 43) = 10/19.
    assert close(check["kappa"], 10 / 19) and not check["parts"]["kappa"]
    assert sc["counts"] == {"both": 2, "judges_only": 0, "grader_only": 2, "neither": 5}
    assert close(sc["raw"]["value"], 7 / 9) and close(sc["ac1"]["value"], 3 / 5)
    assert handgraded.disagreement(toy.scored) == 2 / 9


def test_agreement_is_reported_quotes_off_and_on_overall_and_per_arm_per_answer_and_per_unit(toy) -> None:
    out = handgraded.agreements(toy.scored)
    assert list(out) == ["sc", "correct", "unit_supported", "unit_claim"]
    assert [list(out[k]) for k in out] == [["quotes_off", "quotes_on"]] * 3 + [["any"]]
    assert all(list(block) == ["overall", HHR, BASE] for variants in out.values() for block in variants.values())

    def counts(block: dict) -> tuple:
        assert list(block["counts"]) == ["both", "judges_only", "grader_only", "neither"]
        return tuple(block["counts"].values())

    assert counts(out["sc"]["quotes_on"]["overall"]) == (1, 1, 3, 4)
    assert close(out["sc"]["quotes_on"]["overall"]["kappa"]["value"], 1 / 19)
    assert counts(out["sc"]["quotes_off"][HHR]) == (2, 0, 2, 1)
    base = out["sc"]["quotes_off"][BASE]
    assert counts(base) == (0, 0, 0, 4) and base["kappa"] == {"value": None, "lo": None, "hi": None,
                                                               "dropped": RESAMPLES}
    assert base["raw"]["value"] == 1.0 and base["ac1"]["value"] == 1.0
    assert counts(out["correct"]["quotes_off"]["overall"]) == (4, 0, 1, 4)
    assert counts(out["correct"]["quotes_on"]["overall"]) == (4, 1, 1, 3)
    assert counts(out["unit_supported"]["quotes_off"]["overall"]) == (5, 2, 2, 4)
    assert counts(out["unit_supported"]["quotes_on"]["overall"]) == (4, 2, 3, 4)
    assert counts(out["unit_claim"]["any"]["overall"]) == (10, 1, 1, 1)
    groups = [([1, 0], [1, 0]), ([1], [1]), ([0], [0]), ([0], [1]), ([0, 0], [0, 0]), ([0, 0], [1, 0])]
    assert out["sc"]["quotes_off"]["overall"] == agreement.agreement(groups, ("judges", "grader"))


def test_part_4_is_the_judges_paired_link_1_difference_minus_the_graders_on_one_bootstrap(toy) -> None:
    out = handgraded.link1_differences(toy.scored)
    # hhr minus the baseline per question: the abstention, the refusal and the errored request score 0 on both sides
    judges, grader = [1, 0, -1, 0, 0, 0], [1, 1, 0, 1, 0, 1]
    idx = bootstrap_indices(len(QUESTIONS), RESAMPLES, SEED)
    gap = paired_diff_ci(grader, judges, idx)
    assert out == {"questions": 6, "judges": dict(zip(("delta", "lo", "hi"), mean_ci(judges, idx))),
                   "grader": dict(zip(("delta", "lo", "hi"), mean_ci(grader, idx))),
                   "gap": dict(zip(("delta", "lo", "hi"), gap)), "bias_bound": max(abs(gap[1]), abs(gap[2]))}
    assert close(out["gap"]["delta"], -4 / 6) and out["bias_bound"] >= abs(out["gap"]["delta"])
    check = instrument_check(SWAPS, PLANTS, **handgraded.instrument_inputs(toy.scored))
    assert check["paired_gap_ci"] == [gap[1], gap[2]] and check["parts"]["bias"] == (gap[1] <= 0 <= gap[2])


# ---------------------------------------------------------------------------------------------------- claims, blinding


def test_the_claim_level_estimate_and_its_side_counts_as_worked_by_hand(toy) -> None:
    out = handgraded.claim_level(toy.scored)
    assert out["answers"] == {"compared": 7, "no_f_verdict": 2}
    assert out["by_arm"][HHR] == {
        "claims": 4, "judges_supported": 3, "grader_supported": 4, "judges_share": 0.75, "grader_share": 1.0,
        "difference": -0.25,
        "grader_supported_units": {"n": 4, "f_rejects": 1, "f_rejects_share": 0.25, "f_not_a_claim": 0,
                                   "f_not_a_claim_share": 0.0},
        "grader_rejected_claims": {"n": 0, "f_accepts": 0, "f_accepts_share": None},
        "grader_not_a_claim": {"n": 1, "f_accepts": 0, "f_accepts_share": 0.0}}
    assert out["by_arm"][BASE] == {
        "claims": 6, "judges_supported": 2, "grader_supported": 2, "judges_share": 1 / 3, "grader_share": 1 / 3,
        "difference": 0.0,
        "grader_supported_units": {"n": 3, "f_rejects": 2, "f_rejects_share": 2 / 3, "f_not_a_claim": 1,
                                   "f_not_a_claim_share": 1 / 3},
        "grader_rejected_claims": {"n": 4, "f_accepts": 1, "f_accepts_share": 0.25},
        "grader_not_a_claim": {"n": 1, "f_accepts": 1, "f_accepts_share": 1.0}}
    # Per question, (claims both call claims, F supports, the grader supports): every resample recomputed.
    hhr = [(2, 2, 2), (1, 0, 1), (0, 0, 0), (0, 0, 0), (0, 0, 0), (1, 1, 1)]
    base = [(2, 0, 0), (0, 0, 0), (1, 1, 1), (0, 0, 0), (2, 1, 1), (1, 0, 0)]
    values = []
    for row in bootstrap_indices(len(QUESTIONS), RESAMPLES, SEED):
        h, b = ([sum(arm[i][k] for i in row) for k in range(3)] for arm in (hhr, base))
        values.append((h[1] - h[2]) / h[0] - (b[1] - b[2]) / b[0] if h[0] and b[0] else None)
    defined = [v for v in values if v is not None]
    lo, hi = np.percentile(defined, [2.5, 97.5])
    assert out["estimate"]["value"] == -0.25
    assert close(out["estimate"]["lo"], float(lo)) and close(out["estimate"]["hi"], float(hi))
    assert out["estimate"]["dropped"] == len(values) - len(defined) > 0


def test_the_side_shares_read_f_quotes_on_and_count_only_what_f_calls_supported(toy) -> None:
    # t03's baseline answer judged again. U1, a claim the grader rejects: F calls it supported, but its only quote
    # failed, so it is supported quotes off only. U2, which the grader calls no claim: F calls it a claim, partly
    # supported, which isn't supported.
    t = copies(toy)
    t03 = answer_id("t03", BASE)
    t.judgments[("F", t03, CORE, None, 0)] = judgment("F", t03, f(("U1", True, "supported", 0, 1),
                                                                   ("U2", True, "partial", 0, 0)))
    before, out = handgraded.claim_level(toy.scored), handgraded.claim_level(rescore(t))
    # The grader rejects t05's U1 and U2, t02's U2 and t03's U1: F accepts t02's U2 only, quotes on.
    assert out["by_arm"][BASE]["grader_rejected_claims"] == {"n": 4, "f_accepts": 1, "f_accepts_share": 0.25}
    assert out["by_arm"][BASE]["grader_not_a_claim"] == {"n": 1, "f_accepts": 0, "f_accepts_share": 0.0}
    assert before["by_arm"][BASE]["grader_not_a_claim"] == {"n": 1, "f_accepts": 1, "f_accepts_share": 1.0}
    assert out == {**before, "by_arm": {HHR: before["by_arm"][HHR], BASE: {
        **before["by_arm"][BASE], "grader_not_a_claim": out["by_arm"][BASE]["grader_not_a_claim"]}}}


def test_the_blinding_index_comes_from_the_sitting_one_guesses_on_the_graded_answers(toy) -> None:
    out = handgraded.blinding(toy.scored)
    assert {arm: tuple(out[arm][k] for k in ("n", "right", "wrong", "dont_know")) for arm in ARMS} == {
        HHR: (5, 2, 1, 2), BASE: (4, 2, 1, 1)}
    assert out[HHR]["index"]["value"] == 0.2 and out[BASE]["index"]["value"] == 0.25
    groups = [[(HHR, HHR), (BASE, CANT)], [(HHR, BASE)], [(BASE, BASE)], [(HHR, HHR)], [(HHR, CANT), (BASE, HHR)],
              [(HHR, CANT), (BASE, BASE)]]
    assert out == agreement.blinding(groups, ARMS, CANT)


# ---------------------------------------------------------------------------------------------------- the rest


def test_the_grader_against_themselves_on_the_practice_answers_label_by_label(toy) -> None:
    assert handgraded.practice_agreement(toy.dry, toy.grades) == {
        "answers": 2,
        "1": {"claim": {"n": 3, "agree": 2, "raw": 2 / 3}, "support": {"n": 3, "agree": 2, "raw": 2 / 3},
              "guess": {"n": 2, "agree": 1, "raw": 0.5}},
        "2": {"nuggets": {"n": 4, "agree": 3, "raw": 0.75}, "contradiction": {"n": 2, "agree": 1, "raw": 0.5},
              "abstention": {"n": 2, "agree": 2, "raw": 1.0}, "resolves": {"n": 2, "agree": 1, "raw": 0.5}}}


def test_practice_agreement_refuses_regrades_of_other_answers(toy) -> None:
    other = copy.deepcopy(toy.grades)
    other["practice"]["1"][cid("practice three")] = other["practice"]["1"].pop(P2)
    with pytest.raises(HandGradedError, match="re-graded other practice answers"):
        handgraded.practice_agreement(toy.dry, other)
    for change in (lambda g: g["practice"]["1"][P2]["support"]["units"].update({"U2": {"claim": False,
                                                                                      "support": "n/a"}}),
                   lambda g: g["practice"]["2"][P1]["correctness"]["nuggets"].update({"N3": "yes"})):
        other = copy.deepcopy(toy.grades)
        change(other)
        with pytest.raises(HandGradedError, match="labels other units or nuggets"):
            handgraded.practice_agreement(toy.dry, other)


def test_rejected_keys_follow_the_grading_order(toy) -> None:
    assert handgraded.rejected_keys(toy.grades) == ["t02"]
    other = copy.deepcopy(toy.grades)
    other["keys"]["t05"]["right"] = False
    assert handgraded.rejected_keys(other) == ["t05", "t02"]


def test_the_power_row_reads_the_grids_nearest_e_at_the_chosen_m1_and_judged_runs() -> None:
    assert handgraded.power_row(2 / 9, GRID, 0.35, 1) == {
        "disagreement": 2 / 9, "e": 0.15, "m1": 0.35, "runs": 1,
        "rows": [shown(grid_row(0.35, 0.15, 0.25, 1)), shown(grid_row(0.35, 0.15, 0.5, 1))]}
    assert handgraded.power_row(0.05, GRID, 0.5, 2)["rows"] == [shown(grid_row(0.5, 0.03, g, 2)) for g in (0.25, 0.5)]
    # Halfway between two errors goes to the larger, whose power is lower.
    rates = (0.0, 0.0649, 0.065, 0.1, 0.1249, 0.125, 1.0)
    assert [handgraded.power_row(r, GRID, 0.35, 2)["e"] for r in rates] == [0.03, 0.03, 0.1, 0.1, 0.1, 0.15, 0.15]
    assert handgraded.power_row(None, GRID, 0.35, 1) is None


def test_the_power_row_refuses_a_rate_runs_or_grid_it_cant_read() -> None:
    for rate in (-0.01, 1.01, float("nan")):
        with pytest.raises(HandGradedError, match="isn't a share"):
            handgraded.power_row(rate, GRID, 0.35, 1)
    for runs in (0, 3):
        with pytest.raises(HandGradedError, match="on 1 or 2 runs"):
            handgraded.power_row(0.1, GRID, 0.35, runs)
    with pytest.raises(HandGradedError, match="has no rows"):
        handgraded.power_row(0.1, [], 0.35, 1)
    twice = GRID + [grid_row(0.35, 0.1, 0.5, 1)]
    for grid, m1 in ((GRID, 0.4), (twice, 0.35), ([r for r in GRID if r["gamma"] != 0.25], 0.35)):
        with pytest.raises(HandGradedError, match="no single row per gamma"):
            handgraded.power_row(0.1, grid, m1, 1)


def test_the_summary_holds_every_number_the_check_reports(toy) -> None:
    out = handgraded.summary(toy.scored, toy.grades, toy.dry, power_grid=GRID, m1=0.35, judged_runs=1)
    assert list(out) == ["questions", "answers", "unjudged", "agreement", "link1", "claim_level", "blinding", "keys",
                         "time", "practice", "power_row"]
    assert out["questions"] == 6
    assert out["answers"] == {HHR: {"graded": 5, "status_only": 0, "abstained": 1, "statuses": {}},
                              BASE: {"graded": 4, "status_only": 2, "abstained": 0,
                                     "statuses": {"error": 1, "refused": 1}}}
    assert out["unjudged"] == {HHR: {"F": 1, "C": 1, "answers": 2}, BASE: {"F": 0, "C": 0, "answers": 0},
                               "total": {"F": 1, "C": 1, "answers": 2}}
    assert out["keys"] == {"questions": 6, "rejected": ["t02"], "share": 1 / 6}
    # 2 practice answers and 11 drawn answers shown in each sitting
    assert out["time"] == {"1": {"minutes": 39.0, "answers": 13, "minutes_per_answer": 3.0},
                           "2": {"minutes": 52.0, "answers": 13, "minutes_per_answer": 4.0}}
    assert out["agreement"] == handgraded.agreements(toy.scored)
    assert out["link1"] == handgraded.link1_differences(toy.scored)
    assert out["claim_level"] == handgraded.claim_level(toy.scored)
    assert out["blinding"] == handgraded.blinding(toy.scored)
    assert out["practice"] == handgraded.practice_agreement(toy.dry, toy.grades)
    assert out["power_row"] == handgraded.power_row(2 / 9, GRID, 0.35, 1)

    def plain(x) -> bool:  # what results4 rounds: floats inside dicts and lists, never a tuple or a numpy number
        if isinstance(x, dict):
            return all(isinstance(k, str) and plain(v) for k, v in x.items())
        if isinstance(x, list):
            return all(plain(v) for v in x)
        return type(x) in (str, int, float, bool, type(None)) and x == x

    assert plain(out)


def test_when_every_f_judgment_failed_kappa_cant_be_computed_and_part_3_fails(toy) -> None:
    t = copies(toy)
    for key in [k for k in t.judgments if k[0] == "F" and k[2:] == (CORE, None, 0)]:
        t.judgments[key] = judgment("F", key[1], "unjudged")
    scored = rescore(t)
    given = handgraded.instrument_inputs(scored)
    assert given["judge_sc"] == [0] * 9 and given["human_sc"] == [1, 0, 1, 0, 1, 0, 0, 1, 0]
    check = instrument_check(SWAPS, PLANTS, **given)
    assert check["kappa"] is None and not check["parts"]["kappa"] and not check["passes"]
    sc = handgraded.agreements(scored)["sc"]["quotes_off"]["overall"]
    assert sc["kappa"] == {"value": None, "lo": None, "hi": None, "dropped": RESAMPLES}
    assert close(sc["raw"]["value"], 5 / 9) and sc["ac1"]["value"] is not None
    claims = handgraded.claim_level(scored)
    assert claims["estimate"] == {"value": None, "lo": None, "hi": None, "dropped": RESAMPLES}
    assert claims["answers"] == {"compared": 0, "no_f_verdict": 9}
    out = handgraded.summary(scored, t.grades, toy.dry, power_grid=GRID, m1=0.35, judged_runs=2)
    assert out["unjudged"]["total"] == {"F": 8, "C": 1, "answers": 8}
    assert out["power_row"]["disagreement"] == 4 / 9 and out["power_row"]["e"] == 0.15


# ---------------------------------------------------------------------------------------------------- refusals


def _labels(q: str, arm: str, /, **fields):
    return lambda t: t.grades["answers"][answer_id(q, arm)].update(fields)


def _put(judge: str, q: str, arm: str, j: Judgment | None = None):
    def change(t) -> None:
        t.judgments[(judge, answer_id(q, arm), CORE, None, 0)] = j or judgment(judge, answer_id(q, arm), c())
    return change


T05 = answer_id("t05", HHR)
NULL = {"position": None, "support": None, "correctness": None}
SCORE_REFUSALS = {
    "a question without its run-1 request": (lambda t: t.requests.pop(("t03", BASE)), HandGradedError,
                                             "t03: no run-1 request for base-4.8k-med"),
    "two answers on one request": (lambda t: t.requests.update({("t03", BASE): answer_id("t03", HHR)}),
                                   HandGradedError, "is the run-1 request of two answers"),
    "grades on an answer not drawn": (
        lambda t: t.grades["answers"].update({cid("another question"): t.grades["answers"][T05]}),
        HandGradedError, "which is no run-1 answer"),
    "a question without its key": (lambda t: t.graded.pop("t05"), HandGradedError, "t05: no key"),
    "a question with no key": (lambda t: t.graded.update({"t01": Graded(None, None)}), HandGradedError,
                               "t01: no key"),
    "grades filed under the other arm": (_labels("t05", HHR, arm=BASE), HandGradedError,
                                         "files it under t05's base-4.8k-med answer"),
    "one sitting's labels": (_labels("t05", HHR, correctness=None), HandGradedError,
                             "holds one sitting's labels only"),
    "an answer with something to grade but null labels": (_labels("t05", HHR, **NULL), HandGradedError,
                                                          "has something to grade, but human/grades.json holds no"),
    "labels on a refusal": (_labels("t01", BASE, position=10, support=s1(CANT), correctness=s2()), HandGradedError,
                            "holds labels, but the run-1 answer has nothing to grade \\(refused\\)"),
    "labels on an errored request": (_labels("t06", BASE, position=10, support=s1(CANT), correctness=s2()),
                                     HandGradedError, "nothing to grade \\(error\\)"),
    "the abstention in the grades": (
        lambda t: t.grades["answers"].update({answer_id("t04", HHR): {"question": "t04", "arm": HHR, **NULL}}),
        HandGradedError, "a code-flagged abstention, which the draw leaves out, is in human/grades.json"),
    "labels on the abstention": (
        lambda t: t.grades["answers"].update({answer_id("t04", HHR): {
            "question": "t04", "arm": HHR, "position": 10, "support": s1(CANT, U1=(True, "uncited")),
            "correctness": s2()}}),
        HandGradedError, "nothing to grade \\(ok, a code-flagged abstention\\)"),
    "a drawn answer missing from the grades": (lambda t: t.grades["answers"].pop(answer_id("t03", BASE)),
                                               HandGradedError, "not in human/grades.json, but the draw leaves out"),
    "no F judgment": (lambda t: t.judgments.pop(("F", T05, CORE, None, 0)), HandGradedError,
                      "no core F judgment, though F had something to judge"),
    "no C judgment": (lambda t: t.judgments.pop(("C", answer_id("t02", HHR), CORE, None, 0)), HandGradedError,
                      "no core C judgment"),
    "F on a reply with no unit": (_put("F", "t02", HHR, judgment("F", answer_id("t02", HHR), f())),
                                  HandGradedError, "a core F judgment on an answer F had nothing to judge in"),
    "C on a refusal": (_put("C", "t01", BASE), HandGradedError,
                       "a core C judgment on an answer C had nothing to judge in"),
    "C on the abstention": (_put("C", "t04", HHR), HandGradedError, "a core C judgment on an answer C had nothing"),
    "another answer's judgment": (
        lambda t: t.judgments.update({("F", T05, CORE, None, 0): t.judgments[("F", answer_id("t05", BASE), CORE,
                                                                               None, 0)]}),
        HandGradedError, "the judgment under core's F key is F's on"),
    "another item's judgment": (
        _put("C", "t05", HHR, judgment("C", T05, c(), SELF_AGREEMENT)), HandGradedError,
        f"the judgment under core's C key is C's on .* in '{SELF_AGREEMENT}':"),
    # The same verdict F gave t05's hhr answer, but a planted line's: only the planted name tells them apart.
    "a planted line's judgment": (
        _put("F", "t05", HHR, judgment("F", T05, world()[("t05", HHR)][3], CORE, SWAP)), HandGradedError,
        f"the judgment under core's F key is F's on .* in 'core', planted line '{SWAP}':"),
    "a judgment still to send": (_put("F", "t05", HHR, Judgment("F", T05, CORE, None, "send")), HandGradedError,
                                 "is still 'send' after judging was sealed, so the budget refused it"),
    "a judgment still waiting": (_put("C", "t05", HHR, Judgment("C", T05, CORE, None, "wait")), HandGradedError,
                                 "is still 'wait'"),
    "C's verdict under F": (_put("F", "t05", HHR), HandGradedError, "core's F verdict isn't a judge.SupportVerdict"),
    "F's verdict on another answer's units": (
        _put("F", "t05", HHR, judgment("F", T05, f(("U1", True, "supported", 1, 0)))), HandGradedError,
        "F's verdict names units"),
    "C's verdict on another key": (
        _put("C", "t05", HHR, judgment("C", T05, CorrectnessVerdict({"N1": "yes"}, ("N1",), False, False, "none",
                                                                     "yes", ()))),
        HandGradedError, "C's verdict names nuggets"),
    "the grader's labels on another answer's units": (
        lambda t: t.grades["answers"][T05]["support"]["units"].update({"U9": {"claim": True, "support": "supported"}}),
        GradesError, "made for another answer"),
    "the grader's labels on another key": (
        lambda t: t.grades["answers"][T05]["correctness"]["nuggets"].update({"N3": "yes"}), GradesError,
        "made for another question"),
}


@pytest.mark.parametrize("case", sorted(SCORE_REFUSALS))
def test_score_refuses_what_the_draw_the_sheet_or_the_judging_list_couldnt_have_produced(toy, case) -> None:
    change, error, match = SCORE_REFUSALS[case]
    t = copies(toy)
    assert rescore(t) == toy.scored
    change(t)
    with pytest.raises(error, match=match):
        rescore(t)


def test_the_analysis_refuses_answers_score_didnt_return(toy) -> None:
    with pytest.raises(HandGradedError, match="no hand-graded answer"):
        handgraded.link1_differences([])
    with pytest.raises(HandGradedError, match="listed twice or isn't one of"):
        handgraded.agreements(toy.scored + toy.scored[:1])
    with pytest.raises(HandGradedError, match="listed twice or isn't one of"):
        handgraded.blinding([replace(toy.scored[0], arm="bm25-4.8k-med")] + toy.scored[1:])
    with pytest.raises(HandGradedError, match="t05: needs one answer per arm"):
        handgraded.claim_level(toy.scored[1:])
    with pytest.raises(HandGradedError, match="t05: needs one answer per arm"):
        handgraded.instrument_inputs(toy.scored[1:])
    reordered = toy.scored[2:4] + toy.scored[:2] + toy.scored[4:]
    with pytest.raises(HandGradedError, match="aren't human/grades.json's questions in its order"):
        handgraded.summary(reordered, toy.grades, toy.dry, power_grid=GRID, m1=0.35, judged_runs=1)


# ---------------------------------------------------------------------------------------------------- determinism


def numbers() -> dict:
    """Every number the analysis gives on the toy draw: what the determinism test compares."""
    w = world()
    requests, answers, graded, judgments = inputs(w)
    g = grades_data(w)
    scored = handgraded.score(g, requests, answers, graded, judgments)
    return {"summary": handgraded.summary(scored, g, dry_run_data(), power_grid=GRID, m1=0.35, judged_runs=1),
            "instrument": handgraded.instrument_inputs(scored)}


def _numbers_in_a_new_interpreter(hash_seed: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
    env.update({"PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(STAGE), "PYTHONDONTWRITEBYTECODE": "1"})
    code = "import json; from tests.test_handgraded import numbers; print(json.dumps(numbers(), sort_keys=True))"
    done = subprocess.run([sys.executable, "-c", code], cwd=STAGE, env=env, capture_output=True, text=True,
                          timeout=600)
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_every_number_comes_out_the_same_on_every_run_whatever_the_hash_seed() -> None:
    here = json.dumps(numbers(), sort_keys=True, allow_nan=False) + "\n"
    assert here == json.dumps(numbers(), sort_keys=True, allow_nan=False) + "\n"
    assert _numbers_in_a_new_interpreter("0") == here == _numbers_in_a_new_interpreter("random")


def test_part_4_resamples_the_questions_with_the_plans_table(toy, monkeypatch) -> None:
    seen = []
    monkeypatch.setattr(handgraded, "bootstrap_indices", lambda n, resamples, seed: seen.append(
        (n, resamples, seed)) or bootstrap_indices(n, resamples, seed))
    handgraded.link1_differences(toy.scored)
    assert seen == [(len(QUESTIONS), RESAMPLES, SEED)]
