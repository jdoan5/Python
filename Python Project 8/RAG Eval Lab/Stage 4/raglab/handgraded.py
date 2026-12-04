"""The hand-graded check's analysis: the grader's labels and the judges' run-1 verdicts on the same answers, scored
by the same code (PLAN.md, "The hand-graded check", and "The instrument check", parts 3 and 4).

"The same code derives SC, correct and claim support from the grader's labels as from the judges'"
(PLAN.md:767-768). Every run-1 answer of link 1's two arms to a hand-graded question (human/grades.json) is
scored on both sides by judge.outcome:
- the grader's side through grades.py's adapters: judge.outcome(answer, *grades.quotes_off(
  grades.support_verdict(sitting-1 labels, answer), grades.correctness_verdict(sitting-2 labels, key))). The
  grader gives no quotes, so their side is always quotes off;
- the judges' side from core's run-1 F and C judgments (item "core", judge sample 0): as judged, quotes on, which
  is the primary SC; and through the same grades.quotes_off, quotes off: a claim F calls supported counts whether
  or not its quote held, and C's contradiction counts as stated (PLAN.md:676-677, "as the grader gives no
  quotes").

Three kinds of answer (PLAN.md:733-736; the draw keeps every answer but a code-flagged abstention):
- graded: the grader labelled it. A judgment that failed twice is unjudged (PLAN.md:401-404): it scores 0 and is
  counted, and the answer stays in every answer-level comparison (SC and correct: part 3's κ, part 4's
  differences); leaving it out would hide a judge failure from the check. An answer whose F judgment is unjudged
  has no unit verdicts, so it is out of the per-unit comparisons and the claim-level estimate (claim_level counts
  it under "no_f_verdict");
- status only: refused, empty, truncated, or a request that errored. Nothing to grade or judge: SC 0 on both
  sides by code, out of κ, in part 4;
- abstained: a code-flagged abstention, which the draw leaves out. SC 0 on both sides, so the question's other
  answer alone decides its paired difference (part 4).
A core judgment of a graded answer that never settled was refused for budget. The plan has no rule for a
refused core judgment, so the analysis refuses: the stage stops and the developer decides.

What is reported (PLAN.md:779-787):
- κ, raw agreement and Gwet's AC1 (raglab/agreement.py), judges against grader, each overall and per arm with a
  question-bootstrap interval: per answer on SC and on correct, over the graded answers; per unit on
  supported-or-not and on claim-or-not, over every unit of the graded answers F judged. SC, correct and
  supported are compared quotes off (part 3's κ, PLAN.md:676-677) and quotes on; claim-or-not doesn't depend on
  quotes.
- Part 4 (PLAN.md:680-684): per question, the judges' paired link-1 difference (hhr minus the baseline, quotes
  on: the primary SC) and the grader's, and the gap between them, judges minus grader, each with its 95%
  question-bootstrap interval (stats.bootstrap_indices, seed 20261120). The bias line's X (PLAN.md:692-694) is
  the larger end of the gap's interval in absolute value, so it never understates a bias in either direction.
- The claim-level estimate (PLAN.md:694-697): over the units both F and the grader call claims in the graded
  answers F judged, quotes on as in part 4, F's supported share minus the grader's, hhr minus the baseline, with
  a question-bootstrap interval. "Supported" is judge.UnitVerdict.supported; anything else is a reject
  (PLAN.md:387-388). Beside it, per arm, the share of grader-supported units F rejects (F's "not a claim" is a
  reject, and is also shown on its own) and the share of grader-rejected units F accepts. Of the units the
  grader doesn't call supported, the claims are the grader-rejected units; those the grader calls no claim are
  shown on their own, with the share F accepts.
- Bang's blinding index per arm, from the sitting-1 guesses (raglab/agreement.py).
- The keys the grader rejected ("is this key right?" answered no) and their share; the robustness table
  re-scores link 1 without them.
- The time per answer: each sitting's minutes (human/grades.json, from the first answer shown to the last done,
  the practice re-grade included) over the answers it showed, practice answers included.
- The grader's agreement with themselves on the practice answers (PLAN.md:764-765, 787): the dry run's grades
  against each sitting's re-grade, raw agreement with counts, label by label: four answers can't carry a κ.
- The power row the grader implies (PLAN.md:640-641): the judges' SC disagreement with the grader, read as the
  power grid's judge error e with the grader standing in for the truth (so it is not halved, as a re-judge flip
  rate is), at the grid's nearest e, the m1 already chosen, link 1's judged runs and both gammas. The
  disagreement is part 3's comparison (quotes off), the one κ is read on.

Every function takes plain data (human/grades.json and human/dry-run.json as grades.py reads them, units.Answer,
judgeplan.Graded, verdicts.Judgment) and returns plain numbers: Python ints and floats, None where undefined,
never NaN. Lists follow human/grades.json's question order and, within a question, sheet.ARMS (hhr first).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from raglab import agreement, params, sheet
from raglab.grades import GRADES, correctness_verdict, load, quotes_off, support_verdict
from raglab.judge import CorrectnessVerdict, Nugget, SupportVerdict, UnitVerdict, outcome
from raglab.judgeplan import Graded
from raglab.scope import CORE
from raglab.stats import CONFIDENCE, RESAMPLES, SEED, _percentiles, bootstrap_indices, mean_ci, paired_diff_ci
from raglab.units import Answer
from raglab.verdicts import Judgment

BASE, HHR = params.CHAIN[0][:2]  # link 1: the baseline against hhr; its difference is hhr minus the baseline
ARMS = sheet.ARMS                # the arms the grader grades, in the order every list here follows
CANT_TELL = next(value for value, _ in sheet.GUESSES if value not in ARMS)  # the guess that names no arm
SAMPLE = 0                       # core's run-1 verdicts are each judgment's primary, judge sample 0
GRADED, STATUS, ABSTAINED = "graded", "status", "abstained"
RATERS = ("judges", "grader")
GAMMAS = (0.25, 0.5)             # PLAN.md:639: power is quoted over both
if set(ARMS) != {BASE, HHR}:
    raise ImportError("the grader grades link 1's two arms")


class HandGradedError(ValueError):
    """Inputs the hand-graded analysis can't score as the plan says; the message says what to do instead."""


@dataclass(frozen=True)
class UnitPair:
    """One unit of a graded answer F judged: the grader's verdict (quotes off), and F's, as judged and quotes
    off."""

    id: str
    grader: UnitVerdict
    judges: UnitVerdict
    judges_off: UnitVerdict


@dataclass(frozen=True)
class Scored:
    """One run-1 answer of a hand-graded question, scored on both sides by the same code."""

    question: str
    arm: str
    custom_id: str
    kind: str                 # graded | status (nothing to grade) | abstained (code flag; not drawn)
    status: str               # units.Answer.status, or "error" for a request with no answer
    grader_sc: int            # the grader's, always quotes off: they give no quotes
    grader_correct: int
    judge_sc: int             # the judges' run-1 verdicts as judged (quotes on): the primary SC
    judge_correct: int
    judge_sc_off: int         # the same verdicts through grades.quotes_off: part 3's
    judge_correct_off: int
    f: str                    # core's F judgment: verdict | unjudged | none (nothing to judge, or no unit)
    c: str                    # core's C judgment: verdict | unjudged | none
    units: tuple[UnitPair, ...] = ()  # a graded answer with an F verdict: every unit, in the answer's order
    guess: str | None = None          # a graded answer: the sitting-1 guess (an arm, or "cant-tell")


# ---------------------------------------------------------------------------------------------------- scoring


def _settled(j: Judgment | None, judge: str, cid: str, needed: bool, kind: type) -> tuple[str, object | None]:
    """Where core's run-1 judgment of an answer stands: ("verdict", verdict), ("unjudged", None) or ("none", None)
    when no request was listed. A judgment never settled was refused for budget, which the plan has no rule for."""
    if j is None:
        if needed:
            raise HandGradedError(f"{cid}: no core {judge} judgment, though {judge} had something to judge: pass "
                                  "every judgment of the sealed judging store, keyed as verdicts.groups keys them")
        return "none", None
    if not needed:
        raise HandGradedError(f"{cid}: a core {judge} judgment on an answer {judge} had nothing to judge in (no "
                              "unit, nothing to grade, or a code-flagged abstention): the judgments aren't this "
                              "answer's")
    if (j.judge, j.answered, j.item, j.planted) != (judge, cid, CORE, None):
        planted = "" if j.planted is None else f", planted line {j.planted!r}"
        raise HandGradedError(f"{cid}: the judgment under core's {judge} key is {j.judge}'s on {j.answered} in "
                              f"{j.item!r}{planted}: key each judgment as verdicts.groups does")
    if j.state == "unjudged":
        return "unjudged", None
    if j.state != "verdict":
        raise HandGradedError(f"{cid}: core's {judge} judgment is still {j.state!r} after judging was sealed, so the "
                              "budget refused it. The plan has no rule for a refused core judgment: the stage stops "
                              "here, and the developer decides and logs it as a deviation")
    if not isinstance(j.verdict, kind):
        raise HandGradedError(f"{cid}: core's {judge} verdict isn't a judge.{kind.__name__}")
    return "verdict", j.verdict


def _check_verdicts(cid: str, answer: Answer, key: Sequence[Nugget], f: SupportVerdict | None,
                    c: CorrectnessVerdict | None) -> None:
    """The judges' verdicts name exactly this answer's units and this key's nuggets."""
    units = sorted(u.id for u in answer.units)
    if f is not None and sorted(u.id for u in f.units) != units:
        raise HandGradedError(f"{cid}: F's verdict names units {sorted(u.id for u in f.units)}, but the answer has "
                              f"{units}: it was made on another answer")
    if c is not None and sorted(c.conveyed) != sorted(n.id for n in key):
        raise HandGradedError(f"{cid}: C's verdict names nuggets {sorted(c.conveyed)}, but the key has "
                              f"{sorted(n.id for n in key)}: it was made with another key")


def _kind(cid: str, entry: Mapping | None, answer: Answer | None) -> str:
    """Which of the three kinds an answer is, from human/grades.json's entry and the run-1 answer itself."""
    status = sheet.status_of(answer)
    if entry is None:
        if answer is None or not answer.abstained:
            raise HandGradedError(f"{cid}: not in human/grades.json, but the draw leaves out only a code-flagged "
                                  "abstention: the grades weren't made on these answers")
        return ABSTAINED
    if entry["support"] is None or entry["correctness"] is None:
        if entry["support"] is not None or entry["correctness"] is not None:
            raise HandGradedError(f"{cid}: human/grades.json holds one sitting's labels only: write it again with "
                                  "`human import`")
        if answer is not None and answer.abstained:
            raise HandGradedError(f"{cid}: a code-flagged abstention, which the draw leaves out, is in "
                                  "human/grades.json")
        if status == sheet.OK:
            raise HandGradedError(f"{cid}: the run-1 answer has something to grade, but human/grades.json holds no "
                                  "labels for it: the grades weren't made on these answers")
        return STATUS
    if status != sheet.OK or answer.abstained:
        raise HandGradedError(f"{cid}: human/grades.json holds labels, but the run-1 answer has nothing to grade "
                              f"({status}{', a code-flagged abstention' if answer and answer.abstained else ''}): "
                              "the grades weren't made on these answers")
    return GRADED


def _scored(question: str, arm: str, cid: str, entry: Mapping | None, answer: Answer | None, g: Graded,
            judgments: Mapping[tuple, Judgment]) -> Scored:
    if entry is not None and (entry["question"], entry["arm"]) != (question, arm):
        raise HandGradedError(f"{cid}: human/grades.json files it under {entry['question']}'s {entry['arm']} "
                              f"answer, but it is the run-1 request of {question}'s {arm} answer")
    kind = _kind(cid, entry, answer)
    graded = kind == GRADED
    f_state, f = _settled(judgments.get(("F", cid, CORE, None, SAMPLE)), "F", cid, graded and bool(answer.units),
                          SupportVerdict)
    # judging.judge_requests lists C only with a key and a reference, and F only for an answer with a unit.
    c_state, c = _settled(judgments.get(("C", cid, CORE, None, SAMPLE)), "C", cid,
                          graded and bool(g.key) and bool(g.reference), CorrectnessVerdict)
    status = sheet.status_of(answer)
    if not graded:
        zero = outcome(answer, None, None) if answer is not None else None  # status not ok, or the code flag
        sc, correct = (zero.sc, zero.correct) if zero is not None else (0, 0)
        return Scored(question, arm, cid, kind, status, sc, correct, sc, correct, sc, correct, f_state, c_state)
    _check_verdicts(cid, answer, g.key, f, c)
    grader_f, grader_c = quotes_off(support_verdict(entry["support"], answer),
                                    correctness_verdict(entry["correctness"], g.key))
    mine = outcome(answer, grader_f, grader_c)
    judged = outcome(answer, f, c)
    f_off, c_off = quotes_off(f, c)
    judged_off = outcome(answer, f_off, c_off)
    units: tuple[UnitPair, ...] = ()
    if f is not None:
        by_id = [{u.id: u for u in v.units} for v in (grader_f, f, f_off)]
        units = tuple(UnitPair(u.id, *(m[u.id] for m in by_id)) for u in answer.units)
    return Scored(question, arm, cid, kind, status, mine.sc, mine.correct, judged.sc, judged.correct,
                  judged_off.sc, judged_off.correct, f_state, c_state, units, entry["support"]["guess"])


def score(grades: Mapping, requests: Mapping[tuple[str, str], str], answers: Mapping[str, Answer],
          graded: Mapping[str, Graded], judgments: Mapping[tuple, Judgment]) -> list[Scored]:
    """Every run-1 answer of link 1's two arms to each hand-graded question, scored on both sides.

    grades: human/grades.json as grades.load reads it: its "questions" (in grading order), "answers" (custom_id ->
        {"question", "arm", "position", "support", "correctness"}, null labels for an answer with nothing to grade)
        and "keys".
    requests: (question id, arm) -> the custom_id of that arm's run-1 request (generation sample 0), as
        sheet.run_one_requests gives it from freeze point 2's plan/requests.jsonl; both arms of every graded
        question.
    answers: custom_id -> units.Answer, the sealed store's run-1 answers (judgeplan.Stored.answer). A request with
        no answer (it errored) is absent.
    graded: question id -> judgeplan.Graded from freeze point 2's keys (v3-keys.json through
        judgeplan.graded_questions): the key sitting 2 showed and core's C judged with, never a rebuilt one.
    judgments: (judge, answered custom_id, item, planted, judge sample) -> verdicts.Judgment, keyed as
        verdicts.groups keys them. Only core's run-1 judgments are read: ("F" or "C", custom_id, "core", None, 0).
    Returns one Scored per answer, in human/grades.json's question order and, within a question, sheet.ARMS order.
    Refuses (HandGradedError, or grades.GradesError for labels made on another answer or key) any input the
    draw, the sheet or the judging list couldn't have produced.
    """
    questions = list(grades["questions"])
    drawn = grades["answers"]
    run1: dict[str, tuple[str, str]] = {}
    for q in questions:
        for arm in ARMS:
            cid = requests.get((q, arm))
            if cid is None:
                raise HandGradedError(f"{q}: no run-1 request for {arm}: pass sheet.run_one_requests over freeze "
                                      "point 2's plan/requests.jsonl")
            if cid in run1:
                raise HandGradedError(f"{cid} is the run-1 request of two answers: the request list holds "
                                      "duplicates")
            run1[cid] = (q, arm)
    extra = sorted(set(drawn) - set(run1))
    if extra:
        raise HandGradedError(f"human/grades.json grades {extra[0]}, which is no run-1 answer of {' or '.join(ARMS)} "
                              "to a graded question: the grades weren't made on this request list")
    out = []
    for q in questions:
        g = graded.get(q)
        if g is None or not g.key:
            raise HandGradedError(f"{q}: no key, but sitting 2 grades against the question's key and C judges with "
                                  "it: pass freeze point 2's keys (v3-keys.json through judgeplan.graded_questions)")
        for arm in ARMS:
            cid = requests[(q, arm)]
            out.append(_scored(q, arm, cid, drawn.get(cid), answers.get(cid), g, judgments))
    return out


# ---------------------------------------------------------------------------------------------------- parts 3 and 4


def _by_question(scored: Sequence[Scored]) -> list[tuple[str, dict[str, Scored]]]:
    """The answers by question, in their order: each question with exactly one answer per arm."""
    out: dict[str, dict[str, Scored]] = {}
    for s in scored:
        arms = out.setdefault(s.question, {})
        if s.arm not in ARMS or s.arm in arms:
            raise HandGradedError(f"{s.question}: {s.arm} is listed twice or isn't one of {', '.join(ARMS)}: pass "
                                  "what `score` returns")
        arms[s.arm] = s
    if not out:
        raise HandGradedError("no hand-graded answer: pass what `score` returns")
    for q, arms in out.items():
        if len(arms) != len(ARMS):
            raise HandGradedError(f"{q}: needs one answer per arm ({', '.join(ARMS)}): pass what `score` returns")
    return list(out.items())


def _ci(values: tuple[float, float, float]) -> dict:
    delta, lo, hi = values
    return {"delta": delta, "lo": lo, "hi": hi}


def link1_differences(scored: Sequence[Scored]) -> dict:
    """Part 4 (PLAN.md:680-684): per hand-graded question, the judges' paired link-1 difference (hhr minus the
    baseline, on the primary SC: quotes on) and the grader's, on the run-1 answers the grader graded (an answer
    with nothing to grade, or a code-flagged abstention, is SC 0 on both sides), each with its 95% interval from
    one question-level bootstrap (seed 20261120); and the gap, judges minus grader.

    scored: what `score` returns.
    Returns {"questions": n, "judges" | "grader" | "gap": {"delta", "lo", "hi"}, "bias_bound": X}, X being the
    bias line's "an arm bias of up to X": the larger of |lo| and |hi| of the gap's interval.
    """
    by_q = _by_question(scored)
    judges = [arms[HHR].judge_sc - arms[BASE].judge_sc for _, arms in by_q]
    grader = [arms[HHR].grader_sc - arms[BASE].grader_sc for _, arms in by_q]
    idx = bootstrap_indices(len(by_q), RESAMPLES, SEED)
    gap = _ci(paired_diff_ci(grader, judges, idx))
    return {"questions": len(by_q), "judges": _ci(mean_ci(judges, idx)), "grader": _ci(mean_ci(grader, idx)),
            "gap": gap, "bias_bound": max(abs(gap["lo"]), abs(gap["hi"]))}


def instrument_inputs(scored: Sequence[Scored]) -> dict:
    """What evaluate4.instrument_check takes for parts 3 and 4, under its own parameter names, so that
    `instrument_check(swaps_caught, plants_kept, **instrument_inputs(scored))` runs the check.

    scored: what `score` returns.
    Returns {"judge_sc": [int], "human_sc": [int], "paired_gap_ci": (lo, hi)}: SC on the graded answers, the
    judges' run-1 verdicts quotes off against the grader's (an unjudged judgment scores 0 and stays in; an answer
    with nothing to grade stays out), by question and, within one, in sheet.ARMS order; and part 4's 95% interval
    of the gap.
    """
    judge_sc, human_sc = _part3(_by_question(scored))
    gap = link1_differences(scored)["gap"]
    return {"judge_sc": judge_sc, "human_sc": human_sc, "paired_gap_ci": (gap["lo"], gap["hi"])}


def _part3(by_q: Sequence[tuple[str, Mapping[str, Scored]]]) -> tuple[list[int], list[int]]:
    """Part 3's two SC lists over the graded answers: the judges' quotes off, and the grader's."""
    graded = [by_arm[arm] for _, by_arm in by_q for arm in ARMS if by_arm[arm].kind == GRADED]
    return [s.judge_sc_off for s in graded], [s.grader_sc for s in graded]


# ---------------------------------------------------------------------------------------------------- agreement


Pick = Callable[[Scored], list[tuple[int, int]]]  # (judges' label, grader's label) per item of one answer


def _answer_pick(judges: str, grader: str) -> Pick:
    return lambda s: [(getattr(s, judges), getattr(s, grader))] if s.kind == GRADED else []


def _unit_pick(judges: str, test: str) -> Pick:
    return lambda s: [(int(getattr(getattr(u, judges), test)), int(getattr(u.grader, test))) for u in s.units]


COMPARISONS: dict[str, dict[str, Pick]] = {
    "sc": {"quotes_off": _answer_pick("judge_sc_off", "grader_sc"), "quotes_on": _answer_pick("judge_sc", "grader_sc")},
    "correct": {"quotes_off": _answer_pick("judge_correct_off", "grader_correct"),
                "quotes_on": _answer_pick("judge_correct", "grader_correct")},
    "unit_supported": {"quotes_off": _unit_pick("judges_off", "supported"),
                       "quotes_on": _unit_pick("judges", "supported")},
    "unit_claim": {"any": _unit_pick("judges", "claim")},
}


def _compare(by_q: Sequence[tuple[str, Mapping[str, Scored]]], pick: Pick) -> dict:
    """One comparison overall and per arm: agreement.agreement over the hand-graded questions."""
    out = {}
    for scope in ("overall", *ARMS):
        arms = ARMS if scope == "overall" else (scope,)
        groups = []
        for _, answers in by_q:
            pairs = [p for arm in arms for p in pick(answers[arm])]
            groups.append(([j for j, _ in pairs], [g for _, g in pairs]))
        out[scope] = agreement.agreement(groups, RATERS)
    return out


def agreements(scored: Sequence[Scored]) -> dict:
    """κ, raw agreement and Gwet's AC1, judges against grader, overall and per arm, each with its question-bootstrap
    interval (agreement.agreement, raters "judges" and "grader").

    scored: what `score` returns.
    Returns {"sc" | "correct" | "unit_supported": {"quotes_off" | "quotes_on": {"overall" | arm: block}},
    "unit_claim": {"any": {"overall" | arm: block}}}: SC and correct per graded answer, supported-or-not and
    claim-or-not per unit of the graded answers F judged. "quotes_off" passes the judges' verdicts through
    grades.quotes_off (part 3); the grader's are always quotes off. Each block is agreement.agreement's
    {"n", "questions", "counts": {"both", "judges_only", "grader_only", "neither"},
     "kappa" | "raw" | "ac1": {"value", "lo", "hi", "dropped"}} over every hand-graded question, rater a being the
    judges and a label 1 meaning SC, correct, supported or a claim; arms in sheet.ARMS order.
    """
    by_q = _by_question(scored)
    return {name: {variant: _compare(by_q, pick) for variant, pick in variants.items()}
            for name, variants in COMPARISONS.items()}


# ---------------------------------------------------------------------------------------------------- claims


def _share(k: int, n: int) -> float | None:
    return k / n if n else None


def claim_level(scored: Sequence[Scored]) -> dict:
    """The claim-level estimate beside the bias line (PLAN.md:694-697), quotes on as in part 4.

    Over the units both F and the grader call claims, in the graded answers F judged: per arm, F's supported share
    minus the grader's (UnitVerdict.supported; the grader's through grades.quotes_off); the estimate is hhr's
    minus the baseline's, with a 95% question-bootstrap interval, a resample with no such claim in an arm dropped
    and counted. Per arm beside it: of the units the grader calls supported, the share F rejects (anything but
    supported) and, within it, the share F calls no claim; of the claims the grader rejects, the share F accepts
    (calls supported); and of the units the grader calls no claim, the share F accepts.

    scored: what `score` returns.
    Returns {"estimate": {"value", "lo", "hi", "dropped"},
             "answers": {"compared": graded answers F judged, "no_f_verdict": graded answers without one},
             "by_arm": {arm: {"claims", "judges_supported", "grader_supported", "judges_share", "grader_share",
                              "difference",
                              "grader_supported_units": {"n", "f_rejects", "f_rejects_share", "f_not_a_claim",
                                                         "f_not_a_claim_share"},
                              "grader_rejected_claims": {"n", "f_accepts", "f_accepts_share"},
                              "grader_not_a_claim": {"n", "f_accepts", "f_accepts_share"}}}}.
    """
    by_q = _by_question(scored)
    counts = np.zeros((len(by_q), len(ARMS), 3), dtype=np.int64)  # claims both call claims; F supports; grader does
    # per arm: grader-supported units, F rejects, F no claim; grader-rejected claims, F accepts; grader no claim, F
    # accepts
    side = {arm: [0] * 7 for arm in ARMS}
    compared = without = 0
    for i, (_, answers) in enumerate(by_q):
        for j, arm in enumerate(ARMS):
            s = answers[arm]
            if s.kind != GRADED:
                continue
            if s.f != "verdict":
                without += 1
                continue
            compared += 1
            for u in s.units:
                if u.grader.claim and u.judges.claim:
                    counts[i, j] += (1, int(u.judges.supported), int(u.grader.supported))
                if u.grader.supported:
                    side[arm][0] += 1
                    side[arm][1] += int(not u.judges.supported)
                    side[arm][2] += int(not u.judges.claim)
                elif u.grader.claim:
                    side[arm][3] += 1
                    side[arm][4] += int(u.judges.supported)
                else:
                    side[arm][5] += 1
                    side[arm][6] += int(u.judges.supported)
    h, b = ARMS.index(HHR), ARMS.index(BASE)

    def estimate(t: np.ndarray) -> np.ndarray:
        n = t[..., 0].astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            gap = (t[..., 1] - t[..., 2]) / n  # F's supported share minus the grader's, per arm
        return gap[..., h] - gap[..., b]

    total = counts.sum(axis=0)
    point = estimate(total)
    boot = estimate(counts[bootstrap_indices(len(by_q), RESAMPLES, SEED)].sum(axis=1))
    defined = boot[~np.isnan(boot)]
    lo, hi = _percentiles(defined, CONFIDENCE) if defined.size else (None, None)
    by_arm = {}
    for j, arm in enumerate(ARMS):
        n, f_sup, g_sup = (int(x) for x in total[j])
        gs, rejects, no_claim, gr, accepts, gn, accepts_no_claim = side[arm]
        by_arm[arm] = {
            "claims": n, "judges_supported": f_sup, "grader_supported": g_sup,
            "judges_share": _share(f_sup, n), "grader_share": _share(g_sup, n),
            "difference": _share(f_sup - g_sup, n),
            "grader_supported_units": {"n": gs, "f_rejects": rejects, "f_rejects_share": _share(rejects, gs),
                                       "f_not_a_claim": no_claim, "f_not_a_claim_share": _share(no_claim, gs)},
            "grader_rejected_claims": {"n": gr, "f_accepts": accepts, "f_accepts_share": _share(accepts, gr)},
            "grader_not_a_claim": {"n": gn, "f_accepts": accepts_no_claim,
                                   "f_accepts_share": _share(accepts_no_claim, gn)},
        }
    return {"estimate": {"value": None if np.isnan(point) else float(point), "lo": lo, "hi": hi,
                         "dropped": int(boot.size - defined.size)},
            "answers": {"compared": compared, "no_f_verdict": without}, "by_arm": by_arm}


# ---------------------------------------------------------------------------------------------------- the rest


def blinding(scored: Sequence[Scored]) -> dict:
    """Bang's blinding index per arm from the sitting-1 guesses on the graded answers ("which pipeline do you think
    produced this?", PLAN.md:753, 784), with question-bootstrap intervals (agreement.blinding, seed 20261120).

    scored: what `score` returns.
    Returns agreement.blinding's {arm: {"n", "right", "wrong", "dont_know", "index": {"value", "lo", "hi",
    "dropped"}}} in sheet.ARMS order: "n" counts the arm's graded answers, "right" the guesses naming the arm,
    "wrong" those naming the other arm and "dont_know" the "cant-tell" guesses; "dropped" counts the resamples
    holding none of the arm's graded answers.
    """
    by_q = _by_question(scored)
    groups = [[(arm, answers[arm].guess) for arm in ARMS if answers[arm].kind == GRADED] for _, answers in by_q]
    return agreement.blinding(groups, ARMS, CANT_TELL)


def load_grades(path: Path = GRADES) -> dict:
    """human/grades.json as grades.load reads it, refused whole unless it is in its format: the `grades` that
    `score`, `rejected_keys`, `practice_agreement` and `summary` take.

    path: the file, grades.GRADES (human/grades.json) unless a test passes another.
    """
    return load(path)


def rejected_keys(grades: Mapping) -> list[str]:
    """The graded questions whose key the grader rejected ("is this key right?" answered no, PLAN.md:762, 785-786),
    in human/grades.json's question order: what the robustness table re-scores link 1 without.

    grades: human/grades.json as grades.load reads it: its "questions" and "keys" ({question: {"right": bool}}).
    """
    return [q for q in grades["questions"] if grades["keys"][q]["right"] is False]


def _time(grades: Mapping) -> dict:
    """Each sitting's minutes over the answers it showed: the practice re-grade and every drawn answer."""
    shown = len(grades["practice"]["1"]) + len(grades["answers"])
    return {n: {"minutes": float(grades["minutes"][n]), "answers": shown,
                "minutes_per_answer": float(grades["minutes"][n]) / shown} for n in ("1", "2")}


def _ids(labels: Mapping) -> list[str]:
    return sorted(labels, key=lambda x: (len(x), x))  # U2 before U10


def practice_agreement(dry_run: Mapping, grades: Mapping) -> dict:
    """The grader against themselves on the practice answers (PLAN.md:764-765, 787): the dry run's first grades
    against each golden sitting's re-grade, made without seeing them. Four answers can't carry a κ, so each label
    is raw agreement with its counts (agreement.raw_counts).

    dry_run: human/dry-run.json as grades.load_dry_run reads it ("practice" rows and "labels" by custom_id).
    grades: human/grades.json as grades.load reads it ("practice": {"1": {custom_id: {"support"}}, "2":
        {custom_id: {"correctness"}}}).
    Returns {"answers": n, "1": {"claim", "support", "guess"}, "2": {"nuggets", "contradiction", "abstention",
    "resolves"}}, each {"n", "agree", "raw"}: sitting 1 per unit (claim or not; the support level) and per answer
    (the guess); sitting 2 per nugget and per answer.
    """
    cids = [row["custom_id"] for row in dry_run["practice"]]
    first, again = dry_run["labels"], grades["practice"]
    if sorted(cids) != sorted(again["1"]) or sorted(cids) != sorted(again["2"]) or sorted(cids) != sorted(first):
        raise HandGradedError("the golden sittings re-graded other practice answers than human/dry-run.json lists: "
                              "the grades and the dry run must come from the same practice answers")
    pairs: dict[str, tuple[list, list]] = {k: ([], []) for k in (
        "claim", "support", "guess", "nuggets", "contradiction", "abstention", "resolves")}

    def add(name: str, x: object, y: object) -> None:
        pairs[name][0].append(x)
        pairs[name][1].append(y)

    for cid in cids:
        s0, s1 = first[cid]["support"], again["1"][cid]["support"]
        c0, c2 = first[cid]["correctness"], again["2"][cid]["correctness"]
        if _ids(s0["units"]) != _ids(s1["units"]) or _ids(c0["nuggets"]) != _ids(c2["nuggets"]):
            raise HandGradedError(f"{cid}: the re-grade labels other units or nuggets than the dry run did: they "
                                  "weren't made on the same answer")
        for uid in _ids(s0["units"]):
            add("claim", s0["units"][uid]["claim"], s1["units"][uid]["claim"])
            add("support", s0["units"][uid]["support"], s1["units"][uid]["support"])
        add("guess", s0["guess"], s1["guess"])
        for nid in _ids(c0["nuggets"]):
            add("nuggets", c0["nuggets"][nid], c2["nuggets"][nid])
        for field in ("contradiction", "abstention", "resolves"):
            add(field, c0[field], c2[field])
    raw = {name: agreement.raw_counts(a, b) for name, (a, b) in pairs.items()}
    return {"answers": len(cids), "1": {k: raw[k] for k in ("claim", "support", "guess")},
            "2": {k: raw[k] for k in ("nuggets", "contradiction", "abstention", "resolves")}}


def disagreement(scored: Sequence[Scored]) -> float | None:
    """The judges' SC disagreement with the grader in part 3's comparison (quotes off, the graded answers): the
    share of graded answers whose SC differs; None with no graded answer.

    scored: what `score` returns.
    """
    judge_sc, human_sc = _part3(_by_question(scored))
    return sum(1 for j, h in zip(judge_sc, human_sc) if j != h) / len(judge_sc) if judge_sc else None


def power_row(rate: float | None, grid: Sequence[Mapping], m1: float, runs: int) -> dict | None:
    """The power rows the judges' SC disagreement with the grader implies (PLAN.md:640-641): the grid's judge error
    e nearest the rate (a tie goes to the larger e, the lower power), at the m1 already chosen and link 1's judged
    runs, for both gammas. Read from the grid, never re-simulated.

    rate: `disagreement(scored)`; None gives None.
    grid: analysis/power-grid.json's "link1" rows, each {"m1", "e", "gamma", "R", "delta", "resolvable", "power"}:
        the grid frozen at freeze point 1 that the README's power range is read from (PLAN.md:1268-1270, 1333-1334).
        pilot/REPORT.json's rule-4 rows can't stand in for it: they hold e 0.03 and 0.10 only, and a disagreement
        of 0.125 or more reads e 0.15.
    m1: the grid m1 chosen from the pilot (pilot/REPORT.json's rule4_power.m1_grid).
    runs: link 1's judged runs (evaluate4.confirmatory's chain[0]["judged_runs"]), 1 or 2.
    Returns {"disagreement": rate, "e": e, "m1": m1, "runs": runs,
             "rows": [{"gamma", "delta", "resolvable", "power"}, in gamma order]}.
    """
    if rate is None:
        return None
    if not 0 <= rate <= 1:
        raise HandGradedError(f"the disagreement {rate!r} isn't a share")
    if runs not in (1, 2):
        raise HandGradedError(f"link 1 is judged on 1 or 2 runs, not {runs!r}")
    errors = sorted({float(r["e"]) for r in grid})
    if not errors:
        raise HandGradedError("the power grid has no rows: pass analysis/power-grid.json's \"link1\" rows")
    e = min(errors, key=lambda x: (round(abs(x - rate), 12), -x))
    rows = sorted((r for r in grid if r["m1"] == m1 and r["e"] == e and r["R"] == runs),
                  key=lambda r: float(r["gamma"]))
    if [float(r["gamma"]) for r in rows] != list(GAMMAS):
        raise HandGradedError(f"the power grid has no single row per gamma {GAMMAS} at m1 {m1}, e {e} and {runs} "
                              "run(s): pass analysis/power-grid.json's \"link1\" rows and the m1 rule 4 chose")
    return {"disagreement": rate, "e": e, "m1": m1, "runs": runs,
            "rows": [{"gamma": float(r["gamma"]), "delta": float(r["delta"]), "resolvable": float(r["resolvable"]),
                      "power": float(r["power"])} for r in rows]}


def _counts(by_q: Sequence[tuple[str, Mapping[str, Scored]]]) -> tuple[dict, dict]:
    """Per arm: the answers by kind with the statuses of those with nothing to grade; and the unjudged
    judgments among the graded answers, which score 0 (PLAN.md:401-404)."""
    answers, unjudged = {}, {}
    for arm in ARMS:
        mine = [by_arm[arm] for _, by_arm in by_q]
        statuses: dict[str, int] = {}
        for s in mine:
            if s.kind == STATUS:
                statuses[s.status] = statuses.get(s.status, 0) + 1
        answers[arm] = {"graded": sum(s.kind == GRADED for s in mine),
                        "status_only": sum(s.kind == STATUS for s in mine),
                        "abstained": sum(s.kind == ABSTAINED for s in mine),
                        "statuses": {k: statuses[k] for k in sorted(statuses)}}
        unjudged[arm] = {"F": sum(s.f == "unjudged" for s in mine), "C": sum(s.c == "unjudged" for s in mine),
                         "answers": sum("unjudged" in (s.f, s.c) for s in mine)}
    unjudged["total"] = {k: sum(unjudged[arm][k] for arm in ARMS) for k in ("F", "C", "answers")}
    return answers, unjudged


def summary(scored: Sequence[Scored], grades: Mapping, dry_run: Mapping, *, power_grid: Sequence[Mapping],
            m1: float, judged_runs: int) -> dict:
    """summary.json's "hand_graded": everything PLAN.md:779-787 reports, from the answers `score` scored.

    scored: what `score` returns for `grades`.
    grades: human/grades.json as grades.load reads it; dry_run: human/dry-run.json as grades.load_dry_run reads it.
    power_grid, m1, judged_runs: as `power_row` takes them.
    Returns {"questions": n graded, "answers": {arm: {"graded", "status_only", "abstained", "statuses"}},
             "unjudged": {arm | "total": {"F", "C", "answers"}}, "agreement": `agreements`,
             "link1": `link1_differences`, "claim_level": `claim_level`, "blinding": `blinding`,
             "keys": {"questions", "rejected", "share"}, "time": {"1" | "2": {"minutes", "answers",
             "minutes_per_answer"}}, "practice": `practice_agreement`, "power_row": `power_row`}.
    """
    by_q = _by_question(scored)
    if [q for q, _ in by_q] != list(grades["questions"]):
        raise HandGradedError("the scored answers aren't human/grades.json's questions in its order: pass what "
                              "`score` returns for these grades")
    answers, unjudged = _counts(by_q)
    rejected = rejected_keys(grades)
    return {
        "questions": len(by_q),
        "answers": answers,
        "unjudged": unjudged,
        "agreement": agreements(scored),
        "link1": link1_differences(scored),
        "claim_level": claim_level(scored),
        "blinding": blinding(scored),
        "keys": {"questions": len(by_q), "rejected": rejected, "share": len(rejected) / len(by_q)},
        "time": _time(grades),
        "practice": practice_agreement(dry_run, grades),
        "power_row": power_row(disagreement(scored), power_grid, m1, judged_runs),
    }
