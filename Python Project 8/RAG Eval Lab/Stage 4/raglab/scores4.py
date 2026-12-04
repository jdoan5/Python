"""Each golden answer's scores, and the chain arms' ArmScores for evaluate4.confirmatory (PLAN.md, "How an answer is
scored", "When a judge fails" and "The confirmatory tests").

Everything here takes plain data and returns plain data: each answer's status and parsed reply (units.Answer), the
judges' verdicts (verdicts.Judgment, keyed (judge, answered, item, planted, sample) as verdicts.groups keys them),
the latest scope decision's judged items, the judgment keys refused for budget, and the questions whose key the
reference check rebuilt. Nothing here reads a store, a file or the corpus. Every score is judge.outcome's, the code
that also scores the grader's labels (PLAN.md:767-768).

**Each answer, each judge.** Every status but ok scores 0 (PLAN.md:255-263). An "error" line, whose API errors
outlived its one resubmission, has no record: it scores 0 like an empty reply. A judge's verdict on an answer is in
one of five states:
- "verdict": it validated, and it scores;
- "unjudged": the judge failed twice; what it decides scores 0, and the answer is counted (PLAN.md:401-404);
- "budget-refused": its item was judged, but the judgment was refused for budget. It is never scored as unjudged
  (PLAN.md:1114-1116): what it decides is left out;
- "not-judged": its item was skipped by the scope rule or is never judged (hhr's run 3, the xhigh and max arms;
  PLAN.md:213, 226), or the answer is a masked one outside the 40 drawn (PLAN.md:217, 850-852);
- "not-needed": code scores the answer without that judge. That is a status other than ok or a code-flagged
  abstention (no judge is asked: judging.needs_judging), F on a reply with no unit (nothing to judge), and F on the
  closed-book control, which C alone judges (PLAN.md:216, 375-376).
SC and the penalized score need both judges, correct needs C and the claim support rate F (PLAN.md:401-403). In an
answer's row each is None when a judge it needs is not-judged or budget-refused. A closed-book answer's SC is 0
wherever it is scored, as SC needs a claim F found supported, and its penalized score is always None: F never sees
it, so whether it made an uncited claim, which scores -1 (PLAN.md:548), is unknown.

**The chain's arms** (PLAN.md:540-557). One row per question, in the order given (the 98 fingerprinted questions in
v3 order, PLAN.md:1297-1300), and one column per judged run in generation-sample order: run 1 (sample 0) always,
run 2 (sample 1) in both link-1 arms only when it was judged whole, and heading+bm25's single run only when link 2
was judged and none of its judgments was refused for budget. A core judgment refused for budget has no rule in the
plan (its core is always judged, PLAN.md:1104-1108), so scoring stops there and the developer decides. No score is
ever NaN except the claim support rate, which is NaN where the answer made no claim or F didn't judge it.

**The reference check** (PLAN.md:451-464) is "not needed" when no key was rebuilt, "run" when its item was judged
and none of the re-judges link 1's scored runs need was refused for budget ("if the item doesn't fit the budget,
the README says the check was not run"), and "not run" otherwise. When it ran, `sc_rekeyed` scores each rebuilt
question's link-1 answers with F's verdict and C's re-judge against the rebuilt key, and equals `sc` on every other
question.

**The re-scored variants** feed the robustness rows that change how an answer is scored (PLAN.md:593-598): code
units left out, uncited units set aside (in both, a unit set aside is treated as no claim, so an answer left with
no claim scores SC 0, as judge.SupportVerdict.all_supported needs a claim), and correctness also requiring C's
"resolves = yes".
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Collection, Iterable, Mapping, Sequence

import numpy as np

from raglab import params
from raglab.evaluate4 import ArmScores, citation_failure_stop
from raglab.grades import quotes_off
from raglab.judge import JUDGES, CorrectnessVerdict, Outcome, SupportVerdict, outcome
from raglab.judging import needs_judging
from raglab.scope import CORE
from raglab.units import Answer
from raglab.verdicts import Judgment

STATUSES = ("ok", "refused", "truncated", "empty", "error")  # PLAN.md:255-260
STATES = ("verdict", "unjudged", "budget-refused", "not-judged", "not-needed")
SCORED_STATES = ("verdict", "unjudged", "not-needed")  # the states an answer is scored in
JUDGMENT_STATES = ("verdict", "send", "wait", "unjudged")  # verdicts.Judgment.state

BASE, HHR = params.CHAIN[0][0], params.CHAIN[0][1]
BM25 = params.CHAIN[1][0]
LINK1 = (BASE, HHR)
RUN2, CLOSED_BOOK, REFERENCE_CHECK, LINK2, MASKED = "link1-run2", "closed-book", "reference-check", "link2", "masked"
if not {RUN2, CLOSED_BOOK, REFERENCE_CHECK, LINK2, MASKED} <= set(params.PRIORITY):
    raise ImportError("the scope items scoring reads must be params.PRIORITY's")
ITEMS = (CORE, *params.PRIORITY)

# The item whose verdicts score each judged (condition, generation sample): PLAN.md:211-226 and its priority list
# (PLAN.md:1534-1536). Every other answer (hhr's run 3, the xhigh and max arms) is scored by code only.
_ITEM_OF = {(HHR, 0): CORE, (BASE, 0): CORE, (HHR, 1): RUN2, (BASE, 1): RUN2, (BM25, 0): LINK2,
            ("closed-med", 0): CLOSED_BOOK, ("masked-4.8k-med", 0): MASKED,
            **{(c, 0): c for c in params.PRIORITY if c in params.CONDITIONS}}
_C_ONLY = (CLOSED_BOOK, REFERENCE_CHECK)  # PLAN.md:216, 375-376, 456

CODE_UNITS_OUT = "code units left out"
UNCITED_ASIDE = "uncited units set aside"
RESOLVES_YES = "correctness also requiring resolves = yes"
VARIANTS = (CODE_UNITS_OUT, UNCITED_ASIDE, RESOLVES_YES)  # PLAN.md:594-597, in the table's order

_FIX_JUDGING = ("score only the sealed judging store, with the judge list it was sealed from and the scope record "
                "it was judged under")


# ---------------------------------------------------------------------------------------------------- answers


@dataclass(frozen=True)
class Generated:
    """One golden answer as scoring reads it. A record is checked when it is made."""

    custom_id: str
    condition: str          # one of params.CONDITIONS
    question: str
    sample: int             # the generation sample: hhr's runs 1-3 are samples 0-2 (PLAN.md:244)
    status: str             # one of STATUSES
    answer: Answer | None   # the parsed reply; None exactly when the status is "error" (no record exists)

    def __post_init__(self) -> None:
        where = self.custom_id
        if not (isinstance(self.custom_id, str) and self.custom_id and isinstance(self.question, str)
                and self.question):
            raise ValueError(f"{where!r}: an answer needs its custom_id and its question")
        if self.condition not in params.CONDITIONS:
            raise ValueError(f"{where}: {self.condition!r} isn't a Stage 4 condition")
        runs = params.RUNS.get(self.condition, 1)
        if type(self.sample) is not int or not 0 <= self.sample < runs:
            raise ValueError(f"{where}: {self.condition} has samples 0 to {runs - 1}, not {self.sample!r}")
        if self.status not in STATUSES:
            raise ValueError(f"{where}: status {self.status!r} isn't one of {STATUSES}")
        if self.answer is not None and not isinstance(self.answer, Answer):
            raise ValueError(f"{where}: the reply must be a units.Answer")
        if (self.answer is None) != (self.status == "error"):
            raise ValueError(f"{where}: an \"error\" line has no record, and every other line has one "
                             f"(status {self.status!r}, reply {'missing' if self.answer is None else 'present'})")
        if self.answer is not None and self.answer.status != self.status:
            raise ValueError(f"{where}: status {self.status!r}, but the reply parses as {self.answer.status!r}")

    @property
    def reply(self) -> Answer:
        """The parsed reply, or for an "error" line the empty stand-in judge.outcome scores 0."""
        return self.answer if self.answer is not None else Answer("", "error", None, (), 0, 0, False)


def generated(lines: Mapping[str, object], statuses: Mapping[str, str],
              parsed: Mapping[str, Answer]) -> dict[str, Generated]:
    """Every golden answer as scoring reads it, keyed by custom_id, from what the sealed generation store gives.

    lines: custom_id -> that request's plan line, for every line of plan/requests.jsonl (the golden world's built
      lines): anything with `condition`, `question` and `sample` attributes, as plan4.PlanLine has, and a
      `custom_id` equal to its key if it has one.
    statuses: custom_id -> status, for exactly the same custom_ids: "error" for a line with no record (its API
      errors outlived the one resubmission), otherwise its parsed reply's status.
    parsed: custom_id -> units.Answer, for every line with a record and no other (judgeplan.Stored.answer).
    Refuses any other shape, a field Generated refuses, and two lines for one (condition, question, sample).
    """
    if set(statuses) != set(lines):
        raise ValueError(f"statuses and lines name different answers: {_few(set(statuses) ^ set(lines))}")
    extra = set(parsed) - set(lines)
    if extra:
        raise ValueError(f"replies for answers no plan line lists: {_few(extra)}")
    out = {}
    for cid in sorted(lines):
        line = lines[cid]
        if getattr(line, "custom_id", cid) != cid:
            raise ValueError(f"{cid}: its plan line is {line.custom_id}'s")
        out[cid] = Generated(cid, line.condition, line.question, line.sample, statuses[cid], parsed.get(cid))
    _check_answers(out)
    return out


def _few(ids: Iterable[str]) -> str:
    ids = sorted(map(str, ids))
    return ", ".join(ids[:5]) + (f" and {len(ids) - 5} more" if len(ids) > 5 else "")


def _check_answers(answers: Mapping[str, Generated]) -> None:
    cells: dict[tuple[str, str, int], str] = {}
    for cid in sorted(answers):
        g = answers[cid]
        if not isinstance(g, Generated) or g.custom_id != cid:
            raise ValueError(f"{cid}: answers must map each custom_id to its own Generated record")
        cell = (g.condition, g.question, g.sample)
        if cell in cells:
            raise ValueError(f"{cells[cell]} and {cid} are both {g.condition}'s sample {g.sample} for {g.question}")
        cells[cell] = cid


def item_of(condition: str, sample: int) -> str | None:
    """The scope item whose verdicts score an answer of `condition` at generation sample `sample`: "core" for
    link 1's run 1 in both arms, "link1-run2" for their run 2, an exploratory arm's own name for that arm, and so
    on (PLAN.md:211-226). None for an answer only code scores: hhr's run 3, and the xhigh and max arms."""
    if condition not in params.CONDITIONS:
        raise ValueError(f"{condition!r} isn't a Stage 4 condition")
    return _ITEM_OF.get((condition, sample))


def citation_counts(answers: Mapping[str, Generated]) -> dict[str, tuple[int, int]]:
    """Per arm (condition, in params.CONDITIONS order, arms with no answer left out), its answers' (failed, total)
    citations: what evaluate4.citation_failure_stop reads (PLAN.md:290-293). An "error" line counts none.

    answers: custom_id -> Generated, every golden answer (`generated`'s output).
    """
    _check_answers(answers)
    out = {}
    for condition in params.CONDITIONS:
        mine = [answers[cid].reply for cid in sorted(answers) if answers[cid].condition == condition]
        if mine:
            out[condition] = (sum(a.citations_failed for a in mine), sum(a.citations_total for a in mine))
    return out


# ---------------------------------------------------------------------------------------------------- judging


@dataclass(frozen=True)
class JudgingState:
    """What golden judging left, as scoring reads it: build one with `judging_state`, which checks it."""

    judgments: Mapping[tuple, Judgment]
    judged: tuple[str, ...]
    refused: frozenset[tuple]


def _key(raw: object) -> tuple:
    key = tuple(raw) if isinstance(raw, (tuple, list)) else None
    if (key is None or len(key) != 5 or key[0] not in JUDGES or not isinstance(key[1], str) or key[2] not in ITEMS
            or not (key[3] is None or isinstance(key[3], str)) or type(key[4]) is not int):
        raise ValueError(f"{raw!r} isn't a judgment key (judge, answered custom_id, item, planted, sample)")
    return key


def judging_state(judgments: Mapping[tuple, Judgment], judged: Sequence[str],
                  refused: Iterable[Sequence]) -> JudgingState:
    """Scoring's view of the sealed judging store and the scope record, checked.

    judgments: every judgment of the golden judge list, (judge, answered custom_id, item, planted, sample) ->
      verdicts.Judgment, as verdicts.groups and verdicts.resolve give them; the sample is the primary's judge
      sample (0, or 2 for self-agreement). A judgment with state "verdict" carries judge.check_support's
      SupportVerdict (F) or judge.check_correctness's CorrectnessVerdict (C).
    judged: the judged items of plan/scope.json's last entry (its `decision["judged"]`); the core is always one.
    refused: the judgment keys refused for budget (the judging SEALED.json's "budget_refused" list, or
      judgeplan.budget_refused), each a 5-tuple or a 5-element JSON list. Each is a judgment whose item was judged
      and which is still waiting to be sent.
    Refuses an unknown item, a judged list without the core or with an item twice, a malformed key, a judgment whose
    fields differ from its key, and a budget-refused key that isn't such a judgment.
    """
    judged = tuple(judged)
    if any(not isinstance(i, str) or i not in ITEMS for i in judged) or len(set(judged)) != len(judged):
        raise ValueError(f"judged must name distinct scope items, each one of {ITEMS}: {list(judged)}")
    if CORE not in judged:
        raise ValueError("the scope decision doesn't judge the core, which is always judged (PLAN.md:1104-1108): "
                         "pass the judged items of plan/scope.json's last entry")
    checked: dict[tuple, Judgment] = {}
    for raw, j in judgments.items():
        key = _key(raw)
        if not isinstance(j, Judgment) or (j.judge, j.answered, j.item, j.planted) != key[:4]:
            raise ValueError(f"{key}: not that key's verdicts.Judgment")
        if j.state not in JUDGMENT_STATES:
            raise ValueError(f"{key}: unknown judgment state {j.state!r}")
        checked[key] = j
    keys = frozenset(_key(raw) for raw in refused)
    for key in sorted(keys, key=repr):
        if key[2] not in judged:
            raise ValueError(f"{key}: refused for budget in {key[2]}, which wasn't judged; only a judged item's "
                             "judgments can be refused for budget")
        j = checked.get(key)
        if j is None or j.state not in ("send", "wait"):
            raise ValueError(f"{key}: refused for budget, but it is "
                             f"{'no judgment of the list' if j is None else 'in state ' + repr(j.state)}; "
                             + _FIX_JUDGING)
    return JudgingState(checked, judged, keys)


def judged_runs(state: JudgingState) -> int:
    """How many runs both link-1 arms average (PLAN.md:550-552, 1114-1116): 2 when run 2 was judged whole (its
    item judged and none of its F or C judgments, in either arm, refused for budget), otherwise 1, run 2's verdicts
    then being exploratory. state: `judging_state`'s output."""
    if RUN2 in state.judged and not any(key[2] == RUN2 for key in state.refused):
        return 2
    return 1


# ---------------------------------------------------------------------------------------------------- scoring


@dataclass(frozen=True)
class Scored:
    """One answer with its item, each judge's state, and the verdicts that score it."""

    generated: Generated
    item: str | None                        # item_of(condition, sample)
    f_state: str                            # one of STATES
    c_state: str
    support: SupportVerdict | None          # F's verdict when f_state is "verdict", else None
    correctness: CorrectnessVerdict | None  # C's verdict when c_state is "verdict", else None

    @property
    def scored(self) -> bool:
        """Whether SC is scored: neither judge is not-judged or budget-refused."""
        return self.f_state in SCORED_STATES and self.c_state in SCORED_STATES

    def outcome(self, variant: str | None = None, relaxed: bool = False) -> Outcome:
        """judge.outcome on this answer's verdicts; `variant` is one of VARIANTS, and `relaxed` counts a "supported"
        claim whose quotes all failed as supported (grades.quotes_off on F alone; PLAN.md:588-590)."""
        return _outcome(self.generated.reply, self.support, self.correctness, variant, relaxed)


def _set_aside(support: SupportVerdict, ids: Collection[str]) -> SupportVerdict:
    """F's verdict with the named units treated as no claim, as check_support marks a non-claim."""
    return replace(support, units=tuple(replace(u, claim=False, support="n/a") if u.id in ids else u
                                        for u in support.units))


def _outcome(answer: Answer, support: SupportVerdict | None, correctness: CorrectnessVerdict | None,
             variant: str | None, relaxed: bool) -> Outcome:
    if variant is not None and variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; one of {VARIANTS}")
    if support is not None:
        if relaxed:
            support = quotes_off(support, None)[0]
        if variant == CODE_UNITS_OUT:
            support = _set_aside(support, {u.id for u in answer.units if u.is_code})
        elif variant == UNCITED_ASIDE:
            support = _set_aside(support, {u.id for u in support.units if u.claim and u.support == "uncited"})
    o = outcome(answer, support, correctness)
    if variant == RESOLVES_YES and o.correct and correctness.resolves != "yes":
        # Not correct, so not SC; an SC answer had nothing unbacked, so its penalized score falls from +1 to 0.
        o = Outcome(0, 0, o.support_rate, 0 if o.sc else o.penalized, o.abstained)
    return o


def _judgment(state: JudgingState, judge: str, g: Generated, item: str | None) -> tuple[str, object | None]:
    """(the judge's state on this answer in this item, its verdict or None)."""
    answer = g.answer
    if answer is None or not needs_judging(answer):
        return "not-needed", None
    if judge == "F" and (not answer.units or item in _C_ONLY):
        return "not-needed", None
    if item is None:
        return "not-judged", None
    key = (judge, g.custom_id, item, None, 0)
    if key in state.refused:
        return "budget-refused", None
    j = state.judgments.get(key)
    if item not in state.judged:
        if j is not None and j.state in ("verdict", "unjudged"):
            raise ValueError(f"{key}: {j.state} in {item}, which the scope decision skipped; " + _FIX_JUDGING)
        return "not-judged", None
    if j is None:
        other = ("C" if judge == "F" else "F", g.custom_id, item, None, 0)
        if item == MASKED and other not in state.judgments:
            return "not-judged", None  # not one of the 40 drawn
        raise ValueError(f"{key}: {item} was judged and this answer needs {judge}, but the judge list has no such "
                         "judgment; " + _FIX_JUDGING)
    if j.state == "unjudged":
        return "unjudged", None
    if j.state != "verdict":
        raise ValueError(f"{key}: still {j.state!r} when judging was sealed, yet not refused for budget; "
                         + _FIX_JUDGING)
    if not isinstance(j.verdict, SupportVerdict if judge == "F" else CorrectnessVerdict):
        made_by = "check_support" if judge == "F" else "check_correctness"
        raise ValueError(f"{key}: a {judge} verdict is judge.{made_by}'s {made_by.replace('check_', '')} verdict")
    if judge == "F" and [u.id for u in j.verdict.units] != [u.id for u in answer.units]:
        raise ValueError(f"{key}: F's verdict names units {[u.id for u in j.verdict.units]}, but the answer has "
                         f"{[u.id for u in answer.units]}: it belongs to another answer")
    return "verdict", j.verdict


def score_answers(answers: Mapping[str, Generated], state: JudgingState) -> dict[str, Scored]:
    """Every answer's item, judge states and verdicts, keyed by custom_id (sorted).

    answers: custom_id -> Generated, every golden answer (`generated`'s output).
    state: `judging_state`'s output.
    Refuses an answer a judged item needs a verdict for whose judgment is missing from the list (a masked answer
    with neither judge's judgment wasn't drawn) or still waiting to be sent without being refused for budget, a
    verdict in an item the scope decision skipped, and a verdict of the wrong judge or for another answer's units.
    """
    _check_answers(answers)
    out = {}
    for cid in sorted(answers):
        g = answers[cid]
        item = item_of(g.condition, g.sample)
        f_state, f = _judgment(state, "F", g, item)
        c_state, c = _judgment(state, "C", g, item)
        out[cid] = Scored(g, item, f_state, c_state, f, c)
    return out


def answer_row(s: Scored) -> dict:
    """One line of results/answers.jsonl, before the judge-free metrics are added: JSON-ready, raw floats.

    s: one answer of `score_answers`' output. Returns
    {"custom_id", "condition", "question", "sample", "status", "abstained" (the code flag, or C's "full" when C
    gave a verdict), "code_abstained" (the code flag alone), "units", "citations_total", "citations_failed",
    "f_state", "c_state", "sc", "correct", "support_rate", "penalized"}. sc and penalized are None unless both
    judges are in a scored state; correct is None unless C is, support_rate unless F is, and also None where the
    answer made no claim or abstained. penalized is also None for every closed-book answer, which F never sees.
    """
    g, reply = s.generated, s.generated.reply
    o = s.outcome()
    f_ok, c_ok = s.f_state in SCORED_STATES, s.c_state in SCORED_STATES
    return {"custom_id": g.custom_id, "condition": g.condition, "question": g.question, "sample": g.sample,
            "status": g.status, "abstained": bool(o.abstained), "code_abstained": bool(reply.abstained),
            "units": len(reply.units), "citations_total": reply.citations_total,
            "citations_failed": reply.citations_failed, "f_state": s.f_state, "c_state": s.c_state,
            "sc": o.sc if f_ok and c_ok else None, "correct": o.correct if c_ok else None,
            "support_rate": o.support_rate if f_ok else None,
            "penalized": o.penalized if f_ok and c_ok and s.item != CLOSED_BOOK else None}


def answer_rows(scored: Mapping[str, Scored]) -> list[dict]:
    """`answer_row` for every answer of `score_answers`' output, sorted by custom_id (results/answers.jsonl's
    order)."""
    for cid in sorted(scored):
        if not isinstance(scored[cid], Scored) or scored[cid].generated.custom_id != cid:
            raise ValueError(f"{cid}: scored must map each custom_id to its own Scored answer (score_answers)")
    return [answer_row(scored[cid]) for cid in sorted(scored)]


def state_counts(rows: Sequence[Mapping]) -> dict[str, dict]:
    """Per arm (condition, in params.CONDITIONS order), counts over `answer_rows`' rows: "answers"; "status" (each of
    STATUSES); "f_state" and "c_state" (each of STATES); "sc_unjudged", the answers SC is unjudged for, F or C
    unjudged (counted per arm, PLAN.md:401-404); "lost_citation", answers with a citation that failed its check
    (PLAN.md:290-291); "code_abstained"; and "abstained_by_c_only", where C said "full" without the code flag (where
    the two disagree is reported, PLAN.md:294-299)."""
    unknown = sorted({str(r["condition"]) for r in rows} - set(params.CONDITIONS))
    if unknown:
        raise ValueError(f"rows of unknown arms: {unknown}")
    out: dict[str, dict] = {}
    for condition in params.CONDITIONS:
        mine = [r for r in rows if r["condition"] == condition]
        if not mine:
            continue
        out[condition] = {
            "answers": len(mine),
            "status": {s: sum(r["status"] == s for r in mine) for s in STATUSES},
            "f_state": {s: sum(r["f_state"] == s for r in mine) for s in STATES},
            "c_state": {s: sum(r["c_state"] == s for r in mine) for s in STATES},
            "sc_unjudged": sum("unjudged" in (r["f_state"], r["c_state"]) for r in mine),
            "lost_citation": sum(r["citations_failed"] > 0 for r in mine),
            "code_abstained": sum(bool(r["code_abstained"]) for r in mine),
            "abstained_by_c_only": sum(bool(r["abstained"]) and not r["code_abstained"] for r in mine),
        }
    return out


# ---------------------------------------------------------------------------------------------------- the chain


@dataclass(frozen=True)
class ChainScores:
    """What evaluate4.confirmatory and the robustness table take."""

    arms: dict[str, ArmScores]                  # confirmatory's `arms`: both link-1 arms, and bm25 when judged
    reference_check: str                        # confirmatory's `reference_check`
    variants: dict[str, dict[str, ArmScores]]   # variant (one of VARIANTS) -> link-1 arm -> its re-scored ArmScores
    report: dict                                # JSON-ready; see chain_scores


def _question_ids(questions: Sequence) -> list[str]:
    ids = [getattr(q, "id", None) for q in questions]
    if not ids or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("questions must be a non-empty sequence of questions with distinct ids")
    return ids


def _finite(arm: str, ids: Sequence[str], name: str, x: np.ndarray) -> None:
    bad = np.argwhere(~np.isfinite(x))
    if bad.size:
        i, j = (int(v) for v in bad[0])
        raise ValueError(f"{arm}'s {name} has no finite score for {ids[i]} at sample {j} ({len(bad)} cells in all): "
                         "every question needs exactly one answer in each judged run")


def _arm(arm: str, ids: Sequence[str], cells: Sequence[Sequence[Scored | None]], variant: str | None = None,
         rekeyed: Mapping[str, int] | None = None) -> ArmScores:
    """One arm's ArmScores from its (question, run) cells; a missing cell is caught by the finite check."""
    shape = (len(ids), len(cells[0]))
    sc, correct, rate, penalized, relaxed = (np.full(shape, np.nan) for _ in range(5))
    rk = np.full(shape, np.nan)
    unjudged_f, unjudged_c, lost = (np.zeros(shape, dtype=bool) for _ in range(3))
    for i, row in enumerate(cells):
        for j, s in enumerate(row):
            if s is None:
                continue
            if not s.scored:
                raise ValueError(f"{arm}: {ids[i]} at sample {j} can't be scored (F {s.f_state}, C {s.c_state}): an "
                                 "arm's ArmScores hold judged answers only")
            o = s.outcome(variant)
            sc[i, j], correct[i, j], penalized[i, j] = o.sc, o.correct, o.penalized
            rate[i, j] = np.nan if o.support_rate is None else o.support_rate
            relaxed[i, j] = s.outcome(variant, relaxed=True).sc
            unjudged_f[i, j], unjudged_c[i, j] = s.f_state == "unjudged", s.c_state == "unjudged"
            lost[i, j] = s.generated.reply.citations_failed > 0
            if rekeyed is not None:
                rk[i, j] = rekeyed.get(s.generated.custom_id, o.sc)
    named = {"sc": sc, "correct": correct, "penalized": penalized, "sc_quote_relaxed": relaxed}
    if rekeyed is not None:
        named["sc_rekeyed"] = rk
    for name, x in named.items():
        _finite(arm, ids, name, x)
    return ArmScores(sc=sc, correct=correct, support_rate=rate, penalized=penalized, sc_quote_relaxed=relaxed,
                     unjudged_f=unjudged_f, unjudged_c=unjudged_c, lost_citation=lost,
                     sc_rekeyed=rk if rekeyed is not None else None)


def _reference_check(cells: Mapping[tuple[str, str, int], Scored], state: JudgingState, rebuilt: Sequence[str],
                     runs: int) -> tuple[str, dict[str, int], int]:
    """(state, rebuilt questions' link-1 answers -> SC with C's re-judge, how many re-judges were unjudged)."""
    if not rebuilt:
        return "not needed", {}, 0
    if REFERENCE_CHECK not in state.judged:
        return "not run", {}, 0
    out, unjudged = {}, 0
    for q in rebuilt:
        for arm in LINK1:
            for sample in range(runs):
                s = cells.get((arm, q, sample))
                if s is None:
                    raise ValueError(f"{arm} has no answer to {q} at sample {sample}, which the reference check "
                                     "re-judges")
                c_state, c = _judgment(state, "C", s.generated, REFERENCE_CHECK)
                if c_state == "budget-refused":
                    return "not run", {}, 0
                unjudged += c_state == "unjudged"
                out[s.generated.custom_id] = _outcome(s.generated.reply, s.support, c, None, False).sc
    return "run", out, unjudged


def chain_scores(questions: Sequence, answers: Mapping[str, Generated], state: JudgingState,
                 rebuilt: Collection[str]) -> ChainScores:
    """The chain arms' ArmScores, the reference check's state, the re-scored variants and a report.

    questions: the questions in v3 order, exactly as evaluate4.confirmatory takes them (objects with an `id`, and a
      `target` that confirmatory's per-page test reads): the arms' rows follow this order.
    answers: custom_id -> Generated, every golden answer (`generated`'s output).
    state: `judging_state`'s output.
    rebuilt: the questions whose key the reference check rebuilt (annotations4.rekeyed_keys(...)'s keys; empty when
      v3-rekeys.json is []).
    Returns ChainScores: `arms` and `reference_check` for evaluate4.confirmatory(questions, arms, reference_check);
    `variants` for the robustness table; `report`, JSON-ready: {"judged_runs": 1 or 2, "run2": "whole" |
    "exploratory" (a run-2 judgment was refused for budget) | "not judged", "link2": "judged" | "not judged" |
    "budget-refused" (bm25 is then left out of `arms`, and the developer is told), "reference_check": the state,
    "rebuilt": sorted question ids, "rekeyed_unjudged": how many re-judges of the reference check were unjudged}.
    Stops (raises) when more than 0.5% of an arm's citations failed their check (PLAN.md:292-293), and refuses a
    core judgment refused for budget (a planted one too), a chain arm's answer to a question not in `questions`, a
    question with no answer in a judged run, and anything `score_answers` refuses.
    """
    ids = _question_ids(questions)
    _check_answers(answers)
    core = sorted((key for key in state.refused if key[2] == CORE), key=repr)
    if core:
        raise ValueError(f"{core[0]}: a core judgment was refused for budget ({len(core)} in all). The core, swaps and "
                         "plants included, is always judged (PLAN.md:1104-1108) and the plan has no rule for this: "
                         "scoring stops, and the developer decides, as a logged deviation")
    stopped = citation_failure_stop(citation_counts(answers))
    if stopped:
        raise ValueError(f"more than {params.CITATION_FAILURE_STOP:.1%} of the citations in {', '.join(stopped)} "
                         "failed their check: a mapping bug, and the stage stops (PLAN.md:292-293)")
    rebuilt = sorted(set(rebuilt))
    unknown = [q for q in rebuilt if q not in ids]
    if unknown:
        raise ValueError(f"the reference check rebuilt keys of questions that aren't the questions scored: {unknown}")
    scored = score_answers(answers, state)
    cells: dict[tuple[str, str, int], Scored] = {}
    for s in scored.values():
        g = s.generated
        if g.condition in (BASE, HHR, BM25):
            if g.question not in ids:
                raise ValueError(f"{g.custom_id}: a {g.condition} answer to {g.question}, which isn't one of the "
                                 "questions scored (PLAN.md:1297-1300)")
            cells[(g.condition, g.question, g.sample)] = s
    runs = judged_runs(state)
    reference_check, rekeyed, rekeyed_unjudged = _reference_check(cells, state, rebuilt, runs)

    def grid(arm: str, columns: int) -> list[list[Scored | None]]:
        return [[cells.get((arm, q, sample)) for sample in range(columns)] for q in ids]

    arms = {arm: _arm(arm, ids, grid(arm, runs), rekeyed=rekeyed if reference_check == "run" else None)
            for arm in LINK1}
    if LINK2 not in state.judged:
        link2 = "not judged"
    elif any(key[2] == LINK2 for key in state.refused):
        link2 = "budget-refused"
    else:
        link2 = "judged"
        arms[BM25] = _arm(BM25, ids, grid(BM25, 1))
    variants = {v: {arm: _arm(arm, ids, grid(arm, runs), variant=v) for arm in LINK1} for v in VARIANTS}
    run2 = "not judged" if RUN2 not in state.judged else ("whole" if runs == 2 else "exploratory")
    report = {"judged_runs": runs, "run2": run2, "link2": link2, "reference_check": reference_check,
              "rebuilt": rebuilt, "rekeyed_unjudged": rekeyed_unjudged}
    return ChainScores(arms, reference_check, variants, report)
