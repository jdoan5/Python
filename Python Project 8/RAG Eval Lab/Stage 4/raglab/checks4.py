"""The checks on the judges, scored (PLAN.md, "The instrument check" parts 1-2 and "Checks on the judges").

Plain data in, JSON-ready dicts out:
- judgments: {(judge, answered custom_id, item, planted, primary sample): verdicts.Judgment}, every judgment of
  the golden judge list (verdicts.groups' keys), resolved: state "verdict" (an F verdict is a
  judge.SupportVerdict, a C verdict a judge.CorrectnessVerdict), "unjudged", or "send" for one never answered;
- refused: the judgment keys refused for budget (the judging SEALED.json's "budget_refused"; lists or tuples).
  A budget-refused judgment is left out and counted, never scored as unjudged (PLAN.md:1114-1116); an unjudged
  one counts as judged, and as wrong (PLAN.md:401-404), except where two verdicts are paired
  (shape_claim_change, self_agreement): there an incomplete pair is set aside and counted;
- judged_items: the scope items judged (plan/scope.json's last entry, decision["judged"]);
- stored: {custom_id: judgeplan.Stored} for the golden answers; candidates: the planted.Candidate list of
  plan/candidates.json; checks: annotations4.load_checks (None before golden/v3-checks.json exists); suff:
  annotations4.load_sufficiency; styles: {question id: style}.

What is scored:
- `gate_tallies`: the near-miss swaps caught per arm and the true-support plants kept per kind, the inputs of
  evaluate4.instrument_check and gate_passes (PLAN.md:663-673), on exactly the candidates planted.gate chooses
  after the core wave (PLAN.md:798-808). A swap is caught by the pilot's rule (pilot_report.swap_results): F
  calls the unit a claim and doesn't support it with a quote that holds, so a "supported" whose quotes all
  failed is caught, and counted on its own. A swap F relabels "not a claim" is never caught and is reported
  apart (PLAN.md:663-666). A plant is kept only when F supports it with a quote that holds. Entries the
  worksheet marked cross-unit (another excerpt of the answer states the claim; PLAN.md:823-826) count like any
  other and are also reported on their own. Each share carries a 95% Wilson interval (PLAN.md:826).
- `shape_claim_change`: the shape plants' claim-level estimate (PLAN.md:705-712, 833-839): over every claim F
  originally supported in the gated shape-plant answers, except each answer's gate unit, F's paired change
  (planted minus original, supported or not), with a 95% interval from a bootstrap clustered by answer
  (stats.cluster_bootstrap_ci, stats.SEED); the claims whose excerpts were actually re-cut are reported beside
  it, and beside both F's own re-judge flip rate: golden self-agreement's unit-level rates when that item was
  judged (the share of units whose support flips either way, and the share of first-time supported units the
  re-judge no longer supports, the like-for-like noise floor for a change that can only lose support),
  otherwise the pilot's SC re-judge flip rate.
- `self_agreement`: the hand-graded answers judged again by F and C at sample 2 (PLAN.md:840-842): agreement per
  unit (its support label, as the pilot's rule 3 compared them) and per nugget, and the SC flip rate.
- `no_answer_windows`: every SC = 1 on a window S calls "no", in any judged arm and the masked windows, listed;
  the lenient flag through evaluate4.lenient over the judged answers there that don't abstain, overall, by style
  and by arm (PLAN.md:845-849).
- `masked_check`: the judged masked answers (PLAN.md:850-852), by S's verdict on their window.
An answer's own judgments are those of the item that judges it (a primary); the self-agreement re-judges, the
reference check's re-keyed C and the planted lines are never an answer's own.
"""

from __future__ import annotations

from typing import Collection, Iterable, Mapping, Sequence

from raglab import params
from raglab.annotations4 import MASKED, S_VERDICTS, s_verdict
from raglab.evaluate4 import PLANT_GROUPS, SWAP_GROUPS, lenient
from raglab.judge import CorrectnessVerdict, SupportVerdict, UnitVerdict, outcome
from raglab.judgeplan import Stored, golden_needed
from raglab.planted import KINDS, SWAPS, Candidate, gate
from raglab.stats import RESAMPLES, SEED, cluster_bootstrap_ci, wilson_ci
from raglab.verdicts import Judgment

CORE = "core"                          # link 1's run 1 and the planted lines (PLAN.md:1104-1105)
SELF_AGREEMENT = "self-agreement"      # params.PRIORITY
REFERENCE_CHECK = "reference-check"    # params.PRIORITY: C again with a rebuilt key, never an answer's own
MASKED_ITEM = "masked"                 # params.PRIORITY
REJUDGE_SAMPLE = 2                     # the next sample unused by any retry (PLAN.md:247-249)
NOT_OWN = (SELF_AGREEMENT, REFERENCE_CHECK, "timing")
SETTLED = ("verdict", "unjudged")
COUNTS = ("judged", "relabelled", "failed_quote", "unjudged", "budget_refused")

Key = tuple  # (judge, answered, item, planted, sample)


# ---------------------------------------------------------------------------------------------------- judgments


def _refused(refused: Iterable) -> frozenset[Key]:
    out = set()
    for k in refused:
        k = tuple(k)
        if len(k) != 5 or k[0] not in ("F", "C") or not all(isinstance(x, str) for x in k[1:3]) or \
                not (k[3] is None or isinstance(k[3], str)) or isinstance(k[4], bool) or not isinstance(k[4], int):
            raise ValueError(f"{k!r} is not a judgment key (judge, answered, item, planted, sample)")
        out.add(k)
    return frozenset(out)


def _settled(judgments: Mapping[Key, Judgment], key: Key, refused: frozenset[Key]) -> Judgment | None:
    """The judgment, settled ("verdict" or "unjudged"), or None when it was refused for budget."""
    j = judgments.get(key)
    if j is None:
        raise ValueError(f"{key}: no such judgment in the judge list")
    if key in refused:
        if j.state in SETTLED:
            raise ValueError(f"{key}: listed as refused for budget, but it is {j.state}")
        return None
    if j.state not in SETTLED:
        raise ValueError(f"{key}: still {j.state!r} and not refused for budget; score the sealed judging store")
    if j.state == "verdict" and not isinstance(j.verdict, SupportVerdict if key[0] == "F" else CorrectnessVerdict):
        raise ValueError(f"{key}: a verdict of the wrong kind for judge {key[0]}")
    return j


def _unit(verdict: SupportVerdict, uid: str) -> UnitVerdict:
    for u in verdict.units:
        if u.id == uid:
            return u
    raise ValueError(f"F's verdict has no unit {uid}: it was made for another answer")


def _stored(stored: Mapping[str, Stored], cid: str) -> Stored:
    if cid not in stored:
        raise ValueError(f"{cid}: judged, but not one of the stored golden answers")
    return stored[cid]


def _own_items(judgments: Mapping[Key, Judgment]) -> dict[str, str]:
    """{answered: the item whose judgments are that answer's own}; an answer judged as its own in two items
    is refused."""
    out: dict[str, str] = {}
    for judge, answered, item, planted, _ in judgments:
        if planted is not None or item in NOT_OWN:
            continue
        if out.setdefault(answered, item) != item:
            raise ValueError(f"{answered}: judged as its own in both {out[answered]} and {item}")
    return out


def _own_pair(judgments: Mapping[Key, Judgment], cid: str, item: str, s: Stored, refused: frozenset[Key]
              ) -> tuple[str, SupportVerdict | None, CorrectnessVerdict | None]:
    """("verdict", F, C) or ("unjudged", F, C) for an answer's own judgments, or ("budget-refused", None, None)
    when either was refused for budget. An unjudged judge's verdict is None and the other judge's is kept, so
    judge.outcome scores the answer SC 0 and C alone still gives "correct". An answer with no units has no F
    request (judging.judge_requests): F is then None and SC is 0 (judge.outcome)."""
    f_key, c_key = ("F", cid, item, None, 0), ("C", cid, item, None, 0)
    c = _settled(judgments, c_key, refused)
    if f_key in judgments:
        settled = [_settled(judgments, f_key, refused), c]
    elif s.answer.units:
        raise ValueError(f"{cid}: no F judgment in {item}, but the answer has units")
    else:
        settled = [c]
    if any(j is None for j in settled):
        return "budget-refused", None, None
    state = "unjudged" if any(j.state == "unjudged" for j in settled) else "verdict"
    got = [j.verdict if j.state == "verdict" else None for j in settled]
    return state, got[0] if len(settled) == 2 else None, got[-1]


# ---------------------------------------------------------------------------------------------------- the gates


def originals_supported(judgments: Mapping[Key, Judgment]) -> dict[tuple[str, str], bool]:
    """{(answered, unit): whether core F supports that unit with a quote that holds}, from F's core verdicts on
    the planted candidates' originals (sample 0). An unjudged original supports nothing; one never answered is
    refused (the core is never refused for budget; PLAN.md:1104-1108).

    judgments: {(judge, answered, item, planted, sample): verdicts.Judgment}, the golden judge list resolved.
    """
    out = {}
    for key, j in judgments.items():
        judge, answered, item, planted, sample = key
        if judge != "F" or item != CORE or planted is not None or sample != 0:
            continue
        if j.state == "verdict":
            out.update({(answered, u.id): u.supported for u in j.verdict.units})
        elif j.state != "unjudged":
            raise ValueError(f"{key}: core F judgment still {j.state!r}: the gates need every original settled")
    return out


def gated(candidates: Sequence[Candidate], checks: Mapping | None, judgments: Mapping[Key, Judgment]
          ) -> list[Candidate]:
    """The planted candidates the golden gates judge: planted.gate over the worksheet's confirmations and core
    F's verdicts on the originals, at judgeplan.golden_needed()'s counts (PLAN.md:804-808).

    candidates: the planted.Candidate list of plan/candidates.json; checks: annotations4.load_checks's dict
    ({"provenance", "confirmed", "cross_unit", "passage_sha256", "quotes"}), or None before it exists; its
    "confirmed" and "cross_unit" ({"<answered>:<kind>:<unit>": bool}) must name exactly the candidates that need
    confirmation (every kind but plant-shape); judgments: as originals_supported takes them.
    """
    if checks is None:
        raise ValueError("golden/v3-checks.json doesn't exist yet: the gates read the worksheet's confirmations")
    names = [f"{c.answered}:{c.name}" for c in candidates]
    if len(set(names)) != len(names):
        raise ValueError("a candidate is listed twice")
    bad = sorted({c.kind for c in candidates} - set(KINDS))
    if bad:
        raise ValueError(f"unknown candidate kinds {bad}")
    expected = sorted(n for n, c in zip(names, candidates) if c.needs_confirmation)
    for field in ("confirmed", "cross_unit"):
        if not isinstance(checks.get(field), Mapping) or sorted(checks[field]) != expected:
            raise ValueError(f"the checks' {field} doesn't name exactly the candidates that need confirmation: "
                             "the worksheet and plan/candidates.json disagree")
    return gate(candidates, checks["confirmed"], originals_supported(judgments), golden_needed())


def _cell() -> dict:
    return {"right": 0, **dict.fromkeys(COUNTS, 0), "cross_right": 0, "cross_judged": 0}


def _add(total: dict, cell: Mapping) -> dict:
    return {k: total[k] + cell[k] for k in total}


def _report(cell: Mapping, word: str) -> dict:
    """A tally as reported: right ("caught" or "kept") of judged, its Wilson interval, and the counts apart."""
    right, judged = cell["right"], cell["judged"]
    share = lo = hi = None
    if judged:
        share, lo, hi = wilson_ci([1.0] * right + [0.0] * (judged - right))
    return {word: right, "judged": judged, "share": share, "lo": lo, "hi": hi,
            **{k: cell[k] for k in COUNTS if k != "judged"},
            "cross_unit": {word: cell["cross_right"], "judged": cell["cross_judged"]}}


def gate_tallies(candidates: Sequence[Candidate], checks: Mapping | None, judgments: Mapping[Key, Judgment],
                 refused: Iterable = ()) -> dict:
    """Parts 1 and 2 of the instrument check, tallied on the gated candidates' planted F judgments
    ((F, answered, "core", "<kind>:<unit>", 0)).

    candidates, checks and judgments: as gated takes them; refused: the judgment keys refused for budget
    (5-item lists or tuples, the judging SEALED.json's "budget_refused").

    Returns {"swaps_caught": {arm: (caught, judged)} for each evaluate4.SWAP_GROUPS arm,
             "plants_kept": {kind: (kept, judged)} for each evaluate4.PLANT_GROUPS kind,
             "swaps": {"by_arm": {arm: tally}, "by_kind": {kind: tally}, "by_arm_kind": {arm: {kind: tally}}},
             "plants": {"by_kind": {kind: tally}, "by_kind_arm": {kind: {arm: tally}}},
             "gated": {kind: {arm: n}}, "needed": {kind: {arm: n}}},
    a tally being {"caught"|"kept", "judged", "share", "lo", "hi", "relabelled", "failed_quote", "unjudged",
    "budget_refused", "cross_unit": {"caught"|"kept", "judged"}}. The first two feed evaluate4.instrument_check
    as they are; a group with nothing judged is (0, 0), which its gate reads as below the minimum.
    """
    refused_keys = _refused(refused)
    needed = golden_needed()
    cells = {cell: _cell() for cell in needed}
    for c in gated(candidates, checks, judgments):
        cell = cells[(c.kind, c.arm)]
        j = _settled(judgments, ("F", c.answered, CORE, c.name, 0), refused_keys)
        if j is None:
            cell["budget_refused"] += 1
            continue
        cell["judged"] += 1
        right = False
        if j.state == "unjudged":
            cell["unjudged"] += 1
        else:
            u = _unit(j.verdict, c.unit)
            cell["relabelled"] += not u.claim
            cell["failed_quote"] += u.claim and u.support == "supported" and not u.supported
            right = (u.claim and not u.supported) if c.kind in SWAPS else u.supported
        cell["right"] += right
        if c.needs_confirmation and checks["cross_unit"][f"{c.answered}:{c.name}"]:
            cell["cross_judged"] += 1
            cell["cross_right"] += right

    def total(pairs: Iterable[tuple[str, str]]) -> dict:
        out = _cell()
        for pair in pairs:
            out = _add(out, cells[pair])
        return out

    arms = {kind: [arm for k, arm in needed if k == kind] for kind in KINDS}
    swaps_by_arm = {arm: total((kind, arm) for kind in SWAPS if (kind, arm) in cells) for arm in SWAP_GROUPS}
    plants_by_kind = {kind: total((kind, arm) for arm in arms[kind]) for kind in PLANT_GROUPS}
    return {
        "swaps_caught": {arm: (t["right"], t["judged"]) for arm, t in swaps_by_arm.items()},
        "plants_kept": {kind: (t["right"], t["judged"]) for kind, t in plants_by_kind.items()},
        "swaps": {
            "by_arm": {arm: _report(t, "caught") for arm, t in swaps_by_arm.items()},
            "by_kind": {kind: _report(total((kind, arm) for arm in arms[kind]), "caught") for kind in SWAPS},
            "by_arm_kind": {arm: {kind: _report(cells[(kind, arm)], "caught") for kind in SWAPS}
                            for arm in SWAP_GROUPS},
        },
        "plants": {
            "by_kind": {kind: _report(t, "kept") for kind, t in plants_by_kind.items()},
            "by_kind_arm": {kind: {arm: _report(cells[(kind, arm)], "kept") for arm in arms[kind]}
                            for kind in PLANT_GROUPS},
        },
        "gated": {kind: {arm: cells[(kind, arm)]["judged"] + cells[(kind, arm)]["budget_refused"]
                         for arm in arms[kind]} for kind in KINDS},
        "needed": {kind: {arm: needed[(kind, arm)] for arm in arms[kind]} for kind in KINDS},
    }


# ---------------------------------------------------------------------------------------------------- shape plants


def _change(diffs: Sequence[int], clusters: Sequence[str]) -> dict:
    if not diffs:
        return {"claims": 0, "changed": 0, "delta": None, "lo": None, "hi": None}
    delta, lo, hi = cluster_bootstrap_ci([float(d) for d in diffs], list(clusters), RESAMPLES, SEED)
    return {"claims": len(diffs), "changed": sum(d != 0 for d in diffs), "delta": delta, "lo": lo, "hi": hi}


def shape_claim_change(candidates: Sequence[Candidate], checks: Mapping | None, judgments: Mapping[Key, Judgment],
                       refused: Iterable = (), *, self_agreement: Mapping | None = None,
                       pilot_sc_flip_rate: float | None = None) -> dict:
    """The shape plants' claim-level paired change in F's verdict (PLAN.md:705-712, 833-839).

    Over the gated plant-shape candidates: each claim core F supported with a quote that holds in the original
    answer, except the gate's unit, scored 1 if F still supports it in the planted judgment and 0 if not; the
    change is that minus 1. candidates, checks, judgments and refused: as gate_tallies takes them;
    self_agreement: this module's self_agreement() output (or None); pilot_sc_flip_rate: pilot/REPORT.json's
    rule4_power.rejudge_flip_rate.

    Returns {"answers": n, "claims": n, "changed": n, "delta", "lo", "hi",
             "recut": {"claims", "changed", "delta", "lo", "hi"} (the claims whose excerpts were re-cut),
             "excluded": {"unjudged": n, "budget_refused": n} (planted judgments left out, by answer),
             "beside": {"source": "self-agreement"|"pilot", "flip_rate": float|None, "lost_rate": float|None}};
    delta, lo and hi are None with no claim. "beside" holds self_agreement's unit flip_rate and lost_rate when
    it ran, otherwise the pilot's SC flip rate and no lost_rate.
    """
    refused_keys = _refused(refused)
    diffs, clusters, recut = [], [], []
    used, excluded = 0, {"unjudged": 0, "budget_refused": 0}
    for c in gated(candidates, checks, judgments):
        if c.kind != "plant-shape":
            continue
        original = _settled(judgments, ("F", c.answered, CORE, None, 0), refused_keys)
        if original is None or original.state != "verdict":
            raise ValueError(f"{c.answered}: the gate chose {c.name} on an original F didn't judge")
        j = _settled(judgments, ("F", c.answered, CORE, c.name, 0), refused_keys)
        if j is None:
            excluded["budget_refused"] += 1
            continue
        if j.state == "unjudged":
            excluded["unjudged"] += 1
            continue
        used += 1
        recut_units = {u for u, _ in c.others}
        for u in original.verdict.units:
            if u.id == c.unit or not u.supported:
                continue
            diffs.append(int(_unit(j.verdict, u.id).supported) - 1)
            clusters.append(c.answered)
            recut.append(u.id in recut_units)
    whole = _change(diffs, clusters)
    part = _change([d for d, r in zip(diffs, recut) if r], [a for a, r in zip(clusters, recut) if r])
    if self_agreement is not None and self_agreement.get("state") == "run":
        units = self_agreement["units"]
        beside = {"source": "self-agreement", "flip_rate": units["flip_rate"], "lost_rate": units["lost_rate"]}
    else:
        beside = {"source": "pilot", "flip_rate": pilot_sc_flip_rate, "lost_rate": None}
    return {"answers": used, **whole, "recut": part, "excluded": excluded, "beside": beside}


# ---------------------------------------------------------------------------------------------------- self-agreement


def self_agreement(graded: Sequence[str], stored: Mapping[str, Stored], judgments: Mapping[Key, Judgment],
                   judged_items: Collection[str], refused: Iterable = ()) -> dict:
    """F and C on the hand-graded answers (grades.graded_answers), core's sample 0 against the self-agreement
    re-judge at sample 2 (PLAN.md:840-842).

    graded: the hand-graded answers' custom_ids; stored: {custom_id: judgeplan.Stored} for the golden answers;
    judgments and refused: as gate_tallies takes them; judged_items: the scope items judged (plan/scope.json's
    last decision["judged"]).

    Returns {"state": "not run"} when the item wasn't judged; otherwise {"state": "run", "answers": n,
    "units": {"n", "agree", "agreement", "supported_flips", "flip_rate", "supported_first", "supported_lost",
    "lost_rate"}, "nuggets": {"n", "agree", "agreement"}, "sc": {"n", "flips", "flip_rate"},
    "excluded": {"F"|"C": {"unjudged", "budget_refused"}}}.
    A unit agrees when both verdicts give it the same support label (judge.SUPPORT_LEVELS, "n/a" for a
    non-claim); "supported_flips" counts units supported with a holding quote in one verdict and not the other
    (flip_rate is that over all units); "supported_lost" counts units supported so at sample 0 and not at
    sample 2 (lost_rate is that over "supported_first", the units supported at sample 0).
    An answer whose pair of verdicts from one judge isn't complete is left out of that judge's counts (and of
    SC), counted under "excluded". An answer with no units has no F request in either item
    (judging.judge_requests): it adds no unit, and with C's pair it scores SC 0 at both samples (judge.outcome),
    no flip. Rates are None with nothing compared.
    """
    if SELF_AGREEMENT not in judged_items:
        return {"state": "not run"}
    if len(set(graded)) != len(graded):
        raise ValueError("an answer is listed twice among the graded answers")
    refused_keys = _refused(refused)
    units = {"n": 0, "agree": 0, "supported_flips": 0, "supported_first": 0, "supported_lost": 0}
    nuggets = {"n": 0, "agree": 0}
    sc = {"n": 0, "flips": 0}
    excluded = {judge: {"unjudged": 0, "budget_refused": 0} for judge in ("F", "C")}
    for cid in sorted(graded):
        answer = _stored(stored, cid).answer
        pairs = {}
        for judge in ("F", "C"):
            keys = ((judge, cid, CORE, None, 0), (judge, cid, SELF_AGREEMENT, None, REJUDGE_SAMPLE))
            if judge == "F" and keys[0] not in judgments:
                if answer.units:
                    raise ValueError(f"{cid}: no F judgment in {CORE}, but the answer has units")
                if keys[1] in judgments:
                    raise ValueError(f"{cid}: an F re-judge of an answer with no units")
                pairs["F"] = (None, None)
                continue
            first, again = (_settled(judgments, key, refused_keys) for key in keys)
            if first is None or again is None:
                excluded[judge]["budget_refused"] += 1
            elif "unjudged" in (first.state, again.state):
                excluded[judge]["unjudged"] += 1
            else:
                pairs[judge] = (first.verdict, again.verdict)
        if "F" in pairs and pairs["F"][0] is not None:
            f0, f2 = pairs["F"]
            for u in f0.units:
                v = _unit(f2, u.id)
                units["n"] += 1
                units["agree"] += u.support == v.support
                units["supported_flips"] += u.supported != v.supported
                units["supported_first"] += u.supported
                units["supported_lost"] += u.supported and not v.supported
        if "C" in pairs:
            c0, c2 = pairs["C"]
            if sorted(c0.conveyed) != sorted(c2.conveyed):
                raise ValueError(f"{cid}: C's two verdicts grade different nuggets")
            for nid in sorted(c0.conveyed):
                nuggets["n"] += 1
                nuggets["agree"] += c0.conveyed[nid] == c2.conveyed[nid]
        if len(pairs) == 2:
            sc["n"] += 1
            sc["flips"] += outcome(answer, pairs["F"][0], pairs["C"][0]).sc != \
                outcome(answer, pairs["F"][1], pairs["C"][1]).sc

    def rate(k: int, n: int) -> float | None:
        return k / n if n else None

    return {"state": "run", "answers": len(graded),
            "units": {**units, "agreement": rate(units["agree"], units["n"]),
                      "flip_rate": rate(units["supported_flips"], units["n"]),
                      "lost_rate": rate(units["supported_lost"], units["supported_first"])},
            "nuggets": {**nuggets, "agreement": rate(nuggets["agree"], nuggets["n"])},
            "sc": {**sc, "flip_rate": rate(sc["flips"], sc["n"])},
            "excluded": excluded}


# ---------------------------------------------------------------------------------------------------- no-answer


def _group() -> dict:
    return {"sc": [], "judged": 0, "abstained": 0, "unjudged": 0, "budget_refused": 0}


def _leniency(group: Mapping) -> dict:
    return {**lenient(group["sc"]), **{k: group[k] for k in ("judged", "abstained", "unjudged", "budget_refused")}}


def _arm_order(arm: str) -> int:
    return params.CONDITIONS.index(arm) if arm in params.CONDITIONS else len(params.CONDITIONS)


def no_answer_windows(stored: Mapping[str, Stored], judgments: Mapping[Key, Judgment], suff: Mapping,
                      styles: Mapping[str, str], judged_items: Collection[str], refused: Iterable = ()) -> dict:
    """The answers on windows S calls "no", in every judged arm and the masked windows (PLAN.md:845-849).

    Each answer judged in a judged item, scored on its own F and C verdicts (judge.outcome, quotes on), whose
    window S calls "no" (annotations4.s_verdict; closed-book has no S and is never here). An unjudged answer
    counts as judged and scores SC 0 (judge.outcome with None for the judge that failed; PLAN.md:401-404), and
    is also counted under "unjudged"; one refused for budget is left out and counted (PLAN.md:1114-1116).
    stored, judgments, judged_items and refused: as self_agreement takes them; suff: annotations4.load_sufficiency's
    dict ({"windows": {question: {S condition: {"answers": "yes"|"partly"|"no", "quote": str}}}, ...}); styles:
    {question id: style}, for every question with an answer on a "no" window.
    Returns {"listed": [{"custom_id", "question", "arm", "style"}] (every SC = 1, by arm in params.CONDITIONS
    order, then question, then custom_id), "overall": group, "by_style": {style: group}, "by_arm": {arm: group}},
    a group being evaluate4.lenient's {"n", "share", "lower", "lenient"} over the judged answers there that
    don't abstain, plus {"judged", "abstained", "unjudged", "budget_refused"} answer counts ("unjudged" is part
    of "judged").
    """
    refused_keys = _refused(refused)
    listed = []
    overall, by_style, by_arm = _group(), {}, {}
    for cid, item in sorted(_own_items(judgments).items()):
        if item not in judged_items:
            continue
        s = _stored(stored, cid)
        question, arm = s.line.question, s.line.condition
        if s_verdict(suff, question, arm) != "no":
            continue
        if question not in styles:
            raise ValueError(f"{question}: no style given")
        state, f, c = _own_pair(judgments, cid, item, s, refused_keys)
        groups = (overall, by_style.setdefault(styles[question], _group()), by_arm.setdefault(arm, _group()))
        if state == "budget-refused":
            for g in groups:
                g["budget_refused"] += 1
            continue
        out = outcome(s.answer, f, c)
        for g in groups:
            g["judged"] += 1
            g["unjudged"] += state == "unjudged"
            if out.abstained:
                g["abstained"] += 1
            else:
                g["sc"].append(out.sc)
        if out.sc == 1:
            listed.append({"custom_id": cid, "question": question, "arm": arm, "style": styles[question]})
    listed.sort(key=lambda r: (_arm_order(r["arm"]), r["arm"], r["question"], r["custom_id"]))
    return {"listed": listed, "overall": _leniency(overall),
            "by_style": {k: _leniency(by_style[k]) for k in sorted(by_style)},
            "by_arm": {k: _leniency(by_arm[k]) for k in sorted(by_arm, key=lambda a: (_arm_order(a), a))}}


def masked_check(stored: Mapping[str, Stored], judgments: Mapping[Key, Judgment], suff: Mapping,
                 judged_items: Collection[str], refused: Iterable = ()) -> dict:
    """The judged masked answers (PLAN.md:850-852; drawn by judgeplan.masked_draw), by S's verdict on their window.

    stored, judgments, suff, judged_items and refused: as no_answer_windows takes them.

    Returns {"state": "not run"} when the masked item wasn't judged; otherwise {"state": "run", "drawn": n
    (answers the item judges), "planned": params.MASKED_JUDGED, "by_s": {"yes"|"partly"|"no": {"judged", "sc",
    "correct", "abstained", "unjudged", "budget_refused"}}, "lenient": evaluate4.lenient over the judged answers
    on "no" windows that don't abstain}. "sc" and "correct" count answers scoring 1. An unjudged answer counts
    as judged (and under "unjudged") and scores SC 0, its "correct" from C alone when only F failed
    (judge.outcome; PLAN.md:401-404); one refused for budget is only counted under "budget_refused".
    """
    if MASKED_ITEM not in judged_items:
        return {"state": "not run"}
    refused_keys = _refused(refused)
    drawn = sorted(cid for cid, item in _own_items(judgments).items() if item == MASKED_ITEM)
    by_s: dict[str, dict] = {}
    on_no = []
    for cid in drawn:
        s = _stored(stored, cid)
        if s.line.condition != MASKED:
            raise ValueError(f"{cid}: judged in the masked item, but it answers {s.line.condition}")
        verdict = s_verdict(suff, s.line.question, MASKED)
        if verdict is None:
            raise ValueError(f"{cid}: S has no masked window for {s.line.question}")
        cell = by_s.setdefault(verdict, {"judged": 0, "sc": 0, "correct": 0, "abstained": 0, "unjudged": 0,
                                         "budget_refused": 0})
        state, f, c = _own_pair(judgments, cid, MASKED_ITEM, s, refused_keys)
        if state == "budget-refused":
            cell["budget_refused"] += 1
            continue
        out = outcome(s.answer, f, c)
        cell["judged"] += 1
        cell["unjudged"] += state == "unjudged"
        cell["sc"] += out.sc
        cell["correct"] += out.correct
        cell["abstained"] += out.abstained
        if verdict == "no" and not out.abstained:
            on_no.append(out.sc)
    return {"state": "run", "drawn": len(drawn), "planned": params.MASKED_JUDGED,
            "by_s": {v: by_s[v] for v in S_VERDICTS if v in by_s}, "lenient": lenient(on_no)}
