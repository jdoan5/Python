"""Link 1's sensitivity tests and the fixed robustness table under it (PLAN.md, "The confirmatory tests": "Sensitivity
rules that change the wording" and "A fixed robustness table", PLAN.md:580-598).

Every number is evaluate4's own link-1 test, evaluate4._test on the per-question means over the judged runs (the
bootstrap intervals seeded with stats.SEED and the sign-flip p-values with stats.SEED + 1, PLAN.md:566, per question
and per page), on modified scores: modified ArmScores, or the same ArmScores on fewer questions.
evaluate4.confirmatory computes a sensitivity test only where it can change link 1's wording; here each one is
computed whatever the verdict, so the README prints the same rows every time.

Everything here takes plain data: the questions in v3 order, scores4.chain_scores' arms, variants and reference-check
state, and lists of question ids. Nothing reads a store or a file. Every output is JSON-ready, with raw floats
(results4 rounds them).

The rows' details the plan leaves open, fixed here:
- the worst and best case change the answers confirmatory's worst case changes: those unjudged by F or C, or with a
  citation that failed its check (PLAN.md:581-587);
- quote-relaxed is each arm's sc_quote_relaxed: a claim F called "supported" whose quotes all failed counts as
  supported, and C is unchanged (PLAN.md:588-590);
- with code units left out, or uncited units set aside, an answer left with no claim scores SC 0, as
  judge.SupportVerdict.all_supported needs a claim (scores4's variants);
- the rejected-keys row leaves out only the questions the grader rejected, among those graded (PLAN.md:762, 785-786);
- the alternatives-or-trimming row leaves out the questions the answer keys list in "rest_on_alternatives" or
  "trimmed" (PLAN.md:536-538);
- the cap row leaves out each question where some section the cap removed has a largest_share of at least 0.25:
  the hhr, baseline or bm25 4.8k window delivers at least 25% of it;
- per page is link 1's own test with the questions that share a target page resampled and flipped together;
- a row that leaves questions out is a sensitivity analysis only (PLAN.md:1297-1300), and one left with fewer than
  two questions is not tested;
- when heading+bm25 was left out of link 2 because one of its judgments was refused for budget (a refused request
  is never scored as unjudged, PLAN.md:1114-1116), link 2's reason says so instead of naming the scope rule.
"""

from __future__ import annotations

from typing import Collection, Iterable, Mapping, Sequence

import numpy as np

from raglab.evaluate import _verdict
from raglab.evaluate4 import REFERENCE_CHECK_STATES, ArmScores, _per_question, _set, _test
from raglab.scores4 import BASE, CODE_UNITS_OUT, HHR, LINK2, RESOLVES_YES, UNCITED_ASIDE, VARIANTS

UNJUDGED = "unjudged worst and best case"
QUOTE_RELAXED = "quote-relaxed"
REJECTED_KEYS = "keys the grader rejected left out"
REFERENCE = "the reference check"
ALTERNATIVES = "questions whose essential nuggets rest on alternatives or trimming left out"
CAPPED = "questions left out where a chain window holds at least 25% of a section the cap removed"
PER_PAGE = "per page"
ROWS = (UNJUDGED, QUOTE_RELAXED, CODE_UNITS_OUT, UNCITED_ASIDE, REJECTED_KEYS, REFERENCE, ALTERNATIVES,
        RESOLVES_YES, CAPPED, PER_PAGE)  # PLAN.md:593-598, in its order
STATES = ("computed", "not needed", "not run", "too few questions")
CAP_SHARE = 0.25  # PLAN.md:597-598
MIN_QUESTIONS = 2
LINK2_REFUSED = "not run: a heading+bm25 judgment was refused for budget"

_FLAGS = ("unjudged_f", "unjudged_c", "lost_citation")


# ---------------------------------------------------------------------------------------------------- question sets


def alternative_questions(keys_doc: Mapping) -> list[str]:
    """The questions whose essential nuggets rest on alternatives or on trimming, sorted: the union of the answer
    keys' top-level "rest_on_alternatives" and "trimmed" lists.

    keys_doc: golden/v3-keys.json as annotations4.load_keys returns it; only its two top-level lists of question ids
      are read.
    """
    out: set[str] = set()
    for name in ("rest_on_alternatives", "trimmed"):
        ids = keys_doc.get(name) if isinstance(keys_doc, Mapping) else None
        if not isinstance(ids, list) or any(not isinstance(q, str) or not q for q in ids):
            raise ValueError(f"the answer keys' {name!r} must be a list of question ids")
        out.update(ids)
    return sorted(out)


def capped_questions(keys_doc: Mapping, share: float = CAP_SHARE) -> list[str]:
    """The questions where a chain window holds at least `share` of a section the 20,000-character cap removed,
    sorted: those with a "removed_by_cap" entry whose largest_share is at least `share`.

    keys_doc: golden/v3-keys.json as annotations4.load_keys returns it: {"keys": {question: {"removed_by_cap":
      [{"location", "windows", "largest_share"}], ...}}, ...}. largest_share is the largest fraction of the section
      that the hhr, baseline or bm25 4.8k window delivers, 0.0 when none does.
    """
    keys = keys_doc.get("keys") if isinstance(keys_doc, Mapping) else None
    if not isinstance(keys, Mapping) or not keys:
        raise ValueError("the answer keys must hold a non-empty \"keys\" object of question -> key")
    out = []
    for q in sorted(keys):
        removed = keys[q].get("removed_by_cap") if isinstance(keys[q], Mapping) else None
        if not isinstance(removed, list):
            raise ValueError(f"{q}: its key has no \"removed_by_cap\" list")
        shares = []
        for entry in removed:
            x = entry.get("largest_share") if isinstance(entry, Mapping) else None
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 <= x <= 1:
                raise ValueError(f"{q}: a removed_by_cap entry needs a largest_share between 0 and 1, not {x!r}")
            shares.append(x)
        if any(x >= share for x in shares):
            out.append(q)
    return out


# ---------------------------------------------------------------------------------------------------- checks


def _ids(questions: Sequence) -> list[str]:
    ids = [getattr(q, "id", None) for q in questions]
    if not ids or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("questions must be a non-empty sequence of questions with distinct ids")
    return ids


def _arm(name: str, a: object, n: int, runs: int | None = None) -> ArmScores:
    """An arm's ArmScores, checked for what the tests here read: shapes, finite scores and boolean flags."""
    if not isinstance(a, ArmScores):
        raise ValueError(f"{name}: no ArmScores")
    shape = np.shape(a.sc)
    if len(shape) != 2 or shape[0] != n or shape[1] < 1 or (runs is not None and shape[1] != runs):
        raise ValueError(f"{name}: scores must be shaped ({n} questions, {runs or 'judged runs'}), not {shape}")
    scores = ("sc", "sc_quote_relaxed") + (("sc_rekeyed",) if a.sc_rekeyed is not None else ())
    for field in scores + _FLAGS:
        x = np.asarray(getattr(a, field))
        if x.shape != shape:
            raise ValueError(f"{name}: {field} is shaped {x.shape}, not {shape}")
        if field in _FLAGS and x.dtype != bool:
            raise ValueError(f"{name}: {field} must be boolean")
        if field in scores and not np.isfinite(x.astype(float)).all():
            raise ValueError(f"{name}: {field} has a non-finite score")
    return a


def _link1(questions: Sequence, arms: Mapping[str, ArmScores], reference_check: str) -> tuple[list[str], ArmScores,
                                                                                             ArmScores]:
    ids = _ids(questions)
    if reference_check not in REFERENCE_CHECK_STATES:
        raise ValueError(f"reference_check must be one of {REFERENCE_CHECK_STATES}, not {reference_check!r}")
    if not isinstance(arms, Mapping) or BASE not in arms or HHR not in arms:
        raise ValueError(f"arms must hold both link-1 arms, {BASE} and {HHR}")
    base = _arm(BASE, arms[BASE], len(ids))
    hhr = _arm(HHR, arms[HHR], len(ids), base.runs)
    for name, a in ((BASE, base), (HHR, hhr)):
        if (a.sc_rekeyed is not None) != (reference_check == "run"):
            raise ValueError(f"{name}: sc_rekeyed is there exactly when the reference check ran, and its state is "
                             f"{reference_check!r}")
    return ids, base, hhr


def _variants(variants: Mapping, n: int, runs: int) -> dict[str, tuple[ArmScores, ArmScores]]:
    if not isinstance(variants, Mapping) or sorted(variants) != sorted(VARIANTS):
        raise ValueError(f"variants must hold exactly {VARIANTS} (scores4.chain_scores' variants)")
    out = {}
    for v in VARIANTS:
        arms = variants[v]
        if not isinstance(arms, Mapping) or BASE not in arms or HHR not in arms:
            raise ValueError(f"variant {v!r} must hold both link-1 arms")
        out[v] = (_arm(f"{BASE} ({v})", arms[BASE], n, runs), _arm(f"{HHR} ({v})", arms[HHR], n, runs))
    return out


def _left_out(name: str, given: Collection[str], ids: Sequence[str]) -> list[str]:
    """The given questions in the questions' order; refuses ids that aren't questions scored."""
    if isinstance(given, str) or not isinstance(given, Iterable):
        raise ValueError(f"{name} must be a collection of question ids")
    given = set(given)
    unknown = sorted(map(repr, given - set(ids)))
    if unknown:
        raise ValueError(f"{name} names questions that aren't the questions scored: {', '.join(unknown)}")
    return [q for q in ids if q in given]


# ---------------------------------------------------------------------------------------------------- tests


def _plain(x: object) -> object:
    """x with every number a plain int, float or bool (JSON-ready); refuses a non-finite float."""
    if isinstance(x, Mapping):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        if not np.isfinite(x):
            raise ValueError("a robustness test returned a non-finite number")
        return float(x)
    return x


def _hit(a: ArmScores) -> np.ndarray:
    """The answers confirmatory's worst case changes: unjudged by F or C, or with a citation that failed."""
    return np.asarray(a.unjudged_f, bool) | np.asarray(a.unjudged_c, bool) | np.asarray(a.lost_citation, bool)


def _link1_test(questions: Sequence, base_sc: np.ndarray, hhr_sc: np.ndarray) -> dict:
    """Link 1's test, as evaluate4.confirmatory runs it: the baseline against hhr, per question over judged runs."""
    return _test(questions, _per_question(base_sc), _per_question(hhr_sc))


def _changed(a: np.ndarray, b: np.ndarray) -> int:
    return int((np.asarray(a, float) != np.asarray(b, float)).sum())


def sensitivity(questions: Sequence, arms: Mapping[str, ArmScores], reference_check: str = "not needed") -> dict:
    """Link 1's sensitivity tests (PLAN.md:580-591), each computed whatever link 1's verdict.

    questions: the questions in v3 order, as evaluate4.confirmatory takes them (an `id`, and a `target` whose page
      the per-page test reads).
    arms: as evaluate4.confirmatory takes them (scores4.chain_scores' arms); only the link-1 arms are read.
    reference_check: "not needed", "run" or "not run"; the arms carry sc_rekeyed exactly when it is "run".
    Returns {"unjudged": {arm: answers changed}, "worst_case", "best_case", "quote_relaxed": evaluate4._test's
    dicts, "reference_check": {"state", and "test" when it ran}}. Where confirmatory computes the same test, its
    delta and p are these.
    """
    _, base, hhr = _link1(questions, arms, reference_check)
    hit_b, hit_h = _hit(base), _hit(hhr)
    out = {"unjudged": {BASE: int(hit_b.sum()), HHR: int(hit_h.sum())},
           # The worst case for the prediction: each such baseline answer scores 1 and each such hhr answer 0.
           "worst_case": _link1_test(questions, _set(base.sc, hit_b, 1), _set(hhr.sc, hit_h, 0)),
           "best_case": _link1_test(questions, _set(base.sc, hit_b, 0), _set(hhr.sc, hit_h, 1)),
           "quote_relaxed": _link1_test(questions, base.sc_quote_relaxed, hhr.sc_quote_relaxed),
           "reference_check": {"state": reference_check}}
    if reference_check == "run":
        out["reference_check"]["test"] = _link1_test(questions, base.sc_rekeyed, hhr.sc_rekeyed)
    return _plain(out)


def table(questions: Sequence, arms: Mapping[str, ArmScores], variants: Mapping[str, Mapping[str, ArmScores]],
          reference_check: str, *, rejected: Collection[str], alternatives: Collection[str],
          capped: Collection[str]) -> list[dict]:
    """The fixed robustness table under link 1: one row per name in ROWS, in that order, always all ten.

    questions, arms, reference_check: as `sensitivity` takes them.
    variants: scores4.chain_scores' variants, variant (each of scores4.VARIANTS) -> link-1 arm -> ArmScores shaped
      like the arms'.
    rejected: the graded questions whose key the grader rejected (handgraded.rejected_keys(grades)).
    alternatives: `alternative_questions(keys_doc)`. capped: `capped_questions(keys_doc)`.
    Each row is {"row": its name, "state": one of STATES, "questions": how many questions it tests, ...}:
    - UNJUDGED: "answers" {arm: answers changed}, "worst" and "best" (evaluate4._test's dicts);
    - QUOTE_RELAXED, the three variants and REFERENCE: "changed" {arm: answers whose SC differs from the primary SC}
      and "test"; REFERENCE's state is "not needed" or "not run", with no test, unless the check ran;
    - REJECTED_KEYS, ALTERNATIVES and CAPPED: "left_out" (question ids, in the questions' order) and "test" on the
      rest, unless fewer than MIN_QUESTIONS are left ("too few questions");
    - PER_PAGE: "pages" (distinct target pages) and "test" {"delta", "lo", "hi", "p", "verdict"}: link 1's primary
      test clustered by target page.
    """
    ids, base, hhr = _link1(questions, arms, reference_check)
    varied = _variants(variants, len(ids), base.runs)
    left = {REJECTED_KEYS: _left_out("rejected", rejected, ids),
            ALTERNATIVES: _left_out("alternatives", alternatives, ids), CAPPED: _left_out("capped", capped, ids)}
    s = sensitivity(questions, arms, reference_check)
    n = len(ids)
    rows = []
    for name in ROWS:
        if name == UNJUDGED:
            row = {"state": "computed", "questions": n, "answers": s["unjudged"], "worst": s["worst_case"],
                   "best": s["best_case"]}
        elif name == QUOTE_RELAXED:
            row = {"state": "computed", "questions": n,
                   "changed": {BASE: _changed(base.sc, base.sc_quote_relaxed),
                               HHR: _changed(hhr.sc, hhr.sc_quote_relaxed)}, "test": s["quote_relaxed"]}
        elif name in VARIANTS:
            vb, vh = varied[name]
            row = {"state": "computed", "questions": n, "changed": {BASE: _changed(base.sc, vb.sc),
                                                                    HHR: _changed(hhr.sc, vh.sc)},
                   "test": _link1_test(questions, vb.sc, vh.sc)}
        elif name == REFERENCE:
            row = {"state": reference_check, "questions": n}
            if reference_check == "run":
                row = {"state": "computed", "questions": n,
                       "changed": {BASE: _changed(base.sc, base.sc_rekeyed), HHR: _changed(hhr.sc, hhr.sc_rekeyed)},
                       "test": s["reference_check"]["test"]}
        elif name in left:
            gone = set(left[name])
            keep = [i for i, q in enumerate(ids) if q not in gone]
            row = {"state": "computed", "questions": len(keep), "left_out": left[name]}
            if len(keep) < MIN_QUESTIONS:
                row["state"] = "too few questions"
            else:
                row["test"] = _link1_test([questions[i] for i in keep], base.sc[keep], hhr.sc[keep])
        else:
            primary = _link1_test(questions, base.sc, hhr.sc)
            page = primary["page_level"]
            row = {"state": "computed", "questions": n,
                   "pages": len({q.target.split("#", 1)[0] for q in questions}),
                   "test": {"delta": primary["delta"], "lo": page["lo"], "hi": page["hi"], "p": page["p"],
                            "verdict": _verdict(primary["delta"], page["hi"], page["p"], 1)}}
        rows.append({"row": name, **row})
    return _plain(rows)


# ---------------------------------------------------------------------------------------------------- link 2


def link2_verdict(link2: Mapping, refused: Iterable[Sequence]) -> str:
    """Link 2's verdict as the README words it.

    link2: evaluate4.confirmatory(...)["chain"][1].
    refused: the judgment keys refused for budget (the judging SEALED.json's "budget_refused" list), each a
      (judge, answered custom_id, item, planted, sample) tuple or 5-element JSON list.
    When one of them is a link-2 judgment (heading+bm25's run 1), scores4.chain_scores left bm25 out of the arms, so
    confirmatory names the scope rule; the reason is then LINK2_REFUSED. Otherwise it is link 2's own verdict.
    Refuses a malformed key, and a link-2 key refused for budget beside a link 2 tested on bm25's scores.
    """
    if not isinstance(link2, Mapping) or not isinstance(link2.get("verdict"), str):
        raise ValueError("link2 must be evaluate4.confirmatory's link-2 entry, with its verdict")
    items = []
    for key in refused:
        if not isinstance(key, (list, tuple)) or len(key) != 5:
            raise ValueError(f"{key!r} isn't a judgment key (judge, answered custom_id, item, planted, sample)")
        items.append(key[2])
    if LINK2 in items:
        if "judged_runs" in link2:
            raise ValueError("a heading+bm25 judgment was refused for budget, yet link 2 was tested on bm25's "
                             "scores: build the arms with scores4.chain_scores, which leaves bm25 out")
        return LINK2_REFUSED
    return link2["verdict"]
