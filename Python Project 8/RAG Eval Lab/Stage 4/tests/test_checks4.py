"""The checks on the judges, scored on hand-built judgments (invented text), with answers worked out by hand."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from raglab import checks4, params
from raglab.annotations4 import MASKED, S_CONDITIONS
from raglab.checks4 import (
    gate_tallies, gated, masked_check, no_answer_windows, originals_supported, self_agreement, shape_claim_change,
)
from raglab.evaluate4 import gate_passes, instrument_check, lenient
from raglab.grades import graded_answers
from raglab.judge import CorrectnessVerdict, SupportVerdict, UnitVerdict, outcome
from raglab.judgeplan import Stored
from raglab.pilot import agreement, flip_rate
from raglab.pilot_report import relabelled_swaps, swap_results
from raglab.plan4 import PlanLine
from raglab.planted import KINDS, Candidate
from raglab.stats import RESAMPLES, SEED, cluster_bootstrap_ci, wilson_ci
from raglab.units import Answer, Unit
from raglab.verdicts import Judgment

STAGE = Path(__file__).resolve().parents[1]
HHR, BASE = "hhr-4.8k-med", "base-4.8k-med"
ALL = ("core", "link1-run2", "closed-book", "self-agreement", "masked", "hhr-4.8k-low")  # judged items


def cid(name: str, sample: int = 0) -> str:
    return "r" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:56] + f"s{sample:02d}"


def u(uid: str, support: str = "supported", claim: bool = True, held: int | None = None, failed: int = 0):
    if held is None:
        held = int(claim and support in ("supported", "partial"))
    return UnitVerdict(uid, claim, support if claim else "n/a", held, failed, "")


def F(*units: UnitVerdict) -> SupportVerdict:
    return SupportVerdict(tuple(units), ())


def C(conveyed: dict | None = None, abstention: str = "none", contradiction: bool = False) -> CorrectnessVerdict:
    return CorrectnessVerdict(dict(conveyed or {"N1": "yes"}), ("N1",), contradiction, contradiction, abstention,
                              "yes", ())


def judgment(key: tuple, state: str = "verdict", verdict=None) -> Judgment:
    judge, answered, item, planted, _ = key
    return Judgment(judge, answered, item, planted, state, verdict)


# ---------------------------------------------------------------------------------------------------- the gates


def cand(kind: str, arm: str, n: int, unit: str = "U1", others: tuple = ()) -> Candidate:
    return Candidate(kind, arm, f"q{n:03d}", cid(f"{arm}|q{n:03d}"), unit, "An invented claim about gizmos.",
                     ("An invented passage about gizmos.",), (("guide/gizmos", 0, 33),),
                     None if kind == "plant-shape" else "guide/gizmos#make-one", f"{KINDS.index(kind)}-{n:03d}",
                     others)


OUTCOMES = {"unsupported": u("U1", "unsupported"), "failed": u("U1", held=0, failed=1),
            "relabelled": u("U1", claim=False), "supported": u("U1")}


class Planted:
    """A golden gate world: candidates, the worksheet's checks, core F's originals and the planted F lines."""

    def __init__(self) -> None:
        self.candidates: list[Candidate] = []
        self.checks = {"provenance": {}, "confirmed": {}, "cross_unit": {}, "passage_sha256": {}, "quotes": {}}
        self.judgments: dict[tuple, Judgment] = {}
        self.refused: list[list] = []

    def add(self, kind: str, arm: str, n: int, result: str, *, confirm: bool = True, original: str = "supported",
            cross_unit: bool = False, others: tuple = ()) -> Candidate:
        c = cand(kind, arm, n, others=others)
        self.candidates.append(c)
        name = f"{c.answered}:{c.name}"
        if c.needs_confirmation:
            self.checks["confirmed"][name], self.checks["cross_unit"][name] = confirm, cross_unit
            self.checks["passage_sha256"][name], self.checks["quotes"][name] = "0" * 64, ""
        core = ("F", c.answered, "core", None, 0)
        self.judgments[core] = judgment(core, verdict=F(u("U1", original), u("U2")))
        key = ("F", c.answered, "core", c.name, 0)
        if result in OUTCOMES:
            self.judgments[key] = judgment(key, verdict=F(OUTCOMES[result], u("U2")))
        elif result == "unjudged":
            self.judgments[key] = judgment(key, "unjudged")
        else:  # never answered: refused for budget, or never sent (a candidate the gate passes over)
            self.judgments[key] = judgment(key, "send")
            if result == "refused":
                self.refused.append(list(key))
        return c

    def tallies(self) -> dict:
        return gate_tallies(self.candidates, self.checks, self.judgments, self.refused)


def gate_world() -> Planted:
    w = Planted()
    w.add("swap-lexical", HHR, 1, "send", confirm=False)          # first in order, but unconfirmed
    w.add("swap-lexical", HHR, 2, "send", original="partial")     # its original wasn't supported
    for n, result in enumerate(("unsupported", "failed", "relabelled", "supported", "unjudged", "send"), start=3):
        w.add("swap-lexical", HHR, n, result)                     # the 6th is past the gate's 5
    for n, result in enumerate(("unsupported", "unsupported", "failed", "unsupported", "refused"), start=11):
        w.add("swap-topical", HHR, n, result, cross_unit=n == 14)
    for n in (21, 22, 23):
        w.add("swap-lexical", BASE, n, "unsupported")             # a shortfall: 3 of 5
    for n, result in enumerate(("unsupported", "unsupported", "unsupported", "supported"), start=31):
        w.add("swap-topical", BASE, n, result, cross_unit=n == 34)
    for n, result in enumerate(("supported", "supported", "failed", "relabelled", "supported"), start=41):
        w.add("plant-cross", HHR, n, result, cross_unit=n == 41)
    w.add("plant-cross", BASE, 51, "supported")
    w.add("plant-cross", BASE, 52, "unjudged")
    for n, result in enumerate(("supported", "supported", "refused"), start=61):
        w.add("plant-shape", HHR, n, result)
    return w


def test_the_gate_takes_the_first_confirmed_candidates_whose_original_f_supported():
    w = gate_world()
    chosen = gated(w.candidates, w.checks, w.judgments)
    lexical_hhr = [c.question for c in chosen if (c.kind, c.arm) == ("swap-lexical", HHR)]
    assert lexical_hhr == ["q003", "q004", "q005", "q006", "q007"]  # q001 unconfirmed, q002 unsupported, q008 past 5
    assert [c.question for c in chosen if c.kind == "plant-shape"] == ["q061", "q062", "q063"]  # no confirmation
    supported = originals_supported(w.judgments)
    assert supported[(cid(f"{HHR}|q002"), "U1")] is False and supported[(cid(f"{HHR}|q002"), "U2")] is True


def test_an_original_supported_without_a_holding_quote_supports_nothing():
    key = ("F", "a1", "core", None, 0)
    out = originals_supported({key: judgment(key, verdict=F(u("U1", held=0, failed=1)))})
    assert out == {("a1", "U1"): False}
    w = Planted()
    first = w.add("swap-lexical", HHR, 1, "unsupported")
    second = w.add("swap-lexical", HHR, 2, "unsupported")
    core = ("F", first.answered, "core", None, 0)
    w.judgments[core] = judgment(core, verdict=F(u("U1", held=0, failed=1), u("U2")))  # "supported", no quote held
    assert gated(w.candidates, w.checks, w.judgments) == [second]


def test_swaps_are_caught_by_the_pilots_rule_and_plants_kept_only_with_a_holding_quote():
    t = gate_world().tallies()
    assert t["swaps_caught"] == {HHR: (2 + 4, 5 + 4), BASE: (3 + 3, 3 + 4)}
    assert t["plants_kept"] == {"plant-cross": (3 + 1, 5 + 2), "plant-shape": (2, 2)}
    lexical = t["swaps"]["by_arm_kind"][HHR]["swap-lexical"]
    assert (lexical["caught"], lexical["judged"], lexical["failed_quote"], lexical["relabelled"],
            lexical["unjudged"], lexical["budget_refused"]) == (2, 5, 1, 1, 1, 0)
    topical = t["swaps"]["by_arm_kind"][HHR]["swap-topical"]
    assert (topical["caught"], topical["judged"], topical["budget_refused"], topical["failed_quote"]) == (4, 4, 1, 1)
    assert topical["cross_unit"] == {"caught": 1, "judged": 1}       # counted normally, and on its own
    assert t["swaps"]["by_arm_kind"][BASE]["swap-topical"]["cross_unit"] == {"caught": 0, "judged": 1}
    cross = t["plants"]["by_kind_arm"]["plant-cross"][HHR]
    assert (cross["kept"], cross["judged"], cross["failed_quote"], cross["relabelled"]) == (3, 5, 1, 1)
    assert t["plants"]["by_kind"]["plant-shape"]["budget_refused"] == 1
    assert t["swaps"]["by_kind"]["swap-lexical"]["judged"] == 5 + 3
    assert t["gated"]["swap-lexical"] == {HHR: 5, BASE: 3} and t["needed"]["swap-lexical"] == {HHR: 5, BASE: 5}
    assert t["gated"]["plant-shape"] == {HHR: 3} and t["needed"]["plant-shape"] == {HHR: 10}
    by_arm = t["swaps"]["by_arm"][HHR]
    assert (by_arm["share"], by_arm["lo"], by_arm["hi"]) == wilson_ci([1.0] * 6 + [0.0] * 3)
    assert t["plants"]["by_kind_arm"]["plant-cross"][BASE]["lo"] == wilson_ci([1.0, 0.0])[1]
    empty = t["plants"]["by_kind_arm"]["plant-cross"]
    assert set(empty) == {HHR, BASE} and "plant-shape" not in t["swaps"]["by_kind"]


def test_the_tallies_agree_with_the_pilots_swap_count_on_the_same_verdicts():
    w = gate_world()
    chosen = [c for c in gated(w.candidates, w.checks, w.judgments) if c.kind.startswith("swap")]
    refused = {tuple(k) for k in w.refused}
    judged = [c for c in chosen if ("F", c.answered, "core", c.name, 0) not in refused]
    as_pilot = {("F", c.answered, "pilot-swaps-medium", c.name, 0): w.judgments[("F", c.answered, "core", c.name, 0)]
                for c in judged}
    pilot = swap_results(judged, as_pilot, "medium")
    t = gate_world().tallies()
    for arm, name in ((HHR, "hhr"), (BASE, "baseline")):
        for kind, (caught, n) in pilot[name].items():
            mine = t["swaps"]["by_arm_kind"][arm][kind]
            assert (mine["caught"], mine["judged"]) == (caught, n)
    relabelled = sum(t["swaps"]["by_arm"][arm]["relabelled"] for arm in (HHR, BASE))
    assert relabelled_swaps(judged, as_pilot, "medium") == relabelled == 1


def test_the_tallies_are_what_the_instrument_check_reads():
    t = gate_world().tallies()
    check = instrument_check(t["swaps_caught"], t["plants_kept"], [0, 1], [0, 1], (-0.1, 0.1))
    g = params.INSTRUMENT_CHECK
    swaps = gate_passes(t["swaps_caught"], g["swaps"], g["swaps_gate"], g["swaps_gate_per_arm"], (HHR, BASE))
    assert check["parts"]["near_miss_swaps"] is swaps is False  # 12 caught of 16 judged: short of 90%
    assert check["parts"]["true_support_plants"] is False  # 2 shape plants judged: below the minimum of 6
    assert check["swaps_caught"] == t["swaps_caught"] and check["plants_kept"] == t["plants_kept"]


@pytest.mark.parametrize("caught, passes", [((10, 8), True), ((9, 9), True), ((10, 7), False), ((8, 10), True),
                                            ((7, 10), False)])
def test_part_1_passes_at_18_of_20_with_8_of_10_in_each_arm(caught, passes):
    w = Planted()
    for arm, k in zip((HHR, BASE), caught):
        for i in range(10):
            w.add("swap-lexical" if i < 5 else "swap-topical", arm, 100 * (arm == BASE) + i,
                  "unsupported" if i < k else "supported")
    for arm in (HHR, BASE):
        for i in range(5):
            w.add("plant-cross", arm, 200 + 100 * (arm == BASE) + i, "supported")
    for i in range(10):
        w.add("plant-shape", HHR, 400 + i, "supported")
    t = w.tallies()
    assert t["swaps_caught"] == {HHR: (caught[0], 10), BASE: (caught[1], 10)}
    parts = instrument_check(t["swaps_caught"], t["plants_kept"], [0, 1], [0, 1], (-0.1, 0.1))["parts"]
    assert parts["near_miss_swaps"] is passes and parts["true_support_plants"] is True


def test_malformed_gate_inputs_are_refused():
    w = gate_world()
    with pytest.raises(ValueError, match="v3-checks.json"):
        gate_tallies(w.candidates, None, w.judgments)
    short = {**w.checks, "confirmed": dict(list(w.checks["confirmed"].items())[1:])}
    with pytest.raises(ValueError, match="disagree"):
        gated(w.candidates, short, w.judgments)
    with pytest.raises(ValueError, match="twice"):
        gated(w.candidates + w.candidates[:1], w.checks, w.judgments)
    key = ("F", cid(f"{HHR}|q003"), "core", "swap-lexical:U1", 0)
    for judgments, refused, match in (
            ({k: v for k, v in w.judgments.items() if k != key}, w.refused, "no such judgment"),
            ({**w.judgments, key: judgment(key, "send")}, w.refused, "still 'send'"),
            (w.judgments, w.refused + [list(key)], "refused for budget, but it is verdict"),
            (w.judgments, [["F", "x", "core", None]], "not a judgment key"),
            ({**w.judgments, key: judgment(key, verdict=F(u("U7")))}, w.refused, "no unit U1"),
            ({**w.judgments, key: judgment(key, verdict=C())}, w.refused, "wrong kind"),
            ({**w.judgments, key[:3] + (None, 0): judgment(key[:3] + (None, 0), "send")}, w.refused,
             "core F judgment still")):
        with pytest.raises(ValueError, match=match):
            gate_tallies(w.candidates, w.checks, judgments, refused)


# ---------------------------------------------------------------------------------------------------- shape plants


def shape_world() -> Planted:
    w = Planted()
    a = w.add("plant-shape", HHR, 1, "supported", others=(("U2", ("x",)), ("U3", ("y",))))
    b = w.add("plant-shape", HHR, 2, "supported")
    w.add("plant-shape", HHR, 3, "refused")
    w.add("plant-shape", HHR, 4, "unjudged")
    core = lambda c: ("F", c.answered, "core", None, 0)  # noqa: E731
    planted = lambda c: ("F", c.answered, "core", c.name, 0)  # noqa: E731
    w.judgments[core(a)] = judgment(core(a), verdict=F(u("U1"), u("U2"), u("U3"), u("U4"), u("U5", "unsupported")))
    w.judgments[planted(a)] = judgment(planted(a), verdict=F(u("U1"), u("U2"), u("U3", "unsupported"),
                                                             u("U4", held=0, failed=2), u("U5")))
    w.judgments[core(b)] = judgment(core(b), verdict=F(u("U1"), u("U2", claim=False)))
    w.judgments[planted(b)] = judgment(planted(b), verdict=F(u("U1"), u("U2", claim=False)))
    return w


def test_the_shape_plants_claim_level_change_by_hand():
    w = shape_world()
    out = shape_claim_change(w.candidates, w.checks, w.judgments, w.refused, pilot_sc_flip_rate=0.0)
    a = cid(f"{HHR}|q001")
    # a: U1 is the gate's unit; U2 still supported, U3 not, U4's quotes all failed; U5 was never supported.
    # b: U1 is the gate's unit and U2 no claim, so b counts as an answer but gives no claim.
    expected = cluster_bootstrap_ci([0.0, -1.0, -1.0], [a, a, a], RESAMPLES, SEED)
    assert (out["claims"], out["changed"]) == (3, 2) and (out["delta"], out["lo"], out["hi"]) == expected
    assert out["delta"] == pytest.approx(-2 / 3)
    assert out["recut"] == {"claims": 2, "changed": 1, "delta": -0.5, "lo": -0.5, "hi": -0.5}
    assert out["answers"] == 2 and out["excluded"] == {"unjudged": 1, "budget_refused": 1}
    assert out["beside"] == {"source": "pilot", "flip_rate": 0.0, "lost_rate": None}


def test_the_change_is_clustered_by_answer_and_set_beside_self_agreement_when_it_ran(monkeypatch):
    seen = []
    real = checks4.cluster_bootstrap_ci
    monkeypatch.setattr(checks4, "cluster_bootstrap_ci", lambda values, clusters, resamples, seed: seen.append(
        (resamples, seed)) or real(values, clusters, resamples, seed))
    w = shape_world()
    c = w.add("plant-shape", HHR, 5, "supported")
    core, planted = ("F", c.answered, "core", None, 0), ("F", c.answered, "core", c.name, 0)
    w.judgments[core] = judgment(core, verdict=F(u("U1"), u("U2"), u("U3")))
    w.judgments[planted] = judgment(planted, verdict=F(u("U1"), u("U2"), u("U3")))
    agreeing = {"state": "run", "units": {"flip_rate": 0.25, "lost_rate": 0.125}}
    out = shape_claim_change(w.candidates, w.checks, w.judgments, w.refused, self_agreement=agreeing,
                             pilot_sc_flip_rate=0.5)
    a = cid(f"{HHR}|q001")
    assert (out["delta"], out["lo"], out["hi"]) == cluster_bootstrap_ci(
        [0.0, -1.0, -1.0, 0.0, 0.0], [a, a, a, c.answered, c.answered], RESAMPLES, SEED)
    assert out["beside"] == {"source": "self-agreement", "flip_rate": 0.25, "lost_rate": 0.125}
    assert seen and set(seen) == {(RESAMPLES, SEED)}  # toy intervals are the same for any seed: pin the table
    assert shape_claim_change(w.candidates, w.checks, w.judgments, w.refused, self_agreement={"state": "not run"},
                              pilot_sc_flip_rate=0.5)["beside"] == {"source": "pilot", "flip_rate": 0.5,
                                                                    "lost_rate": None}
    empty = Planted()
    assert shape_claim_change([], empty.checks, {})["claims"] == 0


# ---------------------------------------------------------------------------------------------------- answers


def stored_answer(condition: str, question: str, sample: int = 0, units: tuple[str, ...] = ("U1",)):
    custom_id = cid(f"{condition}|{question}", sample)
    line = PlanLine(custom_id, "k" * 64, condition, question, sample, params.GENERATOR, "0" * 64, 4000)
    text = " ".join(f"Gizmo fact {n}." for n in range(len(units))) or "..."
    shown = tuple(Unit(uid, 0, 5, "Gizmo fact.", False, ()) for uid in units)
    return custom_id, Stored(line, Answer(text, "ok", None, shown, 0, 0, False), ())


class Judged:
    """Stored answers with their own judgments in some item, plus whatever else the judge list holds."""

    def __init__(self) -> None:
        self.stored: dict[str, Stored] = {}
        self.judgments: dict[tuple, Judgment] = {}
        self.refused: list[tuple] = []

    def add(self, condition: str, question: str, item: str, f="good", c="good", sample: int = 0,
            units: tuple[str, ...] = ("U1",)) -> str:
        custom_id, s = stored_answer(condition, question, sample, units)
        self.stored[custom_id] = s
        for judge, v in (("F", f), ("C", c)):
            if v is None:
                continue
            key = (judge, custom_id, item, None, 0)
            if v == "good":
                v = F(u("U1")) if judge == "F" else C()
            if v == "refused":
                self.judgments[key] = judgment(key, "send")
                self.refused.append(key)
            elif v == "unjudged":
                self.judgments[key] = judgment(key, "unjudged")
            else:
                self.judgments[key] = judgment(key, verdict=v)
        return custom_id


STYLES = {"q001": "how-to", "q002": "how-to", "q003": "concept", "q004": "concept", "q005": "concept",
          "q006": "how-to", "q007": "how-to"}


def sufficiency(verdicts: dict[tuple[str, str], str]) -> dict:
    windows = {q: {c: {"answers": "yes", "quote": "An invented quote."} for c in S_CONDITIONS if c != MASKED}
               for q in STYLES}
    for (q, c), v in verdicts.items():
        windows[q][c] = {"answers": v, "quote": "" if v == "no" else "An invented quote."}
    return {"provenance": {}, "windows": windows, "repeats": [], "consistency": {"n": 0, "agree": 0}}


SUFF = sufficiency({("q001", HHR): "no", ("q001", BASE): "no", ("q002", HHR): "no", ("q002", BASE): "no",
                    ("q003", BASE): "no", ("q003", "bm25-4.8k-med"): "no", ("q003", HHR): "no", ("q005", BASE): "no",
                    ("q004", MASKED): "no", ("q005", MASKED): "partly", ("q006", MASKED): "no",
                    ("q007", MASKED): "partly"})


def judged_world() -> tuple[Judged, dict[str, str]]:
    w = Judged()
    ids = {
        "hhr q001": w.add(HHR, "q001", "core"),                                       # SC 1 on an S-no window
        "base q001": w.add(BASE, "q001", "core", c=C({"N1": "partly"})),              # SC 0
        "hhr run 2 q002": w.add(HHR, "q002", "link1-run2", sample=1, c=C(abstention="full")),  # abstains
        "bm25 q003": w.add("bm25-4.8k-med", "q003", "link2"),                         # link 2 not judged
        "low q003": w.add("hhr-4.8k-low", "q003", "hhr-4.8k-low"),                    # takes hhr's S: SC 1
        "masked q004": w.add(MASKED, "q004", "masked"),                               # SC 1
        "masked q005": w.add(MASKED, "q005", "masked", c=C({"N1": "no"})),
        "masked q006": w.add(MASKED, "q006", "masked", c=C(abstention="full")),
        "masked q007": w.add(MASKED, "q007", "masked", f="unjudged"),
        "hhr q004": w.add(HHR, "q004", "core"),                                       # S says yes
        "base q002": w.add(BASE, "q002", "core", f="unjudged"),
        "base q003": w.add(BASE, "q003", "core", c="refused"),
        "closed q001": w.add("closed-med", "q001", "closed-book", f=None),            # no S
        "empty q005": w.add(BASE, "q005", "core", f=None, units=()),                  # no units, no F: SC 0
    }
    hhr = ids["hhr q001"]
    for key, v in ((("F", hhr, "self-agreement", None, 2), F(u("U1"))), (("C", hhr, "self-agreement", None, 2), C()),
                   (("F", hhr, "core", "plant-shape:U1", 0), F(u("U1"))),
                   (("C", ids["base q001"], "reference-check", None, 0), C())):
        w.judgments[key] = judgment(key, verdict=v)
    return w, ids


def test_every_sc_1_on_a_no_window_is_listed_and_leniency_is_read_by_style():
    w, ids = judged_world()
    out = no_answer_windows(w.stored, w.judgments, SUFF, STYLES, ALL, w.refused)
    assert [r["custom_id"] for r in out["listed"]] == [ids["hhr q001"], ids["masked q004"], ids["low q003"]]
    assert out["listed"][0] == {"custom_id": ids["hhr q001"], "question": "q001", "arm": HHR, "style": "how-to"}
    # Judged on no windows: hhr q001 (1), base q001 (0), hhr run 2 q002 (abstains), low q003 (1), masked q004 (1),
    # masked q006 (abstains), base q005 (no units: 0), base q002 (F unjudged: judged, and 0). Left out: bm25 (link 2
    # not judged), base q003 (C refused for budget: counted apart), masked q007 (a partly window).
    overall = out["overall"]
    assert (overall["judged"], overall["abstained"], overall["unjudged"], overall["budget_refused"]) == (8, 2, 1, 1)
    assert {k: overall[k] for k in ("n", "share", "lower", "lenient")} == lenient([1, 0, 1, 1, 0, 0])
    how_to = out["by_style"]["how-to"]
    assert (how_to["n"], how_to["judged"], how_to["abstained"], how_to["unjudged"]) == (3, 5, 2, 1)
    assert {k: how_to[k] for k in ("n", "share", "lower", "lenient")} == lenient([1, 0, 0])
    concept = out["by_style"]["concept"]
    assert {k: concept[k] for k in ("n", "share", "lower", "lenient")} == lenient([1, 1, 0])
    assert list(out["by_arm"]) == [HHR, BASE, MASKED, "hhr-4.8k-low"]  # params.CONDITIONS order
    assert out["by_arm"][BASE]["budget_refused"] == 1 and out["by_arm"][MASKED]["abstained"] == 1


@pytest.mark.parametrize("right, flagged", [(4, False), (5, True)])
def test_lenient_is_evaluate4s_wilson_rule_over_the_answers_that_dont_abstain(right, flagged):
    w = Judged()
    for i in range(43):  # 40 that answer, then 3 that abstain
        w.add(HHR, f"q{i:03d}", "core", c=C() if i < right else C(abstention="full") if i >= 40 else C({"N1": "no"}))
    styles = {f"q{i:03d}": "how-to" for i in range(43)}
    windows = {q: {c: {"answers": "no", "quote": ""} for c in S_CONDITIONS if c != MASKED} for q in styles}
    out = no_answer_windows(w.stored, w.judgments, {"windows": windows}, styles, ALL)
    assert len(out["listed"]) == right
    scores = [1] * right + [0] * (40 - right)
    assert {k: out["overall"][k] for k in ("n", "share", "lower", "lenient")} == lenient(scores)
    assert out["overall"]["lenient"] is flagged  # 5 of 40: the Wilson lower bound clears 0.05; 4 of 40 doesn't
    assert (out["overall"]["judged"], out["overall"]["abstained"]) == (43, 3)
    assert out["overall"]["lower"] == wilson_ci([1.0] * right + [0.0] * (40 - right))[1]


def test_the_masked_answers_by_s_class():
    w, ids = judged_world()
    out = masked_check(w.stored, w.judgments, SUFF, ALL, w.refused)
    assert (out["state"], out["drawn"], out["planned"]) == ("run", 4, params.MASKED_JUDGED)
    assert list(out["by_s"]) == ["partly", "no"]
    assert out["by_s"]["no"] == {"judged": 2, "sc": 1, "correct": 1, "abstained": 1, "unjudged": 0,
                                 "budget_refused": 0}
    # q005 conveys nothing; q007's F is unjudged: judged, SC 0, and correct by C alone.
    assert out["by_s"]["partly"] == {"judged": 2, "sc": 0, "correct": 1, "abstained": 0, "unjudged": 1,
                                     "budget_refused": 0}
    assert out["lenient"] == lenient([1])
    assert masked_check(w.stored, w.judgments, SUFF, ("core",), w.refused) == {"state": "not run"}


def test_an_unjudged_answer_is_judged_scores_0_and_keeps_the_other_judges_verdict():
    w = Judged()
    w.add(HHR, "q001", "core", c="unjudged")                                    # F supports it; C failed
    w.add(MASKED, "q004", "masked", f="unjudged")                               # C alone: correct
    w.add(MASKED, "q006", "masked", f="unjudged", c=C(abstention="full"))       # C's abstention still counts
    w.add(BASE, "q001", "core", f="refused")                                    # left out, whatever C says
    out = no_answer_windows(w.stored, w.judgments, SUFF, STYLES, ALL, w.refused)
    overall = out["overall"]
    assert out["listed"] == [] and (overall["judged"], overall["abstained"], overall["unjudged"],
                                    overall["budget_refused"]) == (3, 1, 3, 1)
    assert {k: overall[k] for k in ("n", "share", "lower", "lenient")} == lenient([0, 0])
    masked = masked_check(w.stored, w.judgments, SUFF, ALL, w.refused)
    assert masked["by_s"] == {"no": {"judged": 2, "sc": 0, "correct": 1, "abstained": 1, "unjudged": 2,
                                     "budget_refused": 0}}
    assert masked["lenient"] == lenient([0])


def test_masked_correct_is_c_alone():
    w = Judged()
    w.add(MASKED, "q004", "masked", f=F(u("U1", "unsupported")))
    by_s = masked_check(w.stored, w.judgments, SUFF, ALL)["by_s"]
    assert (by_s["no"]["judged"], by_s["no"]["sc"], by_s["no"]["correct"]) == (1, 0, 1)


def test_a_masked_answer_with_no_s_window_is_refused():
    w = Judged()
    w.add(MASKED, "q001", "masked")  # SUFF holds no masked window for q001
    with pytest.raises(ValueError, match="no masked window"):
        masked_check(w.stored, w.judgments, SUFF, ALL)


def test_malformed_answer_inputs_are_refused():
    w, ids = judged_world()
    with pytest.raises(ValueError, match="no style"):
        no_answer_windows(w.stored, w.judgments, SUFF, {"q002": "how-to"}, ALL, w.refused)
    with pytest.raises(ValueError, match="not one of the stored"):
        no_answer_windows({}, w.judgments, SUFF, STYLES, ALL, w.refused)
    twice = dict(w.judgments)
    key = ("F", ids["hhr q001"], "masked", None, 0)
    twice[key] = judgment(key, verdict=F(u("U1")))
    with pytest.raises(ValueError, match="judged as its own in both"):
        no_answer_windows(w.stored, twice, SUFF, STYLES, ALL, w.refused)
    no_f = {k: v for k, v in w.judgments.items() if k != ("F", ids["hhr q001"], "core", None, 0)}
    with pytest.raises(ValueError, match="no F judgment"):
        no_answer_windows(w.stored, no_f, SUFF, STYLES, ALL, w.refused)
    moved = dict(w.stored)
    s = moved[ids["masked q004"]]
    moved[ids["masked q004"]] = Stored(PlanLine(**{**s.line.to_json(), "condition": HHR}), s.answer, s.docs)
    with pytest.raises(ValueError, match="answers hhr-4.8k-med"):
        masked_check(moved, w.judgments, SUFF, ALL, w.refused)
    with pytest.raises(ValueError, match="still 'send'"):
        no_answer_windows(w.stored, w.judgments, SUFF, STYLES, ALL, ())


# ---------------------------------------------------------------------------------------------------- self-agreement


def self_world() -> tuple[Judged, list[str]]:
    w = Judged()
    pairs = [
        (F(u("U1"), u("U2", "partial"), u("U3")), F(u("U1"), u("U2", "unsupported"), u("U3")),
         C({"N1": "yes", "N2": "no"}), C({"N1": "yes", "N2": "partly"})),
        (F(u("U1")), F(u("U1", held=0, failed=1)), C(), C()),
        (F(u("U1")), "unjudged", C(), C({"N1": "no"})),
        (F(u("U1"), u("U2", "unsupported"), u("U3", "unsupported")),
         F(u("U1"), u("U2", "contradicted"), u("U3")), C(), "refused"),
    ]
    graded = []
    for n, (f0, f2, c0, c2) in enumerate(pairs, start=1):
        custom_id = w.add(HHR if n % 2 else BASE, f"q{n:03d}", "core", f=f0, c=c0, units=("U1", "U2", "U3")[:3])
        for judge, v in (("F", f2), ("C", c2)):
            key = (judge, custom_id, "self-agreement", None, 2)
            if v == "refused":
                w.judgments[key] = judgment(key, "send")
                w.refused.append(key)
            elif v == "unjudged":
                w.judgments[key] = judgment(key, "unjudged")
            else:
                w.judgments[key] = judgment(key, verdict=v)
        graded.append(custom_id)
    return w, graded


def test_self_agreement_per_unit_per_nugget_and_the_sc_flip_rate_by_hand():
    w, graded = self_world()
    out = self_agreement(graded, w.stored, w.judgments, ALL, w.refused)
    assert out["state"] == "run" and out["answers"] == 4
    # Labels change on q001's U2 and q004's U2 and U3; support flips on q002's U1 (same label, its quote fails the
    # second time: lost) and q004's U3 (gained). Supported at sample 0: q001's U1 and U3, q002's U1, q004's U1.
    # q003's F pair is incomplete (unjudged), and q004's C pair (refused for budget).
    assert out["units"] == {"n": 7, "agree": 4, "supported_flips": 2, "supported_first": 4, "supported_lost": 1,
                            "agreement": 4 / 7, "flip_rate": 2 / 7, "lost_rate": 1 / 4}
    assert out["nuggets"] == {"n": 4, "agree": 2, "agreement": 0.5}
    assert out["sc"] == {"n": 2, "flips": 1, "flip_rate": 0.5}
    assert out["excluded"] == {"F": {"unjudged": 1, "budget_refused": 0}, "C": {"unjudged": 0, "budget_refused": 1}}


def test_self_agreement_agrees_with_the_pilots_agreement_and_flip_rate():
    w, graded = self_world()
    out = self_agreement(graded, w.stored, w.judgments, ALL, w.refused)
    first, again, sc0, sc2 = [], [], [], []
    for custom_id in graded:
        f0, c0 = (w.judgments[(j, custom_id, "core", None, 0)] for j in ("F", "C"))
        f2, c2 = (w.judgments.get((j, custom_id, "self-agreement", None, 2)) for j in ("F", "C"))
        if f2.state == "verdict":
            first += [v.support for v in f0.verdict.units]
            again += [v.support for v in f2.verdict.units]
            if c2.state == "verdict":
                answer = w.stored[custom_id].answer
                sc0.append(outcome(answer, f0.verdict, c0.verdict).sc)
                sc2.append(outcome(answer, f2.verdict, c2.verdict).sc)
    assert out["units"]["agreement"] == agreement(first, again)
    assert out["sc"]["flip_rate"] == flip_rate(sc0, sc2)
    grades = {"answers": {**{c: {"support": {"units": {}}} for c in graded},
                          cid("nothing to grade"): {"support": None}}}
    assert self_agreement(graded_answers(grades), w.stored, w.judgments, ALL, w.refused) == out


def test_self_agreement_not_judged_is_not_run_and_bad_input_is_refused():
    w, graded = self_world()
    assert self_agreement(graded, w.stored, w.judgments, ("core", "link1-run2"), w.refused) == {"state": "not run"}
    with pytest.raises(ValueError, match="twice"):
        self_agreement(graded + graded[:1], w.stored, w.judgments, ALL, w.refused)
    with pytest.raises(ValueError, match="not one of the stored"):
        self_agreement([cid("nobody")], w.stored, w.judgments, ALL, w.refused)
    key = ("C", graded[1], "self-agreement", None, 2)
    with pytest.raises(ValueError, match="different nuggets"):
        self_agreement(graded, w.stored, {**w.judgments, key: judgment(key, verdict=C({"N7": "yes"}))}, ALL,
                       w.refused)
    no_f = {k: v for k, v in w.judgments.items() if k != ("F", graded[0], "core", None, 0)}
    with pytest.raises(ValueError, match="no F judgment in core, but the answer has units"):
        self_agreement(graded, w.stored, no_f, ALL, w.refused)


def test_a_graded_answer_with_no_units_has_no_f_and_scores_0_at_both_samples():
    w = Judged()
    custom_id = w.add(BASE, "q005", "core", f=None, units=())  # judging sends no F for an answer with no units
    key = ("C", custom_id, "self-agreement", None, 2)
    w.judgments[key] = judgment(key, verdict=C())
    out = self_agreement([custom_id], w.stored, w.judgments, ALL)
    assert (out["answers"], out["units"]["n"], out["units"]["agreement"]) == (1, 0, None)
    assert out["nuggets"] == {"n": 1, "agree": 1, "agreement": 1.0}
    assert out["sc"] == {"n": 1, "flips": 0, "flip_rate": 0.0}
    assert out["excluded"] == {"F": {"unjudged": 0, "budget_refused": 0}, "C": {"unjudged": 0, "budget_refused": 0}}
    stray = ("F", custom_id, "self-agreement", None, 2)
    with pytest.raises(ValueError, match="F re-judge of an answer with no units"):
        self_agreement([custom_id], w.stored, {**w.judgments, stray: judgment(stray, verdict=F())}, ALL)


# ---------------------------------------------------------------------------------------------------- determinism


def snapshot() -> str:
    """Every number this module computes on the toy data, as canonical JSON."""
    g = gate_world()
    s = shape_world()
    j, _ = judged_world()
    a, graded = self_world()
    agreeing = self_agreement(graded, a.stored, a.judgments, ALL, a.refused)
    out = {"tallies": g.tallies(),
           "shape": shape_claim_change(s.candidates, s.checks, s.judgments, s.refused, self_agreement=agreeing),
           "no_answer": no_answer_windows(j.stored, j.judgments, SUFF, STYLES, ALL, j.refused),
           "masked": masked_check(j.stored, j.judgments, SUFF, ALL, j.refused), "self": agreeing}
    return json.dumps(out, sort_keys=True, allow_nan=False)


def test_every_number_is_the_same_on_every_run_and_hash_seed():
    first = snapshot()
    assert snapshot() == first
    env = {**os.environ, "PYTHONPATH": str(STAGE), "PYTHONDONTWRITEBYTECODE": "1"}
    for seed in ("0", "random"):
        run = subprocess.run([sys.executable, "-c", "from tests.test_checks4 import snapshot; print(snapshot())"],
                             cwd=STAGE, env={**env, "PYTHONHASHSEED": seed}, capture_output=True, text=True,
                             check=True)
        assert run.stdout.strip() == first
