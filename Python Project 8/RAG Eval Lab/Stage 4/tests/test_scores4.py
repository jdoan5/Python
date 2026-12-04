"""scores4: each golden answer's scores and the chain arms' ArmScores, on toy answers and verdicts (invented text)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from raglab import evaluate4, params, scores4
from raglab.blocks import Citation
from raglab.grades import quotes_off
from raglab.judge import CorrectnessVerdict, SupportVerdict, UnitVerdict, outcome
from raglab.scores4 import BASE, BM25, HHR, Generated, chain_scores, generated, judging_state, score_answers
from raglab.units import Answer, Unit
from raglab.verdicts import Judgment

STAGE = Path(__file__).resolve().parents[1]
CORE, RUN2, LINK2, REF = "core", "link1-run2", "link2", "reference-check"

# ---------------------------------------------------------------------------------------------------- toys

CITE = (Citation(0, 0, 1, "A kite climbs when the line is let out slowly."),)
TEXT = {"cited": "A kite climbs when the line is let out slowly.",
        "uncited": "Most kites fly best in a steady breeze.",
        "code": "```text\nline: out slowly\n```",
        "heading": "## Launching a kite"}
LEVELS = {"supported": (True, "supported", 1, 0), "failed": (True, "supported", 0, 1),
          "partial": (True, "partial", 1, 0), "unsupported": (True, "unsupported", 0, 0),
          "contradicted": (True, "contradicted", 0, 0), "uncited": (True, "uncited", 0, 0),
          "n/a": (False, "n/a", 0, 0)}


def cid(condition: str, question: str, sample: int) -> str:
    return "r" + hashlib.sha256(f"{condition}|{question}".encode()).hexdigest()[:56] + f"s{sample:02d}"


def reply(*kinds: str, status: str = "ok", failed: int = 0, abstained: bool = False) -> Answer:
    """A parsed reply: one unit per kind ("cited", "uncited", "code" (a cited fence), "heading")."""
    units = tuple(Unit(f"U{n}", 0, len(TEXT[k]), TEXT[k], k == "code", () if k in ("uncited", "heading") else CITE)
                  for n, k in enumerate(kinds, start=1))
    text = params.ABSTENTION_SENTENCE if abstained else "\n".join(u.text for u in units)
    total = sum(len(u.citations) for u in units) + failed
    return Answer(text, status, "cyber" if status == "refused" else None, units, total, failed, abstained)


def f_verdict(answer: Answer, *levels: str) -> SupportVerdict:
    """F's verdict, one level per unit (LEVELS; "failed" is supported with every quote failing); by default each
    cited unit supported, each uncited one uncited and a heading no claim."""
    levels = levels or tuple("n/a" if u.text.startswith("#") else "supported" if u.citations else "uncited"
                             for u in answer.units)
    assert len(levels) == len(answer.units)
    return SupportVerdict(tuple(UnitVerdict(u.id, *LEVELS[lv], "") for u, lv in zip(answer.units, levels)), ())


def c_verdict(n1: str = "yes", contradiction: bool = False, claimed: bool | None = None, abstention: str = "none",
              resolves: str = "yes") -> CorrectnessVerdict:
    return CorrectnessVerdict({"N1": n1, "N2": "no"}, ("N1",), contradiction,
                              contradiction if claimed is None else claimed, abstention, resolves, ())


def questions(n: int) -> list:
    return [SimpleNamespace(id=f"q{i:03d}", target=f"guide/page{i // 2}#t") for i in range(1, n + 1)]


def put(t, judge: str, answered: str, item: str, verdict=None, state: str = "verdict") -> None:
    t.judgments[(judge, answered, item, None, 0)] = Judgment(judge, answered, item, None, state,
                                                             verdict if state == "verdict" else None)


def toy(n: int = 24, chain: dict | None = None, judged=(CORE, RUN2, LINK2), sc=lambda condition, q, sample: 1):
    """Every chain answer an ok reply with two cited units, both supported; C finds N1 "yes" exactly where
    sc(condition, question, sample) is 1. Every judged item's lines are judged."""
    t = SimpleNamespace(questions=questions(n), answers={}, judgments={}, judged=list(judged), refused=[])
    for condition, samples in (chain or {HHR: 3, BASE: 2, BM25: 1}).items():
        for q in t.questions:
            for sample in range(samples):
                add(t, condition, q.id, sample, c=c_verdict("yes" if sc(condition, q.id, sample) else "partly"))
    return t


def add(t, condition: str, question: str, sample: int, answer: Answer | None = None, status: str | None = None,
        f=None, c=None, f_state: str = "verdict", c_state: str = "verdict") -> str:
    """Put (or replace) one answer and, when its item is judged, the judgments it needs: F and C as given, or the
    defaults."""
    answer = reply("cited", "cited") if answer is None and status != "error" else answer
    g = Generated(cid(condition, question, sample), condition, question, sample,
                  status or (answer.status if answer is not None else "error"), answer)
    t.answers[g.custom_id] = g
    item = scores4.item_of(condition, sample)
    for judge in ("F", "C"):
        t.judgments.pop((judge, g.custom_id, item, None, 0), None)
    if item in t.judged and answer is not None and answer.status == "ok" and not answer.abstained:
        if answer.units and item != "closed-book":
            put(t, "F", g.custom_id, item, f if f is not None else f_verdict(answer), f_state)
        put(t, "C", g.custom_id, item, c if c is not None else c_verdict(), c_state)
    return g.custom_id


def skip(t, item: str) -> None:
    """The scope decision skips `item`: none of its judgments was made."""
    t.judged.remove(item)
    for key in [k for k in t.judgments if k[2] == item]:
        del t.judgments[key]


def padded(*kinds: str, failed: int = 1) -> Answer:
    """A reply with `failed` failing citations among 199 good ones beside its own: an arm stays under the stop."""
    return reply(*kinds, *["cited"] * 199, failed=failed)


def state(t):
    return judging_state(t.judgments, t.judged, t.refused)


def rows(t) -> dict[str, dict]:
    return {r["custom_id"]: r for r in scores4.answer_rows(score_answers(t.answers, state(t)))}


def chain(t, rebuilt=()):
    return chain_scores(t.questions, t.answers, state(t), rebuilt)


def per_q(x):
    return evaluate4._per_question(x)


# ---------------------------------------------------------------------------------------------------- answers


def test_each_answer_is_scored_by_the_item_that_judges_it():
    item = scores4.item_of
    assert item(HHR, 0) == item(BASE, 0) == "core" and item(HHR, 1) == item(BASE, 1) == "link1-run2"
    assert item(BM25, 0) == "link2" and item("closed-med", 0) == "closed-book"
    assert item("masked-4.8k-med", 0) == "masked"
    for c in ("base-4.8k-med-notitle", "hhr-4.8k-off", "hhr-4.8k-low", "hhr-4.8k-high", "hhr-9.6k-med", "hhr-2.4k-med",
              "hybrid-4.8k-med", "oracle-4.8k-med"):
        assert item(c, 0) == c and c in params.PRIORITY
    assert item(HHR, 2) is None and item("hhr-4.8k-xhigh", 0) is None and item("hhr-4.8k-max", 0) is None
    with pytest.raises(ValueError, match="isn't a Stage 4 condition"):
        item("hhr-4.8k-huge", 0)


def test_generated_joins_lines_statuses_and_replies_and_refuses_any_other_shape():
    line = lambda c, q, s: SimpleNamespace(custom_id=cid(c, q, s), condition=c, question=q, sample=s)  # noqa: E731
    lines = {cid(c, "q001", s): line(c, "q001", s) for c, s in ((HHR, 0), (HHR, 1), (BASE, 0))}
    a, b, e = (cid(c, "q001", s) for c, s in ((HHR, 0), (HHR, 1), (BASE, 0)))
    statuses = {a: "ok", b: "truncated", e: "error"}
    parsed = {a: reply("cited"), b: reply(status="truncated")}
    out = generated(lines, statuses, parsed)
    assert list(out) == sorted(lines) and out[e].answer is None and out[e].reply.status == "error"
    assert outcome(out[e].reply, None, None).sc == 0 and out[b].status == "truncated"
    bad = [({**statuses, "rx": "ok"}, parsed, "different answers"),
           (statuses, {**parsed, "ry": reply("cited")}, "no plan line"),
           ({**statuses, a: "empty"}, parsed, "parses as 'ok'"),
           ({**statuses, e: "ok"}, parsed, "has no record"),
           (statuses, {**parsed, e: reply("cited")}, "has no record"),
           ({**statuses, a: "lost"}, parsed, "isn't one of"),
           ({**statuses, b: "error"}, parsed, "has no record")]
    for s, p, match in bad:
        with pytest.raises(ValueError, match=match):
            generated(lines, s, p)
    with pytest.raises(ValueError, match="plan line is"):
        generated({a: line(HHR, "q001", 1), b: lines[b], e: lines[e]}, statuses, parsed)
    twin = SimpleNamespace(custom_id="rz", condition=HHR, question="q001", sample=0)
    with pytest.raises(ValueError, match="both"):
        generated({**lines, "rz": twin}, {**statuses, "rz": "ok"}, {**parsed, "rz": reply("cited")})
    for condition, sample, match in ((HHR, 3, "samples 0 to 2"), (BM25, 1, "samples 0 to 0"),
                                     ("nope", 0, "isn't a Stage 4 condition")):
        with pytest.raises(ValueError, match=match):
            Generated("rx", condition, "q001", sample, "ok", reply("cited"))


def test_every_answer_scores_exactly_as_judge_outcome_scores_it():
    t = toy(4, chain={HHR: 1, BASE: 1})
    cases = {  # question -> (reply, F levels, C verdict)
        "q001": (reply("cited", "cited"), ("supported", "supported"), c_verdict()),
        "q002": (reply("cited", "uncited"), ("supported", "uncited"), c_verdict()),
        "q003": (reply("cited", "heading"), ("failed", "n/a"), c_verdict(contradiction=False, claimed=True)),
        "q004": (reply("cited"), ("partial",), c_verdict(contradiction=True)),
    }
    more = {  # base's answers: more shapes
        "q001": (reply("cited"), ("contradicted",), c_verdict(abstention="full")),
        "q002": (reply("heading"), ("n/a",), c_verdict()),
        "q003": (reply("cited", "code"), ("supported", "supported"), c_verdict(n1="partly")),
        "q004": (reply("cited"), ("supported",), c_verdict(resolves="no")),
    }
    for condition, spec in ((HHR, cases), (BASE, more)):
        for q, (answer, levels, c) in spec.items():
            add(t, condition, q, 0, answer, f=f_verdict(answer, *levels), c=c)
    got = rows(t)
    for condition, spec in ((HHR, cases), (BASE, more)):
        for q, (answer, levels, c) in spec.items():
            r, o = got[cid(condition, q, 0)], outcome(answer, f_verdict(answer, *levels), c)
            assert (r["sc"], r["correct"], r["support_rate"], r["penalized"], r["abstained"]) == \
                (o.sc, o.correct, o.support_rate, o.penalized, o.abstained)
            assert r["f_state"] == r["c_state"] == "verdict" and r["units"] == len(answer.units)
    assert got[cid(HHR, "q001", 0)]["sc"] == 1 and got[cid(BASE, "q004", 0)]["sc"] == 1
    assert got[cid(BASE, "q001", 0)]["abstained"] and not got[cid(BASE, "q001", 0)]["code_abstained"]
    assert got[cid(BASE, "q001", 0)]["support_rate"] is None  # C's "full": an abstention has no claim rate


def test_code_scores_what_no_judge_is_asked_about():
    t = toy(6, chain={HHR: 3, BASE: 1})
    a = add(t, HHR, "q001", 0, reply("uncited", abstained=True))
    b = add(t, HHR, "q002", 0, reply(status="refused"))
    c = add(t, HHR, "q003", 0, reply("cited", status="truncated"))
    d = add(t, HHR, "q004", 0, reply(status="empty"))
    e = add(t, HHR, "q005", 0, status="error")
    f = add(t, HHR, "q006", 0, reply())  # ok, but nothing cut into a unit: F has nothing to judge
    run3 = cid(HHR, "q001", 2)
    got = rows(t)
    for x in (a, b, c, d, e):
        r = got[x]
        assert (r["f_state"], r["c_state"], r["sc"], r["correct"], r["penalized"]) == ("not-needed", "not-needed", 0,
                                                                                       0, 0)
        assert r["support_rate"] is None
    assert got[a]["code_abstained"] and got[a]["abstained"] and got[e]["status"] == "error" and got[e]["units"] == 0
    assert (got[f]["f_state"], got[f]["c_state"], got[f]["sc"], got[f]["correct"]) == ("not-needed", "verdict", 0, 1)
    assert (got[run3]["f_state"], got[run3]["sc"], got[run3]["correct"]) == ("not-judged", None, None)  # code only
    assert got[cid(HHR, "q001", 1)]["f_state"] == "verdict"
    skip(t, RUN2)
    got = rows(t)
    assert (got[cid(HHR, "q001", 1)]["f_state"], got[cid(HHR, "q001", 1)]["c_state"]) == ("not-judged", "not-judged")
    assert got[cid(HHR, "q001", 1)]["support_rate"] is None and got[b]["sc"] == 0  # code's scores need no judge


def test_the_closed_book_control_and_the_masked_draw():
    t = toy(3, chain={HHR: 1, BASE: 1}, judged=(CORE, "closed-book", "masked"))
    closed = add(t, "closed-med", "q001", 0, reply("uncited", "uncited"), c=c_verdict())
    drawn = add(t, "masked-4.8k-med", "q002", 0, reply("cited"))
    undrawn = cid("masked-4.8k-med", "q003", 0)
    t.answers[undrawn] = Generated(undrawn, "masked-4.8k-med", "q003", 0, "ok", reply("cited"))  # no line: not drawn
    got = rows(t)
    assert (got[closed]["f_state"], got[closed]["c_state"], got[closed]["sc"], got[closed]["correct"]) == \
        ("not-needed", "verdict", 0, 1)  # C alone: correct, never SC
    assert (got[drawn]["f_state"], got[drawn]["sc"]) == ("verdict", 1)
    assert (got[undrawn]["f_state"], got[undrawn]["c_state"], got[undrawn]["sc"]) == ("not-judged", "not-judged", None)
    half = add(t, "masked-4.8k-med", "q001", 0, reply("cited"))
    del t.judgments[("F", half, "masked", None, 0)]  # drawn, since C judged it: F's judgment is missing
    with pytest.raises(ValueError, match="has no such judgment"):
        rows(t)
    del t.judgments[("C", half, "masked", None, 0)]
    assert (rows(t)[half]["f_state"], rows(t)[half]["c_state"]) == ("not-judged", "not-judged")
    skip(t, "masked")
    assert rows(t)[drawn]["f_state"] == "not-judged" and rows(t)[drawn]["sc"] is None
    skip(t, "closed-book")
    assert rows(t)[closed]["c_state"] == "not-judged" and rows(t)[closed]["correct"] is None


def test_a_closed_book_row_has_no_penalized_score():
    t = toy(3, chain={HHR: 1, BASE: 1}, judged=(CORE, "closed-book"))
    right = add(t, "closed-med", "q001", 0, reply("uncited", "uncited"), c=c_verdict())
    wrong = add(t, "closed-med", "q002", 0, reply("uncited"), c=c_verdict(n1="no", contradiction=True))
    refused = add(t, "closed-med", "q003", 0, reply(status="refused"))
    chained = add(t, HHR, "q002", 0, reply("uncited"), c=c_verdict(n1="no", contradiction=True))
    got = rows(t)
    # F never sees a closed-book answer: its SC is 0 and C's correct stands, but S3 (-1 for an uncited claim) is unknown
    assert [(got[x]["sc"], got[x]["correct"], got[x]["penalized"]) for x in (right, wrong, refused)] == \
        [(0, 1, None), (0, 0, None), (0, 0, None)]
    assert (got[chained]["sc"], got[chained]["correct"], got[chained]["penalized"]) == (0, 0, -1)  # F judged it


def test_unjudged_scores_zero_and_budget_refused_is_left_out():
    t = toy(4, chain={HHR: 2, BASE: 2})
    f_unj = add(t, HHR, "q001", 0, f_state="unjudged")
    c_unj = add(t, HHR, "q002", 0, c_state="unjudged")
    refused = add(t, BASE, "q003", 1, c_state="send")
    t.refused.append(["C", refused, RUN2, None, 0])  # a JSON list, as the SEALED file holds it
    got = rows(t)
    scores = lambda r: (r["sc"], r["correct"], r["support_rate"], r["penalized"])  # noqa: E731
    assert scores(got[f_unj]) == (0, 1, None, 0) and scores(got[c_unj]) == (0, 0, 1.0, 0)
    r = got[refused]
    assert (r["f_state"], r["c_state"], r["sc"], r["correct"], r["penalized"]) == ("verdict", "budget-refused", None,
                                                                                   None, None)
    assert r["support_rate"] == 1.0  # F's own verdict still stands
    counts = scores4.state_counts(list(got.values()))
    assert counts[HHR]["sc_unjudged"] == 2 and counts[BASE]["sc_unjudged"] == 0
    assert counts[BASE]["c_state"]["budget-refused"] == 1 and counts[HHR]["f_state"]["unjudged"] == 1


def test_the_judging_state_is_checked():
    t = toy(2, chain={HHR: 1, BASE: 1})
    a = cid(HHR, "q001", 0)
    with pytest.raises(ValueError, match="doesn't judge the core"):
        judging_state(t.judgments, [RUN2], [])
    with pytest.raises(ValueError, match="distinct scope items"):
        judging_state(t.judgments, [CORE, CORE], [])
    with pytest.raises(ValueError, match="distinct scope items"):
        judging_state(t.judgments, [CORE, "timing"], [])
    with pytest.raises(ValueError, match="isn't a judgment key"):
        judging_state({("F", a, CORE, None): t.judgments[("F", a, CORE, None, 0)]}, [CORE], [])
    with pytest.raises(ValueError, match="not that key's"):
        judging_state({("C", a, CORE, None, 0): t.judgments[("F", a, CORE, None, 0)]}, [CORE], [])
    with pytest.raises(ValueError, match="unknown judgment state"):
        judging_state({("F", a, CORE, None, 0): Judgment("F", a, CORE, None, "lost")}, [CORE], [])
    with pytest.raises(ValueError, match="which wasn't judged"):
        judging_state(t.judgments, [CORE], [("F", a, LINK2, None, 0)])
    with pytest.raises(ValueError, match="in state 'verdict'"):
        judging_state(t.judgments, [CORE], [("F", a, CORE, None, 0)])
    with pytest.raises(ValueError, match="no judgment of the list"):
        judging_state(t.judgments, [CORE], [("F", "rnope", CORE, None, 0)])


def test_scoring_refuses_judging_it_cant_trust():
    t = toy(2, chain={HHR: 1, BASE: 1})
    a = cid(HHR, "q001", 0)
    missing = dict(t.judgments)
    del missing[("C", a, CORE, None, 0)]
    with pytest.raises(ValueError, match="has no such judgment"):
        score_answers(t.answers, judging_state(missing, [CORE], []))
    neither = {k: j for k, j in t.judgments.items() if k[1] != a}  # only the masked item's draw may lack both
    with pytest.raises(ValueError, match="has no such judgment"):
        score_answers(t.answers, judging_state(neither, [CORE], []))
    waiting = {**t.judgments, ("C", a, CORE, None, 0): Judgment("C", a, CORE, None, "send")}
    with pytest.raises(ValueError, match="still 'send'"):
        score_answers(t.answers, judging_state(waiting, [CORE], []))
    wrong = Judgment("C", a, CORE, None, "verdict", f_verdict(reply("cited")))
    swapped = {**t.judgments, ("C", a, CORE, None, 0): wrong}
    with pytest.raises(ValueError, match="check_correctness"):
        score_answers(t.answers, judging_state(swapped, [CORE], []))
    other = {**t.judgments, ("F", a, CORE, None, 0): Judgment("F", a, CORE, None, "verdict", f_verdict(reply("cited")))}
    with pytest.raises(ValueError, match="belongs to another answer"):
        score_answers(t.answers, judging_state(other, [CORE], []))
    low = add(t, "hhr-4.8k-low", "q001", 0)
    assert score_answers(t.answers, state(t))[low].f_state == "not-judged"
    put(t, "F", low, "hhr-4.8k-low", f_verdict(t.answers[low].answer))  # a verdict in an item the scope rule skipped
    with pytest.raises(ValueError, match="skipped"):
        score_answers(t.answers, state(t))
    put(t, "F", low, "hhr-4.8k-low", state="unjudged")  # settled unjudged in a skipped item: refused too
    with pytest.raises(ValueError, match="skipped"):
        score_answers(t.answers, state(t))
    put(t, "F", low, "hhr-4.8k-low", state="send")  # a line listed but never sent: not judged
    assert score_answers(t.answers, state(t))[low].f_state == "not-judged"


# ---------------------------------------------------------------------------------------------------- the chain


def test_run_2_counts_only_when_judged_whole():
    t = toy(6)
    assert scores4.judged_runs(state(t)) == 2 and chain(t).report["run2"] == "whole"
    add(t, HHR, "q002", 1, f_state="unjudged")  # failed twice: still judged, so run 2 stays whole
    built = chain(t)
    assert built.arms[HHR].runs == built.arms[BASE].runs == 2 and built.arms[HHR].unjudged_f[1, 1]
    refused = add(t, BASE, "q004", 1, f_state="send")
    t.refused.append(("F", refused, RUN2, None, 0))
    built = chain(t)
    assert scores4.judged_runs(state(t)) == 1 and built.report["run2"] == "exploratory"
    assert built.arms[HHR].runs == built.arms[BASE].runs == 1 and not built.arms[HHR].unjudged_f.any()
    t.refused.clear()
    skip(t, RUN2)
    assert scores4.judged_runs(state(t)) == 1 and chain(t).report["run2"] == "not judged"


def test_the_arms_are_98_questions_by_judged_runs_in_sample_order_and_link_2_pairs_hhr_run_1():
    rng = np.random.default_rng(7)
    wins = {(c, f"q{i:03d}", s): int(rng.random() < p) for c, p in ((BASE, 0.25), (HHR, 0.6), (BM25, 0.3))
            for i in range(1, 99) for s in range(3)}
    t = toy(98, sc=lambda c, q, s: wins[(c, q, s)] if not (c == HHR and s == 1) else 0)  # hhr's run 2 differs
    built = chain(t)
    hhr, base, bm25 = built.arms[HHR], built.arms[BASE], built.arms[BM25]
    assert hhr.sc.shape == base.sc.shape == (98, 2) and bm25.sc.shape == (98, 1)
    assert [hhr.sc[i, 0] for i in range(98)] == [wins[(HHR, f"q{i:03d}", 0)] for i in range(1, 99)]
    assert not hhr.sc[:, 1].any() and hhr.sc_rekeyed is None and built.reference_check == "not needed"
    out = evaluate4.confirmatory(t.questions, built.arms, built.reference_check)
    link2 = out["chain"][1]
    paired = evaluate4._test(t.questions, bm25.sc[:, 0], hhr.sc[:, 0])
    both = evaluate4._test(t.questions, bm25.sc[:, 0], per_q(hhr.sc))
    assert (link2["delta"], link2["p"]) == (paired["delta"], paired["p"]) and link2["judged_runs"] == 1
    assert both["delta"] != paired["delta"]
    assert out["chain"][0]["judged_runs"] == 2


def test_heading_bm25_is_an_arm_only_when_link_2_was_judged_and_nothing_of_it_refused():
    t = toy(6, judged=(CORE, RUN2))
    built = chain(t)
    assert BM25 not in built.arms and built.report["link2"] == "not judged"
    assert evaluate4.confirmatory(t.questions, built.arms)["chain"][1]["verdict"].startswith("not run")
    t = toy(6)
    refused = add(t, BM25, "q003", 0, c_state="send")
    t.refused.append(("C", refused, LINK2, None, 0))
    built = chain(t)
    assert BM25 not in built.arms and built.report["link2"] == "budget-refused"
    t.refused.clear()
    add(t, BM25, "q003", 0)
    assert chain(t).report["link2"] == "judged" and chain(t).arms[BM25].runs == 1


def test_a_core_judgment_refused_for_budget_stops_scoring():
    t = toy(4)
    refused = add(t, HHR, "q002", 0, f_state="send")
    t.refused.append(("F", refused, CORE, None, 0))
    with pytest.raises(ValueError, match="core judgment was refused for budget"):
        chain(t)
    r = rows(t)[refused]  # its row still says what happened, and scores nothing that needs F
    assert (r["f_state"], r["c_state"], r["sc"], r["penalized"], r["correct"], r["support_rate"]) == \
        ("budget-refused", "verdict", None, None, 1, None)
    add(t, HHR, "q002", 0)
    t.refused.clear()
    planted = ("F", cid(BASE, "q003", 0), CORE, "swap-lexical:U1", 0)  # a swap the gate selected, never sent
    t.judgments[planted] = Judgment(*planted[:4], "send")
    assert chain(t).report["judged_runs"] == 2
    t.refused.append(planted)
    with pytest.raises(ValueError, match="swaps and plants included"):
        chain(t)


def test_the_arms_flags_rates_and_quote_relaxed_scores():
    t = toy(6, chain={HHR: 1, BASE: 1, BM25: 1}, judged=(CORE,))
    add(t, HHR, "q001", 0, f_state="unjudged")
    add(t, HHR, "q002", 0, c_state="unjudged")
    add(t, BASE, "q003", 0, padded("cited"))
    failed = reply("cited", "cited")
    add(t, BASE, "q004", 0, failed, f=f_verdict(failed, "supported", "failed"))
    add(t, BASE, "q005", 0, reply("heading"), f=f_verdict(reply("heading"), "n/a"))
    claimed = reply("cited")
    add(t, HHR, "q006", 0, claimed, c=c_verdict(contradiction=False, claimed=True))  # a quote-failed contradiction
    built = chain(t)
    hhr, base = built.arms[HHR], built.arms[BASE]
    assert hhr.unjudged_f[:, 0].tolist() == [True, False, False, False, False, False]
    assert hhr.unjudged_c[:, 0].tolist() == [False, True, False, False, False, False]
    assert base.lost_citation[:, 0].tolist() == [False, False, True, False, False, False]
    assert hhr.sc[0, 0] == hhr.sc[1, 0] == 0 and np.isnan(hhr.support_rate[0, 0]) and hhr.support_rate[1, 0] == 1.0
    assert np.isnan(base.support_rate[4, 0]) and base.sc[4, 0] == 0  # no claim: no rate, and no SC
    assert (base.sc[3, 0], base.sc_quote_relaxed[3, 0], base.support_rate[3, 0]) == (0, 1, 0.5)
    assert hhr.sc[5, 0] == hhr.sc_quote_relaxed[5, 0] == 1  # C's contradiction quote is never relaxed here
    # The quote-relaxed SC is grades.quotes_off's F relaxation, the same code part 3 uses.
    f = f_verdict(failed, "supported", "failed")
    assert outcome(failed, quotes_off(f, None)[0], c_verdict()).sc == base.sc_quote_relaxed[3, 0]
    for x in (hhr, base):
        assert x.sc.dtype == float and x.unjudged_f.dtype == bool and np.isfinite(x.sc).all()
    out = evaluate4.confirmatory(t.questions, built.arms)
    assert out["chain"][0]["unjudged"] == {BASE: 1, HHR: 2}


def test_the_reference_check_is_not_needed_run_or_not_run():
    t = toy(6, judged=(CORE, RUN2, REF))
    assert chain(t).reference_check == "not needed" and chain(t).arms[HHR].sc_rekeyed is None
    for q in ("q002", "q005"):  # the rebuilt keys: hhr's answers convey N1 against them, base's don't
        for arm, sample in ((HHR, 0), (HHR, 1), (BASE, 0), (BASE, 1)):
            put(t, "C", cid(arm, q, sample), REF, c_verdict("yes" if arm == HHR else "no"))
    for arm in (BASE, HHR):
        add(t, arm, "q002", 0, c=c_verdict("partly"))
    put(t, "C", cid(BASE, "q005", 1), REF, state="unjudged")
    built = chain(t, rebuilt=["q005", "q002"])
    hhr, base = built.arms[HHR], built.arms[BASE]
    assert built.reference_check == "run" and built.report["rebuilt"] == ["q002", "q005"]
    assert built.report["rekeyed_unjudged"] == 1 and BM25 not in built.arms
    assert hhr.sc_rekeyed.shape == (6, 2) and hhr.sc_rekeyed[1].tolist() == [1, 1] and hhr.sc[1].tolist() == [0, 1]
    assert base.sc_rekeyed[1].tolist() == [0, 0] and base.sc_rekeyed[4].tolist() == [0, 0]
    keep = [0, 2, 3, 5]
    assert (hhr.sc_rekeyed[keep] == hhr.sc[keep]).all() and (base.sc_rekeyed[keep] == base.sc[keep]).all()
    assert all(v[arm].sc_rekeyed is None for v in built.variants.values() for arm in v)
    out = evaluate4.confirmatory(t.questions, built.arms, built.reference_check)
    assert out["chain"][0]["reference_check"]["state"] == "run"
    t.refused.append(("C", cid(HHR, "q005", 1), REF, None, 0))
    put(t, "C", cid(HHR, "q005", 1), REF, state="send")
    assert chain(t, rebuilt=["q002", "q005"]).reference_check == "not run"  # a re-judge refused for budget
    t.refused.clear()
    skip(t, REF)
    built = chain(t, rebuilt=["q002", "q005"])
    assert built.reference_check == "not run" and built.arms[HHR].sc_rekeyed is None
    with pytest.raises(ValueError, match="aren't the questions scored"):
        chain(t, rebuilt=["q099"])


def test_the_rekeyed_sc_keeps_the_quote_requirement():
    t = toy(4, judged=(CORE, RUN2, REF))
    failed = reply("cited", "cited")
    add(t, HHR, "q002", 0, failed, f=f_verdict(failed, "supported", "failed"))
    for arm, sample in ((HHR, 0), (HHR, 1), (BASE, 0), (BASE, 1)):
        put(t, "C", cid(arm, "q002", sample), REF, c_verdict("yes"))
    built = chain(t, rebuilt=["q002"])
    assert built.reference_check == "run" and built.arms[HHR].sc_quote_relaxed[1].tolist() == [1, 1]
    assert built.arms[HHR].sc_rekeyed[1].tolist() == [0, 1]  # the failed quote still fails against the rebuilt key


def test_the_variants_rescore_code_units_uncited_units_and_resolves():
    t = toy(6, chain={HHR: 1, BASE: 1}, judged=(CORE,))
    code_wrong = reply("cited", "code")
    add(t, HHR, "q001", 0, code_wrong, f=f_verdict(code_wrong, "supported", "unsupported"))
    all_code = reply("code")
    add(t, HHR, "q002", 0, all_code)
    uncited = reply("cited", "uncited")
    add(t, HHR, "q003", 0, uncited)
    only_uncited = reply("uncited", "uncited")
    add(t, HHR, "q004", 0, only_uncited)
    add(t, HHR, "q005", 0, c=c_verdict(resolves="partly"))
    add(t, HHR, "q006", 0, c=c_verdict(n1="partly", resolves="partly"))
    built = chain(t)
    sc = lambda v: built.variants[v][HHR].sc[:, 0].tolist()  # noqa: E731
    assert built.arms[HHR].sc[:, 0].tolist() == [0, 1, 0, 0, 1, 0]
    assert sc(scores4.CODE_UNITS_OUT) == [1, 0, 0, 0, 1, 0]  # all code: no claim left, so no SC
    assert sc(scores4.UNCITED_ASIDE) == [0, 1, 1, 0, 1, 0]  # only uncited claims: none left, SC 0
    assert sc(scores4.RESOLVES_YES) == [0, 1, 0, 0, 0, 0]
    resolves = built.variants[scores4.RESOLVES_YES][HHR]
    assert resolves.correct[4, 0] == 0 and resolves.penalized[4, 0] == 0 and built.arms[HHR].penalized[4, 0] == 1
    aside = built.variants[scores4.UNCITED_ASIDE][HHR]
    assert aside.support_rate[2, 0] == 1.0 and built.arms[HHR].support_rate[2, 0] == 0.5
    assert np.isnan(aside.support_rate[3, 0])
    for v in scores4.VARIANTS:
        x, primary = built.variants[v][HHR], built.arms[HHR]
        assert (x.unjudged_f == primary.unjudged_f).all() and (x.lost_citation == primary.lost_citation).all()
    with pytest.raises(ValueError, match="unknown variant"):
        score_answers(t.answers, state(t))[cid(HHR, "q001", 0)].outcome("quotes everywhere")


def test_the_chain_refuses_missing_or_unknown_questions():
    t = toy(4)
    del t.answers[cid(BASE, "q003", 1)]
    with pytest.raises(ValueError, match="no finite score for q003 at sample 1"):
        chain(t)
    t = toy(4)
    with pytest.raises(ValueError, match="isn't one of the questions scored"):
        chain_scores(t.questions[:3], t.answers, state(t), ())
    with pytest.raises(ValueError, match="distinct ids"):
        chain_scores(t.questions + t.questions[:1], t.answers, state(t), ())
    with pytest.raises(ValueError, match="distinct ids"):
        chain_scores([], t.answers, state(t), ())
    skip(t, RUN2)
    del t.answers[cid(BM25, "q002", 0)]
    with pytest.raises(ValueError, match="bm25-4.8k-med's sc has no finite score for q002 at sample 0"):
        chain(t)


def test_more_than_half_a_percent_of_an_arms_citations_failing_stops_the_stage():
    t = toy(4, chain={HHR: 1, BASE: 1}, judged=(CORE,))
    many = reply(*["cited"] * 99, failed=1)  # 1 of 100 + the arm's other citations: under 0.5% for hhr...
    add(t, HHR, "q001", 0, many)
    counts = scores4.citation_counts(t.answers)
    assert counts[HHR] == (1, 100 + 6) and counts[BASE] == (0, 8)
    assert evaluate4.citation_failure_stop(counts) == [HHR]  # 1/106 > 0.5%
    with pytest.raises(ValueError, match="hhr-4.8k-med failed their check"):
        chain(t)
    add(t, HHR, "q001", 0, reply(*["cited"] * 199, failed=1))  # 1 of 206: 0.49%, under the stop
    assert evaluate4.citation_failure_stop(scores4.citation_counts(t.answers)) == []
    assert chain(t).arms[HHR].lost_citation[0, 0]
    t200 = toy(1, chain={HHR: 1}, judged=(CORE,))  # exactly 0.5% doesn't stop: more than 0.5% does
    add(t200, HHR, "q001", 0, reply(*["cited"] * 199, failed=1))
    assert scores4.citation_counts(t200.answers)[HHR] == (1, 200)
    assert evaluate4.citation_failure_stop(scores4.citation_counts(t200.answers)) == []


def test_state_counts_report_each_arm_and_where_c_and_the_code_flag_disagree():
    t = toy(3, chain={HHR: 1, BASE: 1}, judged=(CORE,))
    add(t, HHR, "q001", 0, reply("uncited", abstained=True))
    add(t, HHR, "q002", 0, c=c_verdict(abstention="full"))
    add(t, BASE, "q002", 0, padded("cited"))  # one of its citations failed its check
    add(t, BASE, "q003", 0, status="error")
    counts = scores4.state_counts(scores4.answer_rows(score_answers(t.answers, state(t))))
    assert list(counts) == [HHR, BASE]
    assert counts[HHR]["code_abstained"] == 1 and counts[HHR]["abstained_by_c_only"] == 1
    assert counts[BASE]["lost_citation"] == 1 and counts[HHR]["lost_citation"] == 0
    assert counts[HHR]["f_state"] == {"verdict": 2, "unjudged": 0, "budget-refused": 0, "not-judged": 0,
                                      "not-needed": 1}
    assert counts[BASE]["status"]["error"] == 1 and counts[BASE]["answers"] == 3
    with pytest.raises(ValueError, match="unknown arms"):
        scores4.state_counts([{"condition": "hhr-4.8k-huge"}])


def snapshot() -> str:
    """Every number of a varied toy chain, as one SHA-256: rows, report, and every array of every ArmScores."""
    rng = np.random.default_rng(11)
    wins = {(c, f"q{i:03d}", s): int(rng.random() < 0.5) for c in (HHR, BASE, BM25) for i in range(1, 31)
            for s in range(3)}
    t = toy(30, judged=(CORE, RUN2, LINK2, REF), sc=lambda c, q, s: wins[(c, q, s)])
    add(t, HHR, "q001", 0, f_state="unjudged")
    add(t, BASE, "q002", 1, padded("cited", "uncited"))
    add(t, HHR, "q003", 1, reply("cited", "code"), c=c_verdict(resolves="no"))
    for arm, sample in ((HHR, 0), (HHR, 1), (BASE, 0), (BASE, 1)):
        put(t, "C", cid(arm, "q004", sample), REF, c_verdict("yes"))
    built = chain(t, rebuilt=["q004"])
    arrays = {f"{name}/{arm}/{field}": np.where(np.isnan(x), -1, x).tolist() if x.dtype == float else x.tolist()
              for name, arms in (("primary", built.arms), *built.variants.items()) for arm, a in arms.items()
              for field, x in vars(a).items() if x is not None}
    body = {"rows": scores4.answer_rows(score_answers(t.answers, state(t))), "report": built.report,
            "reference_check": built.reference_check, "arrays": arrays}
    return hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()


def test_every_number_is_json_ready_and_the_same_on_every_run_and_hash_seed():
    here = snapshot()
    assert snapshot() == here
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
    env.update({"PYTHONPATH": str(STAGE), "PYTHONDONTWRITEBYTECODE": "1"})
    for seed in ("0", "random"):
        run = subprocess.run([sys.executable, "-c", "from tests.test_scores4 import snapshot; print(snapshot())"],
                             cwd=STAGE, env={**env, "PYTHONHASHSEED": seed}, capture_output=True, text=True,
                             timeout=300)
        assert run.returncode == 0, run.stderr
        assert run.stdout.strip() == here
