"""robustness: link 1's sensitivity tests and the fixed robustness table, on synthetic scores and on a toy chain."""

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

from raglab import evaluate4, robustness, scores4
from raglab.evaluate import _verdict
from raglab.evaluate4 import ArmScores, confirmatory
from raglab.robustness import (ALTERNATIVES, CAPPED, LINK2_REFUSED, PER_PAGE, QUOTE_RELAXED, REFERENCE,
                               REJECTED_KEYS, ROWS, UNJUDGED, alternative_questions, capped_questions, link2_verdict,
                               sensitivity, table)
from raglab.scores4 import BASE, BM25, HHR, VARIANTS

STAGE = Path(__file__).resolve().parents[1]
N = 98


def questions(n: int = N) -> list:
    """Questions with distinct targets, at most two to a target page."""
    return [SimpleNamespace(id=f"q{i:03d}", target=f"guide/page{i // 2}#t{i}") for i in range(1, n + 1)]


def arm(sc, relaxed=None, rekeyed=None, unjudged=None, lost=None) -> ArmScores:
    sc = np.asarray(sc, float)
    sc = sc[:, None] if sc.ndim == 1 else sc
    z = np.zeros(sc.shape, bool)
    shaped = lambda x: None if x is None else np.asarray(x, float).reshape(sc.shape)  # noqa: E731
    return ArmScores(sc=sc, correct=sc.copy(), support_rate=sc.copy(), penalized=2 * sc - 1,
                     sc_quote_relaxed=sc.copy() if relaxed is None else shaped(relaxed),
                     unjudged_f=z.copy() if unjudged is None else np.asarray(unjudged, bool).reshape(sc.shape),
                     unjudged_c=z.copy(), lost_citation=z.copy() if lost is None else np.asarray(lost, bool).reshape(
                         sc.shape), sc_rekeyed=shaped(rekeyed))


def scores(seed: int = 3, n: int = N, runs: int = 1, gain: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
    """The baseline's and hhr's SC: hhr wins on about `gain` of the baseline's misses."""
    rng = np.random.default_rng(seed)
    base = (rng.random((n, runs)) < 0.3).astype(float)
    return base, np.maximum(base, (rng.random((n, runs)) < gain).astype(float))


def same_variants(arms: dict) -> dict:
    return {v: {BASE: arms[BASE], HHR: arms[HHR]} for v in VARIANTS}


def full(qs, arms, variants=None, reference_check="not needed", rejected=(), alternatives=(), capped=()):
    return table(qs, arms, variants or same_variants(arms), reference_check, rejected=list(rejected),
                 alternatives=list(alternatives), capped=list(capped))


def rows_by_name(rows: list[dict]) -> dict[str, dict]:
    return {r["row"]: r for r in rows}


def link1(qs, base_sc, hhr_sc) -> dict:
    return evaluate4._test(qs, evaluate4._per_question(base_sc), evaluate4._per_question(hhr_sc))


# ---------------------------------------------------------------------------------------------------- the table


def test_the_table_always_prints_the_same_ten_rows_in_the_plans_order():
    assert ROWS == ("unjudged worst and best case", "quote-relaxed", "code units left out", "uncited units set aside",
                    "keys the grader rejected left out", "the reference check",
                    "questions whose essential nuggets rest on alternatives or trimming left out",
                    "correctness also requiring resolves = yes",
                    "questions left out where a chain window holds at least 25% of a section the cap removed",
                    "per page")
    assert (ROWS[2], ROWS[3], ROWS[7]) == VARIANTS
    qs = questions()
    base, hhr = scores()
    rows = full(qs, {BASE: arm(base), HHR: arm(hhr)})
    assert [r["row"] for r in rows] == list(ROWS)
    assert all(r["state"] in robustness.STATES for r in rows)
    got = rows_by_name(rows)
    assert got[REFERENCE] == {"row": REFERENCE, "state": "not needed", "questions": N}
    assert all(r["questions"] == N for r in rows)
    primary = link1(qs, base, hhr)
    for name in (QUOTE_RELAXED, *VARIANTS, REJECTED_KEYS, ALTERNATIVES, CAPPED):  # nothing changed, nothing left out
        assert (got[name]["test"]["delta"], got[name]["test"]["p"]) == (primary["delta"], primary["p"])
    assert got[UNJUDGED]["worst"]["delta"] == got[UNJUDGED]["best"]["delta"] == primary["delta"]
    json.dumps(rows, allow_nan=False)


def test_sensitivity_agrees_with_confirmatory_wherever_confirmatory_computes_the_same_test():
    qs = questions()
    base, hhr = scores(seed=5)
    rng = np.random.default_rng(9)
    lost = rng.random((N, 1)) < 0.05
    unjudged = rng.random((N, 1)) < 0.05
    relaxed = np.maximum(hhr, rng.random((N, 1)) < 0.1)
    rekeyed = np.where(rng.random((N, 1)) < 0.1, 1 - hhr, hhr)
    arms = {BASE: arm(base, lost=lost, rekeyed=base), HHR: arm(hhr, relaxed=relaxed, unjudged=unjudged,
                                                               rekeyed=rekeyed)}
    out = confirmatory(qs, arms, "run")["chain"][0]
    assert out["verdict"].startswith("supported") and "worst_case" in out and "quote_relaxed" in out
    s = sensitivity(qs, arms, "run")
    assert s["unjudged"] == out["unjudged"] == {BASE: int(lost.sum()), HHR: int(unjudged.sum())}
    for name in ("worst_case", "quote_relaxed"):
        assert (s[name]["delta"], s[name]["p"]) == (out[name]["delta"], out[name]["p"])
    ref = s["reference_check"]
    assert ref["state"] == "run" and (ref["test"]["delta"], ref["test"]["p"]) == (out["reference_check"]["delta"],
                                                                                  out["reference_check"]["p"])
    got = rows_by_name(full(qs, arms, reference_check="run"))
    assert got[UNJUDGED]["answers"] == out["unjudged"] and got[UNJUDGED]["worst"] == s["worst_case"]
    assert got[QUOTE_RELAXED]["test"] == s["quote_relaxed"] and got[REFERENCE]["test"] == ref["test"]
    assert got[QUOTE_RELAXED]["changed"] == {BASE: 0, HHR: int((relaxed != hhr).sum())}
    assert got[REFERENCE]["changed"] == {BASE: 0, HHR: int((rekeyed != hhr).sum())}
    page = got[PER_PAGE]["test"]
    assert (page["delta"], page["lo"], page["hi"], page["p"]) == (out["delta"], *out["page_level"].values())
    assert page["verdict"] == _verdict(out["delta"], out["page_level"]["hi"], out["page_level"]["p"], 1)
    assert got[PER_PAGE]["pages"] == 50


def test_both_arms_relaxed_and_rekeyed_scores_are_read():
    qs = questions()
    base, hhr = scores(seed=5)
    i = np.arange(N)[:, None]
    relaxed = np.where(i % 7 == 0, 1.0, base)  # the baseline's failed quotes, counted as supported
    rekeyed = np.where(i % 5 == 0, 1.0 - base, base)  # the baseline's answers C re-judged differently
    assert (relaxed != base).any() and (rekeyed != base).any()
    arms = {BASE: arm(base, relaxed=relaxed, rekeyed=rekeyed), HHR: arm(hhr, rekeyed=hhr)}
    out = confirmatory(qs, arms, "run")["chain"][0]
    assert out["verdict"].startswith("supported") and "quote_relaxed" in out
    s = sensitivity(qs, arms, "run")
    assert (s["quote_relaxed"]["delta"], s["quote_relaxed"]["p"]) == (out["quote_relaxed"]["delta"],
                                                                      out["quote_relaxed"]["p"])
    ref = s["reference_check"]["test"]
    assert (ref["delta"], ref["p"]) == (out["reference_check"]["delta"], out["reference_check"]["p"])
    got = rows_by_name(full(qs, arms, reference_check="run"))
    assert got[QUOTE_RELAXED]["changed"] == {BASE: int((relaxed != base).sum()), HHR: 0}
    assert got[REFERENCE]["changed"] == {BASE: int((rekeyed != base).sum()), HHR: 0}


def test_the_per_page_row_counts_pages_and_reads_only_the_page_level_test():
    # 21 questions on 3 pages, every target distinct: per question the baseline wins clearly, per page it can't
    pages = ["a"] * 10 + ["b"] * 10 + ["c"]
    qs = [SimpleNamespace(id=f"q{i:03d}", target=f"guide/{page}#s{i}") for i, page in enumerate(pages)]
    base, hhr = np.array([[1.0]] * 20 + [[0.0]]), np.array([[0.0]] * 20 + [[1.0]])
    primary = link1(qs, base, hhr)
    assert primary["verdict"] == "contradicted" and primary["p"] < 0.05 and primary["hi"] < 0  # per question
    row = rows_by_name(full(qs, {BASE: arm(base), HHR: arm(hhr)}))[PER_PAGE]
    assert row["pages"] == 3 and row["test"]["p"] >= 0.05 and row["test"]["hi"] >= 0
    assert row["test"] == {"delta": primary["delta"], **primary["page_level"], "verdict": "inconclusive"}


def test_the_worst_and_best_case_are_computed_whatever_link_1s_verdict():
    qs = questions()
    base = np.tile([0.0, 1.0], N // 2)
    hit = np.zeros(N, bool)
    hit[[1, 3, 4, 10]] = True  # two baseline wins and two misses, unjudged in both arms
    arms = {BASE: arm(base, unjudged=hit), HHR: arm(base.copy(), lost=hit)}
    out = confirmatory(qs, arms)["chain"][0]
    assert out["verdict"] == "inconclusive" and "worst_case" not in out and "best_case" not in out
    s = sensitivity(qs, arms)
    worst_b, worst_h = np.where(hit, 1.0, base), np.where(hit, 0.0, base)
    assert s["worst_case"]["delta"] == pytest.approx(float((worst_h - worst_b).mean())) == -4 / N
    assert s["best_case"]["delta"] == pytest.approx(4 / N)
    assert s["worst_case"] == link1(qs, worst_b[:, None], worst_h[:, None])
    # The mirror, where confirmatory computes it: a contradicted link 1 with unjudged hhr answers.
    b, h = scores(seed=4, gain=0.4)
    arms = {BASE: arm(h), HHR: arm(b, unjudged=np.arange(N) % 9 == 0)}
    out = confirmatory(qs, arms)["chain"][0]
    assert out["verdict"].startswith("contradicted") and "best_case" in out
    s = sensitivity(qs, arms)
    assert (s["best_case"]["delta"], s["best_case"]["p"]) == (out["best_case"]["delta"], out["best_case"]["p"])


def test_each_variant_row_is_link_1_on_that_variants_scores():
    qs = questions()
    base, hhr = scores(seed=6, runs=2)
    arms = {BASE: arm(base), HHR: arm(hhr)}
    rng = np.random.default_rng(2)
    variants = {}
    for k, v in enumerate(VARIANTS):
        flips = rng.random((N, 2)) < 0.04 * (k + 1)
        variants[v] = {BASE: arm(base), HHR: arm(np.where(flips, 0.0, hhr))}
    got = rows_by_name(full(qs, arms, variants))
    for v in VARIANTS:
        want = confirmatory(qs, variants[v])["chain"][0]
        assert (got[v]["test"]["delta"], got[v]["test"]["p"]) == (want["delta"], want["p"])
        assert got[v]["changed"] == {BASE: 0, HHR: int((variants[v][HHR].sc != hhr).sum())}
        assert got[v]["questions"] == N and got[v]["state"] == "computed"
    assert len({got[v]["test"]["delta"] for v in VARIANTS}) == 3


def test_rows_that_leave_questions_out_test_link_1_on_the_rest():
    qs = questions()
    base, hhr = scores(seed=7)
    arms = {BASE: arm(base), HHR: arm(hhr)}
    rejected, alternatives, capped = ["q050", "q007"], ["q003"], [f"q{i:03d}" for i in range(1, 97)]
    got = rows_by_name(full(qs, arms, rejected=rejected, alternatives=alternatives, capped=capped))
    keep = [i for i in range(N) if qs[i].id not in rejected]
    row = got[REJECTED_KEYS]
    assert row["left_out"] == ["q007", "q050"] and row["questions"] == N - 2  # in the questions' order
    assert row["test"] == link1([qs[i] for i in keep], base[keep], hhr[keep])
    assert got[ALTERNATIVES]["left_out"] == ["q003"] and got[ALTERNATIVES]["questions"] == N - 1
    assert got[CAPPED]["questions"] == 2 and got[CAPPED]["state"] == "computed"  # two questions: still tested
    got = rows_by_name(full(qs, arms, capped=[f"q{i:03d}" for i in range(1, 98)]))
    assert got[CAPPED] == {"row": CAPPED, "state": "too few questions", "questions": 1,
                           "left_out": [f"q{i:03d}" for i in range(1, 98)]}
    with pytest.raises(ValueError, match="'q099'"):
        full(qs, arms, rejected=["q001", "q099"])
    with pytest.raises(ValueError, match="collection of question ids"):
        table(qs, arms, same_variants(arms), "not needed", rejected="q001", alternatives=[], capped=[])


def test_the_reference_check_row_follows_its_state():
    qs = questions()
    base, hhr = scores(seed=8)
    plain = {BASE: arm(base), HHR: arm(hhr)}
    for state in ("not needed", "not run"):
        row = rows_by_name(full(qs, plain, reference_check=state))[REFERENCE]
        assert row == {"row": REFERENCE, "state": state, "questions": N}
        assert sensitivity(qs, plain, state)["reference_check"] == {"state": state}
    rekeyed = {BASE: arm(base, rekeyed=base), HHR: arm(hhr, rekeyed=hhr)}
    row = rows_by_name(full(qs, rekeyed, reference_check="run"))[REFERENCE]
    assert row["state"] == "computed" and row["changed"] == {BASE: 0, HHR: 0}
    assert row["test"] == link1(qs, base, hhr)
    for arms, state in ((rekeyed, "not run"), (rekeyed, "not needed"), (plain, "run")):
        with pytest.raises(ValueError, match="sc_rekeyed is there exactly when"):
            sensitivity(qs, arms, state)
    with pytest.raises(ValueError, match="must be one of"):
        sensitivity(qs, plain, "skipped")


def test_question_sets_from_the_answer_keys_and_the_cap_boundary():
    doc = {"rest_on_alternatives": ["q009", "q002"], "trimmed": ["q002", "q004"], "keys": {
        "q001": {"removed_by_cap": [{"location": "a.md#x", "windows": 1, "largest_share": 0.25}]},
        "q002": {"removed_by_cap": [{"location": "a.md#y", "windows": 2, "largest_share": 0.249999}]},
        "q003": {"removed_by_cap": []},
        "q004": {"removed_by_cap": [{"location": "b.md#z", "windows": 0, "largest_share": 0.0},
                                    {"location": "b.md#w", "windows": 3, "largest_share": 1.0}]},
        "q005": {"removed_by_cap": [{"location": "c.md#v", "windows": 0, "largest_share": 0}]}}}
    assert alternative_questions(doc) == ["q002", "q004", "q009"]
    assert capped_questions(doc) == ["q001", "q004"]
    assert capped_questions(doc, share=0.249999) == ["q001", "q002", "q004"]
    assert capped_questions(doc, share=1.0) == ["q004"]
    for bad in ({"rest_on_alternatives": "q001", "trimmed": []}, {"rest_on_alternatives": [], "trimmed": [3]},
                {"trimmed": []}, []):
        with pytest.raises(ValueError, match="list of question ids"):
            alternative_questions(bad)
    for share in (True, -0.1, 1.5, "0.3", None):
        with pytest.raises(ValueError, match="largest_share between 0 and 1"):
            capped_questions({"keys": {"q001": {"removed_by_cap": [{"largest_share": share}]}}})
    with pytest.raises(ValueError, match="no \"removed_by_cap\" list"):
        capped_questions({"keys": {"q001": {"nuggets": []}}})
    with pytest.raises(ValueError, match="non-empty \"keys\""):
        capped_questions({"keys": {}})


def test_malformed_scores_are_refused():
    qs = questions()
    base, hhr = scores(seed=1, runs=2)
    good = {BASE: arm(base), HHR: arm(hhr)}
    cases = [
        ({BASE: arm(base)}, "both link-1 arms"),
        ({BASE: arm(base), HHR: "hhr"}, "no ArmScores"),
        ({BASE: arm(base[:97]), HHR: arm(hhr[:97])}, "shaped"),
        ({BASE: arm(base), HHR: arm(hhr[:, :1])}, "shaped"),
        ({BASE: arm(np.where(base == 1, np.nan, base)), HHR: arm(hhr)}, "non-finite"),
        ({BASE: arm(base, relaxed=np.full((N, 2), np.inf)), HHR: arm(hhr)}, "non-finite"),
        ({BASE: ArmScores(**{**vars(arm(base)), "lost_citation": np.zeros((N, 2))}), HHR: arm(hhr)}, "boolean"),
    ]
    for arms, match in cases:
        with pytest.raises(ValueError, match=match):
            sensitivity(qs, arms)
    with pytest.raises(ValueError, match="distinct ids"):
        sensitivity(qs + qs[:1], good)
    with pytest.raises(ValueError, match="distinct ids"):
        sensitivity([], good)
    variants = same_variants(good)
    for bad, match in (({v: variants[v] for v in VARIANTS[:2]}, "exactly"), ({**variants, "more": good}, "exactly"),
                       ({**variants, VARIANTS[0]: {BASE: arm(base)}}, "both link-1 arms"),
                       ({**variants, VARIANTS[1]: {BASE: arm(base), HHR: arm(hhr[:, :1])}}, "shaped")):
        with pytest.raises(ValueError, match=match):
            table(qs, good, bad, "not needed", rejected=[], alternatives=[], capped=[])


# ---------------------------------------------------------------------------------------------------- link 2


def test_link_2s_reason_names_a_budget_refusal_when_a_heading_bm25_judgment_was_refused():
    qs = questions()
    base, hhr = scores(seed=3)
    out = confirmatory(qs, {BASE: arm(base), HHR: arm(hhr)})["chain"][1]
    assert out["verdict"] == "not run: heading+bm25 was not judged (the scope rule)"
    assert link2_verdict(out, []) == out["verdict"]
    assert link2_verdict(out, [("F", "ra", "link1-run2", None, 0), ["C", "rb", "core", "swap-lexical:U2", 0]]) == \
        out["verdict"]
    assert link2_verdict(out, [["C", "rb", "link2", None, 0]]) == LINK2_REFUSED
    tested = confirmatory(qs, {BASE: arm(base), HHR: arm(hhr), BM25: arm(hhr[:, :1])})["chain"][1]
    assert link2_verdict(tested, []) == tested["verdict"]
    with pytest.raises(ValueError, match="yet link 2 was tested"):
        link2_verdict(tested, [("F", "rb", "link2", None, 0)])
    with pytest.raises(ValueError, match="isn't a judgment key"):
        link2_verdict(out, [("F", "rb", "link2")])
    with pytest.raises(ValueError, match="with its verdict"):
        link2_verdict({"tested": False}, [])


# ---------------------------------------------------------------------------------------------------- with scores4


def toy_chain():
    """A toy chain built by scores4 from toy answers and verdicts: some unjudged answers, a lost citation, a failed
    quote, code and uncited units, a C verdict without "resolves = yes", and a rebuilt key."""
    from tests.test_scores4 import REF, add, c_verdict, chain, cid, f_verdict, padded, put, reply, toy

    rng = np.random.default_rng(13)
    wins = {(c, f"q{i:03d}", s): int(rng.random() < p) for c, p in ((BASE, 0.3), (HHR, 0.6), (BM25, 0.4))
            for i in range(1, 41) for s in range(3)}
    t = toy(40, judged=("core", "link1-run2", "link2", REF), sc=lambda c, q, s: wins[(c, q, s)])
    add(t, HHR, "q001", 0, f_state="unjudged")
    add(t, BASE, "q002", 0, padded("cited"))
    failed = reply("cited", "cited")
    add(t, HHR, "q003", 0, failed, f=f_verdict(failed, "supported", "failed"))
    code = reply("cited", "code")
    add(t, HHR, "q004", 1, code, f=f_verdict(code, "supported", "unsupported"))
    add(t, BASE, "q005", 0, reply("cited", "uncited"))
    add(t, HHR, "q006", 0, c=c_verdict(resolves="partly"))
    for arm_name, sample in ((HHR, 0), (HHR, 1), (BASE, 0), (BASE, 1)):
        put(t, "C", cid(arm_name, "q007", sample), REF, c_verdict("yes" if arm_name == HHR else "no"))
    return t, chain(t, rebuilt=["q007"])


def test_the_table_of_a_chain_scores4_built():
    t, built = toy_chain()
    assert built.reference_check == "run" and built.report["judged_runs"] == 2
    qs = t.questions
    rows = table(qs, built.arms, built.variants, built.reference_check, rejected=["q010"],
                 alternatives=["q011", "q012"], capped=[])
    got = rows_by_name(rows)
    out = confirmatory(qs, built.arms, built.reference_check)["chain"][0]
    assert got[UNJUDGED]["answers"] == out["unjudged"] == {BASE: 1, HHR: 1}
    assert got[QUOTE_RELAXED]["changed"] == {BASE: 0, HHR: 1}
    assert got[scores4.CODE_UNITS_OUT]["changed"] == {BASE: 0, HHR: int(built.arms[HHR].sc[3, 1] == 0)}
    assert got[scores4.UNCITED_ASIDE]["changed"][BASE] == int(built.arms[BASE].sc[4, 0] == 0)
    assert got[scores4.RESOLVES_YES]["changed"] == {BASE: 0, HHR: int(built.arms[HHR].sc[5, 0] == 1)}
    assert got[REFERENCE]["state"] == "computed"
    assert (got[REFERENCE]["test"]["delta"], got[REFERENCE]["test"]["p"]) == (out["reference_check"]["delta"],
                                                                              out["reference_check"]["p"])
    for v in VARIANTS:
        want = confirmatory(qs, built.variants[v])["chain"][0]
        assert (got[v]["test"]["delta"], got[v]["test"]["p"]) == (want["delta"], want["p"])
    assert got[REJECTED_KEYS]["questions"] == 39 and got[ALTERNATIVES]["left_out"] == ["q011", "q012"]
    assert got[CAPPED]["test"] == link1(qs, built.arms[BASE].sc, built.arms[HHR].sc)
    json.dumps(rows, allow_nan=False)


def test_a_refused_link_2_judgment_reaches_the_readme_wording():
    from tests.test_scores4 import add, chain, toy

    t = toy(6)
    refused = add(t, BM25, "q002", 0, f_state="send")
    t.refused.append(["F", refused, "link2", None, 0])
    built = chain(t)
    link2 = confirmatory(t.questions, built.arms, built.reference_check)["chain"][1]
    assert built.report["link2"] == "budget-refused" and link2_verdict(link2, t.refused) == LINK2_REFUSED


# ---------------------------------------------------------------------------------------------------- determinism


def snapshot() -> str:
    """Every number of the toy chain's sensitivity tests and table, as one SHA-256."""
    t, built = toy_chain()
    body = {"sensitivity": sensitivity(t.questions, built.arms, built.reference_check),
            "table": table(t.questions, built.arms, built.variants, built.reference_check, rejected=["q010"],
                           alternatives=["q011"], capped=["q012", "q013"])}
    return hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()


def test_every_number_is_the_same_on_every_run_and_hash_seed():
    here = snapshot()
    assert snapshot() == here
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
    env.update({"PYTHONPATH": str(STAGE), "PYTHONDONTWRITEBYTECODE": "1"})
    for seed in ("0", "random"):
        run = subprocess.run([sys.executable, "-c", "from tests.test_robustness import snapshot; print(snapshot())"],
                             cwd=STAGE, env={**env, "PYTHONHASHSEED": seed}, capture_output=True, text=True,
                             timeout=300)
        assert run.returncode == 0, run.stderr
        assert run.stdout.strip() == here
