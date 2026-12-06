"""The regression gate (raglab/gate.py, `raglab gate`): made-up numbers with known answers, the committed
expectations, the command's exit codes, and the real gate when the corpus and models are present."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from conftest import recorded_environment_differences
from raglab import cli, gate, metrics
from raglab.experiments import BASELINE, CHALLENGER
from raglab.gate import (
    GATED, LISTED, METRICS, NOISE, GateError, compare, derive_expected, dumps, input_problems, load_expected,
)
from test_cli import golden_home, home  # noqa: F401  (fixtures: a mini project with a pinned corpus and golden set)

STAGE = Path(__file__).resolve().parents[1]
STAGE3 = STAGE.parent / "Stage 3"
HHR, BASE = CHALLENGER.name, BASELINE.name
START = {HHR: [1.0, 1.0, 0.5, 0.0], BASE: [0.5, 0.0, 0.0, 0.25]}
runner = CliRunner()


def _configs(values: dict[str, list[float]]) -> dict:
    """Four questions; a question's value is the same on every metric, and the means are rounded as the gate's."""
    out = {}
    for name, per in values.items():
        rows = {f"q{i + 1:03d}": {m: v for m in METRICS} for i, v in enumerate(per)}
        out[name] = {"mean": {m: round(sum(per) / len(per), 6) for m in METRICS}, "per_question": rows}
    return out


def _expected(values: dict[str, list[float]] = START) -> dict:
    return {
        "schema": gate.SCHEMA, "source": {"results": "Stage 3/results", "run_id": "made-up"},
        "inputs": {"corpus_fingerprint": "c", "golden": "golden/v2.yaml", "golden_sha256": "g", "questions": 4,
                   "models_lock_sha256": "m", "headline_budget": 4800},
        "recorded_environment": {"platform": "elsewhere"}, "metrics": list(METRICS), "configs": _configs(values),
    }


# --- comparing, on made-up numbers -------------------------------------------------------------------


def test_identical_numbers_pass_and_list_nothing():
    report = compare(_expected(), _configs(START))
    assert report.passed and report.identical and report.flips == ()
    assert len(report.rows) == len(GATED) * len(METRICS) and {r.status for r in report.rows} == {"same"}
    assert gate.verdict(report) == "passed, identical to expected.json"


def test_a_fall_of_more_than_one_question_s_worth_fails():
    # Two questions fall from 1 to 0 on every metric: hhr's means fall by 0.5, twice the 1/4 one question can move.
    report = compare(_expected(), _configs({**START, HHR: [0.0, 0.0, 0.5, 0.0]}))
    assert not report.passed
    assert [(r.config, r.metric) for r in report.regressions] == [(HHR, m) for m in METRICS]
    assert [(f.question, f.delta) for f in report.flips if f.metric == "mrr@10"] == [("q001", -1.0), ("q002", -1.0)]
    assert gate.flip_counts(report) == {HHR: (2, 0), BASE: (0, 0)}
    assert gate.verdict(report).startswith("failed: 5 metric(s)")


def test_improvements_pass_and_are_reported():
    report = compare(_expected(), _configs({**START, HHR: [1.0, 1.0, 1.0, 1.0]}))
    assert report.passed and not report.identical
    assert {r.status for r in report.rows if r.config == HHR} == {"better"}
    assert {r.status for r in report.rows if r.config == BASE} == {"same"}
    assert gate.flip_counts(report) == {HHR: (0, 2), BASE: (0, 0)}
    assert gate.verdict(report) == "passed, 5 metric(s) improved"


def test_the_tolerance_is_one_question_s_worth_and_its_edge_passes():
    # One question falls from 1 to 0: every mean falls by exactly 1/4, the most one question can move it. That passes.
    one = compare(_expected(), _configs({**START, HHR: [0.0, 1.0, 0.5, 0.0]}))
    assert one.passed and all(r.tolerance == 0.25 for r in one.rows)
    assert {r.status for r in one.rows if r.config == HHR} == {"worse, within tolerance"}
    assert [f.question for f in one.flips] == ["q001"] * len(METRICS)
    # A fall beyond the edge by more than rounding fails; within rounding of it, it passes.
    expected_mean = _expected()["configs"][HHR]["mean"]["mrr@10"]
    for fall, passes in ((0.25 + NOISE / 2, True), (0.25 + 2 * NOISE, False), (NOISE / 2, True)):
        observed = _configs(START)
        observed[HHR]["mean"]["mrr@10"] = expected_mean - fall
        report = compare(_expected(), observed)
        assert report.passed is passes, fall
    assert compare(_expected(), observed).rows[1].status == "same"  # a fall within rounding is no change at all


def test_missing_or_incomplete_expectations_stop_the_gate_instead_of_passing(tmp_path):
    with pytest.raises(GateError, match="no expectations"):
        load_expected(tmp_path / "missing.json")
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    with pytest.raises(GateError, match="not readable JSON"):
        load_expected(tmp_path / "broken.json")
    partial = _expected()
    del partial["configs"][HHR]["mean"]["mrr@10"]
    (tmp_path / "partial.json").write_text(dumps(partial), encoding="utf-8")
    with pytest.raises(GateError, match="lacks a mean"):
        load_expected(tmp_path / "partial.json")
    unconfigured = _expected()
    del unconfigured["configs"][HHR]
    with pytest.raises(GateError, match=r"no numbers for 'heading\+hybrid\+rerank'"):
        compare(unconfigured, _configs(START))
    short = _configs(START)
    del short[BASE]["per_question"]["q004"]
    with pytest.raises(GateError, match="only one of"):
        compare(_expected(), short)
    (tmp_path / "complete.json").write_text(dumps(_expected()), encoding="utf-8")
    assert load_expected(tmp_path / "complete.json") == _expected()


def _damaged(edit) -> dict:
    data = _expected()
    edit(data)
    return data


@pytest.mark.parametrize("edit, message", [
    (lambda d: d.update(configs=[]), "'configs' is not an object"),
    (lambda d: d.update(recorded_environment=["Darwin"]), "'recorded_environment' is not an object"),
    (lambda d: d["source"].pop("run_id"), "'source' has no 'run_id'"),
    (lambda d: d["configs"][HHR]["mean"].update({"mrr@10": "0.625"}), "not a number from 0 to 1"),
    (lambda d: d["configs"][HHR]["mean"].update({"mrr@10": None}), "not a number from 0 to 1"),
    (lambda d: d["configs"][HHR]["mean"].update({"mrr@10": True}), "not a number from 0 to 1"),
    (lambda d: d["configs"][HHR]["mean"].update({"mrr@10": -math.inf}), "not a number from 0 to 1"),
    (lambda d: d["configs"][HHR]["per_question"]["q001"].update({"ndcg@10": math.nan}), "not a number from 0 to 1"),
    (lambda d: d["configs"][HHR]["per_question"]["q001"].update({"ndcg@10": 1.5}), "not a number from 0 to 1"),
    (lambda d: d["configs"][HHR]["per_question"].update({"q001": "1.0"}), "without every headline metric"),
    # A hand-edited mean no longer matches its own per-question values.
    (lambda d: d["configs"][HHR]["mean"].update({"mrr@10": 0.0}), "not the mean of its per-question values on mrr@10"),
])
def test_damaged_expectations_stop_the_gate_and_say_why(tmp_path, edit, message):
    path = tmp_path / "damaged.json"
    path.write_text(json.dumps(_damaged(edit)), encoding="utf-8")  # json.dumps writes NaN and -Infinity as-is
    with pytest.raises(GateError, match="incomplete or damaged") as caught:
        load_expected(path)
    assert message in str(caught.value)


def test_a_stored_mean_may_differ_from_its_values_mean_by_rounding_only(tmp_path):
    # Means are rounded from unrounded values, so they sit within 1e-6 of the rounded values' mean; that passes.
    data = _expected()
    data["configs"][HHR]["mean"]["mrr@10"] += NOISE / 2
    (tmp_path / "rounded.json").write_text(dumps(data), encoding="utf-8")
    assert load_expected(tmp_path / "rounded.json")["configs"][HHR]["mean"]["mrr@10"] == 0.625 + NOISE / 2


def test_changed_inputs_are_named():
    same = {"corpus_fingerprint": "c", "golden_sha256": "g", "questions": 4, "models_lock_sha256": "m"}
    assert input_problems(_expected(), **same) == []
    problems = input_problems(_expected(), **{**same, "golden_sha256": "relabelled"}, headline_budget=9600)
    assert [p.split(":")[0] for p in problems] == ["golden_sha256", "headline_budget"]


def test_the_step_summary_is_markdown_appended_after_earlier_steps(tmp_path):
    report = compare(_expected(), _configs({**START, HHR: [0.0, 0.0, 0.5, 0.0]}))
    text = gate.markdown_summary(report, _expected(), ["platform Linux x86_64 here, Darwin arm64 recorded"])
    assert text.startswith("### RAG Eval Lab retrieval gate: failed")
    assert "| heading+hybrid+rerank | MRR@10 | 0.625000 | 0.125000 | -0.500000 | 0.250000 | **REGRESSION** |" in text
    assert "| heading+hybrid+rerank | q001 | MRR@10 | 1.000000 | 0.000000 | -1.000000 |" in text
    assert "Not the environment Stage 3's results came from (platform Linux x86_64 here" in text
    path = tmp_path / "summary.md"
    path.write_text("an earlier step\n", encoding="utf-8")
    gate.write_step_summary(path, text)
    assert path.read_text(encoding="utf-8") == "an earlier step\n" + text


def test_changes_under_a_failing_mean_are_listed_first_then_the_largest_and_the_summary_keeps_all():
    # The baseline regresses: q002 falls by 1, q001 and q003 by 0.5, on every metric. hhr's q001 falls by 1 on
    # MRR@10 only, a quarter off its mean: within tolerance. The baseline's changes come first, largest first,
    # though hhr's is as large and hhr comes first in every other listing.
    start = {HHR: [1.0, 1.0, 0.5, 0.0], BASE: [1.0, 1.0, 1.0, 0.25]}
    observed = _configs({**start, BASE: [0.5, 0.0, 0.5, 0.25]})
    observed[HHR]["per_question"]["q001"]["mrr@10"] = 0.0
    observed[HHR]["mean"]["mrr@10"] = 0.375
    report = compare(_expected(start), observed)
    assert {r.config for r in report.regressions} == {BASE}
    ranked = gate.ranked_flips(report)
    assert [(f.config, f.question) for f in ranked] == (
        [(BASE, "q002")] * len(METRICS) + [(BASE, "q001")] * len(METRICS) + [(BASE, "q003")] * len(METRICS)
        + [(HHR, "q001")])
    assert [f.metric for f in ranked[:len(METRICS)]] == list(METRICS)
    assert sorted(ranked, key=lambda f: (f.config, f.question, f.metric)) == sorted(
        report.flips, key=lambda f: (f.config, f.question, f.metric))
    # More changes than LISTED: the first LISTED in the table, the rest in a collapsed section, none lost.
    many = {name: [0.0] * 40 for name in START}
    expected = _expected({name: [1.0] * 40 for name in START})
    report = compare(expected, _configs(many))
    text = gate.markdown_summary(report, expected, [])
    assert len(report.flips) == 2 * 40 * len(METRICS) > LISTED
    assert sum(line.startswith(f"| {name} | q") for name in START for line in text.splitlines()) == len(report.flips)
    assert f"<details><summary>The other {len(report.flips) - LISTED} question-and-metric changes</summary>" in text


def test_the_environment_check_names_each_difference():
    recorded = {"platform": "Darwin arm64", "chip": "Apple M5 Max", "torch": "2.15.0"}
    assert gate.environment_differences(recorded, dict(recorded)) == []
    assert gate.environment_differences(recorded, {**recorded, "platform": "Linux x86_64", "chip": None}) == [
        "platform Linux x86_64 here, Darwin arm64 recorded", "chip None here, Apple M5 Max recorded"]


# --- the committed expectations and what the gate checks ---------------------------------------------


def test_the_committed_expectations_are_derived_from_a_committed_run():
    # Re-deriving from the run expected.json names must give its bytes. So that run has to be committed with it:
    # CI's checkout has no runs/ or data/ (both git-ignored). Stage 3's results/ is the source as committed.
    committed = (STAGE / "gate" / "expected.json").read_text(encoding="utf-8")
    source = json.loads(committed)["source"]["results"]
    assert not {"runs", "data"} & set(Path(source).parts), f"{source} is git-ignored; commit the run and derive from it"
    results = STAGE.parent / source
    assert (results / "manifest.json").is_file(), f"{source} is not in this checkout"
    derived = dumps(derive_expected(results))
    assert derived == committed
    expected = json.loads(derived)
    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    for name in (HHR, BASE):
        assert expected["configs"][name]["mean"] == {m: summary["summary"][name][m]["mean"] for m in METRICS}
        assert len(expected["configs"][name]["per_question"]) == summary["questions"] == 98
    assert expected["source"]["summary_sha256"] == hashlib.sha256((results / "summary.json").read_bytes()).hexdigest()
    for personal in ("/Users/", "/home/", "/private/", str(Path.home())):
        assert personal not in derived


def test_ci_pins_the_library_versions_the_expectations_were_computed_with():
    pins = {}
    for line in (STAGE / "ci-constraints.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name, sep, version = line.partition("==")
            assert sep and version.strip(), f"not an exact pin: {line}"
            pins[name.strip().lower()] = version.strip()
    recorded = load_expected(gate.EXPECTED_PATH)["recorded_environment"]
    for name in ("numpy", "scikit-learn", "pyyaml", *gate._NUMERIC_LIBRARIES):
        assert pins.get(name) == recorded[name], name


def test_the_readme_quotes_the_committed_expectations():
    expected = load_expected(gate.EXPECTED_PATH)
    readme = (STAGE / "README.md").read_text(encoding="utf-8")
    for name in (HHR, BASE):
        means = expected["configs"][name]["mean"]
        assert f"| {name} | " + " | ".join(f"{means[m]:.6f}" for m in METRICS) + " |" in readme, name


def test_the_gate_scores_what_stage_4_s_plan_hands_on():
    # "What Stage 5 inherits": hhr (heading+hybrid+rerank) at the 4,800-character budget, judge-free metrics per PR.
    assert GATED == (CHALLENGER, BASELINE) and HHR == "heading+hybrid+rerank"
    assert metrics.HEADLINE_BUDGET == 4800 and METRICS == metrics.HEADLINE_METRICS
    assert METRICS == ("recall@5", "mrr@10", "ndcg@10", "budget_recall@4800", "coverage@4800")


# Every module but the command line (which gains `gate`), the version string and the gate itself.
UNCHANGED = ("__main__.py", "bench.py", "chunking.py", "corpus.py", "evaluate.py", "experiments.py", "golden.py",
             "markdown.py", "metrics.py", "models.py", "neural.py", "report.py", "retrieval.py", "sections.py",
             "stats.py")


def test_stage_5_runs_stage_3_s_code_byte_for_byte():
    ours = {p.name for p in (STAGE / "raglab").glob("*.py")}
    assert ours - set(UNCHANGED) == {"__init__.py", "cli.py", "gate.py"}
    for name in UNCHANGED:
        mine, theirs = ((d / "raglab" / name).read_bytes() for d in (STAGE, STAGE3))
        assert hashlib.sha256(mine).digest() == hashlib.sha256(theirs).digest(), name


# --- the command -----------------------------------------------------------------------------------------


def test_the_command_passes_fails_and_stops_with_distinct_exit_codes(golden_home, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "console", Console(width=250))

    def run(*args: str):
        return runner.invoke(cli.app, list(args))

    assert run("eval", "run", "--out", str(tmp_path / "run"), "--resamples", "1000").exit_code == 0
    expected = tmp_path / "expected.json"
    assert run("gate", "derive", "--results", str(tmp_path / "run"), "--out", str(expected)).exit_code == 0
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    passed = run("gate", "run", "--expected", str(expected))
    assert passed.exit_code == 0, passed.output
    assert "passed, identical to expected.json" in passed.output
    assert summary.read_text(encoding="utf-8").startswith("### RAG Eval Lab retrieval gate: passed")

    clean = expected.read_text(encoding="utf-8")
    real_observe = gate.observe

    def regressed_run(questions, results, configs=GATED):  # every hhr value falls to 0: far beyond one question
        out = real_observe(questions, results, configs)
        out[HHR] = {"mean": {m: 0.0 for m in METRICS},
                    "per_question": {q: {m: 0.0 for m in METRICS} for q in out[HHR]["per_question"]}}
        return out

    monkeypatch.setattr(gate, "observe", regressed_run)
    regressed = run("gate", "run", "--expected", str(expected))
    assert regressed.exit_code == 1 and "REGRESSION" in regressed.output, regressed.output
    monkeypatch.setattr(gate, "observe", real_observe)

    data = json.loads(clean)
    data["configs"][HHR]["mean"]["mrr@10"] = 0.0  # a hand edit: no longer the mean of its own values
    expected.write_text(dumps(data), encoding="utf-8")
    damaged = run("gate", "run", "--expected", str(expected))
    assert damaged.exit_code == 2 and "not the mean of its per-question values" in damaged.output

    data = json.loads(clean)
    data["inputs"]["golden_sha256"] = "0" * 64
    expected.write_text(dumps(data), encoding="utf-8")
    summary.write_text("", encoding="utf-8")
    stopped = run("gate", "run", "--expected", str(expected))
    assert stopped.exit_code == 2 and "golden_sha256" in stopped.output
    # The run's summary page says why the gate stopped, not nothing.
    text = summary.read_text(encoding="utf-8")
    assert text.startswith("### RAG Eval Lab retrieval gate: could not compare") and "- golden_sha256:" in text
    missing = run("gate", "run", "--expected", str(tmp_path / "nowhere.json"))
    assert missing.exit_code == 2 and "no expectations" in missing.output


# --- the real gate ---------------------------------------------------------------------------------------


@pytest.mark.corpus
@pytest.mark.models
def test_the_real_gate_passes_against_the_committed_expectations(real_docs, real_models, monkeypatch):
    monkeypatch.setattr(cli, "console", Console(width=250))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)  # CI's own gate step writes the summary
    result = runner.invoke(cli.app, ["gate", "run", "--expected", str(gate.EXPECTED_PATH)])
    assert result.exit_code == 0, result.output
    if not recorded_environment_differences():  # where Stage 3's results came from, nothing may move at all
        assert "passed, identical to expected.json" in result.output
        assert "0 question(s) worse on some metric, 0 better" in result.output
