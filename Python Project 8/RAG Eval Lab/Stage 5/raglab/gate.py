"""Stage 5's regression gate: Stage 3's committed retrieval numbers, checked on every pull request.

Stage 4's plan hands Stage 5 heading+hybrid+rerank at the 4,800-character
budget ("hhr") and a per-PR check that needs no judge. No generated answers
exist in CI, so the check is retrieval only. The gate scores hhr and Stage 3's
baseline on the 98 golden questions with Stage 3's own code and labels
(golden/v2.yaml), then compares five headline metrics, and every question's
values of them, with gate/expected.json.

gate/expected.json is derived from Stage 3's committed results/ by `raglab
gate derive`, never typed by hand. It names the inputs it holds for: the
corpus, the golden set, the models lock and the headline budget. If any of
them changed, the gate stops (exit 2) rather than compare numbers that no
longer apply.

The tolerance. Each headline metric is a mean over n questions of a value
between 0 and 1, so one question can move it by at most 1/n (1/98 = 0.0102).
A mean may fall by up to that much and still pass: one question's worth, such
as a near-tie between two chunks that another machine's last float bits order
the other way. A larger fall fails (exit 1). Values are stored to six
decimals, so differences up to NOISE are rounding, not change. Every question
whose values moved is listed whether or not the gate fails, and improvements
pass.

expected.json is checked before use: numbers from 0 to 1 where numbers
belong, and each stored mean equal, to within NOISE, to the mean of its stored
per-question values. A damaged file stops the gate (exit 2); it never reads as
a regression or a pass.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from raglab.evaluate import RunResults, _chip, _relative, _rounded
from raglab.experiments import BASELINE, CHALLENGER, RetrievalConfig
from raglab.golden import Question
from raglab.metrics import HEADLINE_BUDGET, HEADLINE_METRICS, LABELS

SCHEMA = 1
# hhr, the pipeline Stage 4's plan hands on; then Stage 3's baseline, whose paragraph chunks and TF-IDF
# exercise shared code hhr never touches.
GATED: tuple[RetrievalConfig, ...] = (CHALLENGER, BASELINE)
METRICS: tuple[str, ...] = HEADLINE_METRICS
# The most one question's value can move, per metric: each is a share or a reciprocal rank, from 0 to 1.
RANGE: Mapping[str, float] = {m: 1.0 for m in METRICS}
NOISE = 2e-6  # values are kept to six decimals, and rounding on each side can move one by up to 1e-6
LISTED = 40   # per-question changes shown first, those under a failing mean and then the largest; see ranked_flips
EXPECTED_PATH = Path(__file__).resolve().parents[1] / "gate" / "expected.json"
_NUMERIC_LIBRARIES = ("torch", "transformers", "sentence-transformers", "tokenizers", "safetensors")


class GateError(Exception):
    """The gate can't compare: no expectations, damaged ones, or ones derived for other inputs."""


# --- the environment the expectations came from ---------------------------------------------


def current_environment() -> dict:
    """What decides the last bits here, in the terms Stage 3's manifest records them."""
    import sklearn
    import yaml

    from raglab.neural import library_versions

    return {"platform": f"{platform.system()} {platform.machine()}", "chip": _chip(),
            "python": platform.python_version(), "numpy": np.__version__, "scikit-learn": sklearn.__version__,
            "pyyaml": yaml.__version__, **library_versions()}


def recorded_environment(manifest: Mapping) -> dict:
    numerics, env = manifest["numerics"], manifest["environment"]
    return {"platform": numerics["platform"], "chip": numerics["chip"], "python": env["python"],
            "numpy": env["numpy"], "scikit-learn": env["scikit-learn"], "pyyaml": env["pyyaml"],
            **{name: numerics[name] for name in _NUMERIC_LIBRARIES}}


def environment_differences(recorded: Mapping, current: Mapping) -> list[str]:
    """Each way this environment differs from the recorded one; empty means the same."""
    return [f"{k} {current.get(k)} here, {v} recorded" for k, v in recorded.items() if current.get(k) != v]


# --- the expectations ----------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def derive_expected(results_dir: Path, configs: Sequence[RetrievalConfig] = GATED) -> dict:
    """gate/expected.json's content, from a run directory `eval run` wrote (by default Stage 3's results/)."""
    try:
        manifest = json.loads((results_dir / "manifest.json").read_text(encoding="utf-8"))
        summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
        lines = [json.loads(line) for line in
                 (results_dir / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line]
        n = manifest["golden"]["questions"]
        per_question: dict[str, dict] = {c.name: {} for c in configs}
        for line in lines:
            if line["config"] in per_question:
                values = dict(zip(summary["metrics"], line["values"], strict=True))
                per_question[line["config"]][line["question"]] = {m: values[m] for m in METRICS}
        for name, rows in per_question.items():
            if len(rows) != n:
                raise GateError(f"{results_dir}: {name!r} has {len(rows)} questions in questions.jsonl, not {n}")
        return {
            "schema": SCHEMA,
            "source": {"results": _relative(results_dir), "run_id": manifest["run_id"],
                       "summary_sha256": _sha256(results_dir / "summary.json"),
                       "questions_sha256": _sha256(results_dir / "questions.jsonl")},
            "inputs": {"corpus_fingerprint": manifest["corpus"]["fingerprint"],
                       "golden": manifest["golden"]["path"], "golden_sha256": manifest["golden"]["sha256"],
                       "questions": n, "models_lock_sha256": manifest["models"]["lock_sha256"],
                       "headline_budget": manifest["scoring"]["headline_budget_chars"]},
            "recorded_environment": recorded_environment(manifest),
            "metrics": list(METRICS),
            "configs": {c.name: {"mean": {m: summary["summary"][c.name][m]["mean"] for m in METRICS},
                                 "per_question": per_question[c.name]} for c in configs},
        }
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise GateError(f"{results_dir} is not a complete run ({type(e).__name__}: {e})") from e


def dumps(expected: Mapping) -> str:
    """Stable bytes: sorted keys, one layout, a final newline."""
    return json.dumps(expected, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def _is_value(v: object) -> bool:
    """A stored metric value: a finite number from 0 to 1 (a JSON true or false is not one)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0.0 <= v <= 1.0


def _config_problems(name: str, block: object) -> list[str]:
    mean = block.get("mean") if isinstance(block, dict) else None
    rows = block.get("per_question") if isinstance(block, dict) else None
    if not isinstance(mean, dict) or set(mean) != set(METRICS) or not isinstance(rows, dict) or not rows:
        return [f"{name!r} lacks a mean or per-question values"]
    if any(not isinstance(v, dict) or set(v) != set(METRICS) for v in rows.values()):
        return [f"{name!r} has a question without every headline metric"]
    if not all(_is_value(v) for v in mean.values()) or not all(
            _is_value(x) for v in rows.values() for x in v.values()):
        return [f"{name!r} has a value that is not a number from 0 to 1"]
    # Stored means are rounded from the unrounded values, so they sit within 1e-6 of the stored values' mean.
    off = [m for m in METRICS if abs(mean[m] - sum(v[m] for v in rows.values()) / len(rows)) > NOISE]
    return [f"{name!r}'s stored mean is not the mean of its per-question values on {', '.join(off)}"] if off else []


def load_expected(path: Path) -> dict:
    if not path.is_file():
        raise GateError(f"no expectations at {path}; `python -m raglab gate derive` writes them from Stage 3's results")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise GateError(f"{path} is not readable JSON ({type(e).__name__}: {e})") from e
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise GateError(f"{path} is not schema {SCHEMA} expectations; re-derive it with `raglab gate derive`")
    problems = []
    blocks = {}
    for key in ("source", "inputs", "recorded_environment", "configs"):
        blocks[key] = data.get(key)
        if not isinstance(blocks[key], dict):
            problems.append(f"no {key!r}" if key not in data else f"{key!r} is not an object")
            blocks[key] = {}
    if data.get("metrics") != list(METRICS):
        problems.append(f"metrics are {data.get('metrics')!r}, not {list(METRICS)!r}")
    for block, key in (("source", "results"), ("source", "run_id"), ("inputs", "golden")):
        if not isinstance(blocks[block].get(key), str):
            problems.append(f"{block!r} has no {key!r}")
    for name, block in blocks["configs"].items():
        problems += _config_problems(name, block)
    if problems:
        raise GateError(f"{path} is incomplete or damaged: {'; '.join(problems)}")
    return data


def input_problems(expected: Mapping, *, corpus_fingerprint: str, golden_sha256: str, questions: int,
                   models_lock_sha256: str | None, headline_budget: int = HEADLINE_BUDGET) -> list[str]:
    """How this checkout's inputs differ from the ones the expectations were derived for."""
    found = {"corpus_fingerprint": corpus_fingerprint, "golden_sha256": golden_sha256, "questions": questions,
             "models_lock_sha256": models_lock_sha256, "headline_budget": headline_budget}
    inputs = expected["inputs"]
    return [f"{key}: expected.json holds for {inputs.get(key)!r}, this checkout has {value!r}"
            for key, value in found.items() if inputs.get(key) != value]


# --- scoring and comparing -----------------------------------------------------------------------


def observe(questions: Sequence[Question], results: RunResults,
            configs: Sequence[RetrievalConfig] = GATED) -> dict:
    """The gated configurations' numbers, computed and rounded exactly as Stage 3's summary and questions files."""
    out = {}
    for c in configs:
        rows = results[c.name]
        out[c.name] = {
            "mean": {m: _rounded(float(np.asarray([r.values[m] for r in rows], dtype=float).mean())) for m in METRICS},
            "per_question": {q.id: {m: _rounded(r.values[m]) for m in METRICS} for q, r in zip(questions, rows)},
        }
    return out


@dataclass(frozen=True)
class Row:
    """One configuration's mean on one metric, against the expectation."""
    config: str
    metric: str
    expected: float
    observed: float
    tolerance: float

    @property
    def delta(self) -> float:
        return self.observed - self.expected

    @property
    def status(self) -> str:
        if abs(self.delta) <= NOISE:
            return "same"
        if self.delta > 0:
            return "better"
        return "worse, within tolerance" if -self.delta <= self.tolerance + NOISE else "REGRESSION"


@dataclass(frozen=True)
class Flip:
    """One question whose value on one metric moved by more than rounding."""
    config: str
    question: str
    metric: str
    expected: float
    observed: float

    @property
    def delta(self) -> float:
        return self.observed - self.expected


@dataclass(frozen=True)
class Report:
    rows: tuple[Row, ...]
    flips: tuple[Flip, ...]
    questions: int
    identical: bool  # every mean and every question's value equal to the last stored digit

    @property
    def regressions(self) -> list[Row]:
        return [r for r in self.rows if r.status == "REGRESSION"]

    @property
    def passed(self) -> bool:
        return not self.regressions


def compare(expected: Mapping, observed: Mapping, configs: Sequence[RetrievalConfig] = GATED) -> Report:
    rows: list[Row] = []
    flips: list[Flip] = []
    n = 0
    for c in configs:
        if c.name not in expected["configs"]:
            raise GateError(f"expected.json has no numbers for {c.name!r}; re-derive it with `raglab gate derive`")
        if c.name not in observed:
            raise GateError(f"{c.name!r} was not scored")
        want, got = expected["configs"][c.name], observed[c.name]
        if set(want["per_question"]) != set(got["per_question"]):
            odd = sorted(set(want["per_question"]) ^ set(got["per_question"]))
            raise GateError(f"{c.name}: {len(odd)} question(s) are in only one of expected.json and this run, "
                            f"e.g. {', '.join(odd[:3])}")
        n = len(got["per_question"])
        for m in METRICS:
            rows.append(Row(c.name, m, want["mean"][m], got["mean"][m], RANGE[m] / n))
        for qid in sorted(got["per_question"]):
            for m in METRICS:
                e, o = want["per_question"][qid][m], got["per_question"][qid][m]
                if abs(o - e) > NOISE:
                    flips.append(Flip(c.name, qid, m, e, o))
    identical = all(expected["configs"][c.name] == observed[c.name] for c in configs)
    return Report(tuple(rows), tuple(flips), n, identical)


# --- reporting -----------------------------------------------------------------------------------


def verdict(report: Report) -> str:
    if not report.passed:
        return f"failed: {len(report.regressions)} metric(s) fell by more than the tolerance"
    better = sum(r.status == "better" for r in report.rows)
    return "passed" + (f", {better} metric(s) improved" if better else "") + (
        ", identical to expected.json" if report.identical else "")


def ranked_flips(report: Report) -> list[Flip]:
    """The changes in the order a reader needs them: those under a failing mean first, then the largest."""
    failing = {(r.config, r.metric) for r in report.regressions}
    configs = list(dict.fromkeys(r.config for r in report.rows))
    return sorted(report.flips, key=lambda f: ((f.config, f.metric) not in failing, -round(abs(f.delta), 6),
                                               configs.index(f.config), f.question, METRICS.index(f.metric)))


def flip_counts(report: Report) -> dict[str, tuple[int, int]]:
    """Per configuration: (questions with any value worse, questions with any value better)."""
    counts = {}
    for name in dict.fromkeys(r.config for r in report.rows):
        mine = [f for f in report.flips if f.config == name]
        counts[name] = (len({f.question for f in mine if f.delta < 0}), len({f.question for f in mine if f.delta > 0}))
    return counts


def preamble(report: Report, expected: Mapping, differences: Sequence[str]) -> list[str]:
    n = report.questions
    source = expected["source"]
    lines = [
        f"{n} golden questions ({expected['inputs']['golden']}) against gate/expected.json, derived from "
        f"{source['results']} (run {source['run_id']}).",
        f"Tolerance: a mean may fall by at most 1/{n} = {1 / n:.4f}, the most one question can move it.",
    ]
    if differences:
        lines.append("Not the environment Stage 3's results came from (" + "; ".join(differences) +
                     "), so last-bit differences can move near-ties.")
    else:
        lines.append("The environment Stage 3's results came from: every number should match exactly.")
    return lines


def markdown_summary(report: Report, expected: Mapping, differences: Sequence[str]) -> str:
    """The step summary GitHub Actions shows on the run's page."""
    out = [f"### RAG Eval Lab retrieval gate: {verdict(report)}", ""]
    out += [line + "  " for line in preamble(report, expected, differences)] + [""]
    out += ["| configuration | metric | expected | observed | change | allowed fall | result |",
            "|---|---|---:|---:|---:|---:|---|"]
    for r in report.rows:
        result = f"**{r.status}**" if r.status == "REGRESSION" else r.status
        out.append(f"| {r.config} | {LABELS[r.metric]} | {r.expected:.6f} | {r.observed:.6f} | {r.delta:+.6f} | "
                   f"{r.tolerance:.6f} | {result} |")
    out.append("")
    for name, (worse, better) in flip_counts(report).items():
        out.append(f"- {name}: {worse} question(s) worse on some metric, {better} better.")
    if report.flips:
        ranked = ranked_flips(report)
        head = ["| configuration | question | metric | expected | observed | change |", "|---|---|---|---:|---:|---:|"]
        out += ["", "Changes per question, those under a failing mean first, then the largest:", ""] + head
        out += [_flip_row(f) for f in ranked[:LISTED]]
        if len(ranked) > LISTED:
            out += ["", f"<details><summary>The other {len(ranked) - LISTED} question-and-metric changes</summary>",
                    ""] + head + [_flip_row(f) for f in ranked[LISTED:]] + ["", "</details>"]
    return "\n".join(out) + "\n"


def _flip_row(f: Flip) -> str:
    return (f"| {f.config} | {f.question} | {LABELS[f.metric]} | {f.expected:.6f} | {f.observed:.6f} | "
            f"{f.delta:+.6f} |")


def could_not_compare_markdown(message: str, details: Sequence[str] = ()) -> str:
    """The step summary when the gate stops (exit 2), so the run's page says why."""
    return "\n".join(["### RAG Eval Lab retrieval gate: could not compare", "", message]
                     + ([""] + [f"- {d}" for d in details] if details else [])) + "\n"


def write_step_summary(path: Path, markdown: str) -> None:
    """Append, as GitHub Actions expects: other steps may have written to the same file."""
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(markdown)
