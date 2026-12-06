"""The pilot's answers and verdicts as a public file: pilot/answers.json. No API call; nothing secret.

    cd "Stage 4" && ../.venv/bin/python analysis/export_pilot.py [STORE]

STORE is the pilot's store, data/api/store/pilot.jsonl under the project by
default. The answers are rebuilt exactly as `pilot report` rebuilds them: the
same requests and windows from the corpus and the code, each stored response
checked against its request's hash, the same unit splitter and citation
checks, and the same verdict rule (verdicts.resolve) over the committed judge
list. API errors were never needed to resolve a pilot verdict (every stored
record succeeded), so the ledger isn't read.

For each of the 12 pilot questions it writes three answers, all generated
with `answer-v1` (the pilot's prompt; golden generation uses `answer-v2`):
- hhr-4.8k-med run 1: heading+hybrid+rerank, a 4,800-character window, medium
  effort; judged at medium, judged again at medium (the noise item) and at low;
- hhr-4.8k-med run 2: the same request sampled again; judged at medium;
- base-4.8k-med: the baseline (RAG Mini Chat's paragraph+TF-IDF), the same
  window size and effort; judged at medium and at low.
Each answer carries its text, its units with their citations mapped to
documentation sections (each with a link to fastapi.tiangolo.com: to the
section when its anchor is the page author's own `{ #anchor }`, else to its
page), each judge's verdict as code validated it, SC per judging item
(pilot_report.sc_of), and the tokens and dollars of every call behind it
(ledger.Pricing.usage_cost at the call's own mode, as the ledger settles it).

Left out: custom_ids, request keys, request and batch ids, ledger groups and
times, body hashes, the swap and closed-book items, and anything from the
ledger or the authorization records. A check then recomputes, from the file
alone, every number it shares with pilot/REPORT.json, and fails on any
difference.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Mapping, Sequence

STAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE))

from raglab import params  # noqa: E402
from raglab.blocks import cited_blocks  # noqa: E402
from raglab.corpus import project_root  # noqa: E402
from raglab.freemetrics import citation_grade  # noqa: E402
from raglab.judge import CorrectnessVerdict, SupportVerdict, outcome  # noqa: E402
from raglab.judging import needs_judging  # noqa: E402
from raglab.ledger import Pricing, money  # noqa: E402
from raglab.pilot import agreement, flip_rate, prose_citation_share, uncited_claim_share  # noqa: E402
from raglab.pilot_report import _answer, paired_difference, sc_of  # noqa: E402
from raglab.units import code_gate  # noqa: E402

PILOT = STAGE / "pilot"
OUT = PILOT / "answers.json"
SITE = "https://fastapi.tiangolo.com"
# (condition, sample, arm): what is exported, in this order, for every question.
EXPORTED = (("hhr-4.8k-med", 0, "hhr"), ("hhr-4.8k-med", 1, "hhr"), ("base-4.8k-med", 0, "baseline"))
# (item, effort, primary sample): the judging items an answer may have, in this order.
ITEMS = (("pilot-medium", "medium", 0), ("pilot-noise", "medium", 2), ("pilot-low", "low", 0))
# The items each exported answer is judged in (judgeplan.pilot_judge_list), when it doesn't abstain.
JUDGED = {("hhr-4.8k-med", 0): ("pilot-medium", "pilot-noise", "pilot-low"), ("hhr-4.8k-med", 1): ("pilot-medium",),
          ("base-4.8k-med", 0): ("pilot-medium", "pilot-low")}
USAGE_FIELDS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
ARMS = {
    "hhr": "heading chunks with the breadcrumb, hybrid+rerank (Stage 3's winner), packed to 4,800 characters",
    "baseline": "RAG Mini Chat as it shipped: paragraph chunks, TF-IDF, no breadcrumb, packed to 4,800 characters",
}
# Keys that must never appear in the public file, and value shapes that would mean an id, a hash or a path leaked.
FORBIDDEN_KEYS = frozenset({"request_id", "batch_id", "request_key", "custom_id", "body_sha256", "group",
                            "received_at", "hmac", "signature", "authorization", "key_sha256", "id_token"})
FORBIDDEN_VALUES = (
    ("a personal path", re.compile(r"/Users/|/home/|/private/|/tmp/|[A-Za-z]:\\Users")),
    ("an API key", re.compile(r"sk-ant-")),
    ("a token", re.compile(r"\bhf_[A-Za-z0-9]{30,}|\bgh[pousr]_[A-Za-z0-9]{36,}")),
    ("a custom_id", re.compile(r"\br[0-9a-f]{56}s\d{2}\b")),
    ("a request or batch id", re.compile(r"\b(?:msgbatch|msg|req)_[A-Za-z0-9]{8,}")),
    ("a 64-hex digest (an HMAC or a key)", re.compile(r"\b[0-9a-f]{64}\b")),
)


class ExportError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------- links


_AUTHORED_ANCHOR = re.compile(r"\{\s*#([^\s}]+)\s*\}")


def page_url(doc_id: str) -> str:
    """The page's address on the docs site (MkDocs directory URLs): index pages are their folder."""
    if doc_id == "index":
        return f"{SITE}/"
    if doc_id.endswith("/index"):
        return f"{SITE}/{doc_id[:-len('index')]}"
    return f"{SITE}/{doc_id}/"


class DocsLinks:
    """Section links built from the pinned corpus: the anchor is kept only where the page's author wrote it as
    `{ #anchor }` (1,130 of the corpus's 1,176 headings); a generated slug might not match the site's, so those
    sections link to their page."""

    def __init__(self, corpus_dir: Path) -> None:
        self.corpus_dir = corpus_dir
        self._authored: dict[str, frozenset[str]] = {}

    def authored(self, doc_id: str) -> frozenset[str]:
        if doc_id not in self._authored:
            path = self.corpus_dir / "docs" / f"{doc_id}.md"
            text = path.read_text(encoding="utf-8") if path.is_file() else ""
            self._authored[doc_id] = frozenset(_AUTHORED_ANCHOR.findall(text))
        return self._authored[doc_id]

    def url(self, location: str) -> str:
        doc_id, _, anchor = location.partition("#")
        base = page_url(doc_id)
        return f"{base}#{anchor}" if anchor and anchor in self.authored(doc_id) else base


# ---------------------------------------------------------------------------------------------------- pieces


def usage_of(response: Mapping) -> dict:
    """The billed counts of one response, thinking tokens included in output_tokens and also given apart."""
    usage = response.get("usage") or {}
    out = {name: int(usage.get(name) or 0) for name in USAGE_FIELDS}
    details = usage.get("output_tokens_details") or {}
    if isinstance(details, Mapping) and details.get("thinking_tokens") is not None:
        out["thinking_tokens"] = int(details["thinking_tokens"])
    return out


def call_json(response: Mapping, mode: str, pricing: Pricing) -> dict:
    """One billed call: its model, how it was sent, its tokens and its dollars as the ledger prices them."""
    priced = "batch" if mode == "batch" else "standard"  # as plan4.counted maps a line's mode to a price
    model = response.get("model")
    cost, flags = pricing.usage_cost(model, response.get("usage") or {}, priced)
    return {"model": model, "mode": priced, "usage": usage_of(response), "cost_usd": money(cost),
            "price_flags": list(flags)}


def section_json(location: str, index, links: DocsLinks) -> dict:
    ref = index.get(location)
    return {"location": location, "doc_id": location.partition("#")[0],
            "heading_path": list(ref.heading_path) if ref is not None else [], "url": links.url(location)}


def citation_json(c, docs, grades: Mapping[str, int], index, links: DocsLinks) -> dict:
    """A citation as the documentation sections its blocks fall in (Block.section, as freemetrics reads it), and
    its grade bucket by freemetrics.citation_grade against the pilot's labels. A citation of heading lines alone
    falls in no section ("heading only"): its pages are given instead."""
    blocks = cited_blocks(c, docs)
    sections = list(dict.fromkeys(b.section for b in blocks if b.section is not None))
    out = {"document": c.document_index, "blocks": [c.start_block, c.end_block],
           "grade": citation_grade(blocks, grades),
           "sections": [section_json(loc, index, links) for loc in sections]}
    if not sections:
        out["pages"] = [{"doc_id": d, "url": page_url(d)} for d in dict.fromkeys(b.doc_id for b in blocks)]
    return out


def support_json(v: SupportVerdict) -> dict:
    return {"units": [{"id": u.id, "claim": u.claim, "support": u.support, "supported": u.supported,
                       "quotes_held": u.quotes_held, "quotes_failed": u.quotes_failed, "reason": u.reason}
                      for u in v.units],
            "all_supported": v.all_supported, "support_rate": v.support_rate, "warnings": list(v.warnings)}


def correctness_json(v: CorrectnessVerdict) -> dict:
    return {"conveyed": dict(sorted(v.conveyed.items())), "essential": list(v.essential), "correct": v.correct,
            "contradiction": v.contradiction, "contradiction_claimed": v.contradiction_claimed,
            "abstention": v.abstention, "resolves": v.resolves, "warnings": list(v.warnings)}


def verdict_json(judgment, lines: Mapping, records: Mapping, pricing: Pricing) -> dict:
    """One judge's verdict on one answer in one item, with the call whose output it is."""
    out = {"judge": judgment.judge, "state": judgment.state}
    if judgment.state != "verdict":
        return out
    v = judgment.verdict
    out.update(support_json(v) if judgment.judge == "F" else correctness_json(v))
    line = lines[judgment.used]
    out["attempt"] = line.role
    out["call"] = call_json(records[judgment.used].response or {}, line.line.mode, pricing)
    return out


def outcome_json(s, f, c, key_needed: bool) -> dict:
    """SC by pilot_report.sc_of (None when a needed verdict is missing) and the supporting numbers by
    judge.outcome; `correct` is None for a question no section answers (C isn't asked)."""
    sc = sc_of(s, f, c, key_needed)
    o = outcome(s.answer, f, c)
    return {"sc": sc, "correct": o.correct if key_needed else None, "support_rate": o.support_rate,
            "penalized": o.penalized, "abstained": o.abstained}


def answer_json(arm: str, s, record, judgments: Mapping, key_needed: bool, grades: Mapping[str, int], index,
                links: DocsLinks, lines: Mapping, records: Mapping, pricing: Pricing) -> dict:
    """One stored answer, as the judges saw it, with every verdict the pilot recorded on it."""
    a = s.answer
    units = [{"id": u.id, "text": u.text, "is_code": u.is_code,
              "citations": [citation_json(c, s.docs, grades, index, links) for c in u.citations]} for u in a.units]
    verdicts, outcomes = [], {}
    for item, effort, sample in ITEMS:
        if item not in JUDGED[(s.line.condition, s.line.sample)]:
            continue
        f = judgments.get(("F", item, sample))
        c = judgments.get(("C", item, sample))
        for j in (f, c):
            if j is not None:
                verdicts.append({"item": item, "effort": effort, **verdict_json(j, lines, records, pricing)})
        fv = f.verdict if f is not None and f.state == "verdict" else None
        cv = c.verdict if c is not None and c.state == "verdict" else None
        outcomes[item] = outcome_json(s, fv, cv, key_needed)  # an abstention, never judged, scores 0
    if not verdicts and needs_judging(a):
        raise ExportError(f"{s.line.question} {s.line.condition} run {s.line.sample + 1}: no verdict recorded")
    return {"arm": arm, "condition": s.line.condition, "run": s.line.sample + 1, "status": a.status,
            "abstained": a.abstained, "text": a.text, "units": units, "code_gate": code_gate(a),
            "citations_total": a.citations_total, "citations_failed": a.citations_failed,
            "generation": call_json(record.response or {}, s.line.mode, pricing),
            "verdicts": verdicts, "outcomes": outcomes}


# ---------------------------------------------------------------------------------------------------- the file


def build(*, questions, stored: Mapping, graded: Mapping, labels: Mapping, all_judgments: Mapping,
          judge_lines: Sequence, records: Mapping, index, links: DocsLinks, pricing: Pricing,
          generation_modes: Mapping[str, str], corpus: Mapping) -> dict:
    """The whole export. `all_judgments` is cli4_judge.judgments' output, keyed (judge, answered, item, planted,
    sample); `records` maps every stored custom_id to its Record; `generation_modes` maps each generation
    custom_id to its plan line's mode (for the totals)."""
    lines = {jl.line.custom_id: jl for jl in judge_lines}
    by_answer: dict[str, dict] = defaultdict(dict)
    for (judge, answered, item, planted, sample), j in all_judgments.items():
        if planted is None and item in {i for i, _, _ in ITEMS}:
            by_answer[answered][(judge, item, sample)] = j
    out_questions = []
    for q in questions:
        g = graded[q.id]
        key_needed = g.key is not None
        answers = []
        for condition, sample, arm in EXPORTED:
            cid, s = _answer(stored, condition, q.id, sample)
            if s is None:
                raise ExportError(f"{q.id}: no stored {condition} run {sample + 1}")
            answers.append(answer_json(arm, s, records[cid], by_answer.get(cid, {}), key_needed,
                                       labels.get(q.id, {}), index, links, lines, records, pricing))
        out_questions.append({
            "id": q.id, "question": q.text, "style": q.style,
            "target": None if q.target is None else section_json(q.target, index, links),
            "key": None if g.key is None else [{"id": n.id, "text": n.text, "essential": n.essential,
                                                "alternatives": list(n.alternatives)} for n in g.key],
            "answers": answers})
    totals: dict[str, list] = {"generation": [], "judging": []}
    for cid, rec in sorted(records.items()):
        if cid in generation_modes:
            totals["generation"].append(call_json(rec.response or {}, generation_modes[cid], pricing))
        elif cid in lines:
            totals["judging"].append(call_json(rec.response or {}, lines[cid].line.mode, pricing))
        else:
            raise ExportError("a stored record matches no pilot request: run this on the pilot's own store")
    return {
        "about": ("Stage 4's pilot: 12 made-up questions, never golden. Answers by claude-haiku-5-5 under "
                  "prompts/answer-v1.md; verdicts by claude-opus-5-5 (F: support of each unit from its own cited "
                  "excerpts; C: correctness against the question's key). A pilot, not a confirmatory result: it "
                  "set operating values for the golden run (pilot/REPORT.md). Written by "
                  "analysis/export_pilot.py from the pilot's store."),
        "corpus": dict(corpus),
        "arms": dict(ARMS),
        "models": {"generator": params.GENERATOR, "judge": params.JUDGE},
        "pricing": {"as_of": pricing.as_of, "file": "pricing.json"},
        "links": ("Each section links to fastapi.tiangolo.com: to the section when its anchor is the page "
                  "author's own { #anchor }, else to its page. The site follows the current FastAPI release; the "
                  "pilot read the docs pinned at the corpus ref."),
        "questions": out_questions,
        "totals": {phase: {"calls": len(calls),
                           "cost_usd": money(sum((Decimal(c["cost_usd"]) for c in calls), Decimal(0)))}
                   for phase, calls in totals.items()},
    }


def dumps(export: Mapping) -> str:
    return json.dumps(export, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def forbidden(obj, where: str = "$") -> list[str]:
    """Every key or value in the export that must not be public."""
    found = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k).lower() in FORBIDDEN_KEYS:
                found.append(f"{where}.{k}: a forbidden key")
            found += forbidden(v, f"{where}.{k}")
    elif isinstance(obj, (list, tuple)):
        for n, v in enumerate(obj):
            found += forbidden(v, f"{where}[{n}]")
    elif isinstance(obj, str):
        found += [f"{where}: {what}" for what, pattern in FORBIDDEN_VALUES if pattern.search(obj)]
    return found


# ---------------------------------------------------------------------------------------------------- the check


def _answers(export: Mapping, arm: str, run: int) -> list[tuple[dict, dict]]:
    return [(q, a) for q in export["questions"] for a in q["answers"] if a["arm"] == arm and a["run"] == run]


def _verdict(a: Mapping, item: str, judge: str) -> dict | None:
    return next((v for v in a["verdicts"] if v["item"] == item and v["judge"] == judge and v["state"] == "verdict"),
                None)


def _as_answer(a: Mapping):
    """Just enough of a units.Answer for pilot.prose_citation_share, rebuilt from the file."""
    return SimpleNamespace(status=a["status"], abstained=a["abstained"],
                           units=[SimpleNamespace(text=u["text"], citations=u["citations"]) for u in a["units"]])


def recomputed(export: Mapping) -> dict:
    """The numbers pilot/REPORT.json also gives, recomputed from the export alone with Stage 4's own functions."""
    out: dict = {}
    hhr = [_as_answer(a) for _, a in _answers(export, "hhr", 1) + _answers(export, "hhr", 2)]
    base = [_as_answer(a) for _, a in _answers(export, "baseline", 1)]
    out["prose_citation_share"] = {"hhr": prose_citation_share(hhr), "baseline": prose_citation_share(base)}
    pairs = {}
    for arm in ("hhr", "baseline"):
        units = []
        for _, a in _answers(export, arm, 1):
            f = _verdict(a, "pilot-medium", "F")
            if f is not None:
                units += [(bool(u["citations"]), v["claim"]) for u, v in zip(a["units"], f["units"])]
        pairs[arm] = units
    out["uncited_claim_share"] = uncited_claim_share(pairs)
    arms, sc_by = {}, {}
    for arm in ("hhr", "baseline"):
        units_m, units_l, nug_m, nug_l, sc_m, sc_l = [], [], [], [], [], []
        by_q = {}
        for q, a in _answers(export, arm, 1):
            fm, fl = _verdict(a, "pilot-medium", "F"), _verdict(a, "pilot-low", "F")
            cm, cl = _verdict(a, "pilot-medium", "C"), _verdict(a, "pilot-low", "C")
            if a["status"] == "ok" and not a["abstained"]:
                for u in a["units"]:
                    units_m.append(next((v["support"] for v in fm["units"] if v["id"] == u["id"]), None) if fm else None)
                    units_l.append(next((v["support"] for v in fl["units"] if v["id"] == u["id"]), None) if fl else None)
                for n in (q["key"] or ()):
                    nug_m.append(cm["conveyed"].get(n["id"]) if cm else None)
                    nug_l.append(cl["conveyed"].get(n["id"]) if cl else None)
            m = a["outcomes"].get("pilot-medium", {}).get("sc")
            low = a["outcomes"].get("pilot-low", {}).get("sc")
            sc_m.append(m)
            sc_l.append(low)
            by_q[q["id"]] = (m, low)
        arms[arm] = {"units": agreement(units_m, units_l), "nuggets": agreement(nug_m, nug_l),
                     "sc_agree": sum(x == y and x is not None for x, y in zip(sc_m, sc_l)), "sc_compared": len(sc_m)}
        sc_by[arm] = by_q
    out["arms"] = arms
    out["paired_difference"] = {
        effort: paired_difference({q: v[i] for q, v in sc_by["hhr"].items()},
                                  {q: v[i] for q, v in sc_by["baseline"].items()})
        for i, effort in enumerate(("medium", "low"))}
    first, again, run1, run2 = [], [], [], []
    for (_, a1), (_, a2) in zip(_answers(export, "hhr", 1), _answers(export, "hhr", 2)):
        x, y = a1["outcomes"].get("pilot-medium", {}).get("sc"), a1["outcomes"].get("pilot-noise", {}).get("sc")
        z = a2["outcomes"].get("pilot-medium", {}).get("sc")
        if x is not None and y is not None:
            first.append(x)
            again.append(y)
        if x is not None and z is not None:
            run1.append(x)
            run2.append(z)
    out["rejudge_flip_rate"] = flip_rate(first, again)
    out["hhr_run_to_run_flip_rate"] = flip_rate(run1, run2)
    out["citations_failed"] = sum(a["citations_failed"] for q in export["questions"] for a in q["answers"])
    return out


def check_against_report(export: Mapping, report: Mapping) -> list[str]:
    """Every difference between the export and pilot/REPORT.json where both give the same number."""
    got = recomputed(export)
    r2, r3, r4 = report["rule2_prompt_fix"], report["rule3_low_effort"], report["rule4_power"]
    expected = {
        "prose_citation_share": r2["prose_citation_share"],
        "uncited_claim_share": r2["uncited_claim_share"],
        "arms": {arm: {k: r3["arms"][arm][k] for k in ("units", "nuggets", "sc_agree", "sc_compared")}
                 for arm in ("hhr", "baseline")},
        "paired_difference": r3["paired_difference"],
        "rejudge_flip_rate": r4["rejudge_flip_rate"],
        "hhr_run_to_run_flip_rate": r4["hhr_run_to_run_flip_rate"],
        "citations_failed": len(report["rule6_citation_failures"]),
    }
    problems = []

    def compare(path: str, a, b) -> None:
        if isinstance(b, Mapping):
            for k in b:
                compare(f"{path}.{k}", (a or {}).get(k) if isinstance(a, Mapping) else None, b[k])
        elif isinstance(b, float) or isinstance(a, float):
            if a is None or b is None or abs(a - b) > 1e-12:
                problems.append(f"{path}: export {a!r}, REPORT.json {b!r}")
        elif a != b:
            problems.append(f"{path}: export {a!r}, REPORT.json {b!r}")

    compare("", got, expected)
    return problems


# ---------------------------------------------------------------------------------------------------- main


def default_store() -> Path:
    return project_root() / "data" / "api" / "store" / "pilot.jsonl"


def export_from_store(store_path: Path) -> dict:
    """Rebuild the pilot's world as `pilot report` does (cli4_judge.pilot_world), from the given store."""
    from raglab import cli4
    from raglab.cli4_judge import judgments
    from raglab.corpus import CorpusLock, default_corpus_dir, default_lock_path
    from raglab.judgeplan import graded_questions, stored_answers
    from raglab.judging import read_judge_list
    from raglab.sets import pilot_questions
    from raglab.store import Store

    if not store_path.is_file():
        raise ExportError(f"no pilot store at {store_path.name}: pass its path")
    questions = pilot_questions()
    docs, by_id, index = cli4._corpus()
    built = {line.custom_id: (line, body, shown) for line, body, shown in cli4.generation_requests("pilot")}
    store = Store(store_path)
    stored = stored_answers(store, built)
    keys = json.loads((PILOT / "keys.json").read_text(encoding="utf-8"))["keys"]
    labels = json.loads((PILOT / "labels.json").read_text(encoding="utf-8"))["labels"]
    graded = graded_questions(questions, keys, by_id, index)
    world = (questions, by_id, index, stored, graded, labels)
    planned = read_judge_list(cli4.REQUEST_LISTS["pilot-judging"])
    all_j = judgments(planned, world, store, {})
    lock = CorpusLock.load(default_lock_path())
    records = {rec.custom_id: rec for rec in store}
    return build(questions=questions, stored=stored, graded=graded, labels=labels, all_judgments=all_j,
                 judge_lines=planned, records=records, index=index,
                 links=DocsLinks(default_corpus_dir(lock.ref)), pricing=Pricing.load(STAGE / "pricing.json"),
                 generation_modes={cid: line.mode for cid, (line, _, _) in built.items()},
                 corpus={"ref": lock.ref, "fingerprint": lock.fingerprint[:12]})


def main(argv: Sequence[str] | None = None, out: Path = OUT) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("store", nargs="?", type=Path, default=None,
                        help="the pilot's store (default: data/api/store/pilot.jsonl under the project)")
    parser.add_argument("--out", type=Path, default=out)
    args = parser.parse_args(argv)
    try:
        export = export_from_store(args.store or default_store())
    except (RuntimeError, ValueError, OSError, KeyError) as e:  # ExportError, StoreError, LedgerError among them
        print(f"Error: {e}", file=sys.stderr)
        return 1
    leaks = forbidden(export)
    if leaks:
        print("Error: the export holds what must not be public:\n  " + "\n  ".join(leaks[:20]), file=sys.stderr)
        return 1
    report = json.loads((PILOT / "REPORT.json").read_text(encoding="utf-8"))
    problems = check_against_report(export, report)
    if problems:
        print("Error: the export disagrees with pilot/REPORT.json:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    args.out.write_text(dumps(export), encoding="utf-8")
    n = sum(len(q["answers"]) for q in export["questions"])
    v = sum(len(a["verdicts"]) for q in export["questions"] for a in q["answers"])
    t = export["totals"]
    print(f"{args.out.name}: {len(export['questions'])} questions, {n} answers, {v} verdicts; the store's "
          f"{t['generation']['calls']} generation calls ${t['generation']['cost_usd']}, {t['judging']['calls']} "
          f"judge calls ${t['judging']['cost_usd']}; agrees with REPORT.json where both report a number")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
