"""The judge-free metrics: what code alone says about each golden answer (PLAN.md, "By code, for every answer").

Every one of the golden answers, in all 15 arms, gets every judge-free metric (PLAN.md:228-230, 300-314). They
feed the exploratory tables (PLAN.md:854-912) and never a test. `answer_metrics` measures one answer, as
units.parse_reply cut it, against the window documents its request carried:
- its units, and how many carry a citation;
- the code gate (units.code_gate);
- its citations by the grade of the cited section: 2, 1, 0, unjudged, or "heading only";
- whether it cites an answering section, and whether it cites a key block (a block holding an essential
  nugget's quote), with the block counts each one's lift over the window is pooled from;
- its units "in a title only";
- its backticked names found in neither the window nor the question;
- its tokens, and its dollars at batch and at standard prices.
`arm_summary` pools one arm's answers with question-bootstrap intervals (stats.SEED, stats.RESAMPLES), and
`citation_integrity` counts each arm's failed citations, where more than 0.5% stops the stage
(PLAN.md:287-293, through evaluate4.citation_failure_stop).

Rules the plan leaves open, fixed here:
- An answer's citations are its distinct cited block ranges, (document, first block, end block), over all its
  units: a reply block that overlaps two units lends its citation to both, and counts once.
- A citation counts under the highest grade among the sections its blocks fall in, and as unjudged only if
  none of those sections is judged. A citation whose blocks are all heading lines (no section) is "heading
  only". Grades are v3's plus the top-up labels (annotations4.cite_grades; PLAN.md:444-449).
- A block is an answering block when its section is graded 2. A block is a key block when some occurrence of
  an essential nugget's quote overlaps it, the quote matched as judge.quote_holds matches (whitespace aside)
  in one document's blocks joined in order: a quote that spans two blocks makes both of them key blocks.
- Lift is pooled per arm over the answers that cite at least one block: the share of their cited blocks that
  are answering (or key) blocks, over that share among their windows' blocks.
- "In a title only" (PLAN.md:309-310): a unit of 40 or more non-whitespace characters, heading lines included
  (only the code gate sets them aside, PLAN.md:302-303), at least one of whose backticked names or numbers
  appears in a window title and in no block. Names and numbers are planted.py's, matched as planted.py matches
  them (a number only as a whole token).
- Titles count as part of the window for "in neither the window nor the question", where the request carried
  them. An untitled arm's documents reach the model without their titles (generate.api_document), so its window
  has none: nothing in it is in a title only, and a name found only in a title is unknown.
- Money is exact (ledger.money); $ per 1,000 answers is rounded to 6 decimals. Medians are nearest-rank
  (pilot.nearest_rank), an observed value.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Iterable, Mapping, Sequence

import numpy as np

from raglab import params
from raglab.blocks import Block, Citation, WindowDoc, cited_blocks
from raglab.evaluate4 import citation_failure_stop
from raglab.ledger import Pricing, money
from raglab.pilot import nearest_rank
from raglab.planted import _NUMBER, _contains_literal, names
from raglab.stats import CONFIDENCE, RESAMPLES, SEED, bootstrap_indices, mean_ci, wilson_ci
from raglab.units import Answer, code_gate

HEADING_ONLY = "heading only"
UNJUDGED = "unjudged"
BUCKETS = ("2", "1", "0", UNJUDGED, HEADING_ONLY)  # PLAN.md:304-305, highest grade first
BLOCK_COUNTS = ("cited", "cited_answering", "cited_key", "window", "window_answering", "window_key")
TOKENS = (("input", "input_tokens"), ("output", "output_tokens"), ("cache_read", "cache_read_input_tokens"),
          ("cache_write", "cache_creation_input_tokens"))  # output_tokens includes thinking
PRICES = ("batch", "standard")  # golden generation is billed at batch prices; the chart sorts by standard
PER_ANSWERS = 1000
USD_PLACES = Decimal("0.000001")
METRICS = ("units", "cited_units", "code_gate", "citations", "cites_answering", "cites_key", "blocks", "long_units",
           "title_only", "names", "unknown_names", "tokens", "usd", "usage_flags")


# ---------------------------------------------------------------------------------------------------- one answer


def essential_quotes(entry: Mapping | None) -> list[str]:
    """Every quote of a key's essential nuggets, in key order without repeats: what makes a block a key block.

    `entry` is one question's key as golden/v3-keys.json holds it (annotations4.load_keys(path)["keys"][qid]):
    {"nuggets": [{"id", "text", "essential": bool, "alternatives": [str], "quotes": [{"section": "R1",
    "quote": str}]}], "reference": [location], "trimmed": int, "removed_by_cap": [...]}. Only each nugget's
    "essential" and its quotes' "quote" are read. None, for a question with no key, gives [].
    """
    if entry is None:
        return []
    nuggets = entry.get("nuggets") if isinstance(entry, Mapping) else None
    if not isinstance(nuggets, list):
        raise ValueError("a key entry needs a list of nuggets (golden/v3-keys.json's keys[question])")
    out = []
    for i, nugget in enumerate(nuggets, start=1):
        if not isinstance(nugget, Mapping) or not isinstance(nugget.get("essential"), bool) \
                or not isinstance(nugget.get("quotes"), list):
            raise ValueError(f"nugget {i}: needs a boolean essential and a list of quotes")
        if not nugget["essential"]:
            continue
        for q in nugget["quotes"]:
            if not isinstance(q, Mapping) or not isinstance(q.get("quote"), str):
                raise ValueError(f"nugget {i}: each quote is {{section, quote}} with a string quote")
            out.append(q["quote"])
    return list(dict.fromkeys(out))


def citation_grade(blocks: Sequence[Block], grades: Mapping[str, int]) -> str:
    """One citation's bucket (one of BUCKETS), from the blocks it names and the question's {location: grade}.

    The highest grade among the sections its blocks fall in ("2", "1" or "0"); "unjudged" if no such section
    is graded; "heading only" if every block it names is a heading line (Block.section None).
    """
    sections = [b.section for b in blocks if b.section is not None]
    if not sections:
        return HEADING_ONLY
    graded = [grades[s] for s in sections if s in grades]
    for g in graded:
        if isinstance(g, bool) or g not in (0, 1, 2):
            raise ValueError(f"a section's grade is 0, 1 or 2, not {g!r}")
    return str(max(graded)) if graded else UNJUDGED


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def key_blocks(docs: Sequence[WindowDoc], quotes: Sequence[str]) -> set[tuple[int, int]]:
    """(document index, block index) of every block some occurrence of a quote overlaps.

    docs: the WindowDocs a request carried; quotes: quote strings (essential_quotes of the question's key).

    Each document's blocks are joined in order and compared with whitespace collapsed, as judge.quote_holds
    compares: a quote inside one block marks that block, a quote across two blocks marks both. A quote is
    never matched across two documents, nor in a title.
    """
    out: set[tuple[int, int]] = set()
    wanted = [q for q in dict.fromkeys(_collapsed(q) for q in quotes) if q]
    for d, doc in enumerate(docs):
        spans, pieces, pos = [], [], 0
        for k, block in enumerate(doc.blocks):
            text = _collapsed(block.text)
            if not text:
                continue
            spans.append((k, pos, pos + len(text)))
            pieces.append(text)
            pos += len(text) + 1
        joined = " ".join(pieces)
        for quote in wanted:
            at = joined.find(quote)
            while at >= 0:
                end = at + len(quote)
                out.update((d, k) for k, start, stop in spans if start < end and at < stop)
                at = joined.find(quote, at + 1)
    return out


def _citations(answer: Answer) -> list[Citation]:
    """The answer's distinct citations, by block range, in unit order."""
    seen: dict[tuple[int, int, int], Citation] = {}
    for unit in answer.units:
        for c in unit.citations:
            seen.setdefault((c.document_index, c.start_block, c.end_block), c)
    return list(seen.values())


def _in_title_only(text: str, titles: Sequence[str], blocks: Sequence[str]) -> bool:
    tokens = dict.fromkeys([*names(text), *_NUMBER.findall(text)])
    return any(any(_contains_literal(t, tok) for t in titles) and not any(_contains_literal(b, tok) for b in blocks)
               for tok in tokens)


def _usage_tokens(usage: Mapping) -> dict[str, int]:
    out = {}
    for name, field in TOKENS:
        value = usage.get(field) or 0
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"usage {field} must be a count of tokens, not {value!r}")
        out[name] = value
    return out


def answer_metrics(answer: Answer, docs: Sequence[WindowDoc], question_text: str, grades: Mapping[str, int],
                   quotes: Sequence[str], usage: Mapping, pricing: Pricing, model: str = params.GENERATOR, *,
                   titled: bool) -> dict:
    """Every judge-free metric of one answer (PLAN.md:300-314), as a JSON-ready dict of counts.

    answer: units.parse_reply's Answer, any status; docs: the WindowDocs its request carried (() for
    closed-book), titles kept as window_documents builds them; question_text: the question as asked; grades:
    {location: 0|1|2} for its question (annotations4.cite_grades(v3, cited)[qid]); quotes: essential_quotes(its
    key entry); usage: the response's usage as the API reported it ({"input_tokens", "output_tokens",
    "cache_read_input_tokens", "cache_creation_input_tokens", ...}); pricing: ledger.Pricing (pricing.json);
    model: the generator; titled: whether the request carried the documents' titles, its condition's
    windows.CONDITIONS[name].titles. An untitled request's documents go without them (generate.api_document),
    so its window has no title: docs' titles are then never read.

    Returns {"units": int, "cited_units": int, "code_gate": bool,
             "citations": {bucket: int for bucket in BUCKETS}, "cites_answering": bool, "cites_key": bool,
             "blocks": {"cited", "cited_answering", "cited_key", "window", "window_answering", "window_key"},
             "long_units": int, "title_only": int, "names": int, "unknown_names": int,
             "tokens": {"input", "output", "cache_read", "cache_write"},
             "usd": {"batch": str, "standard": str}, "usage_flags": [str]}.
    Blocks are counted once each, by (document, block). "long_units" counts the units of 40 or more
    non-whitespace characters, heading lines included, and "title_only" those of them in a title only; "names"
    counts the answer's distinct backticked names and "unknown_names" those in no block, no title the request
    carried and not in the question. Dollars are exact strings (ledger.money) from Pricing.usage_cost;
    "usage_flags" are its flags (unpriced fields, US-only inference).
    """
    if not isinstance(usage, Mapping):
        raise ValueError("an answer's usage is the response's usage mapping")
    if not isinstance(titled, bool):
        raise ValueError("titled is the condition's titles flag (windows.CONDITIONS[name].titles)")
    window = {(d, k): b for d, doc in enumerate(docs) for k, b in enumerate(doc.blocks)}
    answering = {pos for pos, b in window.items() if b.section is not None and grades.get(b.section) == 2}
    keyed = key_blocks(docs, quotes)
    by_grade = dict.fromkeys(BUCKETS, 0)
    cited: set[tuple[int, int]] = set()
    for c in _citations(answer):
        by_grade[citation_grade(cited_blocks(c, docs), grades)] += 1
        cited.update((c.document_index, k) for k in range(c.start_block, c.end_block))
    block_texts = [b.text for b in window.values()]
    titles = [doc.title for doc in docs] if titled else []
    long = [u for u in answer.units if len("".join(u.text.split())) >= params.CODE_GATE_MIN_CHARS]
    found = names(answer.text)
    known = [*block_texts, *titles, question_text]
    usd, flags = {}, []
    for price in PRICES:
        cost, flags = pricing.usage_cost(model, usage, price)
        usd[price] = money(cost)
    return {
        "units": len(answer.units),
        "cited_units": answer.cited_units,
        "code_gate": code_gate(answer),
        "citations": by_grade,
        "cites_answering": bool(cited & answering),
        "cites_key": bool(cited & keyed),
        "blocks": {"cited": len(cited), "cited_answering": len(cited & answering), "cited_key": len(cited & keyed),
                   "window": len(window), "window_answering": len(answering), "window_key": len(keyed)},
        "long_units": len(long),
        "title_only": sum(_in_title_only(u.text, titles, block_texts) for u in long),
        "names": len(found),
        "unknown_names": sum(not any(_contains_literal(t, n) for t in known) for n in found),
        "tokens": _usage_tokens(usage),
        "usd": usd,
        "usage_flags": list(flags),
    }


# ---------------------------------------------------------------------------------------------------- one arm


def _count(row: Mapping, field: str, where: str) -> int:
    value = row.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{where}.{field}: must be a count, not {value!r}")
    return value


def _checked(row: object, qid: str) -> dict:
    """One answer_metrics row, its fields and their types checked; refused whole otherwise."""
    if not isinstance(row, Mapping) or sorted(row) != sorted(METRICS):
        raise ValueError(f"{qid}: not an answer_metrics row (fields {sorted(METRICS)})")
    for field in ("units", "cited_units", "long_units", "title_only", "names", "unknown_names"):
        _count(row, field, qid)
    for field in ("code_gate", "cites_answering", "cites_key"):
        if not isinstance(row[field], bool):
            raise ValueError(f"{qid}.{field}: must be true or false")
    for field, keys in (("citations", BUCKETS), ("blocks", BLOCK_COUNTS), ("tokens", [n for n, _ in TOKENS])):
        if not isinstance(row[field], Mapping) or sorted(row[field]) != sorted(keys):
            raise ValueError(f"{qid}.{field}: must hold exactly {list(keys)}")
        for key in keys:
            _count(row[field], key, f"{qid}.{field}")
    if row["cited_units"] > row["units"] or row["title_only"] > row["long_units"] or \
            row["unknown_names"] > row["names"]:
        raise ValueError(f"{qid}: a part counts more than its whole")
    b = row["blocks"]
    if not (b["cited_answering"] <= b["cited"] and b["cited_key"] <= b["cited"] and
            b["window_answering"] <= b["window"] and b["window_key"] <= b["window"]):
        raise ValueError(f"{qid}.blocks: a part counts more than its whole")
    if not isinstance(row["usd"], Mapping) or sorted(row["usd"]) != sorted(PRICES):
        raise ValueError(f"{qid}.usd: must hold exactly {list(PRICES)}")
    try:
        usd = {p: Decimal(row["usd"][p]) for p in PRICES}
    except (InvalidOperation, TypeError):
        raise ValueError(f"{qid}.usd: dollars are decimal strings (ledger.money)") from None
    if any(not v.is_finite() or v < 0 for v in usd.values()):
        raise ValueError(f"{qid}.usd: dollars are finite and not negative")
    return {**row, "usd": usd}


def _interval(boots: np.ndarray) -> tuple[float | None, float | None]:
    if boots.size == 0:
        return None, None
    tail = (1 - CONFIDENCE) / 2 * 100
    lo, hi = np.percentile(boots, [tail, 100 - tail])
    return float(lo), float(hi)


def _pooled(num: np.ndarray, den: np.ndarray, indices: np.ndarray) -> dict:
    """Σ num / Σ den over the arm's questions, with a question-bootstrap interval; a resample whose Σ den is 0
    has no share and is dropped and counted (None throughout when no question has any den)."""
    total = float(den.sum())
    n_r, d_r = num[indices].sum(axis=1), den[indices].sum(axis=1)
    ok = d_r > 0
    lo, hi = _interval(n_r[ok] / d_r[ok])
    return {"share": float(num.sum()) / total if total else None, "lo": lo, "hi": hi, "num": int(num.sum()),
            "den": int(total), "undefined_resamples": int((~ok).sum())}


def _lift(rows: Sequence[Mapping], cited: str, window: str, indices: np.ndarray) -> dict:
    """The pooled lift of cited blocks over window blocks, over the answers that cite at least one block."""
    citing = np.array([r["blocks"]["cited"] > 0 for r in rows])

    def col(field: str) -> np.ndarray:
        return np.array([r["blocks"][field] for r in rows], dtype=float) * citing

    cn, cd, wn, wd = col(cited), col("cited"), col(window), col("window")
    cn_r, cd_r, wn_r, wd_r = (x[indices].sum(axis=1) for x in (cn, cd, wn, wd))
    ok = (cd_r > 0) & (wn_r > 0)
    lo, hi = _interval((cn_r[ok] / cd_r[ok]) / (wn_r[ok] / wd_r[ok]))
    cited_share = float(cn.sum() / cd.sum()) if cd.sum() else None
    window_share = float(wn.sum() / wd.sum()) if wd.sum() else None
    lift = cited_share / window_share if cited_share is not None and window_share else None
    return {"lift": lift, "lo": lo, "hi": hi, "cited_share": cited_share, "window_share": window_share,
            "answers": int(citing.sum()), "undefined_resamples": int((~ok).sum())}


def _wilson(flags: Sequence[bool]) -> dict:
    if not flags:
        return {"share": None, "lo": None, "hi": None, "yes": 0, "n": 0}
    share, lo, hi = wilson_ci([float(x) for x in flags])
    return {"share": share, "lo": lo, "hi": hi, "yes": int(sum(flags)), "n": len(flags)}


def _per_1000(total: Decimal, n: int) -> str:
    return money((total * PER_ANSWERS / n).quantize(USD_PLACES))


def arm_summary(by_question: Mapping[str, Mapping]) -> dict:
    """One arm's judge-free metrics, pooled, with 95% intervals from a question bootstrap.

    by_question: {question id: answer_metrics(...)}, one answer per question (pass one run: run 1 for the
    chain arms). Questions are taken in sorted order for stats.bootstrap_indices(n, RESAMPLES, SEED).

    Returns {"answers": n,
             "units": {"mean", "lo", "hi"} (units per answer),
             "cited_share": pooled cited units over units,
             "code_gate", "cites_answering", "cites_key": {"share", "lo", "hi", "yes", "n"} (Wilson, over answers),
             "citations": {bucket: pooled bucket count over citations},
             "answering_lift", "key_lift": {"lift", "lo", "hi", "cited_share", "window_share", "answers",
                                            "undefined_resamples"},
             "title_only": pooled over long units, "unknown_names": pooled over names,
             "tokens": {"mean": {"input", "output", "cache_read", "cache_write"}, "median_output": int},
             "usd_per_1000": {"batch": str, "standard": str}},
    where a pooled entry is {"share", "lo", "hi", "num", "den", "undefined_resamples"}. A share with nothing to
    pool over is None, as are its bounds.
    """
    if not by_question:
        raise ValueError("no answers to summarize")
    qids = sorted(by_question)
    rows = [_checked(by_question[q], q) for q in qids]
    n = len(rows)
    indices = bootstrap_indices(n, RESAMPLES, SEED)

    def col(get) -> np.ndarray:
        return np.array([get(r) for r in rows], dtype=float)

    units = col(lambda r: r["units"])
    citations = col(lambda r: sum(r["citations"].values()))
    mean, lo, hi = mean_ci(units, indices)
    outputs = [r["tokens"]["output"] for r in rows]
    return {
        "answers": n,
        "units": {"mean": mean, "lo": lo, "hi": hi},
        "cited_share": _pooled(col(lambda r: r["cited_units"]), units, indices),
        "code_gate": _wilson([r["code_gate"] for r in rows]),
        "citations": {b: _pooled(col(lambda r, b=b: r["citations"][b]), citations, indices) for b in BUCKETS},
        "cites_answering": _wilson([r["cites_answering"] for r in rows]),
        "answering_lift": _lift(rows, "cited_answering", "window_answering", indices),
        "cites_key": _wilson([r["cites_key"] for r in rows]),
        "key_lift": _lift(rows, "cited_key", "window_key", indices),
        "title_only": _pooled(col(lambda r: r["title_only"]), col(lambda r: r["long_units"]), indices),
        "unknown_names": _pooled(col(lambda r: r["unknown_names"]), col(lambda r: r["names"]), indices),
        "tokens": {"mean": {name: sum(r["tokens"][name] for r in rows) / n for name, _ in TOKENS},
                   "median_output": nearest_rank(outputs, 50)},
        "usd_per_1000": {p: _per_1000(sum((r["usd"][p] for r in rows), Decimal(0)), n) for p in PRICES},
    }


# ---------------------------------------------------------------------------------------------------- integrity


def citation_integrity(by_arm: Mapping[str, Iterable[Answer]]) -> dict:
    """Each golden arm's failed citations, and the arms that stop the stage (PLAN.md:287-293).

    by_arm: {condition: its answers (units.parse_reply's Answer, every run)}; conditions are params.CONDITIONS'.
    A failed citation was already dropped from its unit; here it is counted. Returns
    {"arms": {condition: {"answers", "losing" (answers with a failed citation), "failed", "total",
    "share" (None with no citations)}}, "stop": evaluate4.citation_failure_stop's list, in params.CONDITIONS
    order, "limit": params.CITATION_FAILURE_STOP}.
    """
    unknown = sorted(set(by_arm) - set(params.CONDITIONS))
    if unknown:
        raise ValueError(f"not golden arms: {unknown}")
    arms = {}
    for arm in params.CONDITIONS:
        if arm not in by_arm:
            continue
        answers = list(by_arm[arm])
        for a in answers:
            if not 0 <= a.citations_failed <= a.citations_total:
                raise ValueError(f"{arm}: an answer with {a.citations_failed} failed of {a.citations_total} citations")
        failed = sum(a.citations_failed for a in answers)
        total = sum(a.citations_total for a in answers)
        arms[arm] = {"answers": len(answers), "losing": sum(a.citations_failed > 0 for a in answers),
                     "failed": failed, "total": total, "share": failed / total if total else None}
    stop = citation_failure_stop({arm: (a["failed"], a["total"]) for arm, a in arms.items()})
    return {"arms": arms, "stop": stop, "limit": params.CITATION_FAILURE_STOP}
