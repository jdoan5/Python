"""The golden set's v3 annotation files, read and checked (PLAN.md, "Annotations: golden/v3 and pilot/").

Freeze point 2's annotation inputs are `golden/v3.yaml` (read by golden.load_golden), S, the sufficiency audit
(`v3-sufficiency.json`), the answer keys with their reference lists (`v3-keys.json`) and the record of every
draw and model run (`v3-provenance.json`). Freeze point 4 adds what has to wait for the answers: the labels of
cited sections v3 hasn't judged (`v3-cited.yaml`), the swap and plant confirmations (`v3-checks.json`) and the
keys the reference check rebuilt (`v3-rekeys.json`, always written; `[]` when none was).

analysis/v3_annotations.py writes every one of them; this module only reads. Each loader checks its file's
shape and refuses a malformed file whole, listing every problem at once and naming the merge that writes it, so
nothing judges or scores from a half-written or hand-edited file. Nothing here reads the corpus, the API store or
a key: the rules that need the corpus (a quote holds in its block or section; the draws and labels recompute)
are `annotate verify`'s.

The constants are shared with the judging, hand-grading and scoring code: which windows S judges, which S every
arm takes, and the chain's 4.8k windows that order a reference's sections.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Mapping, Sequence

import yaml

from raglab import params
from raglab.golden import GRADES, GoldenSet, _StrictLoader, strict_json
from raglab.planted import KINDS

STAGE = Path(__file__).resolve().parents[1]
GOLDEN_DIR = STAGE.parent / "golden"

# S judges one condition per distinct window (PLAN.md:482-485): the 4.8k windows of hhr, the baseline,
# heading+bm25 and heading+hybrid, hhr's 2.4k and 9.6k windows, the oracle windows, and the masked windows,
# which exist only where hhr's 4.8k window holds a grade-2 section (PLAN.md:217; windows.py:93-97).
S_CONDITIONS = ("hhr-4.8k-med", "base-4.8k-med", "bm25-4.8k-med", "hybrid-4.8k-med", "hhr-2.4k-med",
                "hhr-9.6k-med", "oracle-4.8k-med", "masked-4.8k-med")
MASKED = "masked-4.8k-med"
# The S every arm takes (PLAN.md:489-490). A window is its pipeline's ranking packed to its budget
# (windows.py:86-92), so the effort and thinking arms send hhr's 4.8k window, and the untitled baseline sends
# the baseline's: S's evidence is never a title (PLAN.md:476-477). Closed-book sends no window and has no S
# (PLAN.md:910-911). Every condition in params.CONDITIONS is here; an S condition takes its own.
S_SHARED: Mapping[str, str | None] = MappingProxyType({
    **{c: c for c in S_CONDITIONS},
    "hhr-4.8k-off": "hhr-4.8k-med", "hhr-4.8k-low": "hhr-4.8k-med", "hhr-4.8k-high": "hhr-4.8k-med",
    "hhr-4.8k-xhigh": "hhr-4.8k-med", "hhr-4.8k-max": "hhr-4.8k-med",
    "base-4.8k-med-notitle": "base-4.8k-med",
    "closed-med": None,
})
# The chain's 4.8k windows (PLAN.md:503-504; params.CHAIN): how much of a section they deliver orders a
# reference's sections, and the cap's removed list reports it.
CHAIN_WINDOWS = ("hhr-4.8k-med", "base-4.8k-med", "bm25-4.8k-med")
S_VERDICTS = ("yes", "partly", "no")  # PLAN.md:471-474
CITED_FORMAT = "raglab-cited/1"

_CHECKED_KINDS = tuple(k for k in KINDS if k != "plant-shape")  # what the swap worksheet confirms (planted.py:89-91)
_QID = re.compile(r"^q\d{3}$")  # golden.py:49
_SHA = re.compile(r"^[0-9a-f]{64}$")
_CHECK_KEY = re.compile(r"^r[0-9a-f]{56}s\d{2}:(?P<kind>[a-z-]+):U\d+$")  # <answered custom_id>:<kind>:<unit>
_SHOWN = 25  # problems listed in a refusal, as golden.load_golden lists them
# The analysis/v3_annotations.py command that merges each file: a refusal names the one to run again.
_MERGED_BY = MappingProxyType({
    "v3-sufficiency.json": "golden-merge-sufficiency", "v3-keys.json": "golden-merge-keys",
    "v3-rekeys.json": "golden-merge-rekeys", "v3-checks.json": "golden-merge-swaps",
    "v3-cited.yaml": "golden-merge-cited",
})

Check = Callable[[object], "str | None"]  # what's wrong with a value, or None


class AnnotationFileError(ValueError):
    """A v3 annotation file that isn't in its format: refused whole, never read in part."""


# ---------------------------------------------------------------------------------------------------- checks


def _ok(x: object) -> str | None:
    return None  # checked by the caller


def _str(x: object) -> str | None:
    return None if isinstance(x, str) else "must be text"


def _text(x: object) -> str | None:
    return None if isinstance(x, str) and x.strip() else "must be non-empty text"


def _bool(x: object) -> str | None:
    return None if isinstance(x, bool) else "must be true or false"


def _int(x: object) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _count(x: object) -> str | None:
    return None if _int(x) and x >= 0 else "must be a whole number, 0 or more"


def _sha(x: object) -> str | None:
    return None if isinstance(x, str) and _SHA.fullmatch(x) else "must be a SHA-256 (64 lowercase hex digits)"


def _qid(x: object) -> str | None:
    return None if isinstance(x, str) and _QID.fullmatch(x) else "must be a golden question id such as q001"


def _verdict(x: object) -> str | None:
    return None if isinstance(x, str) and x in S_VERDICTS else f"must be one of {', '.join(S_VERDICTS)}"


def _names(x: object) -> str | None:
    ok = isinstance(x, list) and all(isinstance(s, str) and s.strip() for s in x) and len(set(x)) == len(x)
    return None if ok else "must be a list of distinct non-empty labels"


def _qids(x: object) -> str | None:
    ok = isinstance(x, list) and all(_qid(q) is None for q in x) and x == sorted(set(x))
    return None if ok else "must be a sorted list of distinct question ids"


def _locations(x: object) -> str | None:
    ok = isinstance(x, list) and bool(x) and all(isinstance(s, str) and s.strip() for s in x) and len(set(x)) == len(x)
    return None if ok else "must be a non-empty list of distinct section locations"


def _alternatives(x: object) -> str | None:
    ok = isinstance(x, list) and all(isinstance(s, str) and s.strip() for s in x)
    return None if ok else "must be a list of non-empty texts ([] when there are none)"


def _trims(x: object) -> str | None:
    ok = isinstance(x, dict) and all(_qid(q) is None and _int(n) and n >= 1 for q, n in x.items())
    return None if ok else "must map question ids to the number of sections trimmed (1 or more)"


def _chain_windows(x: object) -> str | None:
    ok = _int(x) and 0 <= x <= len(CHAIN_WINDOWS)
    return None if ok else f"must count the chain's windows that deliver it, 0-{len(CHAIN_WINDOWS)}"


def _share(x: object) -> str | None:
    ok = isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x <= 1 and round(x, 6) == x
    return None if ok else "must be a fraction from 0 to 1, rounded to 6 places"


def _rejudged(x: object) -> str | None:
    """Each whole batch judged again, logged with its first output (PLAN.md:431-432): the run it replaced, whole,
    with that run's SHA-256 and problems."""
    def one(r: object) -> bool:
        if not isinstance(r, dict) or set(r) != {"batch", "first_run", "first_run_sha256", "first_run_problems"}:
            return False
        problems = r["first_run_problems"]
        return (_text(r["batch"]) is None and isinstance(r["first_run"], dict) and _sha(r["first_run_sha256"]) is None
                and isinstance(problems, list) and all(isinstance(p, str) for p in problems))

    ok = isinstance(x, list) and all(one(r) for r in x)
    return None if ok else "must be a list of {batch, first_run, first_run_sha256, first_run_problems}"


def _fields(obj: object, spec: Mapping[str, Check], where: str, problems: list[str]) -> bool:
    """Exactly these keys, each passing its check. False when obj isn't an object at all."""
    if not isinstance(obj, dict):
        problems.append(f"{where}: must be an object with {', '.join(spec)}")
        return False
    for key, check in spec.items():
        if key not in obj:
            problems.append(f"{where}: missing {key!r}")
        elif (bad := check(obj[key])) is not None:
            problems.append(f"{where}.{key}: {bad}")
    problems += [f"{where}: unknown key {key!r}" for key in obj if key not in spec]
    return True


def _top(data: object, keys: Sequence[str], problems: list[str]) -> dict:
    """A file's top level: exactly these keys. {} when it isn't an object."""
    if not isinstance(data, dict):
        problems.append(f"the top level must be an object with {', '.join(keys)}")
        return {}
    problems += [f"top level: missing {k!r}" for k in keys if k not in data]
    problems += [f"top level: unknown key {k!r}" for k in data if k not in keys]
    return data


_PROVENANCE = {"judge_model": _text, "plan_sha256": _sha, "prompt": _sha}


# ---------------------------------------------------------------------------------------------------- reading


def _merge(name: str) -> str:
    """The command that writes the golden file `name`, as a refusal names it."""
    return f"analysis/v3_annotations.py {_MERGED_BY[name]}"


def _refuse(path: Path, problems: list[str], name: str) -> None:
    if problems:
        shown = "\n  ".join(problems[:_SHOWN])
        more = f"\n  … and {len(problems) - _SHOWN} more" if len(problems) > _SHOWN else ""
        raise AnnotationFileError(f"{path.name} has {len(problems)} problem(s), so nothing reads it. Merge it again "
                                  f"with {_merge(name)}; never edit it by hand:\n  {shown}{more}")


def _text_of(path: Path, name: str) -> str:
    try:
        return path.read_bytes().decode("utf-8")
    except OSError as e:
        raise AnnotationFileError(f"can't read {path}: {e}") from e
    except UnicodeDecodeError as e:
        raise AnnotationFileError(f"{path.name} is not UTF-8 ({e}); merge it again with {_merge(name)}") from e


def _read_json(path: Path, name: str) -> object:
    text = _text_of(path, name)
    try:
        return strict_json(text)
    except (ValueError, RecursionError) as e:  # bad JSON and a repeated key are both ValueErrors
        raise AnnotationFileError(f"{path.name} is not JSON with unique keys ({e}); merge it again with "
                                  f"{_merge(name)}") from e


def _required(path: Path | None, name: str, what: str) -> Path:
    path = path if path is not None else GOLDEN_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} doesn't exist yet: {what} is merged by {_merge(name)} and pushed with "
                                "freeze point 2's inputs, before any golden answer (PLAN.md:411-418)")
    return path


def _optional(path: Path | None, name: str) -> Path | None:
    path = path if path is not None else GOLDEN_DIR / name
    return path if path.exists() else None


# ---------------------------------------------------------------------------------------------------- S


def _s_entry(entry: object, where: str, problems: list[str]) -> None:
    """One window's verdict (PLAN.md:471-480): a yes or partly carries the quote that shows it, at most
    QUOTE_MAX_CHARS long (golden/prompts/v3-sufficiency.md:10); a no carries "". Whether the quote holds inside
    one block of the window is the merge's check, which needs the corpus."""
    if not _fields(entry, {"answers": _verdict, "quote": _str}, where, problems):
        return
    answers, quote = entry.get("answers"), entry.get("quote")
    if _verdict(answers) is not None or not isinstance(quote, str):
        return
    if answers == "no" and quote != "":
        problems.append(f"{where}: a 'no' carries no quote (\"\")")
    elif answers != "no" and not quote.strip():
        problems.append(f"{where}: a {answers!r} needs the quote that shows it")
    elif len(quote) > params.QUOTE_MAX_CHARS:
        problems.append(f"{where}: the quote runs to {len(quote)} characters; the limit is {params.QUOTE_MAX_CHARS}")


def _s_windows(windows: object, problems: list[str]) -> dict | None:
    """{question: {S condition: verdict}}: every question has every S condition but the masked one, which
    appears only where the question has a masked window. None when it can't be read at all."""
    if not isinstance(windows, dict) or not windows:
        problems.append("windows: must be a non-empty object of question -> condition -> {answers, quote}")
        return None
    for qid, by_condition in windows.items():
        if _qid(qid) is not None:
            problems.append(f"windows: {qid!r} is not a golden question id")
        if not isinstance(by_condition, dict):
            problems.append(f"windows.{qid}: must be an object of condition -> {{answers, quote}}")
            continue
        problems += [f"windows.{qid}: no verdict for {c} (only {MASKED} is left out, where there is no masked window)"
                     for c in S_CONDITIONS if c != MASKED and c not in by_condition]
        for cond, entry in by_condition.items():
            if cond in S_CONDITIONS:
                _s_entry(entry, f"windows.{qid}.{cond}", problems)
            else:
                problems.append(f"windows.{qid}: {cond!r} is not a condition S judges; an arm that shares a window "
                                "takes its S through S_SHARED")
    return windows


def _s_repeats(repeats: object, windows: Mapping | None, problems: list[str]) -> list | None:
    """The windows judged twice (PLAN.md:487): each repeats a window in `windows`, whose verdict is its first;
    the second appears only here. Checked against `windows` only when that could be read."""
    if not isinstance(repeats, list):
        problems.append("repeats: must be a list of {question, condition, first, second}")
        return None
    seen: set[tuple[str, str]] = set()
    for i, r in enumerate(repeats):
        where = f"repeats[{i}]"
        spec = {"question": _qid, "condition": _str, "first": _verdict, "second": _verdict}
        if not _fields(r, spec, where, problems) or not all(isinstance(r.get(k), str) for k in spec):
            continue
        q, c = r["question"], r["condition"]
        if (q, c) in seen:
            problems.append(f"{where}: {q} {c} is repeated twice")
        seen.add((q, c))
        if windows is None:
            continue
        by_condition = windows.get(q)
        judged = by_condition.get(c) if isinstance(by_condition, dict) else None
        if not isinstance(judged, dict):
            problems.append(f"{where}: {q} {c} has no verdict in windows, so there is nothing it repeats")
        elif r["first"] != judged.get("answers"):
            problems.append(f"{where}: first is {r['first']!r}, but windows holds {judged.get('answers')!r} for {q} "
                            f"{c} (the first verdict is the one that counts)")
    return repeats


def _s_consistency(consistency: object, repeats: list | None, problems: list[str]) -> None:
    if not _fields(consistency, {"n": _count, "agree": _count}, "consistency", problems) or repeats is None:
        return
    pairs = [(r.get("first"), r.get("second")) for r in repeats if isinstance(r, dict)]
    agree = sum(1 for first, second in pairs if first == second)
    if _count(consistency.get("n")) is None and consistency["n"] != len(repeats):
        problems.append(f"consistency.n is {consistency['n']!r}, but repeats holds {len(repeats)}")
    if _count(consistency.get("agree")) is None and consistency["agree"] != agree:
        problems.append(f"consistency.agree is {consistency.get('agree')!r}, but {agree} repeats agree with their "
                        "first verdict")


def load_sufficiency(path: Path | None = None) -> dict:
    """`golden/v3-sufficiency.json`: S, the sufficiency audit, checked.

    {"provenance": {judge_model, plan_sha256, prompt},
     "windows": {question: {S condition: {"answers": "yes"|"partly"|"no", "quote": str}}},
     "repeats": [{question, condition, first, second}], "consistency": {"n", "agree"}}
    """
    path = _required(path, "v3-sufficiency.json", "S, the sufficiency audit,")
    data = _read_json(path, "v3-sufficiency.json")
    problems: list[str] = []
    top = _top(data, ("provenance", "windows", "repeats", "consistency"), problems)
    if "provenance" in top:
        _fields(top["provenance"], _PROVENANCE, "provenance", problems)
    windows = _s_windows(top["windows"], problems) if "windows" in top else None
    repeats = _s_repeats(top["repeats"], windows, problems) if "repeats" in top else None
    if "consistency" in top:
        _s_consistency(top["consistency"], repeats, problems)
    _refuse(path, problems, "v3-sufficiency.json")
    return data


def s_verdict(suff: Mapping, question: str, arm: str) -> str | None:
    """S's verdict on the window `arm` sends for `question`: "yes", "partly" or "no" (PLAN.md:492-494). None when
    the arm has no S (closed-book) or the question has no window in it (masked, where hhr's 4.8k window holds no
    grade-2 section). An arm that shares a window takes that window's S (S_SHARED)."""
    if arm not in S_SHARED:
        raise ValueError(f"not a Stage 4 condition: {arm!r}")
    condition = S_SHARED[arm]
    if condition is None:
        return None
    by_condition = suff["windows"].get(question)
    if by_condition is None:
        raise ValueError(f"S has no verdicts for {question}: it isn't a question of this S file (check the id, "
                         "and that the file is the merged golden one)")
    verdict = by_condition.get(condition)
    if verdict is None:
        if condition == MASKED:
            return None
        raise ValueError(f"S has no verdict for {question} on {condition}, which every question has: load the file "
                         "with load_sufficiency, which refuses such a file")
    return verdict["answers"]


# ---------------------------------------------------------------------------------------------------- keys


def _quotes(quotes: object, sections: list[str] | None, where: str, problems: list[str]) -> set[str] | None:
    """The reference sections a nugget's quotes name (R1..), or None when they can't be read."""
    if not isinstance(quotes, list):
        return None  # reported with the nugget's fields
    if not quotes:
        problems.append(f"{where}: needs a quote from a reference section that states it")
        return None
    named: set[str] = set()
    for q in quotes:
        if not _fields(q, {"section": _str, "quote": _text}, f"{where} quote", problems):
            continue
        section = q.get("section")
        if sections is None or not isinstance(section, str):
            continue
        if section in sections:
            named.add(section)
        else:
            problems.append(f"{where}: a quote names {section!r}, but the reference holds "
                            f"{'R1' if len(sections) == 1 else f'R1-R{len(sections)}'}")
    return named


def _nuggets(nuggets: object, sections: list[str] | None, where: str, problems: list[str]) -> None:
    """2-5 nuggets, numbered N1.. in order, 1-3 of them essential (params.KEYS; PLAN.md:519). Each carries a quote,
    and an essential one carries a quote from every reference section, an alternative's wording included
    (PLAN.md:520-534; the rule of check_key in analysis/v3_annotations.py)."""
    if not isinstance(nuggets, list):
        return  # reported with the key's fields
    k = params.KEYS
    if not k["min_nuggets"] <= len(nuggets) <= k["max_nuggets"]:
        problems.append(f"{where}: {len(nuggets)} nuggets, not {k['min_nuggets']}-{k['max_nuggets']}")
    essential = 0
    for i, nugget in enumerate(nuggets, start=1):
        at = f"{where} nugget {i}"
        spec = {"id": _str, "text": _text, "essential": _bool, "alternatives": _alternatives, "quotes": _ok}
        if not _fields(nugget, spec, at, problems):
            continue
        if "id" in nugget and nugget["id"] != f"N{i}":
            problems.append(f"{at}: id is {nugget['id']!r}; nuggets are numbered N1, N2, ... in order")
        if "quotes" in nugget and not isinstance(nugget["quotes"], list):
            problems.append(f"{at}.quotes: must be a list of {{section, quote}}")
        named = _quotes(nugget.get("quotes"), sections, at, problems)
        if nugget.get("essential") is True:
            essential += 1
            if sections is not None and named is not None and named != set(sections):
                missing = ", ".join(s for s in sections if s not in named)
                problems.append(f"{at}: an essential nugget is quoted from every reference section; "
                                f"none from {missing}")
    if not k["min_essential"] <= essential <= k["max_essential"]:
        problems.append(f"{where}: {essential} essential nuggets, not {k['min_essential']}-{k['max_essential']}")


def _removed(removed: object, reference: Sequence[str], where: str, problems: list[str]) -> None:
    """Every section the 20,000-character cap removed (PLAN.md:514-515), with how many of the chain's windows
    deliver any of it and the largest share one holds: 0 and 0.0 for a section no window delivers."""
    if not isinstance(removed, list):
        return  # reported with the key's fields
    seen: set[str] = set()
    for i, r in enumerate(removed):
        at = f"{where}.removed_by_cap[{i}]"
        if not _fields(r, {"location": _text, "windows": _chain_windows, "largest_share": _share}, at, problems):
            continue
        loc, n, share = r.get("location"), r.get("windows"), r.get("largest_share")
        if isinstance(loc, str):
            if loc in reference:
                problems.append(f"{at}: {loc} is in the reference; the list holds only sections the cap removed")
            if loc in seen:
                problems.append(f"{at}: {loc} is listed twice")
            seen.add(loc)
        if _chain_windows(n) is None and _share(share) is None and (n == 0) != (share == 0):
            problems.append(f"{at}: windows {n} and largest_share {share} disagree (a section no window delivers "
                            "shows 0 and 0.0)")


def _key_entry(entry: object, where: str, problems: list[str]) -> None:
    """One question's key and reference (PLAN.md:496-534): the nuggets, the reference's locations in document
    order (R<i> is a section's position), how many sections the trim fallback dropped, and the cap's list."""
    spec = {"nuggets": _ok, "reference": _locations, "trimmed": _count, "removed_by_cap": _ok}
    if not _fields(entry, spec, where, problems):
        return
    for name in ("nuggets", "removed_by_cap"):
        if name in entry and not isinstance(entry[name], list):
            problems.append(f"{where}.{name}: must be a list")
    reference = entry.get("reference")
    readable = _locations(reference) is None
    sections = [f"R{i}" for i in range(1, len(reference) + 1)] if readable else None
    _nuggets(entry.get("nuggets"), sections, where, problems)
    _removed(entry.get("removed_by_cap"), reference if readable else (), where, problems)


def _rests_on_alternatives(entry: object) -> bool:
    nuggets = entry.get("nuggets") if isinstance(entry, dict) else None
    return isinstance(nuggets, list) and any(
        isinstance(n, dict) and n.get("essential") is True and bool(n.get("alternatives")) for n in nuggets)


def load_keys(path: Path | None = None) -> dict:
    """`golden/v3-keys.json`: the answer keys and their reference lists, checked.

    {"provenance": {judge_model, plan_sha256, prompt, worksheets, trims: {question: n}},
     "keys": {question: {"nuggets": [{id, text, essential, alternatives, quotes: [{section, quote}]}],
                         "reference": [location], "trimmed": n,
                         "removed_by_cap": [{location, windows, largest_share}]}},
     "rest_on_alternatives": [question], "trimmed": [question]}

    The two lists are the ones PLAN.md:536-537 asks for at freeze point 2: `trimmed` and the provenance's trims
    name exactly the keys whose reference the trim fallback cut; each question in `rest_on_alternatives` has an
    essential nugget with alternatives.
    """
    path = _required(path, "v3-keys.json", "the file of answer keys")
    data = _read_json(path, "v3-keys.json")
    problems: list[str] = []
    top = _top(data, ("provenance", "keys", "rest_on_alternatives", "trimmed"), problems)
    if "provenance" in top:
        _fields(top["provenance"], _PROVENANCE | {"worksheets": _names, "trims": _trims}, "provenance", problems)
    keys = top.get("keys", {})
    if not isinstance(keys, dict) or ("keys" in top and not keys):
        problems.append("keys: must be a non-empty object of question -> key")
        keys = {}
    for qid, entry in keys.items():
        if _qid(qid) is not None:
            problems.append(f"keys: {qid!r} is not a golden question id")
        _key_entry(entry, f"keys.{qid}", problems)
    trims = {qid: e["trimmed"] for qid, e in keys.items()
             if isinstance(e, dict) and _count(e.get("trimmed")) is None and e["trimmed"] > 0}
    if "trimmed" in top:
        if (bad := _qids(top["trimmed"])) is not None:
            problems.append(f"trimmed: {bad}")
        elif top["trimmed"] != sorted(trims):
            problems.append(f"trimmed: must list exactly the questions whose key has trimmed > 0, {sorted(trims)}, "
                            f"not {top['trimmed']}")
    prov = top.get("provenance")
    if isinstance(prov, dict) and _trims(prov.get("trims")) is None and prov["trims"] != trims:
        problems.append(f"provenance.trims: must equal each trimmed key's count, {trims}, not {prov['trims']}")
    if "rest_on_alternatives" in top:
        rest = top["rest_on_alternatives"]
        if (bad := _qids(rest)) is not None:
            problems.append(f"rest_on_alternatives: {bad}")
        else:
            for qid in rest:
                if qid not in keys:
                    problems.append(f"rest_on_alternatives: {qid} has no key")
                elif not _rests_on_alternatives(keys[qid]):
                    problems.append(f"rest_on_alternatives: {qid} has no essential nugget with alternatives")
    _refuse(path, problems, "v3-keys.json")
    return data


def keys_for_judging(keys: Mapping) -> dict[str, Mapping]:
    """{question: key}, what judgeplan.graded_questions takes. It reads only the nuggets' id, text, essential and
    alternatives and the reference; the quotes and the cap's list stay out of every judge's view."""
    return dict(keys["keys"])


# ---------------------------------------------------------------------------------------------------- rekeys


def load_rekeys(path: Path | None = None) -> list[dict] | None:
    """`golden/v3-rekeys.json`, or None before it exists: the keys the reference check rebuilt (PLAN.md:451-461).

    [{"question", "triggered_by": [location], "fp2_key": <the v3-keys entry>, "key": <the rebuilt entry, same
    shape>, "provenance": {worksheet, sha256, judge_model, prompt}}], sorted by question; [] when none was
    rebuilt. `triggered_by` lists, sorted, the top-up grade-2 sections the freeze-point-2 reference lacks. A
    rebuilt reference may still lose them to the cap, and is judged again all the same.
    """
    path = _optional(path, "v3-rekeys.json")
    if path is None:
        return None
    data = _read_json(path, "v3-rekeys.json")
    problems: list[str] = []
    if not isinstance(data, list):
        problems.append("the top level must be a list of rebuilt keys, [] when none was rebuilt")
        data = []
    questions = []
    for i, e in enumerate(data):
        where = f"[{i}]"
        spec = {"question": _qid, "triggered_by": _locations, "fp2_key": _ok, "key": _ok, "provenance": _ok}
        if not _fields(e, spec, where, problems):
            continue
        if isinstance(e.get("question"), str):
            questions.append(e["question"])
            where = f"[{i}] {e['question']}"
        for name in ("fp2_key", "key"):
            if name in e:
                _key_entry(e[name], f"{where}.{name}", problems)
        if "provenance" in e:
            spec = {"worksheet": _text, "sha256": _sha, "judge_model": _text, "prompt": _sha}
            _fields(e["provenance"], spec, f"{where}.provenance", problems)
        triggered, fp2 = e.get("triggered_by"), e.get("fp2_key")
        if _locations(triggered) is None:
            if triggered != sorted(triggered):
                problems.append(f"{where}.triggered_by: must be sorted")
            fp2_reference = fp2.get("reference") if isinstance(fp2, dict) else None
            if isinstance(fp2_reference, list):
                problems += [f"{where}.triggered_by: {loc} is already in the freeze-point-2 reference, so it "
                             "triggers nothing" for loc in triggered if loc in fp2_reference]
    if questions != sorted(set(questions)):
        problems.append("entries must be sorted by question, each question once")
    _refuse(path, problems, "v3-rekeys.json")
    return data


def rekeyed_keys(rekeys: Sequence[Mapping] | None) -> dict[str, Mapping]:
    """{question: rebuilt key}, for the reference check's re-judges: {} before the file exists or when it is []."""
    return {e["question"]: e["key"] for e in rekeys or ()}


# ---------------------------------------------------------------------------------------------------- checks


def load_checks(path: Path | None = None) -> dict | None:
    """`golden/v3-checks.json`, or None before it exists: the blind worksheet's confirmations of the swap and
    plant candidates (PLAN.md:791-797, 814-832), keyed by `<answered custom_id>:<kind>:<unit>`.

    {"provenance": {judge_model, plan_sha256, prompt, worksheets, candidates_sha256},
     "confirmed": {key: bool}, "cross_unit": {key: bool}, "passage_sha256": {key: sha256}, "quotes": {key: str}}

    Every key is in all four maps. A swap is confirmed when its passage doesn't state the claim, a cross-section
    plant when it does (the pilot's rule, cmd_pilot_merge_swaps in analysis/v3_annotations.py); the quote is the
    worksheet's, "" exactly when the passage doesn't state the claim.
    """
    path = _optional(path, "v3-checks.json")
    if path is None:
        return None
    data = _read_json(path, "v3-checks.json")
    problems: list[str] = []
    values = {"confirmed": _bool, "cross_unit": _bool, "passage_sha256": _sha, "quotes": _str}
    top = _top(data, ("provenance", *values), problems)
    if "provenance" in top:
        spec = _PROVENANCE | {"worksheets": _names, "candidates_sha256": _sha}
        _fields(top["provenance"], spec, "provenance", problems)
    maps = {}
    for name, check in values.items():
        if name not in top:
            continue
        if not isinstance(top[name], dict):
            problems.append(f"{name}: must be an object of check key -> value")
            continue
        maps[name] = top[name]
        problems += [f"{name}.{key}: {bad}" for key, v in top[name].items() if (bad := check(v)) is not None]
    for key in sorted({k for m in maps.values() for k in m}):
        match = _CHECK_KEY.fullmatch(key)
        if not match or match["kind"] not in _CHECKED_KINDS:
            problems.append(f"{key!r} is not a check key: <answered custom_id>:<kind>:<unit>, the kind one of "
                            f"{', '.join(_CHECKED_KINDS)}")
            continue
        missing = [name for name in values if name in maps and key not in maps[name]]
        if missing:
            problems.append(f"{key}: missing from {', '.join(missing)} (every candidate is in all four)")
            continue
        if len(maps) < len(values) or not isinstance(maps["confirmed"][key], bool) or \
                not isinstance(maps["quotes"][key], str):
            continue
        swap = match["kind"].startswith("swap")
        states = maps["confirmed"][key] != swap  # a swap is confirmed when the passage doesn't state the claim
        quote = maps["quotes"][key]
        if states and not quote.strip():
            problems.append(f"{key}: the passage states the claim, so it needs the worksheet's quote")
        elif not states and quote != "":
            problems.append(f"{key}: the passage doesn't state the claim, so its quote is \"\"")
    _refuse(path, problems, "v3-checks.json")
    return data


# ---------------------------------------------------------------------------------------------------- cited


def _cited_labels(labels: object, problems: list[str]) -> None:
    if not isinstance(labels, dict):
        problems.append("labels: must be a mapping of question -> section -> grade")
        return
    for qid, graded in labels.items():
        if _qid(qid) is not None:
            problems.append(f"labels: {qid!r} is not a golden question id")
        if not isinstance(graded, dict):
            problems.append(f"labels.{qid}: must be a mapping of section -> grade")
            continue
        for loc, grade in graded.items():
            if not isinstance(loc, str) or not loc.strip():
                problems.append(f"labels.{qid}: {loc!r} is not a section location")
            elif isinstance(grade, bool) or grade not in GRADES:
                problems.append(f"labels.{qid}: {loc} has grade {grade!r}; grades are 0, 1 or 2")


def load_cited(path: Path | None = None) -> dict | None:
    """`golden/v3-cited.yaml`, or None before it exists: the top-up labels of the sections golden answers cite
    that v3.yaml hasn't judged (PLAN.md:444-449), with their own provenance.

    {format: raglab-cited/1, provenance: {judge_model, plan_sha256, prompt, generation_sealed_sha256, worksheets,
     rejudged: [{batch, first_run, first_run_sha256, first_run_problems}]}, labels: {question: {location: 0|1|2}}}
    """
    path = _optional(path, "v3-cited.yaml")
    if path is None:
        return None
    text = _text_of(path, "v3-cited.yaml")
    try:
        data = yaml.load(text, Loader=_StrictLoader)  # noqa: S506 - a SafeLoader subclass
    except (yaml.YAMLError, RecursionError, ValueError) as e:  # ValueError: an integer too long to convert
        raise AnnotationFileError(f"{path.name} is not YAML without repeated keys or aliases ({e}); merge it again "
                                  f"with {_merge('v3-cited.yaml')}") from e
    problems: list[str] = []
    top = _top(data, ("format", "provenance", "labels"), problems)
    if "format" in top and top["format"] != CITED_FORMAT:
        problems.append(f"format: must be {CITED_FORMAT!r}, not {top['format']!r}")
    if "provenance" in top:
        spec = _PROVENANCE | {"generation_sealed_sha256": _sha, "worksheets": _names, "rejudged": _rejudged}
        _fields(top["provenance"], spec, "provenance", problems)
    if "labels" in top:
        _cited_labels(top["labels"], problems)
    _refuse(path, problems, "v3-cited.yaml")
    return data


def cite_grades(v3: GoldenSet, cited: Mapping | None) -> dict[str, dict[str, int]]:
    """{question: {location: grade}}: v3.yaml's judgments plus the top-up labels, for the cite metrics and the
    reference check. The top-up only adds: it labels sections v3 hasn't judged (PLAN.md:444-449), so a label on a
    section v3 judged is refused, never laid over v3's grade. `cited` None (before freeze point 4) gives v3's."""
    grades = {q.id: dict(q.judgments) for q in v3.questions}
    if cited is None:
        return grades
    problems = []
    for qid, labels in cited["labels"].items():
        if qid not in grades:
            problems.append(f"{qid} is not a question of {v3.path.name}")
            continue
        problems += [f"{qid}: {loc} is judged {grades[qid][loc]} in {v3.path.name}; the top-up labels only sections "
                     f"v3 hasn't judged and never overwrites one" for loc in labels if loc in grades[qid]]
    if problems:
        raise AnnotationFileError("the top-up labels don't fit v3.yaml; merge v3-cited.yaml again with "
                                  f"{_merge('v3-cited.yaml')}:\n  " + "\n  ".join(problems[:_SHOWN]))
    for qid, labels in cited["labels"].items():
        grades[qid].update(labels)
    return grades
