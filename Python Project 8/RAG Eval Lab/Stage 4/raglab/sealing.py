"""Sealing the stores committed at freeze points 3 and 5 (PLAN.md, "Freeze points" and "Reproducibility").

`store seal --phase generation|judging` writes four files under store/<phase>/:
- `<phase>.jsonl.gz`: the phase's stored records, sealed (seal.py: canonical
  JSONL sorted by custom_id, gzipped with mtime 0);
- `ledger.jsonl`: the whole ledger as it stands, every phase, as canonical JSONL;
- `authorizations.json`: the authorization records its reservations name, in
  the order data/api/authorization.json holds them, HMACs kept, the key never read;
- `SEALED.json`, written last: what the other three hold, the SHA-256s of
  freeze point 2's files (for judging, 3's and 4's too) and the inputs the store
  was sealed from. It holds no time, so sealing the same store again writes the
  same bytes.
Nothing is written until every check below has passed, and a seal that stopped
before SEALED.json can simply be run again. A SEALED.json already written,
here or on origin/main, is never replaced by other bytes.

Only allowlisted fields are kept, never a header (PLAN.md, "Reproducibility"),
so a record's `request_id` is dropped, and so is a sent event's and one an API
error's text wrote into a ledger event's reason. The allowlists
are what the code writes today: an unknown block type, key, usage field or
ledger event is refused, never copied, so a new API field can't carry
documentation text into the repository unseen. Where the plan names no rule,
this module fixes one:
- a citation keeps its block range, the SHA-256 and length of its cited text
  with whitespace removed, and `intact`, the live check (blocks.citation_intact),
  so a citation that failed live is told apart from corpus drift;
- thinking text and signatures, and redacted thinking, become SHA-256s;
- a judge's text blocks become one block holding its output: the parsed JSON
  object with each F quote and C's reference quote sealed (seal.seal_quote)
  against what it quotes, plus `raw_len`, the quote's own length (check_support
  warns on it); output that isn't a JSON object becomes its length and SHA-256
  (and its JSON type, if it is JSON), and an object holding anything the judge's
  output schema doesn't let it write is refused;
- a timing request on the judge list (judge "timing") is sealed as an answer is;
- the plan asks only for the answers and the ledger: duplicate attempts
  (store.py, `add_duplicate`) are listed with what the ledger counts for them,
  never sealed.

Unsealing rebuilds what the code reads from the pinned corpus: cited text as
the cited blocks' texts joined, a held quote as its collapsed text padded with
spaces to its raw length, a failed quote as that many NULs (never in the corpus,
so it fails again), output that never parsed as "" and other JSON as its type's
empty value (both fail validation as they did). Before anything is written, every
record must unseal to what it was live: the same `units.parse_reply` answer
(cited text compared without whitespace, which nothing past the citation check
reads) for an answer, the same `verdicts` outcome and verdict for a judge output.

A list line with no answer: a generation request the API failed after its one
resubmission is an outcome (PLAN.md, "How an answer is scored": status error)
and is listed as `errored`; one never sent stops the seal. In judging, a
judgment still to send in a judged part is budget-refused (PLAN.md, "Scope
rule") once the cap refuses it, the request it would send next bound at more
than the caps leave: SEALED.json lists those keys. One the cap would still take
stops the seal, and so does a timing request neither answered nor failed twice.
Every line of a request list, sent or not, must rebuild to its planned body.

`store verify` (verify_store) checks a sealed store against its SEALED.json, the
pinned corpus, the code and git, and lists every mismatch it finds: it rebuilds
the cited blocks and every request, and re-derives what SEALED.json records
(PLAN.md, "Reproducibility"). `judge plan`, `judge submit` and `eval run
--offline` run it first. Online, it reads origin/main too, after checking it is
what GitHub holds; offline, for the rebuild test, it reads only the working
tree. At freeze point 6, `store copy-ledger` (copy_ledger) copies the ledger and
its authorization records beside the results under the same rules, and
manifest_inputs() is what every results manifest records about its inputs.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import zlib
from collections import Counter
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from typing import Callable, Iterable, Iterator, Mapping, Sequence, TypeVar

from raglab import cli4, freeze
from raglab.authorize import LEDGER_PHASE, record_sha256
from raglab.blocks import Citation, CitationError, WindowDoc, cited_blocks, citation_intact, squash
from raglab.judge import InvalidVerdict, read_output
from raglab.judging import JudgeLine, read_judge_list
from raglab.ledger import (
    KNOWN_USAGE_FIELDS, Ledger, LedgerError, Pricing, State, default_mirror, fold, money, read_events,
)
from raglab.plan4 import PlanLine, read_plan
from raglab.seal import (
    MESSAGE_FIELDS, RECORD_FIELDS, read_sealed, seal_quote, sha, unlisted_files, unseal_quote, write_sealed,
)
from raglab.store import API_VERSION, Record, Store, body_sha256, canonical
from raglab.units import Answer, parse_reply
from raglab.verdicts import RESUBMITS, failures_from, groups, resolve

STAGE = Path(__file__).resolve().parents[1]
FORMAT = "raglab-sealed/1"
PHASES = ("generation", "judging")
SEALED_RECORD_FIELDS = tuple(f for f in RECORD_FIELDS if f != "request_id")  # request_id is a response header
STORE_FILES = {"generation": "generation.jsonl.gz", "judging": "judging.jsonl.gz"}
LEDGER_FILE, AUTHORIZATIONS_FILE, SEALED_FILE = "ledger.jsonl", "authorizations.json", "SEALED.json"
REQUEST_LISTS = {"generation": "plan/requests.jsonl", "judging": "plan/judge-requests.jsonl"}
AUTHORIZATION_FIELDS = frozenset({"phase", "ledger_phase", "cap", "plan_sha256", "requests", "requests_sha256",
                                  "commit", "at", "hmac"})  # authorize.authorize's record


class SealError(ValueError):
    """The store can't be sealed as it stands; nothing was written."""


class StoreMismatch(ValueError):
    """A sealed store doesn't hold what its SEALED.json says. `mismatches` lists every one found, and the message
    lists them all, then what to do (`remedy`)."""

    def __init__(self, *mismatches: str, remedy: str = "") -> None:
        self.mismatches = list(mismatches)
        if len(mismatches) == 1:
            message = mismatches[0]
        else:
            message = f"{len(mismatches)} mismatches:\n" + "\n".join(f"- {m}" for m in mismatches)
        super().__init__(f"{message}\n{remedy}" if remedy else message)


def pretty(obj: object) -> bytes:
    """The form of a committed JSON file: indented, sorted, UTF-8, one final newline."""
    return (json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------------------------------- messages

# The keys the pinned SDK's types give each block and citation the code reads (anthropic 2.6.0: TextBlock,
# ThinkingBlock, RedactedThinkingBlock, CitationContentBlockLocation).
_TEXT_KEYS = frozenset({"type", "text", "citations"})
_CITATION_KEYS = frozenset({"type", "cited_text", "document_index", "document_title", "start_block_index",
                            "end_block_index", "file_id"})
_INDEX_KEYS = ("document_index", "start_block_index", "end_block_index")
_THINKING_KEYS = frozenset({"type", "thinking", "signature"})
_REDACTED_KEYS = frozenset({"type", "data"})
_STOP_DETAILS_KEYS = frozenset({"type", "category", "explanation"})  # RefusalStopDetails
USAGE_FIELDS = KNOWN_USAGE_FIELDS  # the ledger's: any other usage field was flagged when it was settled
_HELP = "check what it holds, and add it to the allowlist in raglab/sealing.py, before sealing"


def _allowed(obj: object, keys: frozenset[str], what: str) -> Mapping:
    if not isinstance(obj, Mapping):
        raise SealError(f"{what} that isn't a JSON object")
    extra = sorted(set(obj) - keys)
    if extra:
        raise SealError(f"{what} carries {', '.join(map(str, extra))}, which the sealed format doesn't list: {_HELP}")
    return obj


def _text(value: object, what: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise SealError(f"{what} isn't text")
    return value


def _seal_citation(c: object, docs: Sequence[WindowDoc]) -> dict:
    if isinstance(c, Mapping) and c.get("type") != "content_block_location":
        raise SealError(f"a citation of type {c.get('type')!r}, which the sealed format doesn't list: {_HELP}")
    _allowed(c, _CITATION_KEYS, "a citation")
    if c.get("file_id") is not None:
        raise SealError("a citation names an uploaded file, which this stage never sends")
    out: dict = {"type": c["type"]}
    for k in _INDEX_KEYS:
        if k in c:
            if c[k] is not None and (isinstance(c[k], bool) or not isinstance(c[k], int)):
                raise SealError(f"a citation's {k} isn't a whole number")
            out[k] = c[k]
    text = _text(c.get("cited_text"), "a citation's cited_text") if "cited_text" in c else ""
    out["cited_squash_sha256"], out["cited_squash_len"] = sha(squash(text)), len(squash(text))
    try:
        out["intact"] = citation_intact(Citation.from_api(c), docs)
    except (CitationError, KeyError, TypeError, ValueError):
        out["intact"] = False  # counted as failed by parse_reply, live and sealed alike
    return out


def _unseal_citation(s: Mapping, docs: Sequence[WindowDoc]) -> dict:
    out = {k: s[k] for k in ("type", *_INDEX_KEYS) if k in s}
    text = ""
    if s["intact"]:
        c = Citation(int(s["document_index"]), int(s["start_block_index"]), int(s["end_block_index"]), "")
        text = "".join(b.text for b in cited_blocks(c, docs))
        if sha(squash(text)) != s["cited_squash_sha256"] or len(squash(text)) != s["cited_squash_len"]:
            raise ValueError("a citation sealed as intact doesn't match the blocks it names: the corpus or the "
                             "rebuild changed")
    out["cited_text"] = text
    d = s.get("document_index")
    if isinstance(d, int) and not isinstance(d, bool) and 0 <= d < len(docs):
        out["document_title"] = docs[d].title
    return out


def _seal_thinking(block: Mapping) -> dict:
    if block.get("type") == "redacted_thinking":
        _allowed(block, _REDACTED_KEYS, "a redacted_thinking block")
        return {"type": "redacted_thinking", "data_sha256": sha(_text(block.get("data"), "redacted thinking"))}
    _allowed(block, _THINKING_KEYS, "a thinking block")
    thinking = _text(block.get("thinking"), "a thinking block's text")
    return {"type": "thinking", "thinking_sha256": sha(thinking), "thinking_len": len(thinking),
            "signature_sha256": sha(_text(block.get("signature"), "a thinking block's signature"))}


def _unseal_thinking(block: Mapping) -> dict:
    if block["type"] == "redacted_thinking":
        return {"type": "redacted_thinking", "data": ""}
    return {"type": "thinking", "thinking": "", "signature": ""}


def _blocks(message: object) -> list:
    if not isinstance(message, Mapping):
        raise SealError("a response that isn't a JSON object")
    blocks = message.get("content")
    if blocks is None:
        return []
    if not isinstance(blocks, list) or not all(isinstance(b, Mapping) for b in blocks):
        raise SealError("a response whose content isn't a list of blocks")
    return blocks


def _with_content(message: Mapping, content: list) -> dict:
    """The message's allowlisted top-level fields, with its sealed content."""
    out = {k: message[k] for k in MESSAGE_FIELDS if k in message and k != "content"}
    usage = out.get("usage")
    if usage is not None:
        if not isinstance(usage, Mapping):
            raise SealError("a response whose usage isn't a JSON object")
        unknown = sorted(set(usage) - USAGE_FIELDS)
        if unknown:
            raise SealError(f"usage carries {', '.join(unknown)}, which the ledger doesn't know: {_HELP}")
    if out.get("stop_details") is not None:
        _allowed(out["stop_details"], _STOP_DETAILS_KEYS, "a response's stop_details")
    out["content"] = content
    return out


def seal_generation_message(message: Mapping, docs: Sequence[WindowDoc]) -> dict:
    """An answer (or a timing run's answer) as the sealed store keeps it, against the documents its request carried."""
    content = []
    for block in _blocks(message):
        kind = block.get("type")
        if kind == "text":
            _allowed(block, _TEXT_KEYS, "a text block")
            out: dict = {"type": "text"}
            if "text" in block:
                out["text"] = _text(block["text"], "a text block's text") if block["text"] is not None else None
            if "citations" in block:
                cites = block["citations"]
                if cites is not None and not isinstance(cites, list):
                    raise SealError("a text block whose citations aren't a list")
                out["citations"] = None if cites is None else [_seal_citation(c, docs) for c in cites]
            content.append(out)
        elif kind in ("thinking", "redacted_thinking"):
            content.append(_seal_thinking(block))
        else:
            raise SealError(f"a content block of type {kind!r}, which the sealed format doesn't list: {_HELP}")
    return _with_content(message, content)


def unseal_generation_message(sealed: Mapping, docs: Sequence[WindowDoc]) -> dict:
    """The message as units.parse_reply reads it: cited text rebuilt from the corpus, thinking as ""."""
    content = []
    for block in sealed.get("content") or ():
        if block["type"] == "text":
            out = {k: block[k] for k in ("type", "text") if k in block}
            if "citations" in block:
                cites = block["citations"]
                out["citations"] = None if cites is None else [_unseal_citation(c, docs) for c in cites]
            content.append(out)
        elif block["type"] in ("thinking", "redacted_thinking"):
            content.append(_unseal_thinking(block))
        else:
            raise ValueError(f"a sealed block of type {block['type']!r}")
    return {**{k: v for k, v in sealed.items() if k != "content"}, "content": content}


def answer_view(answer: Answer) -> Answer:
    """An answer with each citation's cited text without whitespace, the form the sealed store keeps it in."""
    units = tuple(replace(u, citations=tuple(replace(c, cited_text=squash(c.cited_text)) for c in u.citations))
                  for u in answer.units)
    return replace(answer, units=units)


def check_generation_contract(message: Mapping, sealed: Mapping, docs: Sequence[WindowDoc]) -> None:
    """Refuse a sealed answer that doesn't parse as the stored one does: same text, status, units, citations
    and failures (units.parse_reply)."""
    if answer_view(parse_reply(unseal_generation_message(sealed, docs), docs)) != \
            answer_view(parse_reply(message, docs)):
        raise SealError("the sealed answer doesn't parse as the stored one does (units, citations or failures "
                        "differ)")


# ---------------------------------------------------------------------------------------------------- judge outputs

JudgeSource = Mapping[str, str] | str  # F: the excerpts by id; C: the reference, joined as check_correctness joins it


def _seal_quote(quote: object, source: str) -> dict:
    if not isinstance(quote, str):
        raise SealError("a judge's quote isn't text")
    return {**seal_quote(quote, source), "raw_len": len(quote)}


def _unseal_quote(sealed: Mapping, source: str) -> str:
    text = unseal_quote(sealed, source)
    if text is None:
        return "\x00" * sealed["raw_len"]  # never in the corpus: a failed quote fails again
    if len(text) > sealed["raw_len"]:
        raise ValueError("a sealed quote is longer than the judge's own")
    return text + " " * (sealed["raw_len"] - len(text))


def _quotes(obj: dict, judge: str, source: JudgeSource) -> Iterator[tuple[dict, str, str]]:
    """Every quote a judge's output holds, as (the object holding it, its key, the text it quotes)."""
    if judge == "F":
        if not isinstance(source, Mapping):
            raise TypeError("F's quotes are checked against its excerpts by id")
        units = obj.get("units")
        for unit in units if isinstance(units, list) else ():
            quotes = unit.get("quotes") if isinstance(unit, dict) else None
            for q in quotes if isinstance(quotes, list) else ():
                if isinstance(q, dict) and "quote" in q:
                    excerpt = q.get("excerpt")
                    yield q, "quote", source.get(excerpt, "") if isinstance(excerpt, str) else ""
    elif judge == "C":
        if not isinstance(source, str):
            raise TypeError("C's reference quote is checked against the joined reference")
        c = obj.get("contradiction")
        if isinstance(c, dict) and "reference_quote" in c:
            yield c, "reference_quote", source
    else:
        raise ValueError(f"judge must be F or C, not {judge!r}")


# The keys each judge's output schema lets it write (prompts/judge-F-v1.schema.json, judge-C-v1.schema.json), by the
# object holding them; the containers hold the next level down, every other value is a scalar.
_OUTPUT_KEYS = {
    "F": {"output": frozenset({"units"}), "units": frozenset({"id", "claim", "support", "quotes", "reason"}),
          "quotes": frozenset({"excerpt", "quote"})},
    "C": {"output": frozenset({"nuggets", "contradiction", "abstention", "resolves", "reason"}),
          "nuggets": frozenset({"id", "conveyed", "answer_quote"}),
          "contradiction": frozenset({"present", "reference_quote", "answer_quote"})},
}
_LISTS = ("units", "quotes", "nuggets")
# Output that is JSON but not an object fails validation by its type alone: it is rebuilt as that type's empty value.
_EMPTY_JSON = {"list": "[]", "str": '""', "int": "0", "float": "0.0", "bool": "false", "NoneType": "null"}


def _check_shape(obj: Mapping, judge: str, where: str = "output") -> None:
    """Refuse anything the judge's output schema doesn't let it write: structured output never writes it, so it
    could only be text nobody has checked."""
    keys = _OUTPUT_KEYS[judge]
    _allowed(obj, keys[where], f"an item of {judge}'s {where}" if where in _LISTS else f"{judge}'s {where}")
    for k, v in obj.items():
        if k in keys and k in _LISTS:
            if v is None:
                continue
            if not isinstance(v, list):
                raise SealError(f"{judge}'s {k} isn't a list: {_HELP}")
            for item in v:
                _check_shape(item, judge, k)
        elif k in keys:
            if v is not None:
                _check_shape(v, judge, k)
        elif not (v is None or isinstance(v, (str, int, float))):
            raise SealError(f"{judge}'s {k} isn't a single value: {_HELP}")


def _seal_output(text: str, judge: str, source: JudgeSource) -> dict:
    try:
        obj = json.loads(text)
    except ValueError:
        return {"unparsed": {"len": len(text), "sha256": sha(text)}}
    if not isinstance(obj, dict):
        return {"unparsed": {"len": len(text), "sha256": sha(text), "json": type(obj).__name__}}
    _check_shape(obj, judge)
    obj = copy.deepcopy(obj)
    for holder, key, quoted in list(_quotes(obj, judge, source)):
        holder[key] = _seal_quote(holder[key], quoted)
    try:
        canonical(obj)
    except ValueError:
        raise SealError("a judge's output holds a number JSON can't store (NaN or infinity)") from None
    return {"json": obj}


def seal_judge_message(message: Mapping, judge: str, source: JudgeSource) -> dict:
    """A judge's response as the sealed store keeps it: its text blocks replaced by one block holding the output,
    each quote sealed against what it quotes (F: `source[excerpt]`, "" for an excerpt it doesn't have; C: the
    joined reference)."""
    content: list = []
    texts: list[str] = []
    at = None
    for block in _blocks(message):
        kind = block.get("type")
        if kind == "text":
            _allowed(block, _TEXT_KEYS, "a judge's text block")
            if block.get("citations"):
                raise SealError("a judge's output carries citations; judges are shown no documents")
            texts.append(_text(block.get("text"), "a judge's text"))
            if at is None:
                at = len(content)
                content.append(None)
        elif kind in ("thinking", "redacted_thinking"):
            content.append(_seal_thinking(block))
        else:
            raise SealError(f"a content block of type {kind!r}, which the sealed format doesn't list: {_HELP}")
    if at is not None:
        content[at] = {"type": "text", "output": _seal_output("".join(texts), judge, source)}
    return _with_content(message, content)


def unseal_judge_message(sealed: Mapping, judge: str, source: JudgeSource) -> dict:
    """The response as judge.read_output reads it: the output's JSON with its quotes rebuilt, or "" if it never
    parsed (so it fails again as it did)."""
    content = []
    for block in sealed.get("content") or ():
        if block["type"] == "text":
            output = block["output"]
            if "json" in output:
                obj = copy.deepcopy(output["json"])
                for holder, key, quoted in list(_quotes(obj, judge, source)):
                    holder[key] = _unseal_quote(holder[key], quoted)
                text = json.dumps(obj, ensure_ascii=False)
            else:
                text = _EMPTY_JSON[output["unparsed"]["json"]] if "json" in output["unparsed"] else ""
            content.append({"type": "text", "text": text})
        elif block["type"] in ("thinking", "redacted_thinking"):
            content.append(_unseal_thinking(block))
        else:
            raise ValueError(f"a sealed block of type {block['type']!r}")
    return {**{k: v for k, v in sealed.items() if k != "content"}, "content": content}


def judged(message: Mapping, validate: Callable[[Mapping], object]) -> tuple:
    """What `verdicts` makes of a stored judge response: refused, truncated, or the validator's verdict, or the
    error it raised (InvalidVerdict, or a crash, which happens live and sealed alike)."""
    stop = message.get("stop_reason")
    if stop == "refusal":
        return ("refused",)
    if stop == "max_tokens":
        return ("truncated",)
    try:
        return ("valid", validate(read_output(message)))
    except InvalidVerdict as e:
        return ("invalid", str(e))
    except Exception as e:  # noqa: BLE001 - compared, never hidden: a crash must happen sealed exactly as live
        return ("raised", type(e).__name__, str(e))


def check_judge_contract(message: Mapping, sealed: Mapping, judge: str, source: JudgeSource,
                         validate: Callable[[Mapping], object]) -> None:
    """Refuse a sealed judge output that doesn't give the stored one's outcome: the same verdict with the same
    warnings, or the same failure."""
    if judged(unseal_judge_message(sealed, judge, source), validate) != judged(message, validate):
        raise SealError("the sealed output doesn't give the verdict the stored one gives")


# ---------------------------------------------------------------------------------------------------- the ledger

# Today's events, as ledger.py writes them: per kind, the shapes it takes, as (required fields, optional fields).
EVENT_FIELDS: dict[str, tuple[tuple[frozenset[str], frozenset[str]], ...]] = {
    "reserve": ((frozenset({"event", "group", "phase", "mode", "at", "authorization", "items"}), frozenset()),),
    "sent": ((frozenset({"event", "group", "at"}), frozenset({"batch_id"})),),  # its request_id is dropped
    "settle": ((frozenset({"event", "group", "custom_id", "outcome", "model", "usage", "cost", "flags", "at"}),
                frozenset({"detail"})),),
    "resend": ((frozenset({"event", "group", "custom_id", "reason", "at"}), frozenset()),),
    "unknown": ((frozenset({"event", "group", "custom_id", "reason", "at"}), frozenset()),),
    "acknowledge": ((frozenset({"event", "group", "custom_id", "reason", "at"}), frozenset()),
                    (frozenset({"event", "phase", "kind", "reason", "at"}), frozenset())),
    "release": ((frozenset({"event", "group", "reason", "at"}), frozenset()),),
}
RESERVED_ITEM_FIELDS = frozenset({"custom_id", "model", "bound", "input_tokens", "max_tokens"})
# A request-id header's value inside free text: an API error's reason (llm.ApiError's str names its request id, and
# the error message the SDK gives can quote it again).
REQUEST_ID_TEXT = re.compile(r"req_[0-9A-Za-z_-]+")
REQUEST_ID_DROPPED = "req_(dropped)"


def copy_events(events: Iterable[Mapping]) -> list[dict]:
    """The ledger as it is committed: every event in order, its fields allowlisted. Refuses an unknown kind or
    field, and a copy that doesn't fold (ledger.fold) as the ledger does. A sent event's request id is dropped, and
    so is one written into a reason (an "unknown" attempt or a released batch keeps its API error's text)."""
    out = []
    for n, event in enumerate(events, start=1):
        if not isinstance(event, Mapping):
            raise SealError(f"ledger line {n} isn't a JSON object")
        kind = event.get("event")
        if kind == "sent":
            event = {k: v for k, v in event.items() if k != "request_id"}
        if isinstance(event.get("reason"), str):
            event = {**event, "reason": REQUEST_ID_TEXT.sub(REQUEST_ID_DROPPED, event["reason"])}
        keys = set(event)
        if not any(required <= keys <= required | optional for required, optional in EVENT_FIELDS.get(kind, ())):
            raise SealError(f"ledger line {n}: a {kind!r} event with fields {sorted(keys)}, which today's ledger "
                            f"never writes: {_HELP}")
        if kind == "reserve" and not (isinstance(event["items"], list) and all(
                isinstance(i, Mapping) and set(i) == RESERVED_ITEM_FIELDS for i in event["items"])):
            raise SealError(f"ledger line {n}: a reservation's items aren't the ones today's ledger writes")
        if kind == "settle":
            usage = event["usage"]
            if not isinstance(usage, Mapping) or set(usage) - USAGE_FIELDS:
                raise SealError(f"ledger line {n}: a settlement's usage holds fields the ledger doesn't know: {_HELP}")
        out.append(copy.deepcopy(dict(event)))
    try:
        fold(out)
    except ArithmeticError:  # decimal.InvalidOperation: a cost or a bound that isn't a number
        raise SealError("the ledger's copy doesn't fold: it holds a cost or a bound that isn't a number") from None
    except (LedgerError, KeyError, TypeError, ValueError) as e:
        raise SealError(f"the ledger's copy doesn't fold: {e}") from None
    return out


def named_authorizations(records: Sequence[Mapping], events: Iterable[Mapping]) -> list[dict]:
    """The authorization records the ledger's reservations name (authorize.record_sha256), each once, in the
    order the record file holds them. Refuses a named record the file doesn't hold."""
    named = {e["authorization"] for e in events if e.get("event") == "reserve"}
    out, seen = [], set()
    for r in records:
        digest = record_sha256(dict(r))
        if digest in named and digest not in seen:
            if set(r) != AUTHORIZATION_FIELDS:
                raise SealError(f"the authorization record {digest[:12]} doesn't have the fields `budget authorize` "
                                "writes; restore data/api/authorization.json from its backup")
            out.append(dict(r))
            seen.add(digest)
    missing = sorted(named - seen)
    if missing:
        raise SealError(f"{len(missing)} reservation(s) name an authorization data/api/authorization.json doesn't "
                        f"hold (e.g. {missing[0][:12]}): restore the record file from its backup, then seal")
    return out


def ledger_bytes(events: Sequence[Mapping]) -> bytes:
    return b"".join(canonical(e) + b"\n" for e in events)


# ---------------------------------------------------------------------------------------------------- freeze state


_COMMIT = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")  # a full commit id, SHA-1 or SHA-256


@dataclass(frozen=True)
class Origin:
    """The freeze points as git reads them (freeze.py): `require`, a file's SHA-256 on origin/main, whether the
    local origin/main is what GitHub holds (`check_remote`), a file as a commit holds it (`show`) and whether a
    commit is on origin/main (`is_ancestor`). Tests pass their own freeze points (`files`), or an object with the
    same methods."""

    stage: Path
    files: Mapping[int, Sequence[str]] | None = None

    def points(self) -> Mapping[int, Sequence[str]]:
        return self.files or freeze.FREEZE_POINTS

    def require(self, fp: int, what: str) -> None:
        freeze.require(fp, what, self.stage, dict(self.files) if self.files else None)

    def sha256(self, rel: str) -> str | None:
        return freeze.origin_sha256(self.stage, rel)

    def check_remote(self) -> None:
        freeze.check_remote(self.stage)

    def _git(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=self.stage, capture_output=True, timeout=60)

    def show(self, commit: str, rel: str) -> bytes | None:
        """`rel` (relative to the stage folder) as `commit` holds it, or None if git can't show it."""
        if not _COMMIT.fullmatch(commit):
            return None
        shown = self._git("show", f"{commit}:./{rel}")
        return shown.stdout if shown.returncode == 0 else None

    def is_ancestor(self, commit: str) -> bool:
        return bool(_COMMIT.fullmatch(commit)) and \
            self._git("merge-base", "--is-ancestor", commit, "origin/main").returncode == 0


def recorded_sha256(stage: Path, rel: str) -> str:
    """A freeze point file's SHA-256 as SEALED.json records it: that of its bytes, and for a sealed .gz, that of
    the JSONL inside it (PLAN.md, "Reproducibility"). Read once `require` has checked the file is pushed."""
    path = stage / rel
    if not path.is_file():
        raise SealError(f"{rel} doesn't exist here")
    data = path.read_bytes()
    return _sha256(gzip.decompress(data) if rel.endswith(".gz") else data)


def fp2_hashes(stage: Path = STAGE, offline: bool = False, origin: Origin | None = None) -> dict[str, str]:
    """Freeze point 2's files and their SHA-256s, after checking they are on origin/main (unless offline)."""
    origin = origin or Origin(stage)
    if not offline:
        origin.require(2, "recording freeze point 2")
    return {rel: recorded_sha256(stage, rel) for rel in origin.points()[2]}


def check_report_consistency(stage: Path = STAGE) -> None:
    """pilot/REPORT.json must agree with the files freeze point 2 holds beside it: the answer prompt it names
    exists, the splitter fix it records is pilot/splitter-fix.json, and the pilot didn't stop the stage."""
    report = json.loads((stage / "pilot" / "REPORT.json").read_text(encoding="utf-8"))
    if report.get("stop") is not False:
        raise SealError("pilot/REPORT.json says the pilot stopped the stage (rule 6): nothing is sealed")
    if not isinstance(report.get("fp1_commit"), str):
        raise SealError("pilot/REPORT.json names no freeze point 1 commit: run `pilot report` again")
    v2 = (stage / "prompts" / "answer-v2.md").is_file()
    if (report.get("answer_prompt") == "answer-v2.md") != v2:
        raise SealError(f"pilot/REPORT.json names {report.get('answer_prompt')!r} as the answer prompt, but "
                        f"prompts/answer-v2.md {'exists' if v2 else 'is missing'}: run `pilot report` again")
    fix = stage / "pilot" / "splitter-fix.json"
    recorded = json.loads(fix.read_text(encoding="utf-8")) if fix.is_file() else None
    if recorded != report.get("rule7_splitter_fix"):
        raise SealError("pilot/REPORT.json's rule7_splitter_fix isn't pilot/splitter-fix.json: run `pilot report` "
                        "again")


# ---------------------------------------------------------------------------------------------------- reading


def _folder(stage: Path, phase: str) -> Path:
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {', '.join(PHASES)}, not {phase!r}")
    return stage / "store" / phase


def read_sealed_json(stage: Path, phase: str) -> dict:
    path = _folder(stage, phase) / SEALED_FILE
    if not path.is_file():
        raise StoreMismatch(f"store/{phase}/SEALED.json doesn't exist: seal the store first (store seal --phase "
                            f"{phase})")
    sealed = json.loads(path.read_text(encoding="utf-8"))
    if sealed.get("format") != FORMAT or sealed.get("phase") != phase:
        raise StoreMismatch(f"store/{phase}/SEALED.json isn't a {FORMAT} file for the {phase} phase")
    return sealed


def read_store(stage: Path = STAGE, phase: str = "generation") -> tuple[dict, list[dict]]:
    """(SEALED.json, the sealed rows), each row's file checked against it (seal.read_sealed)."""
    sealed = read_sealed_json(stage, phase)
    try:
        return sealed, read_sealed(_folder(stage, phase) / sealed["store"]["file"], sealed["store"])
    except (OSError, ValueError) as e:
        raise StoreMismatch(f"store/{phase}: {e}") from None


def _committed(stage: Path, phase: str, part: str) -> bytes:
    """A sealed store's ledger or authorizations file, its bytes checked against SEALED.json."""
    meta = read_sealed_json(stage, phase)[part]
    try:
        raw = (_folder(stage, phase) / meta["file"]).read_bytes()
    except OSError as e:
        raise StoreMismatch(f"store/{phase}: {e}") from None
    if _sha256(raw) != meta["sha256"]:
        raise StoreMismatch(f"store/{phase}/{meta['file']} doesn't match its SEALED.json")
    return raw


def ledger_copy(stage: Path = STAGE, phase: str = "generation") -> list[dict]:
    """The ledger as committed with a sealed store, checked against its SEALED.json. `ledger.fold` of it gives
    each request's API errors (verdicts.failures_from)."""
    raw = _committed(stage, phase, "ledger")
    events = [json.loads(line) for line in raw.splitlines() if line.strip()]
    expected = read_sealed_json(stage, phase)["ledger"]["events"]
    if len(events) != expected:
        raise StoreMismatch(f"store/{phase}/{LEDGER_FILE} holds {len(events)} events, SEALED.json says {expected}")
    return events


def authorizations_copy(stage: Path = STAGE, phase: str = "generation") -> list[dict]:
    """The authorization records committed with a sealed store, checked against its SEALED.json: the records its
    ledger copy's reservations name (authorize.record_sha256), HMACs and all."""
    records = json.loads(_committed(stage, phase, "authorizations"))
    if [record_sha256(r) for r in records] != read_sealed_json(stage, phase)["authorizations"]["record_sha256"]:
        raise StoreMismatch(f"store/{phase}/{AUTHORIZATIONS_FILE} doesn't hold the records SEALED.json names")
    return records


def generation_status(stage: Path = STAGE) -> dict[str, str]:
    """Each golden generation request's outcome in the sealed store, by custom_id: "answered", or "error" for one
    the API failed after its one resubmission (PLAN.md, "How an answer is scored": it scores 0)."""
    sealed, rows = read_store(stage, "generation")
    out = {row["custom_id"]: "answered" for row in rows}
    out |= {cid: "error" for cid in sealed["errored"]}
    return dict(sorted(out.items()))


def _record(row: Mapping, response: Mapping | None) -> Record:
    return Record(**{k: row[k] for k in SEALED_RECORD_FIELDS if k != "response"}, response=response, request_id=None)


def sealed_records(rows: Iterable[Mapping], built: Mapping[str, tuple[PlanLine, Mapping, Sequence[WindowDoc]]]
                   ) -> list[Record]:
    """The sealed answers as store records, each unsealed against the documents its rebuilt request carries: what
    judgeplan.stored_answers reads."""
    out = []
    for row in rows:
        cid = row["custom_id"]
        if cid not in built:
            raise StoreMismatch(f"{cid}: a sealed answer whose request the code doesn't rebuild")
        line, _, docs = built[cid]
        if row["body_sha256"] != line.body_sha256:
            raise StoreMismatch(f"{cid}: the sealed answer's request isn't the one the code rebuilds")
        out.append(_record(row, unseal_generation_message(row["response"], docs)))
    return out


class SealedStore:
    """Unsealed records by custom_id: what verdicts.resolve reads from a store."""

    def __init__(self, records: Iterable[Record] = ()) -> None:
        self._records: dict[str, Record] = {}
        for rec in records:
            if rec.custom_id in self._records:
                raise StoreMismatch(f"{rec.custom_id} is sealed twice")
            self._records[rec.custom_id] = rec

    def get(self, custom_id: str) -> Record | None:
        return self._records.get(custom_id)

    def __contains__(self, custom_id: object) -> bool:
        return custom_id in self._records

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[Record]:
        return iter(sorted(self._records.values(), key=lambda r: r.custom_id))


Source = Callable[[JudgeLine], "JudgeSource | Sequence[WindowDoc]"]


def unseal_judging_row(row: Mapping, jl: JudgeLine, source: Source) -> dict:
    """A sealed judging record's response, by its judge list line: a judge's output, or a timing run's answer."""
    if jl.judge in ("F", "C"):
        return unseal_judge_message(row["response"], jl.judge, source(jl))
    if jl.judge == "timing":
        return unseal_generation_message(row["response"], source(jl))
    raise StoreMismatch(f"{jl.line.custom_id}: a judge list line for judge {jl.judge!r}")


def sealed_judge_store(rows: Iterable[Mapping], lines: Mapping[str, JudgeLine], source: Source) -> SealedStore:
    """The sealed judging records, unsealed by their judge list lines (`lines`, by custom_id). `source(line)` is what
    a line's output is checked against: F's excerpts by id, C's joined reference, or a timing request's documents."""
    out = []
    for row in rows:
        jl = lines.get(row["custom_id"])
        if jl is None:
            raise StoreMismatch(f"{row['custom_id']}: a sealed judging record that isn't on the judge list")
        out.append(_record(row, unseal_judging_row(row, jl, source)))
    return SealedStore(out)


# ---------------------------------------------------------------------------------------------------- sealing


@dataclass(frozen=True)
class JudgingWorld:
    """What sealing the judging store takes from the golden judging world, by judge list line:
    - bodies: each request's body rebuilt from the sealed answers and the code, by custom_id;
    - source: what a line's message is checked against (`Source`);
    - validator: the check a judge's output must pass (judge.check_support or judge.check_correctness);
    - budget_refused: the judgment keys (verdicts.groups) still to send in a judged part once judging has
      stopped, given the sealed store and each custom_id's API errors (PLAN.md, "Scope rule"); each is taken only
      if the cap refuses the request it would send next (still_fitting).
    Every line of the judge list needs its body, sent or not: the seal and `store verify` rebuild them all."""

    bodies: Mapping[str, Mapping]
    source: Source
    validator: Callable[[JudgeLine], Callable[[Mapping], object]]
    budget_refused: Callable[[SealedStore, Mapping[str, int]], Iterable[Sequence]]


@dataclass
class _Live:
    """The live phase as the seal reads it, under the ledger's lock."""

    events: list[dict]
    state: State
    records: dict[str, Record]
    duplicates: list[Record]
    authorizations: list[dict]


def _open_ledger(api: Path) -> Ledger:
    """cli4.open_ledger for this api folder: locked while open, its mirror's agreement checked, nothing appended."""
    stored = (api / "store").is_dir() and any(p.stat().st_size > 0 for p in (api / "store").glob("*.jsonl"))
    return Ledger(api / "ledger.jsonl", Pricing.load(cli4.STAGE / "pricing.json"), cli4.caps(), mirror=default_mirror(),
                  expect_history=stored)


def _read_live(ledger: Ledger, api: Path, phase: str) -> _Live:
    store = Store(api / "store" / f"{LEDGER_PHASE[phase]}.jsonl")
    duplicates: list[Record] = []
    if store.duplicates_path.exists():
        raw, torn = read_events(store.duplicates_path)
        if torn:
            raise SealError(f"{store.duplicates_path.name} ends in a torn line: inspect it before sealing")
        duplicates = [Record(**r) for r in raw]
    path = api / "authorization.json"
    authorizations = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    return _Live(list(ledger.events()), ledger.state, {r.custom_id: r for r in store}, duplicates, authorizations)


def _check_ledger(live: _Live, phase: str) -> None:
    """Refuse a phase that is still running, or a ledger with flags nobody has accepted."""
    state, booked = live.state, LEDGER_PHASE[phase]
    running = [i for (g, c), i in state.items.items() if i.phase == booked and (
        i.status in ("reserved", "sent") or (i.status == "unknown" and (g, c) not in state.cleared))]
    if running:
        i = running[0]
        raise SealError(f"{len(running)} {phase} request(s) are still reserved, sent or unknown (e.g. {i.custom_id} in "
                        f"{i.group}, {i.status}): collect them, or settle them with `batch reconcile`, `batch orphan` "
                        "or `batch resend`, before sealing")
    flagged = state.unacknowledged()
    if flagged:
        i = flagged[0]
        raise SealError(f"{len(flagged)} settlement(s) carry flags nobody has accepted (e.g. {i.custom_id} in "
                        f"{i.group}): read them with `budget status` and run `budget acknowledge` yourself first")


def _check_records(live: _Live, phase: str, lines: Mapping[str, PlanLine], bodies: Mapping[str, Mapping]
                   ) -> list[dict]:
    """Every stored record is on the list, built from its planned body, and paid for exactly as stored; every
    paid answer is stored. Returns the duplicate attempts as SEALED.json lists them, each with what the ledger
    counts for its attempt (its settled cost, or its bound if it never settled)."""
    booked = LEDGER_PHASE[phase]
    settles = {(e["group"], e["custom_id"]): e for e in live.events
               if e["event"] == "settle" and e["outcome"] == "succeeded"}
    duplicates = []
    for rec, duplicate in [*((r, False) for r in live.records.values()), *((r, True) for r in live.duplicates)]:
        cid = rec.custom_id
        line = lines.get(cid)
        if line is None:
            raise SealError(f"{cid}: a stored record that isn't on {REQUEST_LISTS[phase]}")
        if rec.phase != booked or rec.outcome != "succeeded" or rec.error is not None:
            raise SealError(f"{cid}: a stored record that isn't a {booked} response that succeeded")
        if (rec.request_key, rec.condition, rec.body_sha256) != (line.request_key, line.condition, line.body_sha256):
            raise SealError(f"{cid}: the stored request isn't the one {REQUEST_LISTS[phase]} plans")
        if cid not in bodies:
            raise SealError(f"{cid}: the code doesn't rebuild this request any more")
        if body_sha256(bodies[cid]) != line.body_sha256:
            raise SealError(f"{cid}: the rebuilt body differs from the planned one (code or corpus changed)")
        settle, item = settles.get((rec.group, cid)), live.state.items.get((rec.group, cid))
        if duplicate:
            if item is None or item.phase != booked:
                raise SealError(f"{cid}: a duplicate response from {rec.group}, where the ledger never reserved it: "
                                "find out where it came from before sealing")
            duplicates.append({"custom_id": cid, "group": rec.group, "cost": money(item.committed)})
        elif settle is None:
            raise SealError(f"{cid}: stored, but the ledger has no settlement for its attempt ({rec.group}): run the "
                            "phase's collect, which settles it from the store, then seal")
        if settle is not None and dict((rec.response or {}).get("usage") or {}) != settle["usage"]:
            raise SealError(f"{cid}: the stored usage isn't what the ledger settled ({rec.group})")
    held = {(r.group, r.custom_id) for r in [*live.records.values(), *live.duplicates]}
    for (group, cid), item in live.state.items.items():
        paid = item.phase == booked and item.status == "settled" and item.outcome == "succeeded"
        if paid and (group, cid) not in held:
            raise SealError(f"{cid} was answered and paid for ({group}), but its response isn't stored: restore it "
                            "with the phase's collect --refetch, never by paying again")
    return sorted(duplicates, key=lambda d: (d["custom_id"], d["group"]))


def _errored(live: _Live, lines: Sequence[PlanLine]) -> list[str]:
    """The generation lines the API failed after their one resubmission. Refuses a line never sent, and one sent
    but neither answered nor failed twice: every line must be answered or errored."""
    failed = failures_from(live.state.items)
    sent = {c for (_, c), i in live.state.items.items()
            if i.phase == LEDGER_PHASE["generation"] and i.status not in ("reserved", "released")}
    errored, never, waiting = [], [], []
    for line in lines:
        cid = line.custom_id
        if cid in live.records:
            continue
        if failed.get(cid, 0) > RESUBMITS:
            errored.append(cid)
        elif cid not in sent:
            never.append(cid)
        else:
            waiting.append(cid)
    if never:
        raise SealError(f"{len(never)} planned request(s) were never sent (e.g. {never[0]}): send them with "
                        "`gen submit --set golden` and collect them; a sealed store lists every request as answered "
                        "or failed twice")
    if waiting:
        raise SealError(f"{len(waiting)} request(s) were sent but are neither answered nor failed twice (e.g. "
                        f"{waiting[0]}): run `gen submit --set golden` (an API error is sent once more) and `gen "
                        "collect --set golden`, then seal")
    if set(live.records) | set(errored) != {line.custom_id for line in lines} or set(live.records) & set(errored):
        raise SealError("the stored answers and the errored requests aren't exactly the request list")
    return sorted(errored)


def unbuilt(lines: Iterable[PlanLine], bodies: Mapping[str, Mapping]) -> tuple[list[str], list[str]]:
    """The lines of a request list, sent or not, whose request the code no longer rebuilds, and those it rebuilds
    to another body than the one planned (`store verify` rebuilds every judge request: PLAN.md,
    "Reproducibility")."""
    missing, changed = [], []
    for line in lines:
        body = bodies.get(line.custom_id)
        if body is None:
            missing.append(line.custom_id)
        elif body_sha256(body) != line.body_sha256:
            changed.append(line.custom_id)
    return missing, changed


def _check_bodies(lines: Iterable[PlanLine], bodies: Mapping[str, Mapping], listed: str) -> None:
    missing, changed = unbuilt(lines, bodies)
    if missing:
        raise SealError(f"{len(missing)} line(s) of {listed} the code doesn't rebuild any more (e.g. {missing[0]}): "
                        "every listed request, sent or not, must rebuild; restore the code the list was planned with")
    if changed:
        raise SealError(f"{len(changed)} line(s) of {listed} rebuild to another body than the planned one (e.g. "
                        f"{changed[0]}): the code or the corpus changed; restore the ones the list was planned with")


def timing_left(lines: Iterable[JudgeLine], answered: Iterable[str], failures: Mapping[str, int]) -> list[str]:
    """The timing requests on the judge list neither answered nor failed twice. The timing run is sent under the
    judging authorization (PLAN.md, "Phases"; "Latency": 200 calls, never scored) and nothing is sent once the
    judging store is sealed, so the seal waits for every one; one the API failed twice is an outcome, and the
    ledger copy shows it."""
    done = set(answered)
    return [jl.line.custom_id for jl in lines if jl.judge == "timing" and jl.line.custom_id not in done
            and failures.get(jl.line.custom_id, 0) <= RESUBMITS]


def cap_headroom(state: State, phase: str = "judging") -> Decimal:
    """What the caps still let a ledger phase reserve (ledger.Ledger.headroom), from a folded ledger: the live one
    when sealing, the sealed copy when verifying."""
    caps = cli4.caps()
    return min(caps.total - state.committed(), caps.phase(phase) - state.committed(phase))


def still_fitting(refused: Iterable[Sequence], lines: Sequence[JudgeLine], store: SealedStore | Store,
                  failures: Mapping[str, int], validator: Callable[[JudgeLine], Callable[[Mapping], object]],
                  headroom: Decimal) -> list[str]:
    """Of the judgments given as budget-refused, the custom_ids of the requests they would send next that the
    caps would still take: a request fits when its plan line's bound is at most `headroom`, as the runner reserves
    it (runner.fitting). Only a judgment the cap refuses is refused for budget (PLAN.md, "Scope rule": one that
    doesn't fit is skipped): one never sent, or waiting for its one resubmission, that still fits isn't sent yet.
    Refuses a judgment that isn't still to send, and a request with no bound (never counted)."""
    by_key = groups([jl for jl in lines if jl.judge in ("F", "C")])
    out = []
    for key in refused:
        roles = by_key.get(tuple(key))
        if roles is None:
            raise SealError(f"budget_refused gave {list(key)!r}, which isn't an F or C judgment of the judge list")
        judgment = resolve(roles, store, failures, validator(roles["primary"]))
        if judgment.state != "send" or judgment.next is None:
            raise SealError(f"budget_refused gave {list(key)!r}, whose state is {judgment.state!r}: only a judgment "
                            "still to send can be refused for budget")
        line = judgment.next.line
        try:
            bound = Decimal(line.bound)
        except (TypeError, ValueError, ArithmeticError):
            raise SealError(f"{line.custom_id}: a judge request with no bound, which the judge list never holds "
                            f"(`judge plan` counts every line)") from None
        if bound <= headroom:
            out.append(line.custom_id)
    return out


def _sealed_rows(records: Iterable[Record], seal: Callable[[Record], dict]) -> list[dict]:
    rows = []
    for rec in sorted(records, key=lambda r: r.custom_id):
        try:
            response = seal(rec)
        except SealError as e:
            raise SealError(f"{rec.custom_id}: {e}") from None
        data = rec.to_json()
        rows.append({**{k: data[k] for k in SEALED_RECORD_FIELDS}, "response": response})
    return rows


def _seal_answer(rec: Record, docs: Sequence[WindowDoc]) -> dict:
    sealed = seal_generation_message(rec.response, docs)
    check_generation_contract(rec.response, sealed, docs)
    return sealed


def _seal_judging(rec: Record, jl: JudgeLine, world: JudgingWorld) -> dict:
    if jl.judge == "timing":
        return _seal_answer(rec, world.source(jl))
    if jl.judge not in ("F", "C"):
        raise SealError(f"a judge list line for judge {jl.judge!r}")
    source = world.source(jl)
    sealed = seal_judge_message(rec.response, jl.judge, source)
    check_judge_contract(rec.response, sealed, jl.judge, source, world.validator(jl))
    return sealed


def _models(rows: Sequence[Mapping]) -> dict[str, int]:
    models = Counter()
    for row in rows:
        model = row["response"].get("model")
        if not isinstance(model, str):
            raise SealError(f"{row['custom_id']}: a response that names no model")
        models[model] += 1
    return dict(sorted(models.items()))


def _judgment_keys(keys: Iterable[Sequence], lines: Iterable[JudgeLine]) -> list[list]:
    """Budget-refused judgment keys as SEALED.json lists them, each an F or C judgment the list holds (a timing
    request is no judgment)."""
    primaries = {(jl.judge, jl.answered, jl.item, jl.planted, jl.line.sample) for jl in lines
                 if jl.role == "primary" and jl.judge in ("F", "C")}
    out = []
    for key in keys:
        key = tuple(key)
        if key not in primaries:
            raise SealError(f"budget_refused gave {key!r}, which isn't a judgment of the judge list")
        out.append(key)
    return [list(k) for k in sorted(set(out), key=lambda k: tuple("" if v is None else v for v in k))]


def _build_sealed(phase: str, stage: Path, live: _Live, *, origin: Origin, built=None,
                 judging: JudgingWorld | None = None, corpus_fingerprint: str) -> tuple[dict, list[dict], bytes, bytes]:
    """Every check, in memory: (SEALED.json, the sealed rows, the ledger copy's bytes, the authorizations' bytes)."""
    request_path = stage / REQUEST_LISTS[phase]
    _check_ledger(live, phase)
    events = copy_events(live.events)
    authorizations = named_authorizations(live.authorizations, events)
    plan_sha256 = _sha256((stage / "PLAN.md").read_bytes())
    other_plan = [record_sha256(r)[:12] for r in authorizations if r["plan_sha256"] != plan_sha256]
    if other_plan:
        raise SealError(f"{len(other_plan)} authorization record(s) the ledger names were given for another PLAN.md "
                        f"(e.g. {other_plan[0]}): the plan changed after they were given, which is a deviation; log "
                        "it in the README before anything is sealed")
    report = json.loads((stage / "pilot" / "REPORT.json").read_text(encoding="utf-8"))
    extra: dict = {}
    if phase == "generation":
        lines = read_plan(request_path)
        n_lines, by_id = len(lines), {line.custom_id: line for line in lines}
        bodies = {cid: body for cid, (_, body, _) in built.items()}
        duplicates = _check_records(live, phase, by_id, bodies)
        _check_bodies(lines, bodies, REQUEST_LISTS[phase])
        extra["errored"] = _errored(live, lines)
        rows = _sealed_rows(live.records.values(), lambda rec: _seal_answer(rec, built[rec.custom_id][2]))
        counts = {"by_condition": dict(sorted(Counter(r["condition"] for r in rows).items()))}
        freeze_points: dict = {}
    else:
        jls = read_judge_list(request_path)
        n_lines, by_jl = len(jls), {jl.line.custom_id: jl for jl in jls}
        duplicates = _check_records(live, phase, {c: jl.line for c, jl in by_jl.items()}, judging.bodies)
        _check_bodies([jl.line for jl in jls], judging.bodies, REQUEST_LISTS[phase])
        failures = failures_from(fold(events).items)
        timing = timing_left(jls, live.records, failures)
        if timing:
            raise SealError(f"{len(timing)} timing request(s) are neither answered nor failed twice (e.g. {timing[0]}):"
                            " run `judge timing --set golden` (an API error is sent once more), then seal; nothing is "
                            "sent once the judging store is sealed")
        rows = _sealed_rows(live.records.values(), lambda rec: _seal_judging(rec, by_jl[rec.custom_id], judging))
        store = sealed_judge_store(rows, by_jl, judging.source)
        refused = _judgment_keys(judging.budget_refused(store, failures), jls)
        headroom = cap_headroom(live.state, LEDGER_PHASE[phase])
        fits = still_fitting(refused, jls, store, failures, judging.validator, headroom)
        if fits:
            raise SealError(f"{len(fits)} judgment(s) still to send fit what the judging cap leaves "
                            f"(${money(headroom)}; e.g. {fits[0]}): send them with `judge submit --set golden` and "
                            "`judge collect --set golden`, then seal. Only a judgment the cap refuses is "
                            "budget-refused")
        extra["budget_refused"] = refused
        judged_lines = [by_jl[r["custom_id"]] for r in rows]
        counts = {"by_item": dict(sorted(Counter(jl.item for jl in judged_lines).items())),
                  "by_judge": dict(sorted(Counter(jl.judge for jl in judged_lines).items()))}
        freeze_points = {str(fp): {rel: recorded_sha256(stage, rel) for rel in origin.points()[fp]} for fp in (3, 4)}
        generation_copy = stage / "store" / "generation" / LEDGER_FILE
        if not generation_copy.is_file() or not ledger_bytes(events).startswith(generation_copy.read_bytes()):
            raise SealError("the ledger doesn't begin with the copy sealed at freeze point 3 (store/generation/"
                            "ledger.jsonl): a ledger only grows, so find out what rewrote it before sealing")
    jsonl = b"".join(canonical(r) + b"\n" for r in rows)
    ledger_raw, authorizations_raw = ledger_bytes(events), pretty(authorizations)
    sealed = {
        "format": FORMAT,
        "phase": phase,
        "store": {"file": STORE_FILES[phase], "records": len(rows), "jsonl_sha256": _sha256(jsonl)},
        "record_fields": list(SEALED_RECORD_FIELDS),
        "message_fields": list(MESSAGE_FIELDS),
        "ledger": {"file": LEDGER_FILE, "events": len(events), "sha256": _sha256(ledger_raw)},
        "authorizations": {"file": AUTHORIZATIONS_FILE, "records": len(authorizations),
                           "sha256": _sha256(authorizations_raw),
                           "record_sha256": [record_sha256(r) for r in authorizations]},
        "request_list": {"path": REQUEST_LISTS[phase], "lines": n_lines, "sha256": _sha256(request_path.read_bytes())},
        "plan_sha256": plan_sha256,
        "fp1_commit": report["fp1_commit"],
        "freeze_point_2": {rel: recorded_sha256(stage, rel) for rel in origin.points()[2]},
        "freeze_points": freeze_points,
        "corpus_fingerprint": corpus_fingerprint,
        "models": _models(rows),
        "counts": {**counts, "duplicates": len(duplicates)},
        "duplicates": duplicates,
        **extra,
    }
    return sealed, rows, ledger_raw, authorizations_raw


def _check_folder(folder: Path, phase: str, sealed_raw: bytes, origin: Origin) -> None:
    """Refuse stray files, and a SEALED.json already written with other bytes here or on origin/main. Files a
    seal stopped before SEALED.json left behind are simply written again."""
    names = {STORE_FILES[phase], LEDGER_FILE, AUTHORIZATIONS_FILE, SEALED_FILE}
    if folder.exists():
        stray = sorted(p.name for p in folder.iterdir() if p.name not in names | {n + ".tmp" for n in names})
        if stray:
            raise SealError(f"store/{phase}/ holds {', '.join(stray)}, which a sealed store never holds (an iCloud "
                            "' 2' copy?): remove it, then seal again")
        here = folder / SEALED_FILE
        if here.is_file() and here.read_bytes() != sealed_raw:
            raise SealError(f"store/{phase}/SEALED.json already exists with other content: the {phase} store was "
                            "sealed from other inputs. Replacing it is a deviation: log it in the README, then remove "
                            f"store/{phase}/ yourself and seal again")
    pushed = origin.sha256(f"store/{phase}/{SEALED_FILE}")
    if pushed is not None and pushed != _sha256(sealed_raw):
        raise SealError(f"store/{phase}/SEALED.json is on origin/main with other content: the sealed store never "
                        "changes")


def _replace(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_store(folder: Path, sealed: Mapping, rows: Sequence[Mapping], ledger_raw: bytes,
                authorizations_raw: bytes) -> None:
    """The four files, each through a temporary name, SEALED.json last."""
    folder.mkdir(parents=True, exist_ok=True)
    gz = folder / sealed["store"]["file"]
    tmp = gz.with_name(gz.name + ".tmp")
    written = write_sealed(rows, tmp)
    if written["jsonl_sha256"] != sealed["store"]["jsonl_sha256"]:
        raise SealError("the sealed file written isn't the one checked")
    os.replace(tmp, gz)
    _replace(folder / LEDGER_FILE, ledger_raw)
    _replace(folder / AUTHORIZATIONS_FILE, authorizations_raw)
    _replace(folder / SEALED_FILE, pretty(sealed))


Built = Mapping[str, tuple[PlanLine, Mapping, Sequence[WindowDoc]]]  # custom_id -> (plan line, body, documents)


def golden_built() -> dict[str, tuple[PlanLine, Mapping, Sequence[WindowDoc]]]:
    """Every golden generation request rebuilt from the corpus and the code (cli4.generation_requests), by
    custom_id."""
    return {line.custom_id: (line, body, docs) for line, body, docs in cli4.generation_requests("golden")}


def golden_judging() -> JudgingWorld:
    """The golden judging world when none is given: the one the `store` commands use (cli4_store.judging_world,
    which the golden judging code provides; until it does, it refuses)."""
    from raglab import cli4_store

    return cli4_store.judging_world()


def pinned_fingerprint() -> str:
    """The corpus fingerprint corpus.lock.json pins."""
    from raglab.corpus import CorpusLock, default_lock_path

    return CorpusLock.load(default_lock_path()).fingerprint


_T = TypeVar("_T")


def _made(given: _T | Callable[[], _T] | None) -> _T | None:
    """What was given, or what it makes when it is a function: a world is built only once the checks before it
    have passed."""
    return given() if callable(given) else given


def seal_store(phase: str, stage: Path = STAGE, api: Path | None = None, *, origin: Origin | None = None,
               built: Built | Callable[[], Built] | None = None,
               judging: JudgingWorld | Callable[[], JudgingWorld] | None = None,
               corpus_fingerprint: str | None = None) -> dict:
    """Seal a phase's store under store/<phase>/ and return its SEALED.json. Reads no key.

    It needs freeze point 2 on origin/main (and 3 and 4 for judging), PLAN.md as origin/main holds it and a pilot
    report that agrees with them. `built` (generation) is every golden request rebuilt from the code
    (golden_built()), by custom_id; `judging` is the golden judging world (golden_judging()). Either may be a
    function that makes it, called once the freeze points are checked. `api` is data/api (cli4.api_dir), whose
    ledger is held locked throughout. Tests pass their own `origin` and corpus fingerprint.

    Judging is sealed once it has stopped: every timing request answered or failed twice, and every judgment still
    to send in a judged part (`judging.budget_refused`) refused by the cap, its next request's bound over what the
    cap leaves (still_fitting).
    """
    folder = _folder(stage, phase)
    origin = origin or Origin(stage)
    api = api or cli4.api_dir()
    for fp in (2,) if phase == "generation" else (2, 3, 4):
        origin.require(fp, f"sealing the {phase} store")
    plan = stage / "PLAN.md"
    if not plan.is_file() or origin.sha256("PLAN.md") != _file_sha256(plan):
        raise SealError("PLAN.md isn't the file on origin/main (freeze point 1), and every sealed store records it: "
                        "restore it from origin/main, then seal")
    check_report_consistency(stage)
    if phase == "generation":
        built = _made(built)
        if built is None:
            built = golden_built()
    else:
        judging = _made(judging) if judging is not None else golden_judging()
        if judging is None:
            raise SealError("sealing the judging store needs the golden judging world, which rebuilds each judge "
                            "request and what its output quotes")
    if corpus_fingerprint is None:
        corpus_fingerprint = pinned_fingerprint()
    with _open_ledger(api) as ledger:
        live = _read_live(ledger, api, phase)
        sealed, rows, ledger_raw, authorizations_raw = _build_sealed(
            phase, stage, live, origin=origin, built=built, judging=judging, corpus_fingerprint=corpus_fingerprint)
        _check_folder(folder, phase, pretty(sealed), origin)
        write_store(folder, sealed, rows, ledger_raw, authorizations_raw)
    return sealed


# ---------------------------------------------------------------------------------------------------- verifying

SEALED_KEYS = frozenset({"format", "phase", "store", "record_fields", "message_fields", "ledger", "authorizations",
                         "request_list", "plan_sha256", "fp1_commit", "freeze_point_2", "freeze_points",
                         "corpus_fingerprint", "models", "counts", "duplicates"})
OUTCOMES = {"generation": "errored", "judging": "budget_refused"}  # each phase's list of lines left without a reply
# The request list each authorization approved, by the record's phase (cli4.REQUEST_LISTS, relative to the stage
# folder): a record names only the list's file name (authorize.authorize).
AUTHORIZED_LISTS = {"pilot": "pilot/requests.jsonl", "pilot-judging": "pilot/judge-requests.jsonl", **REQUEST_LISTS}
RESULTS = "results"  # where `store copy-ledger` copies the ledger at freeze point 6, beside the results
VERIFY_REMEDY = ("Restore what changed from origin/main; a store that isn't pushed yet may be sealed again (store "
                 "seal). Changing anything already pushed is a deviation, logged in the README first.")
_UNREADABLE = (KeyError, TypeError, ValueError, AttributeError, IndexError, OSError, EOFError, zlib.error,
               LedgerError, ArithmeticError)


@dataclass
class _Verify:
    """One verify_store run: what it checks against, and every mismatch found so far."""

    stage: Path
    online: bool
    origin: Origin
    fingerprint: str
    plan_sha256: str | None
    found: list[str] = field(default_factory=list)

    def add(self, mismatch: str) -> None:
        self.found.append(mismatch)

    def step(self, what: str, run: Callable[[], _T]) -> _T | None:
        """Run one check. A file it can't even read is one more mismatch, never a stop: every one is listed."""
        try:
            return run()
        except StoreMismatch as e:
            self.found.extend(e.mismatches)
        except SealError as e:
            self.add(f"{what}: {e}")
        except _UNREADABLE as e:
            self.add(f"{what} can't be checked ({type(e).__name__}: {e})")
        return None


def citation_mismatches(sealed: Mapping, docs: Sequence[WindowDoc]) -> list[str]:
    """A sealed answer's citations whose `intact` flag disagrees with the blocks they name, rebuilt from the
    corpus: one sealed as intact whose blocks no longer hash to its cited text (the corpus drifted), or one sealed
    as failed whose blocks now do."""
    out = []
    for b, block in enumerate(sealed.get("content") or ()):
        if block.get("type") != "text":
            continue
        for n, c in enumerate(block.get("citations") or ()):
            if _blocks_match(c, docs) != c["intact"]:
                out.append(f"block {b}, citation {n} was sealed as {'intact' if c['intact'] else 'failed'}, but the "
                           f"blocks it names {'no longer' if c['intact'] else 'now'} hold its cited text")
    return out


def _blocks_match(c: Mapping, docs: Sequence[WindowDoc]) -> bool:
    try:
        text = squash("".join(b.text for b in cited_blocks(Citation(*(int(c[k]) for k in _INDEX_KEYS), ""), docs)))
    except (CitationError, KeyError, TypeError, ValueError):
        return False
    return sha(text) == c["cited_squash_sha256"] and len(text) == c["cited_squash_len"]


def quote_mismatches(sealed: Mapping, judge: str, source: JudgeSource) -> list[str]:
    """A sealed judge output's quotes sealed as held that no longer rebuild from what they quote."""
    out = []
    for block in sealed.get("content") or ():
        output = block.get("output") if block.get("type") == "text" else None
        if not output or "json" not in output:
            continue
        for holder, key, quoted in _quotes(output["json"], judge, source):
            if holder[key].get("held"):
                try:
                    unseal_quote(holder[key], quoted)
                except (ValueError, KeyError, TypeError):
                    out.append(f"a {key} sealed as held no longer rebuilds from what it quotes")
    return out


def verify_store(stage: Path = STAGE, phases: Sequence[str] | None = None, offline: bool = False, *,
                 origin: Origin | None = None, built: Built | Callable[[], Built] | None = None,
                 judging: JudgingWorld | Callable[[], JudgingWorld] | None = None,
                 corpus_fingerprint: str | None = None) -> dict[str, dict]:
    """Check sealed stores against their SEALED.json, the pinned corpus, the code and git, and return each
    phase's SEALED.json. Raises StoreMismatch listing every mismatch found. Reads no key, and nothing under
    data/api.

    `phases` defaults to generation, plus judging once store/judging/ exists (here, or on origin/main). For each:
    - the folder holds the four files store seal writes and nothing else (an iCloud ' 2' copy is a mismatch);
    - SEALED.json is in the form store seal writes, and each file matches it: the sealed records (seal.read_sealed),
      the ledger copy (canonical, allowlisted, and it folds) and the authorization records (exactly the set its
      reservations name, each given for this PLAN.md);
    - every file whose SHA-256 it records (freeze point 2's; for judging, 3's and 4's) still has it, a .gz by its
      decompressed JSONL; the request list, PLAN.md, the freeze point 1 commit and the corpus fingerprint too;
    - every line of the request list, sent or not, rebuilt from the code hashes to its planned body; every record
      is on the list and the ledger copy settled it with its usage; every citation's `intact` flag agrees with the
      blocks it names, rebuilt from the corpus, and every quote sealed as held rebuilds from what it quotes;
    - what SEALED.json derives from them: models, counts, duplicates, and `errored` (generation, from the ledger
      copy's failures) or `budget_refused` (judging, from the sealed store: each judgment the cap refused, as the
      ledger copy's headroom shows); every generation line and every timing request is sealed or failed twice;
    - the generation ledger copy begins the judging one, which begins results/ledger.jsonl once copied there.
    Online, it first checks the local origin/main is what GitHub holds (freeze.check_remote; a FreezeError if
    not); then every recorded file must be on origin/main with the bytes recorded, PLAN.md too, a store pushed at
    all must be pushed whole with the bytes here, and each authorization's request list at its commit (`git show
    <commit>:./<list>`) must hash to the record's requests_sha256, its commit on origin/main. Offline (the rebuild
    test), git isn't read at all: recorded SHA-256s are compared with the working tree.

    Generation rebuilds its requests with golden_built() unless `built` is given; judging rebuilds its requests,
    sources and budget-refused judgments with the golden judging world, golden_judging() unless `judging` is given.
    Either may be a function that makes it, called only when its phase is verified, after the remote check (the
    requests only once a generation SEALED.json exists to check them against). Every line of a request list is
    rebuilt, sent or not. Tests pass their own `origin` and fingerprint.
    """
    origin = origin or Origin(stage)
    online = not offline
    if online:
        origin.check_remote()
    if phases is None:
        phases = [p for p in PHASES if p == "generation" or _folder(stage, p).exists()
                  or (online and origin.sha256(f"store/{p}/{SEALED_FILE}") is not None)]
    unknown = sorted(set(phases) - set(PHASES))
    if unknown:
        raise ValueError(f"phase must be one of {', '.join(PHASES)}, not {', '.join(map(repr, unknown))}")
    if "judging" in phases:
        judging = _made(judging) if judging is not None else golden_judging()
        if judging is None:
            raise SealError("verifying the judging store needs the golden judging world, which rebuilds each judge "
                            "request and what its outputs quote")
    if "generation" in phases and (_folder(stage, "generation") / SEALED_FILE).is_file():
        built = _made(built)
        if built is None:
            built = golden_built()
    plan = stage / "PLAN.md"
    v = _Verify(stage, online, origin, corpus_fingerprint or pinned_fingerprint(),
                _sha256(plan.read_bytes()) if plan.is_file() else None)
    if v.plan_sha256 is None:
        v.add("PLAN.md doesn't exist here: restore it from origin/main")
    elif online and origin.sha256("PLAN.md") != v.plan_sha256:
        v.add("PLAN.md isn't the file on origin/main (freeze point 1)")
    out = {}
    for phase in (p for p in PHASES if p in phases):
        sealed = _verify_phase(v, phase, built, judging)
        if sealed is not None:
            out[phase] = sealed
    if "judging" in phases:
        v.step(f"store/judging/{LEDGER_FILE}", lambda: _verify_growth(v))
        v.step(f"{RESULTS}/{LEDGER_FILE}", lambda: _verify_results(v))
    if v.found:
        raise StoreMismatch(*dict.fromkeys(v.found), remedy=VERIFY_REMEDY)
    return out


def _verify_phase(v: _Verify, phase: str, built: Built | None, judging: JudgingWorld | None) -> dict | None:
    """Every check of one phase's store; its SEALED.json if that could be read."""
    where = f"store/{phase}/{SEALED_FILE}"
    sealed = v.step(where, lambda: _read_sealed(v, phase))
    if sealed is None:
        return None
    folder = _folder(v.stage, phase)
    names = (STORE_FILES[phase], LEDGER_FILE, AUTHORIZATIONS_FILE)
    stray = unlisted_files(folder, names)
    if stray:
        v.add(f"store/{phase}/ holds {', '.join(stray)}, which a sealed store never holds (an iCloud ' 2' copy, or "
              "a seal's leftover): remove it")
    for name in names:
        if not (folder / name).is_file():
            v.add(f"store/{phase}/{name} doesn't exist: restore it from origin/main")
    if v.online:
        v.step(f"store/{phase}/", lambda: _verify_pushed_store(v, phase))
    v.step(where, lambda: _verify_header(v, phase, sealed))
    v.step("pilot/REPORT.json", lambda: _verify_report(v, phase, sealed))
    v.step(where, lambda: _verify_recorded(v, phase, sealed))
    lines = v.step(REQUEST_LISTS[phase], lambda: _verify_request_list(v, phase, sealed))
    copied = v.step(f"store/{phase}/{LEDGER_FILE}", lambda: _verify_ledger_copy(v, phase, sealed))
    events, state = copied if copied is not None else (None, None)
    v.step(f"store/{phase}/{AUTHORIZATIONS_FILE}", lambda: _verify_authorizations(v, phase, sealed, events))
    rows = v.step(f"store/{phase}/{STORE_FILES[phase]}", lambda: _verify_rows(v, phase, sealed))
    if rows is None:
        return sealed
    v.step(where, lambda: _verify_models(v, phase, sealed, rows))
    if lines is None:
        return sealed
    if phase == "generation":
        v.step(where, lambda: _verify_generation(v, sealed, rows, lines, built, events, state))
    else:
        v.step(where, lambda: _verify_judging(v, sealed, rows, lines, judging, events, state))
    return sealed


def _read_sealed(v: _Verify, phase: str) -> dict | None:
    where = f"store/{phase}/{SEALED_FILE}"
    path = _folder(v.stage, phase) / SEALED_FILE
    if not path.is_file():
        v.add(f"{where} doesn't exist: seal the store (store seal --phase {phase}), or restore it from origin/main")
        return None
    raw = path.read_bytes()
    sealed = json.loads(raw)
    if not isinstance(sealed, dict) or set(sealed) != SEALED_KEYS | {OUTCOMES[phase]} or \
            sealed["format"] != FORMAT or sealed["phase"] != phase:
        v.add(f"{where} isn't the {FORMAT} file store seal writes for the {phase} phase")
        return None
    if pretty(sealed) != raw:
        v.add(f"{where} isn't in the form store seal writes it in (edited by hand?)")
    return sealed


def _verify_pushed_store(v: _Verify, phase: str) -> None:
    """A store pushed at all must be pushed whole, with the bytes here. One not pushed yet is fine: it is verified
    before its push."""
    names = (SEALED_FILE, STORE_FILES[phase], LEDGER_FILE, AUTHORIZATIONS_FILE)
    pushed = {name: v.origin.sha256(f"store/{phase}/{name}") for name in names}
    if all(p is None for p in pushed.values()):
        return
    for name, p in pushed.items():
        path = _folder(v.stage, phase) / name
        if p is None:
            v.add(f"store/{phase}/{name} isn't on origin/main, though the rest of the store is: push it")
        elif not path.is_file() or _sha256(path.read_bytes()) != p:
            v.add(f"store/{phase}/{name} isn't the file on origin/main")


def _verify_header(v: _Verify, phase: str, sealed: Mapping) -> None:
    where = f"store/{phase}/{SEALED_FILE}"
    if sealed["record_fields"] != list(SEALED_RECORD_FIELDS) or sealed["message_fields"] != list(MESSAGE_FIELDS):
        v.add(f"{where} lists other record or message fields than store seal keeps")
    named = (sealed["store"]["file"], sealed["ledger"]["file"], sealed["authorizations"]["file"],
             sealed["request_list"]["path"])
    if named != (STORE_FILES[phase], LEDGER_FILE, AUTHORIZATIONS_FILE, REQUEST_LISTS[phase]):
        v.add(f"{where} names other files than a sealed {phase} store holds")
    if v.plan_sha256 is not None and sealed["plan_sha256"] != v.plan_sha256:
        v.add(f"{where} was sealed under another PLAN.md (its plan_sha256 isn't PLAN.md's)")
    if sealed["corpus_fingerprint"] != v.fingerprint:
        v.add(f"{where} was sealed against another corpus (fingerprint {str(sealed['corpus_fingerprint'])[:12]}, "
              f"corpus.lock.json pins {v.fingerprint[:12]}): verify with the pinned corpus")


def _verify_report(v: _Verify, phase: str, sealed: Mapping) -> None:
    report = json.loads((v.stage / "pilot" / "REPORT.json").read_text(encoding="utf-8"))
    if sealed["fp1_commit"] != report.get("fp1_commit"):
        v.add(f"store/{phase}/{SEALED_FILE} names another freeze point 1 commit than pilot/REPORT.json")
    check_report_consistency(v.stage)


def _verify_recorded(v: _Verify, phase: str, sealed: Mapping) -> None:
    """Every file whose SHA-256 SEALED.json records: freeze point 2's, and for judging 3's and 4's."""
    where = f"store/{phase}/{SEALED_FILE}"
    later = sealed["freeze_points"]
    if sorted(later) != ([] if phase == "generation" else ["3", "4"]):
        v.add(f"{where} records other freeze points than a sealed {phase} store does")
    for fp, files in [(2, sealed["freeze_point_2"]), *((int(k), later[k]) for k in ("3", "4") if k in later)]:
        if sorted(files) != sorted(v.origin.points()[fp]):
            v.add(f"{where} records other files than freeze point {fp}'s")
        for rel, recorded in sorted(files.items()):
            _verify_file(v, rel, recorded, where)


def _verify_file(v: _Verify, rel: str, recorded: str, where: str) -> None:
    path = v.stage / rel
    if not path.is_file():
        v.add(f"{rel} doesn't exist here, though {where} records it: restore it from origin/main")
        return
    data = path.read_bytes()
    try:
        here = _sha256(gzip.decompress(data) if rel.endswith(".gz") else data)
    except (OSError, EOFError, zlib.error):
        here = None
    if here != recorded:
        v.add(f"{rel} isn't the file {where} records (SHA-256 {str(recorded)[:12]}, here "
              f"{here[:12] if here else 'unreadable'})")
    if v.online:
        pushed = v.origin.sha256(rel)
        if pushed is None:
            v.add(f"{rel} isn't on origin/main: push it")
        elif pushed != _sha256(data):
            v.add(f"{rel} isn't the file on origin/main")


def _verify_request_list(v: _Verify, phase: str, sealed: Mapping) -> list | None:
    rel = REQUEST_LISTS[phase]
    path = v.stage / rel
    if not path.is_file():
        v.add(f"{rel} doesn't exist here: restore it from origin/main")
        return None
    lines = read_plan(path) if phase == "generation" else read_judge_list(path)
    if {"path": rel, "lines": len(lines), "sha256": _sha256(path.read_bytes())} != sealed["request_list"]:
        v.add(f"{rel} isn't the request list store/{phase}/{SEALED_FILE} records")
    return lines


def _events(raw: bytes, where: str, v: _Verify) -> list[dict]:
    events = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if ledger_bytes(events) != raw:
        v.add(f"{where} isn't canonical JSONL")
    return events


def _allowlisted(v: _Verify, where: str, events: list[dict]) -> State | None:
    """The copy's events must be today's, allowlisted, and fold (copy_events); their state, if they do."""
    try:
        copied = copy_events(events)
    except SealError as e:
        v.add(f"{where}: {e}")
        return None
    if copied != events:
        v.add(f"{where} holds fields the ledger's allowlist drops (a request id)")
    return fold(copied)


def _verify_ledger_copy(v: _Verify, phase: str, sealed: Mapping) -> tuple[list[dict], State | None] | None:
    where = f"store/{phase}/{LEDGER_FILE}"
    path = _folder(v.stage, phase) / LEDGER_FILE
    if not path.is_file():
        return None
    raw = path.read_bytes()
    if _sha256(raw) != sealed["ledger"]["sha256"]:
        v.add(f"{where} doesn't match its SEALED.json (SHA-256)")
    events = _events(raw, where, v)
    if len(events) != sealed["ledger"]["events"]:
        v.add(f"{where} holds {len(events)} events, its SEALED.json says {sealed['ledger']['events']}")
    return events, _allowlisted(v, where, events)


def _records(v: _Verify, where: str, raw: bytes) -> list[dict] | None:
    """An authorizations copy's records, each checked (_verify_record)."""
    records = json.loads(raw)
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        v.add(f"{where} isn't a list of authorization records")
        return None
    if pretty(records) != raw:
        v.add(f"{where} isn't in the form store seal writes it in (edited by hand?)")
    for r in records:
        _verify_record(v, where, r)
    return records


def _verify_record(v: _Verify, where: str, r: Mapping) -> None:
    """An authorization record as `budget authorize` writes it, given for this PLAN.md; online, the request list
    it approved is the one its commit holds, and that commit is on origin/main. Shown by its SHA-256 only."""
    digest = record_sha256(dict(r))[:12]
    if set(r) != AUTHORIZATION_FIELDS:
        v.add(f"{where}: record {digest} doesn't have the fields budget authorize writes")
        return
    phase = r["phase"]
    if phase not in AUTHORIZED_LISTS or r["ledger_phase"] != LEDGER_PHASE[phase] or \
            r["requests"] != Path(AUTHORIZED_LISTS[phase]).name:
        v.add(f"{where}: record {digest} pairs a phase, ledger phase and request list budget authorize never pairs")
        return
    if v.plan_sha256 is not None and r["plan_sha256"] != v.plan_sha256:
        v.add(f"{where}: record {digest} was given for another PLAN.md (its plan_sha256 isn't PLAN.md's)")
    if not v.online:
        return
    commit, listed = r["commit"], AUTHORIZED_LISTS[phase]
    if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
        v.add(f"{where}: record {digest} names no commit")
        return
    shown = v.origin.show(commit, listed)
    if shown is None:
        v.add(f"{where}: record {digest}: git can't show {listed} at commit {commit[:8]} (fetch from GitHub first)")
    elif _sha256(shown) != r["requests_sha256"]:
        v.add(f"{where}: record {digest}: {listed} at commit {commit[:8]} isn't the list it authorized")
    if not v.origin.is_ancestor(commit):
        v.add(f"{where}: record {digest} was given at commit {commit[:8]}, which isn't on origin/main")


def _verify_named(v: _Verify, where: str, records: Sequence[Mapping], events: Sequence[Mapping] | None) -> None:
    """The records must be exactly those the ledger copy's reservations name, each once."""
    if events is None:
        return
    digests = [record_sha256(dict(r)) for r in records]
    named = {e.get("authorization") for e in events if e.get("event") == "reserve"}
    if len(set(digests)) != len(digests):
        v.add(f"{where} holds a record twice")
    missing, extra = sorted(named - set(digests)), sorted(set(digests) - named)
    if missing:
        v.add(f"{len(missing)} reservation(s) in the ledger copy name an authorization {where} doesn't hold (e.g. "
              f"{str(missing[0])[:12]})")
    if extra:
        v.add(f"{where} holds {len(extra)} record(s) no reservation in the ledger copy names (e.g. {extra[0][:12]})")


def _verify_authorizations(v: _Verify, phase: str, sealed: Mapping, events: Sequence[Mapping] | None) -> None:
    where = f"store/{phase}/{AUTHORIZATIONS_FILE}"
    path = _folder(v.stage, phase) / AUTHORIZATIONS_FILE
    if not path.is_file():
        return
    raw = path.read_bytes()
    meta = sealed["authorizations"]
    if _sha256(raw) != meta["sha256"]:
        v.add(f"{where} doesn't match its SEALED.json (SHA-256)")
    records = _records(v, where, raw)
    if records is None:
        return
    if [record_sha256(r) for r in records] != meta["record_sha256"] or len(records) != meta["records"]:
        v.add(f"{where} doesn't hold the records its SEALED.json names")
    _verify_named(v, where, records, events)


def _verify_rows(v: _Verify, phase: str, sealed: Mapping) -> list[dict] | None:
    name = STORE_FILES[phase]
    where = f"store/{phase}/{name}"
    path = _folder(v.stage, phase) / name
    if not path.is_file():
        return None
    try:
        rows = read_sealed(path, sealed["store"])
    except ValueError as e:  # its SHA-256 or its count isn't what SEALED.json records
        v.add(f"store/{phase}/{e}" if str(e).startswith(name) else f"{where}: {e}")
        return None
    if _sha256(b"".join(canonical(r) + b"\n" for r in rows)) != sealed["store"]["jsonl_sha256"]:
        v.add(f"{where} isn't canonical JSONL")
    ids = [r["custom_id"] for r in rows]
    if ids != sorted(set(ids)):
        v.add(f"{where} doesn't hold each custom_id once, in order")
    odd = [r["custom_id"] for r in rows if set(r) != set(SEALED_RECORD_FIELDS)]
    if odd:
        v.add(f"{where}: {len(odd)} record(s) don't hold exactly the sealed record fields (e.g. {odd[0]})")
    return rows


def _verify_models(v: _Verify, phase: str, sealed: Mapping, rows: Sequence[Mapping]) -> None:
    if _models(rows) != sealed["models"]:
        v.add(f"store/{phase}/{SEALED_FILE}'s models aren't what the sealed responses report")


def _settles(events: Sequence[Mapping] | None) -> dict[tuple[str, str], Mapping] | None:
    if events is None:
        return None
    return {(e["group"], e["custom_id"]): e for e in events
            if e.get("event") == "settle" and e.get("outcome") == "succeeded"}


def _verify_body(v: _Verify, line: PlanLine, body: Mapping | None) -> None:
    """A listed request, sent or not, rebuilt from the code: it must hash to its planned body."""
    if body is None:
        v.add(f"{line.custom_id}: the code doesn't rebuild this request any more")
    elif body_sha256(body) != line.body_sha256:
        v.add(f"{line.custom_id}: the request the code rebuilds isn't the planned one (code or corpus changed)")


def _verify_row(v: _Verify, phase: str, row: Mapping, line: PlanLine, body: Mapping | None,
                settles: Mapping[tuple[str, str], Mapping] | None) -> None:
    """A sealed record against its list line, its request rebuilt from the code, and the ledger copy."""
    cid = row["custom_id"]
    if (row["request_key"], row["condition"], row["body_sha256"]) != \
            (line.request_key, line.condition, line.body_sha256):
        v.add(f"{cid}: the sealed record's request isn't the one {REQUEST_LISTS[phase]} plans")
    if (row["phase"], row["outcome"], row["error"]) != (LEDGER_PHASE[phase], "succeeded", None):
        v.add(f"{cid}: a sealed record that isn't a {phase} response that succeeded")
    _verify_body(v, line, body)
    if settles is None:
        return
    settle = settles.get((row["group"], cid))
    if settle is None:
        v.add(f"{cid}: the ledger copy has no settlement for its attempt ({row['group']})")
    elif dict((row["response"] or {}).get("usage") or {}) != settle["usage"]:
        v.add(f"{cid}: its usage isn't what the ledger copy settled ({row['group']})")


def _verify_duplicates(v: _Verify, phase: str, sealed: Mapping, planned: set[str], state: State) -> None:
    """Each duplicate SEALED.json lists is an attempt the ledger copy holds for a listed request, at its cost."""
    listed = sealed["duplicates"]
    if listed != sorted(listed, key=lambda d: (d["custom_id"], d["group"])):
        v.add(f"store/{phase}/{SEALED_FILE}'s duplicates aren't in custom_id order")
    for d in listed:
        item = state.items.get((d["group"], d["custom_id"]))
        if set(d) != {"custom_id", "group", "cost"} or d["custom_id"] not in planned or item is None or \
                item.phase != LEDGER_PHASE[phase] or money(item.committed) != d["cost"]:
            v.add(f"store/{phase}/{SEALED_FILE} lists a duplicate attempt ({d['custom_id']} in {d['group']}) the "
                  "ledger copy doesn't hold at that cost")


def _verify_generation(v: _Verify, sealed: Mapping, rows: Sequence[Mapping], lines: Sequence[PlanLine], built: Built,
                       events: Sequence[Mapping] | None, state: State | None) -> None:
    where = f"store/generation/{SEALED_FILE}"
    by_id = {line.custom_id: line for line in lines}
    settles = _settles(events)
    for row in rows:
        cid = row["custom_id"]
        line = by_id.get(cid)
        if line is None:
            v.add(f"{cid}: a sealed record that isn't on {REQUEST_LISTS['generation']}")
            continue
        entry = built.get(cid)
        _verify_row(v, "generation", row, line, None if entry is None else entry[1], settles)
        if entry is not None:
            for problem in citation_mismatches(row["response"], entry[2]):
                v.add(f"{cid}: {problem}")
    sealed_ids = {row["custom_id"] for row in rows}
    for line in lines:  # an errored line's request is rebuilt too
        if line.custom_id not in sealed_ids:
            entry = built.get(line.custom_id)
            _verify_body(v, line, None if entry is None else entry[1])
    counts = {"by_condition": dict(sorted(Counter(r["condition"] for r in rows).items())),
              "duplicates": len(sealed["duplicates"])}
    if counts != sealed["counts"]:
        v.add(f"{where}'s counts aren't what the sealed records give")
    if state is None:
        return
    failed = failures_from(state.items)
    answered = {row["custom_id"] for row in rows}
    left = [line.custom_id for line in lines if line.custom_id not in answered]
    errored = sorted(cid for cid in left if failed.get(cid, 0) > RESUBMITS)
    neither = [cid for cid in left if failed.get(cid, 0) <= RESUBMITS]
    if neither:
        v.add(f"{len(neither)} line(s) of {REQUEST_LISTS['generation']} are neither sealed nor failed twice in the "
              f"ledger copy (e.g. {neither[0]})")
    if sealed["errored"] != errored:
        v.add(f"{where}'s errored list isn't the lines the ledger copy shows failed twice")
    _verify_duplicates(v, "generation", sealed, set(by_id), state)


def _judging_mismatches(row: Mapping, jl: JudgeLine, source: Source) -> list[str]:
    if jl.judge == "timing":
        return citation_mismatches(row["response"], source(jl))
    if jl.judge in ("F", "C"):
        return quote_mismatches(row["response"], jl.judge, source(jl))
    return [f"a judge list line for judge {jl.judge!r}"]


def _verify_judging(v: _Verify, sealed: Mapping, rows: Sequence[Mapping], jls: Sequence[JudgeLine],
                    world: JudgingWorld, events: Sequence[Mapping] | None, state: State | None) -> None:
    where = f"store/judging/{SEALED_FILE}"
    by_jl = {jl.line.custom_id: jl for jl in jls}
    settles = _settles(events)
    listed = []
    for row in rows:
        cid = row["custom_id"]
        jl = by_jl.get(cid)
        if jl is None:
            v.add(f"{cid}: a sealed record that isn't on {REQUEST_LISTS['judging']}")
            continue
        listed.append(row)
        _verify_row(v, "judging", row, jl.line, world.bodies.get(cid), settles)
        for problem in v.step(cid, lambda: _judging_mismatches(row, jl, world.source)) or ():
            v.add(f"{cid}: {problem}")
    sealed_ids = {row["custom_id"] for row in listed}
    for jl in jls:  # every judge request is rebuilt, sent or not (PLAN.md, "Reproducibility")
        if jl.line.custom_id not in sealed_ids:
            _verify_body(v, jl.line, world.bodies.get(jl.line.custom_id))
    judged = [by_jl[r["custom_id"]] for r in listed]
    counts = {"by_item": dict(sorted(Counter(jl.item for jl in judged).items())),
              "by_judge": dict(sorted(Counter(jl.judge for jl in judged).items())),
              "duplicates": len(sealed["duplicates"])}
    if counts != sealed["counts"]:
        v.add(f"{where}'s counts aren't what the sealed records give")
    if state is None:
        return
    _verify_duplicates(v, "judging", sealed, set(by_jl), state)
    failures = failures_from(state.items)
    timing = timing_left(jls, sealed_ids, failures)
    if timing:
        v.add(f"{len(timing)} timing request(s) of {REQUEST_LISTS['judging']} are neither sealed nor failed twice in "
              f"the ledger copy (e.g. {timing[0]})")

    def budget() -> None:
        store = sealed_judge_store(listed, by_jl, world.source)
        refused = _judgment_keys(world.budget_refused(store, failures), jls)
        if refused != sealed["budget_refused"]:
            v.add(f"{where}'s budget_refused list isn't what the sealed store and the ledger copy give")
            return
        headroom = cap_headroom(state, LEDGER_PHASE["judging"])
        fits = still_fitting(refused, jls, store, failures, world.validator, headroom)
        if fits:
            v.add(f"{where}'s budget_refused list holds {len(fits)} judgment(s) whose next request fit what the "
                  f"judging cap left when it was sealed (e.g. {fits[0]}): only one the cap refuses is budget-refused")

    v.step(f"{where}'s budget_refused list", budget)


def _verify_growth(v: _Verify) -> None:
    """The ledger only grows: the copy sealed at freeze point 3 begins the one sealed at freeze point 5."""
    generation, judging = (_folder(v.stage, p) / LEDGER_FILE for p in PHASES)
    if generation.is_file() and judging.is_file() and not judging.read_bytes().startswith(generation.read_bytes()):
        v.add("store/judging/ledger.jsonl doesn't begin with store/generation/ledger.jsonl: a ledger only grows")


def _verify_results(v: _Verify) -> None:
    """results/ledger.jsonl, once `store copy-ledger` wrote it: freeze point 5's copy begins it, it is allowlisted
    and folds, and results/authorizations.json beside it holds exactly the records its reservations name."""
    folder = v.stage / RESULTS
    path = folder / LEDGER_FILE
    if not path.is_file():
        return
    where = f"{RESULTS}/{LEDGER_FILE}"
    raw = path.read_bytes()
    sealed = _folder(v.stage, "judging") / LEDGER_FILE
    if sealed.is_file() and not raw.startswith(sealed.read_bytes()):
        v.add(f"{where} doesn't begin with store/judging/ledger.jsonl (freeze point 5's copy): copy it again (store "
              "copy-ledger)")
    events = _events(raw, where, v)
    _allowlisted(v, where, events)
    authorizations = folder / AUTHORIZATIONS_FILE
    if not authorizations.is_file():
        v.add(f"{RESULTS}/{AUTHORIZATIONS_FILE} doesn't exist beside {where}: copy them again (store copy-ledger)")
        return
    records = _records(v, f"{RESULTS}/{AUTHORIZATIONS_FILE}", authorizations.read_bytes())
    if records is not None:
        _verify_named(v, f"{RESULTS}/{AUTHORIZATIONS_FILE}", records, events)


# ---------------------------------------------------------------------------------------------------- the results


def _running(state: State) -> list:
    return [i for (g, c), i in state.items.items()
            if i.status in ("reserved", "sent") or (i.status == "unknown" and (g, c) not in state.cleared)]


def copy_ledger(stage: Path = STAGE, out: Path | None = None, api: Path | None = None, *,
                origin: Origin | None = None) -> dict:
    """Copy the ledger as it stands, with the authorization records its reservations name, beside the results
    (freeze point 6; PLAN.md, "The ledger"): <out>/ledger.jsonl and <out>/authorizations.json (out: results/),
    under the sealed copies' rules (copy_events, named_authorizations). Returns what it wrote. Reads no key.

    It needs freeze point 5 on origin/main, and the copy sealed there must begin the new one. Nothing may still be
    reserved, sent or unknown in any phase, and no flag may wait for the developer: the copy is the ledger's last
    word. A copy already on origin/main is never replaced by other bytes.
    """
    origin = origin or Origin(stage)
    api = api or cli4.api_dir()
    out = out if out is not None else stage / RESULTS
    try:
        rel = out.resolve().relative_to(stage.resolve()).as_posix()
    except ValueError:
        raise SealError(f"{out} isn't in the stage folder: the copy is committed with the results (--out "
                        f"{RESULTS})") from None
    if rel == "store" or rel.startswith("store/"):
        raise SealError(f"{rel}/ holds the sealed stores, which never change: copy the ledger beside the results "
                        f"(--out {RESULTS})")
    origin.require(5, "copying the ledger with the results")
    sealed_copy = _committed(stage, "judging", "ledger")
    with _open_ledger(api) as ledger:
        state = ledger.state
        running = _running(state)
        if running:
            i = running[0]
            raise SealError(f"{len(running)} request(s) are still reserved, sent or unknown (e.g. {i.custom_id} in "
                            f"{i.group}, {i.status}): settle them first (`batch status` lists them)")
        flagged = state.unacknowledged()
        if flagged:
            i = flagged[0]
            raise SealError(f"{len(flagged)} settlement(s) carry flags nobody has accepted (e.g. {i.custom_id} in "
                            f"{i.group}): read them with `budget status` and run `budget acknowledge` yourself first")
        events = copy_events(ledger.events())
        path = api / "authorization.json"
        records = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        authorizations = named_authorizations(records, events)
        ledger_raw, authorizations_raw = ledger_bytes(events), pretty(authorizations)
        if not ledger_raw.startswith(sealed_copy):
            raise SealError("the ledger doesn't begin with the copy sealed at freeze point 5 (store/judging/"
                            "ledger.jsonl): a ledger only grows, so find out what rewrote it before copying")
        for name, data in ((LEDGER_FILE, ledger_raw), (AUTHORIZATIONS_FILE, authorizations_raw)):
            pushed = origin.sha256(f"{rel}/{name}")
            if pushed is not None and pushed != _sha256(data):
                raise SealError(f"{rel}/{name} is on origin/main with other content: a change now is a deviation, "
                                "logged in the README first")
        out.mkdir(parents=True, exist_ok=True)
        _replace(out / LEDGER_FILE, ledger_raw)
        _replace(out / AUTHORIZATIONS_FILE, authorizations_raw)
    return {"ledger": {"file": f"{rel}/{LEDGER_FILE}", "events": len(events), "sha256": _sha256(ledger_raw),
                       "sealed_events": sealed_copy.count(b"\n")},
            "authorizations": {"file": f"{rel}/{AUTHORIZATIONS_FILE}", "records": len(authorizations),
                               "sha256": _sha256(authorizations_raw)}}


def _file_sha256(path: Path) -> str:
    return _sha256(path.read_bytes())


def _shas(stage: Path, pattern: str) -> dict[str, str]:
    """The SHA-256 of each file a pattern (relative to the stage folder, one glob in its last part) matches."""
    base, _, glob = pattern.rpartition("/")
    return {f"{base}/{p.name}": _file_sha256(p) for p in sorted((stage / base).glob(glob)) if p.is_file()}


def manifest_inputs(stage: Path = STAGE, *, corpus_fingerprint: str | None = None) -> dict:
    """What every results manifest records about its inputs (PLAN.md, "Reproducibility"): the SHA-256s of PLAN.md,
    the prompts (the stage's, and the golden worksheets' v3 prompts), the schemas, pricing.json,
    requirements-lock.txt, both SEALED.json files and freeze point 2's files; the corpus fingerprint; the SDK and
    API versions; and the models the sealed responses report, by phase. Nothing in it changes from run to run: no
    time, run id, commit or code hash. Run verify_store first; this only reads the working tree.
    """
    sealed = {phase: read_sealed_json(stage, phase) for phase in PHASES}
    fp2 = fp2_hashes(stage, offline=True)
    fingerprint = corpus_fingerprint or pinned_fingerprint()
    for phase, s in sealed.items():
        if s["freeze_point_2"] != fp2:
            raise StoreMismatch(f"freeze point 2's files aren't the ones store/{phase}/SEALED.json records: run "
                                "`store verify`")
        if s["corpus_fingerprint"] != fingerprint:
            raise StoreMismatch(f"store/{phase}/SEALED.json was sealed against another corpus than corpus.lock.json "
                                "pins")
    try:
        sdk = importlib.metadata.version("anthropic")
    except importlib.metadata.PackageNotFoundError:
        raise ValueError("the anthropic SDK isn't installed: install requirements-lock.txt") from None
    return {
        "plan_sha256": _file_sha256(stage / "PLAN.md"),
        "prompts": _shas(stage, "prompts/*.md"),
        "schemas": _shas(stage, "prompts/*.schema.json"),
        "golden_prompts": _shas(stage, "../golden/prompts/v3-*.md"),
        "pricing_sha256": _file_sha256(stage / "pricing.json"),
        "requirements_lock_sha256": _file_sha256(stage / "requirements-lock.txt"),
        "sealed": {f"store/{p}/{SEALED_FILE}": _file_sha256(_folder(stage, p) / SEALED_FILE) for p in PHASES},
        "freeze_point_2": fp2,
        "corpus_fingerprint": fingerprint,
        "sdk": {"anthropic": sdk},
        "api_version": API_VERSION,
        "models": {phase: s["models"] for phase, s in sealed.items()},
    }
