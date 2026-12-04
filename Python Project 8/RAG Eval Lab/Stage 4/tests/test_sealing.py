"""Sealing the generation and judging stores (PLAN.md, "Freeze points" and "Reproducibility"), on toy data.

Every message shape must unseal to what the code read live, nothing a sealed
file holds may be documentation text, every refusal must leave nothing
written, and sealing the same store again must give the same bytes.
"""

from __future__ import annotations

import copy
import gzip
import json
import shutil
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from raglab import cli4, cli4_store, freeze, runner, sealing
from raglab.authorize import record_sha256
from raglab.freeze import FreezeError
from raglab.judge import InvalidVerdict, check_correctness, check_support, excerpts, read_output
from raglab.judgeplan import graded_questions, stored_answers
from raglab.ledger import Caps, fold, money
from raglab.llm import ApiError, fake_message
from raglab.plan4 import as_request, line_for, write_plan
from raglab.sealing import (
    SealError, SealedStore, StoreMismatch, answer_view, check_generation_contract, check_judge_contract, copy_events,
    judged, named_authorizations, seal_generation_message, seal_judge_message, unseal_generation_message,
    unseal_judge_message,
)
from raglab.store import Store, canonical
from raglab.units import parse_reply
from raglab.verdicts import failures_from, groups, resolve
from tests import sealed_toy as toy_data
from tests.sealed_toy import (
    ARMS, C_BASE, C_HHR, CORPUS_PHRASES, F_BASE, F_BASE_INVALID, F_HHR, F_PLANTED, FINGERPRINT, JUDGE_TOKENS, KEYS,
    PLANTED, QUESTIONS, REPORT, abstention, authorization, cite, corpus, empty, f_unit, file_sha256, judge_reply,
    open_ledger, planned, recounted, refusal, reply, rewrite_judge_list, rich_reply, run2_line, send, stored,
    toy_generation, toy_judging, truncated, unsent_line, window, with_timing, write_authorizations,
)
from tests.test_authorize import git


@pytest.fixture
def docs():
    by_id, index = corpus()
    return window(by_id, index)


def no_corpus_text(obj: object) -> None:
    text = canonical(obj).decode("utf-8")
    for phrase in CORPUS_PHRASES:
        assert phrase not in text, phrase


# ---------------------------------------------------------------------------------------------------- answers


def _generation_shapes(docs) -> dict[str, dict]:
    base = reply(docs, "t01", ARMS[0])
    no_cites = copy.deepcopy(base)
    no_cites["content"][1]["citations"] = None
    loose = fake_message(content=[{"type": "text", "text": "A claim.", "citations": [
        {"type": "content_block_location", "cited_text": "x", "document_index": 0, "start_block_index": None,
         "end_block_index": None},
        {"type": "content_block_location", "cited_text": "x", "document_index": 0, "start_block_index": 0},
        {"type": "content_block_location", "document_index": 0, "start_block_index": 0, "end_block_index": 1},
        {"type": "content_block_location", "cited_text": None, "document_index": 0, "start_block_index": 0,
         "end_block_index": 1},
        cite(docs, 7, 0, 1, "a document the window doesn't have")]}])
    return {"answer": base, "baseline": reply(docs, "t01", ARMS[1]), "rich": rich_reply(docs), "refusal": refusal(),
            "truncated": truncated(), "empty": empty(), "abstention": abstention(), "citations null": no_cites,
            "broken citations": loose,
            "text null": fake_message(content=[{"type": "text", "text": None}]),
            "no content": {k: v for k, v in fake_message().items() if k != "content"}}


SHAPES = ("answer", "baseline", "rich", "refusal", "truncated", "empty", "abstention", "citations null",
          "broken citations", "text null", "no content")


@pytest.mark.parametrize("shape", SHAPES)
def test_every_answer_shape_unseals_to_the_answer_parse_reply_read(shape: str, docs) -> None:
    message = _generation_shapes(docs)[shape]
    sealed = seal_generation_message(message, docs)
    check_generation_contract(message, sealed, docs)
    live, unsealed = parse_reply(message, docs), parse_reply(unseal_generation_message(sealed, docs), docs)
    assert answer_view(unsealed) == answer_view(live)
    assert (unsealed.status, unsealed.citations_total, unsealed.citations_failed, unsealed.failures) == \
        (live.status, live.citations_total, live.citations_failed, live.failures)
    assert canonical(seal_generation_message(copy.deepcopy(message), docs)) == canonical(sealed)  # deterministic
    no_corpus_text(sealed)


def test_a_citation_keeps_its_blocks_the_hash_of_its_text_and_whether_it_held(docs) -> None:
    sealed = seal_generation_message(rich_reply(docs), docs)
    thinking, redacted, *texts = sealed["content"]
    assert set(thinking) == {"type", "thinking_sha256", "thinking_len", "signature_sha256"}
    assert set(redacted) == {"type", "data_sha256"}
    cites = [t["citations"][0] for t in texts]
    # Blocks joined as the API joins them, joined with other whitespace, other text, blocks past the end.
    assert [c["intact"] for c in cites] == [True, True, False, False]
    assert set(cites[0]) == {"type", "document_index", "start_block_index", "end_block_index",
                             "cited_squash_sha256", "cited_squash_len", "intact"}
    assert (cites[0]["start_block_index"], cites[0]["end_block_index"]) == (0, 2)
    unsealed = unseal_generation_message(sealed, docs)
    assert unsealed["content"][0] == {"type": "thinking", "thinking": "", "signature": ""}
    assert unsealed["content"][1] == {"type": "redacted_thinking", "data": ""}
    rebuilt = unsealed["content"][2]["citations"][0]
    assert rebuilt["cited_text"] == "".join(b.text for b in docs[0].blocks[0:2])
    assert rebuilt["document_title"] == docs[0].title
    assert unsealed["content"][4]["citations"][0]["cited_text"] == ""  # a failed citation fails again
    answer = parse_reply(unsealed, docs)
    assert (answer.citations_total, answer.citations_failed) == (4, 2)


def test_unsealing_refuses_a_corpus_that_drifted(docs) -> None:
    sealed = seal_generation_message(reply(docs, "t01", ARMS[0]), docs)
    block = replace(docs[0].blocks[0], text="Turn the key three times.")
    drifted = [replace(docs[0], blocks=(block, *docs[0].blocks[1:])), *docs[1:]]
    with pytest.raises(ValueError, match="corpus or the rebuild changed"):
        unseal_generation_message(sealed, drifted)


def test_the_request_id_header_and_unlisted_top_level_fields_are_dropped(docs) -> None:
    message = {**reply(docs, "t01", ARMS[0]), "_request_id": "req_toy", "container": None}
    sealed = seal_generation_message(message, docs)
    assert set(sealed) == set(sealing.MESSAGE_FIELDS)


@pytest.mark.parametrize("change, match", [
    (lambda m: m["content"].append({"type": "tool_use", "id": "t", "name": "n", "input": {}}), "tool_use"),
    (lambda m: m["content"][1].update(annotations=[]), "annotations"),
    (lambda m: m["content"][1]["citations"][0].update(source="x"), "source"),
    (lambda m: m["content"][1]["citations"][0].update(type="char_location"), "char_location"),
    (lambda m: m["content"][1]["citations"][0].update(file_id="file_toy"), "uploaded file"),
    (lambda m: m["content"][1]["citations"][0].update(document_index="0"), "whole number"),
    (lambda m: m["content"][1]["citations"][0].update(start_block_index=True), "whole number"),
    (lambda m: m["content"][1].update(citations={}), "aren't a list"),
    (lambda m: m["content"][1].update(text=3), "isn't text"),
    (lambda m: m["content"].insert(0, {"type": "thinking", "thinking": "", "signature": "", "extra": 1}), "extra"),
    (lambda m: m["usage"].update(new_counter=3), "new_counter"),
    (lambda m: m.update(stop_details={"type": "refusal", "category": None, "explanation": None, "note": "x"}), "note"),
    (lambda m: m.update(content="text"), "list of blocks"),
    (lambda m: m.update(usage=[1]), "usage isn't a JSON object"),
])
def test_anything_the_allowlists_dont_name_is_refused(change, match: str, docs) -> None:
    message = copy.deepcopy(reply(docs, "t01", ARMS[0]))
    change(message)
    with pytest.raises(SealError, match=match):
        seal_generation_message(message, docs)


def test_a_response_that_isnt_a_json_object_is_refused(docs) -> None:
    with pytest.raises(SealError, match="isn't a JSON object"):
        seal_generation_message(["a list"], docs)


def test_a_sealed_answer_that_parses_differently_is_refused(docs) -> None:
    message = reply(docs, "t01", ARMS[0])
    sealed = seal_generation_message(message, docs)
    sealed["content"][1]["citations"][0]["intact"] = False
    sealed["content"][1]["citations"][0].pop("document_index")
    with pytest.raises(SealError, match="doesn't parse as the stored one"):
        check_generation_contract(message, sealed, docs)


# ---------------------------------------------------------------------------------------------------- judge outputs


@pytest.fixture
def judged_answers(docs):
    """hhr's and the baseline's answers to t01, and C's key and reference for t01 (joined as C reads it)."""
    by_id, index = corpus()
    hhr, base = (parse_reply(reply(docs, "t01", arm), docs) for arm in ARMS)
    g = graded_questions(list(QUESTIONS), KEYS, by_id, index)["t01"]
    return {"hhr": hhr, "base": base, "graded": g, "reference": "\n\n".join(r.text for r in g.reference)}


def _f(world, docs, name: str, planted: str | None = None):
    answer = world[name]
    ex = excerpts(answer, docs, PLANTED.get(planted))
    return ex, (lambda out: check_support(out, answer, docs, PLANTED.get(planted)))


def _c(world):
    g = world["graded"]
    return world["reference"], (lambda out: check_correctness(out, g.key, g.reference))


F_SHAPES = {
    "held, other whitespace, over 300 characters": ("hhr", None, judge_reply(F_HHR, thinking=True)),
    "planted": ("hhr", "swap", judge_reply(F_PLANTED)),
    "unknown excerpt": ("base", None, judge_reply(F_BASE_INVALID)),
    "failed and held": ("base", None, judge_reply(F_BASE)),
    "another unit's excerpt": ("hhr", None, judge_reply({"units": [
        *F_HHR["units"][:1], f_unit("U2", "supported", ("U4.E1", "key: twice")), *F_HHR["units"][2:]]})),
    "empty and blank quotes": ("hhr", None, judge_reply({"units": [
        F_HHR["units"][0], f_unit("U2", "supported", ("U2.E1", ""), ("U2.E1", "   \n ")), *F_HHR["units"][2:]]})),
    "unsupported, quoting what isn't there": ("base", None, judge_reply({"units": [
        f_unit("U1", "supported", ("U1.E1", "Pour lamp oil through the side cap")),
        f_unit("U2", "unsupported", ("U2.E1", "in the attic"))]})),
    "failed, over 300 characters": ("base", None, judge_reply({"units": [
        f_unit("U1", "supported", ("U1.E1", "Pour lamp oil through the side cap. " * 10)),
        f_unit("U2", "unsupported", ("U2.E1", "in the attic"))]})),
    "a missing field": ("base", None, judge_reply({"units": [{"id": "U1"}, {"id": "U2"}]})),
    "not JSON": ("hhr", None, judge_reply("The answer is well supported.")),
    "a JSON list": ("hhr", None, judge_reply([1, 2])),
    "truncated": ("hhr", None, judge_reply('{"units": [{"id": "U1"', "max_tokens")),
    "refused": ("hhr", None, judge_reply("", "refusal")),
    "no text": ("hhr", None, fake_message(content=[], model="claude-opus-5-5")),
    "two text blocks": ("hhr", None, fake_message(model="claude-opus-5-5", content=[
        {"type": "text", "text": json.dumps(F_HHR)[:40]}, {"type": "text", "text": json.dumps(F_HHR)[40:]}])),
}


@pytest.mark.parametrize("shape", list(F_SHAPES))
def test_every_f_output_shape_gives_its_verdict_again(shape: str, judged_answers, docs) -> None:
    name, planted, message = F_SHAPES[shape]
    source, validate = _f(judged_answers, docs, name, planted)
    sealed = seal_judge_message(message, "F", source)
    check_judge_contract(message, sealed, "F", source, validate)
    assert judged(unseal_judge_message(sealed, "F", source), validate) == judged(message, validate)
    assert canonical(seal_judge_message(copy.deepcopy(message), "F", source)) == canonical(sealed)
    no_corpus_text(sealed)


C_SHAPES = {
    "a contradiction that holds": judge_reply(C_HHR),
    "a contradiction that doesn't": judge_reply(C_BASE),
    "none": judge_reply(toy_data.c_output("yes", None)),
    "a bad enum": judge_reply({**C_HHR, "abstention": "maybe"}),
    "refused": judge_reply("", "refusal"),
}


@pytest.mark.parametrize("shape", list(C_SHAPES))
def test_every_c_output_shape_gives_its_verdict_again(shape: str, judged_answers) -> None:
    message = C_SHAPES[shape]
    source, validate = _c(judged_answers)
    sealed = seal_judge_message(message, "C", source)
    check_judge_contract(message, sealed, "C", source, validate)
    assert judged(unseal_judge_message(sealed, "C", source), validate) == judged(message, validate)
    no_corpus_text(sealed)


def test_quotes_are_sealed_against_what_they_quote(judged_answers, docs) -> None:
    sealed = seal_judge_message(judge_reply(F_BASE), "F", _f(judged_answers, docs, "base")[0])
    output = sealed["content"][0]["output"]["json"]
    failed, held = output["units"][0]["quotes"][0]["quote"], output["units"][1]["quotes"][0]["quote"]
    assert failed == {"held": False, "len": 22, "sha256": failed["sha256"], "raw_len": 22}
    assert held["held"] and set(held) == {"held", "at", "len", "sha256", "raw_len"}
    long = seal_judge_message(judge_reply(F_HHR), "F", _f(judged_answers, docs, "hhr")[0])
    quote = long["content"][0]["output"]["json"]["units"][3]["quotes"][0]["quote"]
    assert quote["held"] and quote["len"] == len("key: twice wick: raised") and quote["raw_len"] == 322
    verdict = judged(unseal_judge_message(long, "F", _f(judged_answers, docs, "hhr")[0]),
                     _f(judged_answers, docs, "hhr")[1])[1]
    assert verdict.warnings == ("U4: a quote of 322 characters",)
    c = seal_judge_message(judge_reply(C_HHR), "C", judged_answers["reference"])
    assert c["content"][0]["output"]["json"]["contradiction"]["reference_quote"]["held"]
    unsealed = read_output(unseal_judge_message(c, "C", judged_answers["reference"]))
    assert unsealed["contradiction"]["reference_quote"] == "The glass chimney must sit flat, or the flame smokes."


def test_output_that_isnt_a_json_object_is_kept_as_its_length_and_hash(judged_answers, docs) -> None:
    source = _f(judged_answers, docs, "hhr")[0]
    sealed = seal_judge_message(judge_reply("The answer is well supported."), "F", source)
    assert sealed["content"] == [{"type": "text", "output": {"unparsed": {
        "len": 29, "sha256": sealing.sha("The answer is well supported.")}}}]
    with pytest.raises(InvalidVerdict, match="isn't JSON"):
        read_output(unseal_judge_message(sealed, "F", source))
    listed = seal_judge_message(judge_reply(["a list", "of text"]), "F", source)
    assert listed["content"][0]["output"]["unparsed"]["json"] == "list"
    assert read_output(unseal_judge_message(listed, "F", source)) == []


def test_a_wrong_source_is_caught_before_anything_is_written(judged_answers, docs) -> None:
    source, validate = _f(judged_answers, docs, "hhr")
    message = judge_reply(F_HHR)
    sealed = seal_judge_message(message, "F", {})  # every quote sealed as failed
    with pytest.raises(SealError, match="doesn't give the verdict"):
        check_judge_contract(message, sealed, "F", source, validate)


@pytest.mark.parametrize("message, match", [
    (fake_message(content=[{"type": "text", "text": "{}", "citations": [{"type": "content_block_location"}]}]),
     "citations"),
    (judge_reply('{"units": [{"id": "U1", "claim": NaN}]}'), "NaN"),
    (fake_message(content=[{"type": "tool_use", "id": "t", "name": "n", "input": {}}]), "tool_use"),
    (judge_reply({"units": [f_unit("U1", "supported", ("U1.E1", 7))]}), "isn't text"),
    (judge_reply({"units": [], "verdict": "supported"}), "verdict"),
    (judge_reply({"units": [{"id": "U1", "quotes": ["a bare quote"]}]}), "isn't a JSON object"),
    (judge_reply({"units": [{"id": "U1", "reason": {"text": "nested"}}]}), "single value"),
    (judge_reply({"units": {"U1": {}}}), "isn't a list"),
])
def test_judge_outputs_the_format_doesnt_list_are_refused(message, match: str, judged_answers, docs) -> None:
    with pytest.raises(SealError, match=match):
        seal_judge_message(message, "F", _f(judged_answers, docs, "base")[0])


def test_judged_compares_a_crash_by_its_type_and_message() -> None:
    def boom(out):
        raise KeyError("claim")

    assert judged(judge_reply({"units": []}), boom) == ("raised", "KeyError", "'claim'")
    assert judged(judge_reply("x", "refusal"), boom) == ("refused",)
    assert judged(judge_reply("x", "max_tokens"), boom) == ("truncated",)
    assert judged(judge_reply("not json"), boom)[0] == "invalid"


# ---------------------------------------------------------------------------------------------------- the ledger


def _events() -> list[dict]:
    """A standard call as ledger.py records it: reserved, sent (its request id kept live), settled."""
    return [{"event": "reserve", "group": "pilot-00001", "phase": "pilot", "mode": "standard", "at": "t",
             "authorization": "a" * 64, "items": [{"custom_id": "c1", "model": "claude-haiku-5-5", "bound": "0.01",
                                                   "input_tokens": 10, "max_tokens": 10}]},
            {"event": "sent", "group": "pilot-00001", "at": "t", "request_id": "req_toy"},
            {"event": "settle", "group": "pilot-00001", "custom_id": "c1", "outcome": "succeeded",
             "model": "claude-haiku-5-5", "usage": {"input_tokens": 1, "output_tokens": 1}, "cost": "0.0001",
             "flags": [], "at": "t"}]


def test_the_ledger_copy_drops_request_ids_and_still_folds() -> None:
    copied = copy_events(_events())
    assert copied[1] == {"event": "sent", "group": "pilot-00001", "at": "t"}
    assert fold(copied).items[("pilot-00001", "c1")].status == "settled"


def test_a_request_id_inside_a_reason_is_dropped_too() -> None:
    # The runner writes an API error's text as the reason of an attempt it marks unknown, or of a batch it releases.
    events = _events()[:2] + [{"event": "unknown", "group": "pilot-00001", "custom_id": "c1",
                               "reason": str(ApiError("server", 500, None, "req_toy_kept", "toy")), "at": "t"}]
    copied = copy_events(events)
    assert b"req_toy_kept" not in canonical(copied) and copy_events(copied) == copied
    assert copied[2]["reason"] == "server (HTTP 500) [req_(dropped)]: toy"
    assert fold(copied).items[("pilot-00001", "c1")].status == "unknown"
    released = {"event": "release", "group": "pilot-00001", "reason": "batch create refused: client (HTTP 400) "
                "[req_toy_other]: toy (request req_toy_other)", "at": "t"}
    assert b"req_toy_other" not in canonical(copy_events([*_events()[:1], released]))


@pytest.mark.parametrize("change, match", [
    (lambda e: e.append({"event": "refund", "group": "pilot-00001", "at": "t"}), "refund"),
    (lambda e: e[2].update(note="x"), "never writes"),
    (lambda e: e[0]["items"][0].update(title="x"), "items"),
    (lambda e: e[2]["usage"].update(new_counter=1), "usage"),
    (lambda e: e.insert(0, e.pop(1)), "doesn't fold"),
    (lambda e: e.append("an event"), "isn't a JSON object"),
    (lambda e: e[2].update(cost="abc"), "a cost or a bound that isn't a number"),
    (lambda e: e[0]["items"][0].update(bound="x"), "a cost or a bound that isn't a number"),
])
def test_a_ledger_event_todays_ledger_never_writes_is_refused(change, match: str) -> None:
    events = _events()
    change(events)
    with pytest.raises(SealError, match=match):
        copy_events(events)


def test_only_the_authorizations_the_reservations_name_are_copied_in_file_order() -> None:
    records = [authorization("pilot", 1), authorization("generation", 2), authorization("generation", 3)]
    events = [{"event": "reserve", "authorization": record_sha256(r)} for r in (records[2], records[0], records[2])]
    assert named_authorizations(records, events) == [records[0], records[2]]
    with pytest.raises(SealError, match="restore the record file") as refused:
        named_authorizations(records[:2], events)
    assert records[2]["hmac"] not in str(refused.value)
    odd = {**records[0], "note": "x"}
    with pytest.raises(SealError, match="fields"):
        named_authorizations([odd], [{"event": "reserve", "authorization": record_sha256(odd)}])


# ------------------------------------------------------------------------------------------------- the generation store


@pytest.fixture
def toy(tmp_path: Path):
    return toy_generation(tmp_path, cli4.api_dir())


def seal(toy, phase: str = "generation", **changes) -> dict:
    kwargs = {"origin": toy.origin, "built": toy.built, "judging": toy.world, "corpus_fingerprint": FINGERPRINT}
    return sealing.seal_store(phase, toy.stage, toy.api, **(kwargs | changes))


def folder(toy, phase: str = "generation") -> Path:
    return toy.stage / "store" / phase


def snapshot(path: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(path.iterdir())} if path.exists() else {}


def live_events(toy) -> list[dict]:
    return [json.loads(line) for line in (toy.api / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]


def sealed_bytes(path: Path) -> bytes:
    """Every sealed file's bytes, the store decompressed: what a search for documentation text must search."""
    return b"".join(gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes() for p in path.iterdir())


def test_the_generation_store_seals_its_answers_the_ledger_and_the_authorizations_it_names(toy, monkeypatch) -> None:
    def forbid(*args, **kwargs):
        raise AssertionError("sealing never calls freeze.forbid")

    monkeypatch.setattr(freeze, "forbid", forbid)
    sealed = seal(toy)
    out = folder(toy)
    assert sorted(snapshot(out)) == ["SEALED.json", "authorizations.json", "generation.jsonl.gz", "ledger.jsonl"]
    assert (out / "SEALED.json").read_bytes() == sealing.pretty(sealed)
    late, errored = toy.ids["t03-hhr-s1"], toy.ids["t03-hhr-s0"]
    copied = fold(sealing.ledger_copy(toy.stage))
    lost = next(g for (g, c), i in copied.items.items() if c == late and i.status == "unknown")
    assert sealed["store"]["records"] == 8 and sealed["errored"] == [errored]
    assert sealed["counts"] == {"by_condition": {ARMS[1]: 3, ARMS[0]: 5}, "duplicates": 1}
    assert sealed["duplicates"] == [{"custom_id": late, "group": lost, "cost": money(copied.items[(lost, late)].bound)}]
    assert sealed["models"] == {"claude-haiku-5-5": 8}
    assert sealed["record_fields"] == list(sealing.SEALED_RECORD_FIELDS) and "request_id" not in sealed["record_fields"]
    assert sealed["request_list"] == {"path": "plan/requests.jsonl", "lines": 9,
                                      "sha256": file_sha256(toy.stage / "plan" / "requests.jsonl")}
    assert sealed["plan_sha256"] == file_sha256(toy.stage / "PLAN.md")
    assert sealed["fp1_commit"] == REPORT["fp1_commit"] and sealed["corpus_fingerprint"] == FINGERPRINT
    assert sealed["freeze_point_2"] == {rel: file_sha256(toy.stage / rel) for rel in freeze.FREEZE_POINTS[2]}
    assert sealed["freeze_points"] == {}
    used = [toy.authorizations[0], toy.authorizations[2]]  # the second generation record names no reservation
    assert (out / "authorizations.json").read_bytes() == sealing.pretty(used)
    assert sealed["authorizations"]["record_sha256"] == [record_sha256(r) for r in used]
    assert sealing.authorizations_copy(toy.stage) == used
    events = live_events(toy)
    assert sealed["ledger"]["events"] == len(events)
    assert sealing.ledger_copy(toy.stage) == [{k: v for k, v in e.items() if k != "request_id"} for e in events]
    everything = sealed_bytes(out)
    assert b"req_toy" not in everything and b"request_id" not in everything
    for secret in (b"toy-signature", b"toy-redacted-data", b"The key comes first", b"Refill it with water"):
        assert secret not in everything
    no_corpus_text(everything.decode("utf-8"))


def test_the_sealed_answers_read_back_as_the_live_ones(toy) -> None:
    seal(toy)
    sealed, rows = sealing.read_store(toy.stage)
    assert all(set(row) == set(sealing.SEALED_RECORD_FIELDS) for row in rows)
    live = stored_answers(Store(toy.api / "store" / "generation.jsonl"), toy.built)
    again = stored_answers(sealing.sealed_records(rows, toy.built), toy.built)
    assert {c: answer_view(s.answer) for c, s in again.items()} == {c: answer_view(s.answer) for c, s in live.items()}
    status = sealing.generation_status(toy.stage)
    assert len(status) == 9 and status.pop(toy.ids["t03-hhr-s0"]) == "error" and set(status.values()) == {"answered"}
    assert failures_from(fold(sealing.ledger_copy(toy.stage)).items) == {toy.ids["t03-hhr-s0"]: 2}


def test_reading_a_sealed_store_refuses_one_that_doesnt_match_its_sealed_json(toy) -> None:
    with pytest.raises(StoreMismatch, match="seal the store first"):
        sealing.read_store(toy.stage)
    seal(toy)
    _, rows = sealing.read_store(toy.stage)
    unbuilt = {cid: v for cid, v in toy.built.items() if cid != rows[0]["custom_id"]}
    with pytest.raises(StoreMismatch, match="doesn't rebuild"):
        sealing.sealed_records(rows, unbuilt)
    records = sealing.sealed_records(rows, toy.built)
    with pytest.raises(StoreMismatch, match="sealed twice"):
        SealedStore([records[0], records[0]])
    (folder(toy) / "ledger.jsonl").write_bytes(b"{}\n")
    with pytest.raises(StoreMismatch, match="ledger.jsonl"):
        sealing.ledger_copy(toy.stage)
    (folder(toy) / "authorizations.json").unlink()
    with pytest.raises(StoreMismatch, match="authorizations.json"):
        sealing.authorizations_copy(toy.stage)
    gz = folder(toy) / "generation.jsonl.gz"
    gz.write_bytes(gzip.compress(b"{}\n"))
    with pytest.raises(StoreMismatch, match="doesn't match SEALED.json"):
        sealing.read_store(toy.stage)


def test_freeze_point_2_is_recorded_from_the_files_origin_main_holds(toy) -> None:
    hashes = sealing.fp2_hashes(toy.stage, origin=toy.origin)
    assert hashes == {rel: file_sha256(toy.stage / rel) for rel in freeze.FREEZE_POINTS[2]}
    (toy.stage / "pilot" / "REPORT.md").write_text("# Edited after the push\n", encoding="utf-8")
    with pytest.raises(FreezeError, match="pilot/REPORT.md"):
        sealing.fp2_hashes(toy.stage, origin=toy.origin)
    assert sealing.fp2_hashes(toy.stage, offline=True, origin=toy.origin)["pilot/REPORT.md"] != \
        hashes["pilot/REPORT.md"]


def test_sealing_again_writes_the_same_bytes(toy) -> None:
    seal(toy)
    first = snapshot(folder(toy))
    seal(toy)  # an identical rerun is fine
    assert snapshot(folder(toy)) == first
    shutil.rmtree(folder(toy))
    seal(toy)
    assert snapshot(folder(toy)) == first


def test_a_seal_stopped_before_sealed_json_is_run_again(toy, monkeypatch) -> None:
    seal(toy)
    clean = snapshot(folder(toy))
    shutil.rmtree(folder(toy))
    real = sealing._replace

    def power_cut(path: Path, data: bytes) -> None:
        if path.name == sealing.SEALED_FILE:
            raise OSError("the power went out")
        real(path, data)

    monkeypatch.setattr(sealing, "_replace", power_cut)
    with pytest.raises(OSError):
        seal(toy)
    monkeypatch.setattr(sealing, "_replace", real)
    assert sorted(snapshot(folder(toy))) == ["authorizations.json", "generation.jsonl.gz", "ledger.jsonl"]
    (folder(toy) / "ledger.jsonl").write_bytes(b"torn")
    (folder(toy) / "SEALED.json.tmp").write_bytes(b"{")
    seal(toy)
    assert snapshot(folder(toy)) == clean


def test_a_seal_from_other_inputs_never_replaces_one_already_written(toy) -> None:
    seal(toy)
    first = snapshot(folder(toy))
    with pytest.raises(SealError, match="already exists with other content"):
        seal(toy, corpus_fingerprint="another-corpus")
    with open_ledger(toy.api) as ledger:  # the ledger grew, so its copy would too
        ledger.accept_for_phase("judging", "us_inference", "toy")
    with pytest.raises(SealError, match="already exists with other content"):
        seal(toy)
    assert snapshot(folder(toy)) == first


def test_a_seal_on_origin_main_is_never_replaced(toy) -> None:
    seal(toy)
    toy.origin.push_point(3)
    shutil.rmtree(folder(toy))
    with pytest.raises(SealError, match="on origin/main with other content"):
        seal(toy, corpus_fingerprint="another-corpus")
    assert not folder(toy).exists()
    seal(toy)  # the bytes on origin/main may be written again


def test_a_stray_file_in_the_store_folder_stops_the_seal(toy) -> None:
    folder(toy).mkdir(parents=True)
    (folder(toy) / "SEALED 2.json").write_bytes(b"{}")
    with pytest.raises(SealError, match="SEALED 2.json"):
        seal(toy)
    assert snapshot(folder(toy)) == {"SEALED 2.json": b"{}"}


def _new_line(toy, question: str = "t03", sample: int = 2):
    """One more planned request, pushed with the request list: never sent unless a test sends it."""
    line, body, docs = toy.built[toy.ids["t03-base-s0"]]
    new = line_for(ARMS[1], question, sample, body)
    toy.built[new.custom_id] = (new, body, docs)
    write_plan(toy.stage / "plan" / "requests.jsonl", [entry[0] for entry in toy.built.values()])
    toy.origin.push("plan/requests.jsonl")
    return new


def _rewrite_store(toy, change) -> None:
    path = toy.api / "store" / "generation.jsonl"
    rows = change([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()])
    path.write_text("".join(canonical(r).decode("utf-8") + "\n" for r in rows), encoding="utf-8")


def _rewrite_report(toy, **changes) -> None:
    report = {**REPORT, **changes}
    (toy.stage / "pilot" / "REPORT.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    toy.origin.push("pilot/REPORT.json")


def _flagged(toy) -> None:
    body = {**toy.built[toy.ids["t01-hhr-s0"]][1], "max_tokens": 1001}  # a pilot request of its own
    message = fake_message()
    message["usage"]["inference_geo"] = "us"
    with open_ledger(toy.api) as ledger:
        send(ledger, Store(toy.api / "store" / "pilot.jsonl"), "pilot", [(line_for(ARMS[0], "p02", 0, body), message)],
             toy.authorizations[0])


def _errored_once(toy) -> None:
    new = _new_line(toy)
    with open_ledger(toy.api) as ledger:
        send(ledger, Store(toy.api / "store" / "generation.jsonl"), "generation", [(new, None)], toy.authorizations[2])


def _still_sent(toy) -> None:
    with open_ledger(toy.api) as ledger:
        group = ledger.reserve("generation", "batch", [planned(toy.line("t03-hhr-s0"))],
                               record_sha256(toy.authorizations[2]))
        ledger.mark_sent(group, batch_id="msgbatch_toy_open")


def _not_planned(toy) -> None:
    body = {**toy.built[toy.ids["t03-base-s0"]][1], "max_tokens": 1001}
    Store(toy.api / "store" / "generation.jsonl").add(stored(line_for(ARMS[1], "t09", 0, body), "generation",
                                                             fake_message(), "generation-00003"))


def _usage(rows):
    rows[0]["response"]["usage"]["output_tokens"] += 1
    return rows


def _tool_use(rows):
    rows[0]["response"]["content"].append({"type": "tool_use", "id": "t", "name": "n", "input": {}})
    return rows


def _row(**changes):
    """A change to the first stored record: its fields, or (`model=None`) its response's model dropped."""
    def change(rows):
        if changes.pop("model", "") is None:
            del rows[0]["response"]["model"]
        rows[0].update(changes)
        return rows
    return change


def _stray_duplicate(toy) -> None:
    store = Store(toy.api / "store" / "generation.jsonl")
    store.add_duplicate(stored(toy.line("t01-hhr-s0"), "generation", fake_message("Another."), "generation-00099"))


def _torn_duplicates(toy) -> None:
    with open(toy.api / "store" / "generation.duplicates.jsonl", "ab") as f:
        f.write(b'{"custom_id": ')


def _rebuilt(toy, name: str) -> None:
    """The code now rebuilds `name`'s request with another body."""
    line, body, docs = toy.built[toy.ids[name]]
    toy.built[line.custom_id] = (line, {**body, "max_tokens": 999}, docs)


def _plan_changed(toy, pushed: bool = False) -> None:
    (toy.stage / "PLAN.md").write_text("# Another toy plan\n", encoding="utf-8")
    if pushed:
        toy.origin.push("PLAN.md")


REFUSALS = {
    "a request never sent": (lambda toy: _new_line(toy), {}, "never sent"),
    "a request that failed once": (_errored_once, {}, "neither answered nor failed twice"),
    "a batch still out": (_still_sent, {}, "still reserved, sent or unknown"),
    "a flag nobody accepted": (_flagged, {}, "flags nobody has accepted"),
    "an authorization missing": (lambda toy: write_authorizations(toy.api, toy.authorizations[:2]), {},
                                 "name an authorization"),
    "a record not on the list": (_not_planned, {}, "isn't on plan/requests.jsonl"),
    "usage the ledger didn't settle": (lambda toy: _rewrite_store(toy, _usage), {}, "stored usage"),
    "a paid answer not stored": (lambda toy: _rewrite_store(toy, lambda rows: rows[1:]), {}, "isn't stored"),
    "a block the format doesn't list": (lambda toy: _rewrite_store(toy, _tool_use), {}, "tool_use"),
    "a record of another phase": (lambda toy: _rewrite_store(toy, _row(phase="pilot")), {}, "isn't a generation"),
    "a record of another request": (lambda toy: _rewrite_store(toy, _row(condition="closed-med")), {},
                                    "isn't the one plan/requests.jsonl plans"),
    "a record no settlement paid for": (lambda toy: _rewrite_store(toy, _row(group="generation-00004")), {},
                                        "no settlement for its attempt"),
    "a response that names no model": (lambda toy: _rewrite_store(toy, _row(model=None)), {}, "names no model"),
    "a duplicate from nowhere": (_stray_duplicate, {}, "never reserved it"),
    "a torn duplicates file": (_torn_duplicates, {}, "torn line"),
    "a request the code doesn't rebuild": (lambda toy: toy.built.pop(toy.ids["t01-hhr-s0"]), {}, "doesn't rebuild"),
    "an errored request the code rebuilds differently": (lambda toy: _rebuilt(toy, "t03-hhr-s0"), {},
                                                         "rebuild to another body than the planned one"),
    "an errored request the code doesn't rebuild": (lambda toy: toy.built.pop(toy.ids["t03-hhr-s0"]), {},
                                                    "the code doesn't rebuild any more"),
    "PLAN.md changed since its push": (_plan_changed, {}, "PLAN.md isn't the file on origin/main"),
    "authorizations given for another PLAN.md": (lambda toy: _plan_changed(toy, pushed=True), {},
                                                 "were given for another PLAN.md"),
    "a pilot that stopped the stage": (lambda toy: _rewrite_report(toy, stop=True), {}, "stopped the stage"),
    "a report naming another prompt": (lambda toy: _rewrite_report(toy, answer_prompt="answer-v1.md"), {},
                                       "answer-v1.md"),
    "a report with another splitter fix": (lambda toy: _rewrite_report(toy, rule7_splitter_fix=None), {},
                                           "rule7_splitter_fix"),
    "a report with no freeze point 1 commit": (lambda toy: _rewrite_report(toy, fp1_commit=None), {},
                                               "no freeze point 1 commit"),
    "freeze point 2 changed since its push": (
        lambda toy: (toy.stage / "../golden/v3.yaml").write_text("questions: [1]\n", encoding="utf-8"), {},
        "freeze point 2"),
}


@pytest.mark.parametrize("case", list(REFUSALS))
def test_every_refusal_leaves_nothing_written(case: str, toy) -> None:
    prepare, changes, match = REFUSALS[case]
    prepare(toy)
    with pytest.raises((SealError, FreezeError), match=match):
        seal(toy, **changes)
    assert not folder(toy).exists()


def test_a_rebuilt_body_that_changed_is_refused(toy) -> None:
    line, body, docs = toy.built[toy.ids["t01-hhr-s0"]]
    built = {**toy.built, line.custom_id: (line, {**body, "max_tokens": 999}, docs)}
    with pytest.raises(SealError, match="rebuilt body differs"):
        seal(toy, built=built)
    assert not folder(toy).exists()


def test_a_sealed_answer_that_breaks_the_contract_stops_the_seal(toy, monkeypatch) -> None:
    real = sealing.seal_generation_message

    def lossy(message, docs):
        sealed = real(message, docs)
        for block in sealed.get("content") or ():
            if block.get("type") == "text" and block.get("text"):
                block["text"] += " Added."
                break
        return sealed

    monkeypatch.setattr(sealing, "seal_generation_message", lossy)
    with pytest.raises(SealError, match="doesn't parse as the stored one"):
        seal(toy)
    assert not folder(toy).exists()


def test_an_accepted_flag_no_longer_stops_the_seal(toy) -> None:
    _flagged(toy)
    with open_ledger(toy.api) as ledger:
        ledger.accept_for_phase("pilot", "us_inference", "toy: accepted")
    assert seal(toy)["ledger"]["events"] == len(live_events(toy))


# ---------------------------------------------------------------------------------------------------- the judging store


@pytest.fixture
def judged_toy(toy):
    seal(toy)
    return toy_judging(toy)


def test_the_judging_store_seals_every_output_and_lists_what_the_budget_refused(judged_toy) -> None:
    toy = judged_toy
    generation = json.loads((folder(toy) / "SEALED.json").read_text(encoding="utf-8"))
    sealed = seal(toy, "judging")
    out = folder(toy, "judging")
    assert sorted(snapshot(out)) == ["SEALED.json", "authorizations.json", "judging.jsonl.gz", "ledger.jsonl"]
    assert sealed["counts"] == {"by_item": {"core": 6, "plants": 2, "timing": 1},
                                "by_judge": {"C": 3, "F": 5, "timing": 1}, "duplicates": 0}
    run2 = toy.ids["t01-hhr-s1"]
    assert sealed["budget_refused"] == [["C", run2, "run2", None, 0], ["F", run2, "run2", None, 0]]
    assert sealed["models"] == {"claude-haiku-5-5": 1, "claude-opus-5-5": 8}
    assert sealed["freeze_points"]["3"]["store/generation/generation.jsonl.gz"] == generation["store"]["jsonl_sha256"]
    assert sealed["freeze_points"]["3"]["store/generation/SEALED.json"] == file_sha256(folder(toy) / "SEALED.json")
    assert sorted(sealed["freeze_points"]["4"]) == sorted(freeze.FREEZE_POINTS[4])
    assert sealed["request_list"]["lines"] == len(toy.judge_lines)
    assert (out / "ledger.jsonl").read_bytes().startswith((folder(toy) / "ledger.jsonl").read_bytes())
    assert (out / "authorizations.json").read_bytes() == sealing.pretty(
        [toy.authorizations[0], toy.authorizations[2], toy.authorizations[3]])
    everything = sealed_bytes(out)
    for secret in (b"req_toy", b"toy-judge-signature", b"toy-timing-signature", b"Never refill a hot lantern"):
        assert secret not in everything
    no_corpus_text(everything.decode("utf-8"))


def test_the_sealed_judging_store_resolves_every_judgment_as_the_live_one(judged_toy) -> None:
    toy = judged_toy
    seal(toy, "judging")
    _, rows = sealing.read_store(toy.stage, "judging")
    by_id = {jl.line.custom_id: jl for jl in toy.judge_lines}
    sealed = sealing.sealed_judge_store(rows, by_id, toy.world.source)
    live = Store(toy.api / "store" / "judging.jsonl")
    failures = failures_from(fold(sealing.ledger_copy(toy.stage, "judging")).items)
    states = []
    for roles in groups([jl for jl in toy.judge_lines if jl.judge in ("F", "C")]).values():
        validate = toy.world.validator(roles["primary"])
        judgment = resolve(roles, sealed, failures, validate)
        assert judgment == resolve(roles, live, failures, validate)
        states.append(judgment.state)
    assert sorted(states) == ["send", "send", "verdict", "verdict", "verdict", "verdict", "verdict"]
    timing = next(jl for jl in toy.judge_lines if jl.judge == "timing")
    record, docs = sealed.get(timing.line.custom_id), toy.world.source(timing)
    assert record.timing == {"first_text_s": 1.25, "total_s": 3.5}
    assert answer_view(parse_reply(record.response, docs)) == \
        answer_view(parse_reply(live.get(timing.line.custom_id).response, docs))


def _bogus_budget(toy):
    return replace(toy.world, budget_refused=lambda store, failures: [("F", "r" + "0" * 59, "run2", None, 0)])


def _timing_budget(toy):
    """A world that gives the timing request as budget-refused: a timing request is no judgment."""
    jl = next(jl for jl in toy.judge_lines if jl.judge == "timing")
    key = (jl.judge, jl.answered, jl.item, jl.planted, jl.line.sample)
    return replace(toy.world, budget_refused=lambda store, failures: [key])


def _judged_budget(toy):
    """A world that gives a judgment with a valid verdict as budget-refused."""
    key = ("F", toy.ids["t01-hhr-s0"], "core", None, 0)
    return replace(toy.world, budget_refused=lambda store, failures: [key])


def _wrong_source(toy):
    return replace(toy.world, source=lambda jl: {} if jl.judge == "F" else toy.world.source(jl))


def _unsent_rebuilt(toy):
    """A world that rebuilds a judge request never sent with another body."""
    cid = unsent_line(toy).custom_id
    return replace(toy.world, bodies={**toy.world.bodies, cid: {**toy.world.bodies[cid], "max_tokens": 1}})


def _unsent_unbuilt(toy):
    """A world that no longer rebuilds a judge request never sent."""
    cid = unsent_line(toy).custom_id
    return replace(toy.world, bodies={c: body for c, body in toy.world.bodies.items() if c != cid})


def _api_errors(toy, line, n: int, mode: str = "batch") -> None:
    """`line` sent n times under the judging authorization, each time an API error."""
    with open_ledger(toy.api) as ledger:
        for _ in range(n):
            send(ledger, Store(toy.api / "store" / "judging.jsonl"), "judging", [(line, None)], toy.authorizations[3],
                 mode=mode)


def _run2_fits(toy, errors: int = 0) -> None:
    """Run 2 counted as the other judge requests are, so the cap would still take it; its F sent `errors` times,
    each an API error (once: it waits for its one resubmission)."""
    recounted(toy, "run2", JUDGE_TOKENS)
    _api_errors(toy, run2_line(toy, "F"), errors)


def _judging_unknown(toy) -> None:
    """A judge request sent and marked unknown, never resent or cleared: it may have been billed, and may come back."""
    line = unsent_line(toy)
    with open_ledger(toy.api) as ledger:
        group = ledger.reserve("judging", "batch", [planned(line)], record_sha256(toy.authorizations[-1]))
        ledger.mark_sent(group, batch_id="msgbatch_toy_lost")
        ledger.mark_unknown(group, line.custom_id, "abandoned: toy")


def _rewritten_generation_ledger(toy) -> None:
    path = folder(toy) / "ledger.jsonl"
    path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[1:]))
    toy.origin.push_point(3)


def _unknown_judge(toy) -> None:
    path = toy.stage / "plan" / "judge-requests.jsonl"
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    timing = next(line for line in lines if line["judge"] == "timing")
    timing["judge"] = "G"
    path.write_text("".join(canonical(line).decode("utf-8") + "\n" for line in lines), encoding="utf-8")
    toy.origin.push_point(4)


TIMING_LEFT = r"timing request\(s\) are neither answered nor failed twice"
# name -> (change the toy, the seal's arguments or a function of the toy giving its world, what the refusal says)
JUDGING_REFUSALS = {
    "a line for a judge the list never has": (_unknown_judge, {}, "for judge 'G'"),
    "no judging world": (lambda toy: None, {"judging": None}, "golden judging world"),
    "a budget-refused key off the list": (lambda toy: None, _bogus_budget, "isn't a judgment of the judge list"),
    "a timing request given as budget-refused": (lambda toy: None, _timing_budget,
                                                 "isn't a judgment of the judge list"),
    "a judgment with a verdict given as budget-refused": (lambda toy: None, _judged_budget,
                                                          "only a judgment still to send"),
    "the wrong source": (lambda toy: None, _wrong_source, "doesn't give the verdict"),
    "a rewritten generation ledger": (_rewritten_generation_ledger, {}, "doesn't begin with the copy"),
    "freeze point 4 changed since its push": (
        lambda toy: (toy.stage / "plan" / "scope.json").write_text("{\"x\": 1}\n", encoding="utf-8"), {},
        "freeze point 4"),
    "an attempt left unknown": (_judging_unknown, {}, "still reserved, sent or unknown"),
    "a judgment never sent that the cap would take": (_run2_fits, {}, "fit what the judging cap leaves"),
    "a judgment waiting for its resend that the cap would take": (lambda toy: _run2_fits(toy, errors=1), {},
                                                                  "fit what the judging cap leaves"),
    "a timing request never sent": (with_timing, {}, TIMING_LEFT),
    "a timing request that failed once": (lambda toy: _api_errors(toy, with_timing(toy), 1, "standard"), {},
                                          TIMING_LEFT),
    "an unsent judge request the code rebuilds differently": (lambda toy: None, _unsent_rebuilt,
                                                              "rebuild to another body than the planned one"),
    "an unsent judge request the code doesn't rebuild": (lambda toy: None, _unsent_unbuilt,
                                                         "the code doesn't rebuild any more"),
}


@pytest.mark.parametrize("case", list(JUDGING_REFUSALS))
def test_every_judging_refusal_leaves_nothing_written(case: str, judged_toy) -> None:
    prepare, changes, match = JUDGING_REFUSALS[case]
    prepare(judged_toy)
    if callable(changes):
        changes = {"judging": changes(judged_toy)}
    with pytest.raises((SealError, FreezeError), match=match):
        seal(judged_toy, "judging", **changes)
    assert not folder(judged_toy, "judging").exists()


def test_a_judgment_is_refused_for_budget_only_once_the_cap_refuses_its_next_request(judged_toy) -> None:
    toy = judged_toy
    store = Store(toy.api / "store" / "judging.jsonl")
    with open_ledger(toy.api) as ledger:
        headroom, failures = ledger.headroom("judging"), failures_from(ledger.state.items)
        assert sealing.cap_headroom(ledger.state, "judging") == headroom
    refused = toy.world.budget_refused(store, failures)
    run2 = sorted(run2_line(toy, judge).custom_id for judge in ("C", "F"))
    bound = Decimal(run2_line(toy, "F").bound)
    assert Decimal(run2_line(toy, "C").bound) == bound > headroom  # the toy's run 2: more than the cap leaves

    def fitting(room: Decimal) -> list[str]:
        return sorted(sealing.still_fitting(refused, toy.judge_lines, store, failures, toy.world.validator, room))

    assert fitting(headroom) == []
    assert fitting(bound) == run2  # a bound equal to what the cap leaves fits, as the runner reserves it
    assert fitting(bound - Decimal("0.01")) == []


def test_run_2_is_budget_refused_once_the_cap_leaves_less_than_its_bound(judged_toy, monkeypatch) -> None:
    toy = judged_toy
    recounted(toy, "run2", JUDGE_TOKENS)
    bound = Decimal(run2_line(toy, "F").bound)
    monkeypatch.setattr(sealing, "cap_headroom", lambda state, phase="judging": bound)
    with pytest.raises(SealError, match=r"2 judgment\(s\) still to send fit what the judging cap leaves"):
        seal(toy, "judging")
    assert not folder(toy, "judging").exists()
    monkeypatch.setattr(sealing, "cap_headroom", lambda state, phase="judging": bound - Decimal("0.01"))
    run2 = toy.ids["t01-hhr-s1"]
    assert seal(toy, "judging")["budget_refused"] == [["C", run2, "run2", None, 0], ["F", run2, "run2", None, 0]]


def _judging_cap(monkeypatch, room: Decimal, api) -> None:
    """The judging phase's own cap lowered so that what the caps leave judging is exactly `room` (cli4.caps, which
    the ledger, the runner and the seal all read)."""
    real = cli4.caps()
    with open_ledger(api) as ledger:
        judging, left = ledger.state.committed("judging"), real.total - ledger.state.committed()
    assert room < left
    caps = Caps(total=real.total, phases={**real.phases, "judging": judging + room})
    monkeypatch.setattr(cli4, "caps", lambda: caps)


def _line(toy, judge: str, item: str, role: str):
    return next(jl.line for jl in toy.judge_lines if (jl.judge, jl.item, jl.role) == (judge, item, role))


# ---------------------------------------------------------------------------------------------------- F1


def test_f1_the_seal_and_the_runner_agree_on_what_still_fits(judged_toy, monkeypatch) -> None:
    toy = judged_toy
    recounted(toy, "run2", JUDGE_TOKENS)  # run 2 counted like the other judge requests: the cap would take it
    with pytest.raises(SealError, match=r"2 judgment\(s\) still to send fit what the judging cap leaves"):
        seal(toy, "judging")
    assert not folder(toy, "judging").exists()
    line = run2_line(toy, "F")
    bound = Decimal(line.bound)
    req = as_request(line, toy.world.bodies[line.custom_id])
    for room, fits in ((bound, True), (bound - Decimal("0.000001"), False)):
        _judging_cap(monkeypatch, room, toy.api)
        with open_ledger(toy.api) as ledger:
            assert ledger.headroom("judging") == room
            assert bool(runner.fitting(ledger, "judging", [req])) is fits  # what a batch submit would still send
        if fits:
            with pytest.raises(SealError, match="fit what the judging cap leaves"):
                seal(toy, "judging")
            assert not folder(toy, "judging").exists()
        else:
            run2 = toy.ids["t01-hhr-s1"]
            assert seal(toy, "judging")["budget_refused"] == [["C", run2, "run2", None, 0],
                                                              ["F", run2, "run2", None, 0]]
            assert sealing.verify_store(toy.stage, ["judging"], True, origin=toy.origin, judging=toy.world,
                                        corpus_fingerprint=FINGERPRINT)


def test_f1_the_bound_compared_is_the_request_sent_next(judged_toy, monkeypatch) -> None:
    """Run 2's F stops at max_tokens, so its truncation re-run (twice max_tokens, a larger bound) is next; its C gives
    a verdict. With what the cap leaves between the primary's bound and the re-run's, F is budget-refused."""
    toy = judged_toy
    recounted(toy, "run2", JUDGE_TOKENS)
    primary, rerun = _line(toy, "F", "run2", "primary"), _line(toy, "F", "run2", "truncation")
    with open_ledger(toy.api) as ledger:
        send(ledger, Store(toy.api / "store" / "judging.jsonl"), "judging",
             [(primary, judge_reply('{"units": [{"id": "U1"', "max_tokens")),
              (_line(toy, "C", "run2", "primary"), judge_reply(C_HHR))], toy.authorizations[-1])
    small, big = Decimal(primary.bound), Decimal(rerun.bound)
    assert small < big
    _judging_cap(monkeypatch, (small + big) / 2, toy.api)
    sealed = seal(toy, "judging")
    assert sealed["budget_refused"] == [["F", toy.ids["t01-hhr-s1"], "run2", None, 0]]
    assert sealing.verify_store(toy.stage, ["judging"], True, origin=toy.origin, judging=toy.world,
                                corpus_fingerprint=FINGERPRINT)  # verify re-derives it from the judging cap too
    _judging_cap(monkeypatch, big, toy.api)  # the re-run fits now: verify says the list holds one that fit
    found = pytest.raises(sealing.StoreMismatch, sealing.verify_store, toy.stage, ["judging"], True,
                          origin=toy.origin, judging=toy.world, corpus_fingerprint=FINGERPRINT).value.mismatches
    assert len(found) == 1 and "whose next request fit what the judging cap left" in found[0], found


def test_f1_an_uncounted_judge_line_stops_the_seal(judged_toy) -> None:
    toy = judged_toy
    rewrite_judge_list(toy, [replace(jl, line=replace(jl.line, counted_input=None, input_tokens=None, bound=None))
                             if jl.item == "run2" else jl for jl in toy.judge_lines])
    with pytest.raises(SealError, match="a judge request with no bound"):
        seal(toy, "judging")
    assert not folder(toy, "judging").exists()


def test_a_timing_request_the_api_failed_twice_is_sealed_as_failed(judged_toy) -> None:
    toy = judged_toy
    line = with_timing(toy)
    _api_errors(toy, line, 2, "standard")
    sealed = seal(toy, "judging")
    assert sealed["counts"]["by_judge"]["timing"] == 1 and sealed["request_list"]["lines"] == len(toy.judge_lines)
    assert failures_from(fold(sealing.ledger_copy(toy.stage, "judging")).items)[line.custom_id] == 2
    assert set(sealing.verify_store(toy.stage, ["judging"], True, origin=toy.origin, judging=toy.world,
                                    corpus_fingerprint=FINGERPRINT)) == {"judging"}


def test_the_judging_seal_takes_the_golden_judging_world_by_default(judged_toy, monkeypatch) -> None:
    toy = judged_toy
    monkeypatch.setattr(cli4_store, "judging_world", lambda: toy.world)
    sealed = sealing.seal_store("judging", toy.stage, toy.api, origin=toy.origin, corpus_fingerprint=FINGERPRINT)
    assert seal(toy, "judging") == sealed


# ---------------------------------------------------------------------------------------------------- origin/main


def test_freeze_points_are_read_from_origin_main(tmp_path: Path) -> None:
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "--bare", "-b", "main", str(origin))
    repo = tmp_path / "repo"
    toy = toy_generation(repo / "Project", cli4.api_dir())
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test")
    git(repo, "add", "Project/Stage 4/PLAN.md")
    git(repo, "commit", "-m", "plan")
    git(repo, "remote", "add", "origin", str(origin))
    git(repo, "push", "-u", "origin", "main")
    real = sealing.Origin(toy.stage)
    with pytest.raises(FreezeError, match="freeze point 2"):
        seal(toy, origin=real)
    assert not folder(toy).exists()
    git(repo, "add", ".")
    git(repo, "commit", "-m", "freeze point 2")
    git(repo, "push", "origin", "main")
    sealed = seal(toy, origin=real)
    git(repo, "add", ".")
    git(repo, "commit", "-m", "the sealed answers")
    git(repo, "push", "origin", "main")
    shutil.rmtree(folder(toy))
    with pytest.raises(SealError, match="on origin/main with other content"):
        seal(toy, origin=real, corpus_fingerprint="another-corpus")
    assert seal(toy, origin=real) == sealed
