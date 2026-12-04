"""`store verify`, the ledger copied with the results, and the manifest's inputs (PLAN.md, "Freeze points" and
"Reproducibility"), on toy stores.

verify_store must pass on a store as store seal wrote it, offline and online, and
list every mismatch it is shown: one toy store per case. FakeOrigin plays
origin/main and git's history, so no test needs the network or a key.
"""

from __future__ import annotations

import gzip
import importlib.metadata
import json
import shutil
import subprocess
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from raglab import cli4, cli4_store, llm, sealing
from raglab.authorize import record_sha256
from raglab.freeze import FreezeError
from raglab.llm import fake_message
from raglab.plan4 import line_for
from raglab.seal import read_sealed, write_sealed
from raglab.sealing import SealError, StoreMismatch
from raglab.store import Store
from tests.sealed_toy import (
    ARMS, FINGERPRINT, FREEZE_FILES, JUDGE_TOKENS, STAGE_FILES, file_sha256, open_ledger, planned, recounted, send,
    toy_generation, toy_judging, unsent_line,
)
from tests.test_authorize import git


@pytest.fixture
def toy(tmp_path: Path):
    """The generation store sealed, freeze point 2 pushed; the store itself not pushed yet."""
    toy = toy_generation(tmp_path, cli4.api_dir())
    seal(toy)
    return toy


@pytest.fixture
def judged(toy):
    """Both stores sealed; the generation store pushed with freeze points 3 and 4, the judging one not yet."""
    toy_judging(toy)
    seal(toy, "judging")
    return toy


def seal(toy, phase: str = "generation") -> dict:
    return sealing.seal_store(phase, toy.stage, toy.api, origin=toy.origin, built=toy.built, judging=toy.world,
                              corpus_fingerprint=FINGERPRINT)


def verify(toy, phases=None, offline: bool = True, **changes) -> dict:
    kwargs = {"origin": toy.origin, "built": toy.built, "judging": toy.world, "corpus_fingerprint": FINGERPRINT}
    return sealing.verify_store(toy.stage, phases, offline, **(kwargs | changes))


def folder(toy, phase: str = "generation") -> Path:
    return toy.stage / "store" / phase


def mismatches(toy, phases=None, offline: bool = True, **changes) -> list[str]:
    with pytest.raises(StoreMismatch) as e:
        verify(toy, phases, offline, **changes)
    assert str(e.value).endswith(sealing.VERIFY_REMEDY)
    return e.value.mismatches


def sealed_json(toy, phase: str = "generation") -> dict:
    return json.loads((folder(toy, phase) / "SEALED.json").read_text(encoding="utf-8"))


def rewrite_sealed(toy, change, phase: str = "generation") -> None:
    """SEALED.json changed and written back in the form store seal writes."""
    sealed = sealed_json(toy, phase)
    change(sealed)
    (folder(toy, phase) / "SEALED.json").write_bytes(sealing.pretty(sealed))


def rewrite_rows(toy, change, phase: str = "generation") -> None:
    """The sealed records changed, with SEALED.json made to match them: only what verify rebuilds can tell."""
    path = folder(toy, phase) / sealing.STORE_FILES[phase]
    rows = change(read_sealed(path, sealed_json(toy, phase)["store"]))
    meta = write_sealed(rows, path)
    rewrite_sealed(toy, lambda s: s.update(store=meta), phase)


def rewrite_ledger_copy(toy, change, phase: str = "generation") -> None:
    """The ledger copy changed, with SEALED.json made to match it."""
    path = folder(toy, phase) / "ledger.jsonl"
    raw = sealing.ledger_bytes(change([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]))
    path.write_bytes(raw)
    rewrite_sealed(toy, lambda s: s.update(ledger={"file": "ledger.jsonl", "events": raw.count(b"\n"),
                                                   "sha256": sealing._sha256(raw)}), phase)


def rewrite_authorizations_copy(toy, change, phase: str = "generation") -> None:
    """The authorizations copy changed, with SEALED.json made to match it."""
    path = folder(toy, phase) / "authorizations.json"
    records = change(json.loads(path.read_text(encoding="utf-8")))
    raw = sealing.pretty(records)
    path.write_bytes(raw)
    rewrite_sealed(toy, lambda s: s.update(authorizations={
        "file": "authorizations.json", "records": len(records), "sha256": sealing._sha256(raw),
        "record_sha256": [record_sha256(r) for r in records]}), phase)


def drifted(docs, d: int = 0, b: int = 0, text: str | None = None):
    """The documents with one block's text changed, as a corpus that drifted gives them."""
    def block(i, blk):
        return replace(blk, text=blk.text + " Changed." if text is None else text) if i == b else blk
    return [replace(doc, blocks=tuple(block(i, blk) for i, blk in enumerate(doc.blocks))) if n == d else doc
            for n, doc in enumerate(docs)]


def rebuilt_with(toy, name: str, *, body=None, docs=None) -> dict:
    line, old_body, old_docs = toy.built[toy.ids[name]]
    return {**toy.built, line.custom_id: (line, old_body if body is None else body, old_docs if docs is None else docs)}


# ---------------------------------------------------------------------------------------------------- what passes


def test_a_store_as_sealed_verifies_offline_and_online(toy) -> None:
    sealed = sealed_json(toy)
    assert verify(toy) == {"generation": sealed}
    assert verify(toy, offline=False) == {"generation": sealed}  # verified before its push
    toy.origin.push_point(3)
    assert verify(toy, ["generation"], offline=False) == {"generation": sealed}


def test_both_stores_verify_once_judged(judged) -> None:
    both = {"generation": sealed_json(judged), "judging": sealed_json(judged, "judging")}
    assert verify(judged) == both  # judging is verified once its folder exists
    assert verify(judged, offline=False) == both
    judged.origin.push_point(5)
    assert verify(judged, offline=False) == both
    assert verify(judged, ["judging"]) == {"judging": both["judging"]}


def test_verify_reads_no_key_and_nothing_under_data_api(judged, monkeypatch) -> None:
    def keychain():
        raise AssertionError("store verify never reads the key")

    monkeypatch.setattr(llm, "keychain_key", keychain)
    shutil.rmtree(judged.api)
    assert set(verify(judged, offline=False)) == {"generation", "judging"}


def test_offline_verify_never_reads_git(toy) -> None:
    class NoGit:
        def points(self):
            return toy.origin.points()

        def __getattr__(self, name):
            raise AssertionError(f"offline verify read git ({name})")

    assert verify(toy, origin=NoGit())


def test_judging_needs_the_golden_judging_world(judged) -> None:
    with pytest.raises(ValueError, match="golden judging world"):
        verify(judged, judging=None)
    assert verify(judged, ["generation"], judging=None)
    with pytest.raises(ValueError, match="phase must be one of"):
        verify(judged, ["pilot"])


def test_verify_takes_the_golden_judging_world_by_default(judged, monkeypatch) -> None:
    # What `eval run --offline` calls: no world, no requests and no fingerprint given.
    monkeypatch.setattr(cli4_store, "judging_world", lambda: judged.world)
    monkeypatch.setattr(sealing, "golden_built", lambda: judged.built)
    monkeypatch.setattr(sealing, "pinned_fingerprint", lambda: FINGERPRINT)
    both = {"generation": sealed_json(judged), "judging": sealed_json(judged, "judging")}
    assert sealing.verify_store(judged.stage, None, True) == both
    monkeypatch.setattr(cli4_store, "judging_world", lambda: replace(judged.world, budget_refused=lambda s, f: []))
    with pytest.raises(StoreMismatch, match="budget_refused list isn't"):
        sealing.verify_store(judged.stage, None, True)


def test_a_stale_origin_main_stops_online_verify(toy) -> None:
    toy.origin.stale = True
    with pytest.raises(FreezeError, match="isn't what GitHub holds"):
        verify(toy, offline=False)
    assert verify(toy)  # offline reads no ref at all


def test_a_world_given_as_a_function_is_built_only_once_it_is_needed(judged) -> None:
    def never():
        raise AssertionError("built for a phase that isn't checked, or before the checks ahead of it passed")

    assert set(verify(judged, ["generation"], judging=never)) == {"generation"}
    assert set(verify(judged, ["judging"], built=never)) == {"judging"}
    assert set(verify(judged, built=lambda: judged.built, judging=lambda: judged.world)) == {"generation", "judging"}
    judged.origin.stale = True
    with pytest.raises(FreezeError, match="isn't what GitHub holds"):
        verify(judged, offline=False, built=never, judging=never)
    judged.origin.stale = False
    sealed = folder(judged) / "SEALED.json"
    kept = sealed.read_bytes()
    sealed.unlink()  # nothing to check the requests against: they aren't rebuilt
    found = mismatches(judged, ["generation"], built=never)
    assert any("SEALED.json doesn't exist: seal the store" in m for m in found)
    sealed.write_bytes(kept)
    shutil.rmtree(folder(judged, "judging"))
    assert seal(judged, "judging") == sealing.seal_store("judging", judged.stage, judged.api, origin=judged.origin,
                                                         judging=lambda: judged.world, corpus_fingerprint=FINGERPRINT)
    _unpushed(judged, "human/grades.json")
    with pytest.raises(FreezeError, match="needs freeze point 4"):
        sealing.seal_store("judging", judged.stage, judged.api, origin=judged.origin, judging=never,
                           corpus_fingerprint=FINGERPRINT)


def test_every_mismatch_is_listed_at_once(toy) -> None:
    (toy.stage / "../golden/v3-keys.json").write_text("{\"edited\": true}\n", encoding="utf-8")
    (folder(toy) / "generation 2.jsonl.gz").write_bytes(b"")
    path = folder(toy) / "ledger.jsonl"
    path.write_bytes(path.read_bytes().replace(b"generation-00003", b"generation-00009", 1))
    found = mismatches(toy)
    assert len(found) >= 3
    assert any("../golden/v3-keys.json isn't the file store/generation/SEALED.json records" in m for m in found)
    assert any("generation 2.jsonl.gz" in m for m in found)
    assert any("ledger.jsonl doesn't match its SEALED.json" in m for m in found)


# ---------------------------------------------------------------------------------------------------- what it catches


def _first_row_custom_id(rows):
    rows[0]["custom_id"] = "r" + "0" * 56 + "s00"
    return sorted(rows, key=lambda r: r["custom_id"])


def _usage(rows):
    rows[0]["response"]["usage"]["output_tokens"] += 1
    return rows


def _flip_intact(rows):
    """A citation sealed as intact marked failed: the blocks it names still hold its text."""
    for row in rows:
        for block in row["response"]["content"]:
            for c in block.get("citations") or ():
                if c["intact"]:
                    c["intact"] = False
                    return rows
    raise AssertionError("no intact citation")


def _drop_authorization(records):
    return [r for r in records if r["phase"] != "generation"]


def _request_id(events):
    sent = next(e for e in events if e["event"] == "sent")
    sent["request_id"] = "req_toy_kept"
    return events


def _twice(events):
    return [events[0], *events]


def _generation_record(toy) -> dict:
    return next(r for r in toy.authorizations if r["phase"] == "generation" and
                record_sha256(r) in sealed_json(toy)["authorizations"]["record_sha256"])


def _pilot_record(toy) -> dict:
    return next(r for r in toy.authorizations if r["phase"] == "pilot")


def _unpushed(toy, rel: str) -> None:
    del toy.origin.pushed[rel]


def _list_at_commit(toy) -> None:
    toy.origin.commits[_generation_record(toy)["commit"]]["plan/requests.jsonl"] = b"another list\n"


def _not_a_number(events):
    next(e for e in events if e["event"] == "settle")["cost"] = "abc"
    return events


def _reason_request_id(events):
    """An API error's request id left in the reason of an attempt marked unknown."""
    next(e for e in events if e["event"] == "unknown")["reason"] += " [req_toy_kept]"
    return events


def _rows(toy):
    return read_sealed(folder(toy) / "generation.jsonl.gz", sealed_json(toy)["store"])


def _rewrite_raw(toy, lines) -> None:
    """The sealed records written as exactly these lines, with SEALED.json made to match."""
    raw = b"".join(lines)
    (folder(toy) / "generation.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))
    rewrite_sealed(toy, lambda s: s.update(store={"file": "generation.jsonl.gz", "records": raw.count(b"\n"),
                                                  "jsonl_sha256": sealing._sha256(raw)}))


def _ledger_not_canonical(toy) -> None:
    path = folder(toy) / "ledger.jsonl"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    raw = b"".join(json.dumps(e).encode("utf-8") + b"\n" for e in events)
    path.write_bytes(raw)
    rewrite_sealed(toy, lambda s: s.update(ledger={"file": "ledger.jsonl", "events": len(events),
                                                   "sha256": sealing._sha256(raw)}))


# name -> (change the toy, offline, online, what the mismatch says); None: verify passes in that mode.
GENERATION_CASES = {
    "an iCloud ' 2' copy": (
        lambda toy: shutil.copy(folder(toy) / "ledger.jsonl", folder(toy) / "ledger 2.jsonl"),
        "ledger 2.jsonl", "ledger 2.jsonl"),
    "a seal's leftover": (lambda toy: (folder(toy) / "SEALED.json.tmp").write_bytes(b"{"), "SEALED.json.tmp", "tmp"),
    "a store file missing": (lambda toy: (folder(toy) / "authorizations.json").unlink(),
                             "authorizations.json doesn't exist", "authorizations.json doesn't exist"),
    "SEALED.json missing": (lambda toy: (folder(toy) / "SEALED.json").unlink(),
                            "seal the store (store seal --phase generation)", "seal the store"),
    "SEALED.json that isn't JSON": (lambda toy: (folder(toy) / "SEALED.json").write_bytes(b"{"),
                                    "can't be checked (JSONDecodeError", "JSONDecodeError"),
    "SEALED.json of another phase": (lambda toy: rewrite_sealed(toy, lambda s: s.update(phase="judging")),
                                     "isn't the raglab-sealed/1 file", "isn't the raglab-sealed/1 file"),
    "SEALED.json edited by hand": (
        lambda toy: (folder(toy) / "SEALED.json").write_text(json.dumps(sealed_json(toy)), encoding="utf-8"),
        "isn't in the form store seal writes", "isn't in the form"),
    "sealed records that don't match SEALED.json": (
        lambda toy: (folder(toy) / "generation.jsonl.gz").write_bytes(gzip.compress(b"{}\n")),
        "store/generation/generation.jsonl.gz doesn't match SEALED.json", "doesn't match SEALED.json"),
    "a sealed file that isn't gzip": (lambda toy: (folder(toy) / "generation.jsonl.gz").write_bytes(b"not gzip"),
                                      "generation.jsonl.gz can't be checked", "can't be checked"),
    "counts edited": (lambda toy: rewrite_sealed(toy, lambda s: s["counts"].update(duplicates=0)),
                      "counts aren't what the sealed records give", "counts aren't"),
    "models edited": (lambda toy: rewrite_sealed(toy, lambda s: s.update(models={"claude-haiku-5-5": 9})),
                      "models aren't what the sealed responses report", "models aren't"),
    "an errored line dropped": (lambda toy: rewrite_sealed(toy, lambda s: s.update(errored=[])),
                                "errored list isn't the lines the ledger copy shows failed twice", "errored list"),
    "a duplicate at another cost": (
        lambda toy: rewrite_sealed(toy, lambda s: s["duplicates"][0].update(cost="9.99")),
        "lists a duplicate attempt", "duplicate attempt"),
    "another freeze point 1 commit": (lambda toy: rewrite_sealed(toy, lambda s: s.update(fp1_commit="2" * 40)),
                                      "another freeze point 1 commit", "freeze point 1 commit"),
    "a freeze point 2 file changed": (
        lambda toy: (toy.stage / "../golden/v3-keys.json").write_text("{\"edited\": true}\n", encoding="utf-8"),
        "../golden/v3-keys.json isn't the file store/generation/SEALED.json records", "v3-keys.json isn't the file"),
    "a freeze point 2 file deleted": (lambda toy: (toy.stage / "pilot" / "REPORT.md").unlink(),
                                      "pilot/REPORT.md doesn't exist here", "pilot/REPORT.md doesn't exist here"),
    "the request list changed": (
        lambda toy: (toy.stage / "plan" / "requests.jsonl").write_bytes(
            (toy.stage / "plan" / "requests.jsonl").read_bytes() + b"\n"),
        "plan/requests.jsonl isn't the request list", "isn't the request list"),
    "a freeze point 2 file not pushed": (lambda toy: _unpushed(toy, "pilot/REPORT.md"), None,
                                         "pilot/REPORT.md isn't on origin/main: push it"),
    "PLAN.md changed": (lambda toy: (toy.stage / "PLAN.md").write_text("# Another plan\n", encoding="utf-8"),
                        "was sealed under another PLAN.md", "PLAN.md isn't the file on origin/main"),
    "a ledger copy edited": (
        lambda toy: (folder(toy) / "ledger.jsonl").write_bytes(
            (folder(toy) / "ledger.jsonl").read_bytes().replace(b"batch", b"Batch", 1)),
        "ledger.jsonl doesn't match its SEALED.json", "ledger.jsonl doesn't match"),
    "a ledger copy that doesn't fold": (lambda toy: rewrite_ledger_copy(toy, _twice), "doesn't fold", "doesn't fold"),
    "a ledger copy that keeps a request id": (lambda toy: rewrite_ledger_copy(toy, _request_id),
                                              "allowlist drops", "allowlist drops"),
    "an authorization record dropped": (
        lambda toy: rewrite_authorizations_copy(toy, _drop_authorization),
        "name an authorization store/generation/authorizations.json doesn't hold", "doesn't hold"),
    "an authorization no reservation names": (
        lambda toy: rewrite_authorizations_copy(toy, lambda records: [*records, toy.authorizations[1]]),
        "no reservation in the ledger copy names", "no reservation"),
    "an authorization record edited": (
        lambda toy: (folder(toy) / "authorizations.json").write_bytes(
            (folder(toy) / "authorizations.json").read_bytes().replace(b"3.00", b"9.00", 1)),
        "authorizations.json doesn't match its SEALED.json", "authorizations.json doesn't match"),
    "an authorization for another plan": (
        lambda toy: rewrite_authorizations_copy(toy, lambda records: [
            {**r, "plan_sha256": "f" * 64} if r["phase"] == "pilot" else r for r in records]),
        "was given for another PLAN.md", "another PLAN.md"),
    "a list other than the one authorized at its commit": (_list_at_commit, None, "isn't the list it authorized"),
    "a list git can't show": (
        lambda toy: toy.origin.commits[_pilot_record(toy)["commit"]].pop("pilot/requests.jsonl"), None,
        "git can't show pilot/requests.jsonl"),
    "an authorization at a commit not on origin/main": (
        lambda toy: toy.origin.on_main.discard(_generation_record(toy)["commit"]), None, "which isn't on origin/main"),
    "a sealed record off the list": (lambda toy: rewrite_rows(toy, _first_row_custom_id),
                                     "a sealed record that isn't on plan/requests.jsonl", "isn't on plan/requests"),
    "usage the ledger copy didn't settle": (lambda toy: rewrite_rows(toy, _usage),
                                            "its usage isn't what the ledger copy settled", "usage"),
    "an intact flag that disagrees with its blocks": (
        lambda toy: rewrite_rows(toy, _flip_intact), "sealed as failed, but the blocks it names now hold", "now hold"),
    "a store pushed in part": (lambda toy: toy.origin.push("store/generation/SEALED.json"), None,
                               "isn't on origin/main, though the rest of the store is"),
    "a ledger copy whose cost isn't a number": (lambda toy: rewrite_ledger_copy(toy, _not_a_number), "doesn't fold",
                                                "doesn't fold"),
    "a ledger copy that keeps a request id in a reason": (lambda toy: rewrite_ledger_copy(toy, _reason_request_id),
                                                          "allowlist drops", "allowlist drops"),
    "records out of order": (
        lambda toy: _rewrite_raw(toy, [sealing.canonical(r) + b"\n" for r in reversed(_rows(toy))]),
        "doesn't hold each custom_id once, in order", "in order"),
    "records that aren't canonical": (
        lambda toy: _rewrite_raw(toy, [json.dumps(r).encode("utf-8") + b"\n" for r in _rows(toy)]),
        "generation.jsonl.gz isn't canonical JSONL", "isn't canonical JSONL"),
    "a record that keeps its request id": (
        lambda toy: rewrite_rows(toy, lambda rows: [{**rows[0], "request_id": "req_toy_kept"}, *rows[1:]]),
        "don't hold exactly the sealed record fields", "sealed record fields"),
    "an answer from an attempt the ledger never settled": (
        lambda toy: rewrite_rows(toy, lambda rows: [{**rows[0], "group": "generation-00099"}, *rows[1:]]),
        "has no settlement for its attempt", "no settlement"),
    "SEALED.json with a key it never has": (lambda toy: rewrite_sealed(toy, lambda s: s.update(note="x")),
                                            "isn't the raglab-sealed/1 file", "isn't the raglab-sealed/1 file"),
    "a ledger copy that isn't canonical": (_ledger_not_canonical, "ledger.jsonl isn't canonical JSONL",
                                           "isn't canonical JSONL"),
}


@pytest.mark.parametrize("case", list(GENERATION_CASES))
def test_verify_lists_each_mismatch_in_the_generation_store(case: str, toy) -> None:
    change, offline, online = GENERATION_CASES[case]
    change(toy)
    for is_offline, expected in ((True, offline), (False, online)):
        if expected is None:
            verify(toy, offline=is_offline)
            continue
        found = mismatches(toy, offline=is_offline)
        assert any(expected in m for m in found), (case, is_offline, found)


def test_a_dropped_answer_is_caught_even_with_sealed_json_made_to_match(toy) -> None:
    def drop(rows):
        gone = rows[0]
        rewrite_sealed(toy, lambda s: (s["counts"]["by_condition"].update(
            {gone["condition"]: s["counts"]["by_condition"][gone["condition"]] - 1}),
            s["models"].update({gone["response"]["model"]: s["models"][gone["response"]["model"]] - 1})))
        return rows[1:]

    rewrite_rows(toy, drop)
    for offline in (True, False):
        found = mismatches(toy, offline=offline)
        assert len(found) == 1 and "neither sealed nor failed twice" in found[0], found


def test_the_readers_refuse_what_sealed_json_doesnt_name(toy) -> None:
    _, rows = sealing.read_store(toy.stage)
    rows[0]["body_sha256"] = "0" * 64
    with pytest.raises(StoreMismatch, match="isn't the one the code rebuilds"):
        sealing.sealed_records(rows, toy.built)
    rewrite_sealed(toy, lambda s: s["authorizations"].update(record_sha256=s["authorizations"]["record_sha256"][::-1]))
    with pytest.raises(StoreMismatch, match="doesn't hold the records SEALED.json names"):
        sealing.authorizations_copy(toy.stage)
    rewrite_sealed(toy, lambda s: s["ledger"].update(events=s["ledger"]["events"] + 1))
    with pytest.raises(StoreMismatch, match="SEALED.json says"):
        sealing.ledger_copy(toy.stage)


def test_a_store_pushed_with_other_bytes_is_caught_online(toy) -> None:
    toy.origin.push_point(3)
    toy.origin.pushed["store/generation/ledger.jsonl"] = "0" * 64
    verify(toy)
    assert "store/generation/ledger.jsonl isn't the file on origin/main" in mismatches(toy, offline=False)


@pytest.mark.parametrize("case, built, expected", [
    ("a request the code rebuilds differently", lambda toy: rebuilt_with(
        toy, "t01-hhr-s0", body={**toy.built[toy.ids["t01-hhr-s0"]][1], "max_tokens": 999}),
     "the request the code rebuilds isn't the planned one"),
    ("a request the code doesn't rebuild",
     lambda toy: {c: v for c, v in toy.built.items() if c != toy.ids["t01-hhr-s0"]},
     "the code doesn't rebuild this request any more"),
    ("an errored request the code rebuilds differently", lambda toy: rebuilt_with(
        toy, "t03-hhr-s0", body={**toy.built[toy.ids["t03-hhr-s0"]][1], "max_tokens": 999}),
     "the request the code rebuilds isn't the planned one"),
    ("an errored request the code doesn't rebuild",
     lambda toy: {c: v for c, v in toy.built.items() if c != toy.ids["t03-hhr-s0"]},
     "the code doesn't rebuild this request any more"),
    ("cited blocks that drifted", lambda toy: rebuilt_with(
        toy, "t01-hhr-s0", docs=drifted(toy.built[toy.ids["t01-hhr-s0"]][2])),
     "was sealed as intact, but the blocks it names no longer hold its cited text"),
    ("a failed citation's blocks that now hold its text", lambda toy: rebuilt_with(
        toy, "t01-hhr-s1", docs=drifted(toy.built[toy.ids["t01-hhr-s1"]][2], d=1, text="Refill it with water.")),
     "was sealed as failed, but the blocks it names now hold its cited text"),
])
def test_verify_rebuilds_every_request_and_its_cited_blocks(case: str, built, expected: str, toy) -> None:
    found = mismatches(toy, built=built(toy))
    assert any(expected in m for m in found), found


def test_a_store_sealed_against_another_corpus_is_caught(toy) -> None:
    assert any("sealed against another corpus" in m for m in mismatches(toy, corpus_fingerprint="another-corpus"))


# ---------------------------------------------------------------------------------------------------- the judging store


def _drifted_quotes(toy):
    world = toy.world

    def source(jl):
        s = world.source(jl)
        if jl.judge == "F":
            return {k: "Changed. " + t for k, t in s.items()}
        return "Changed. " + s if jl.judge == "C" else s
    return replace(world, source=source)


def _drifted_timing(toy):
    world = toy.world
    return replace(world, source=lambda jl: drifted(world.source(jl)) if jl.judge == "timing" else world.source(jl))


def _rebuilt_judge_body(toy):
    jl = next(jl for jl in toy.judge_lines if jl.judge == "C" and jl.role == "primary")
    body = toy.world.bodies[jl.line.custom_id]
    return replace(toy.world, bodies={**toy.world.bodies, jl.line.custom_id: {**body, "max_tokens": 1}})


def _unsent_rebuilt(toy):
    """The world rebuilds a judge request never sent with another body."""
    cid = unsent_line(toy).custom_id
    return replace(toy.world, bodies={**toy.world.bodies, cid: {**toy.world.bodies[cid], "max_tokens": 1}})


def _unsent_unbuilt(toy):
    """The world no longer rebuilds a judge request never sent."""
    cid = unsent_line(toy).custom_id
    return replace(toy.world, bodies={c: body for c, body in toy.world.bodies.items() if c != cid})


def _shortened_generation_ledger(toy) -> None:
    path = folder(toy) / "ledger.jsonl"
    path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[1:]))


JUDGING_CASES = {
    "a held quote that doesn't rebuild": (None, _drifted_quotes, "no longer rebuilds from what it quotes"),
    "a judge request that rebuilds differently": (None, _rebuilt_judge_body,
                                                  "the request the code rebuilds isn't the planned one"),
    "a timing answer's cited blocks that drifted": (None, _drifted_timing,
                                                    "sealed as intact, but the blocks it names no longer hold"),
    "budget_refused edited": (lambda toy: rewrite_sealed(toy, lambda s: s.update(budget_refused=[]), "judging"),
                              None, "budget_refused list isn't what the sealed store and the ledger copy give"),
    "a budget_refused the world no longer gives": (
        None, lambda toy: replace(toy.world, budget_refused=lambda store, failures: []), "budget_refused list isn't"),
    "a freeze point 4 file changed": (
        lambda toy: (toy.stage / "plan" / "scope.json").write_text("{\"x\": 1}\n", encoding="utf-8"), None,
        "plan/scope.json isn't the file store/judging/SEALED.json records"),
    "a generation ledger copy that doesn't begin the judging one": (
        _shortened_generation_ledger, None,
        "store/judging/ledger.jsonl doesn't begin with store/generation/ledger.jsonl"),
    "judging counts edited": (
        lambda toy: rewrite_sealed(toy, lambda s: s["counts"]["by_judge"].update(F=4), "judging"), None,
        "counts aren't what the sealed records give"),
    "an unsent judge request that rebuilds differently": (None, _unsent_rebuilt,
                                                          "the request the code rebuilds isn't the planned one"),
    "an unsent judge request the code doesn't rebuild": (None, _unsent_unbuilt,
                                                         "the code doesn't rebuild this request any more"),
}


@pytest.mark.parametrize("case", list(JUDGING_CASES))
def test_verify_lists_each_mismatch_in_the_judging_store(case: str, judged) -> None:
    change, world, expected = JUDGING_CASES[case]
    if change is not None:
        change(judged)
    changes = {} if world is None else {"judging": world(judged)}
    found = mismatches(judged, **changes)
    assert any(expected in m for m in found), found


def test_freeze_points_3_and_4_must_be_pushed_online(judged) -> None:
    _unpushed(judged, "human/grades.json")
    verify(judged)
    assert "human/grades.json isn't on origin/main: push it" in mismatches(judged, offline=False)


def test_a_freeze_point_file_left_out_of_sealed_json_is_listed(judged) -> None:
    rewrite_sealed(judged, lambda s: s["freeze_points"]["4"].pop(sorted(s["freeze_points"]["4"])[0]), "judging")
    for offline in (True, False):
        assert any("records other files than freeze point 4's" in m for m in mismatches(judged, offline=offline))


def test_a_dropped_timing_answer_is_caught_even_with_sealed_json_made_to_match(judged) -> None:
    timing = next(jl.line.custom_id for jl in judged.judge_lines if jl.judge == "timing")

    def drop(rows):
        gone = next(r for r in rows if r["custom_id"] == timing)

        def change(s):
            s["counts"]["by_item"].pop("timing")
            s["counts"]["by_judge"].pop("timing")
            s["models"].pop(gone["response"]["model"])
        rewrite_sealed(judged, change, "judging")
        return [r for r in rows if r is not gone]

    rewrite_rows(judged, drop, "judging")
    found = mismatches(judged, ["judging"])
    assert len(found) == 1 and "timing request(s) of plan/judge-requests.jsonl are neither sealed nor failed twice" \
        in found[0], found


def test_a_budget_refused_judgment_the_cap_would_have_taken_is_caught(toy, monkeypatch) -> None:
    toy_judging(toy)
    recounted(toy, "run2", JUDGE_TOKENS)  # run 2 now fits what the cap leaves
    with monkeypatch.context() as m:  # a seal that let it through
        m.setattr(sealing, "cap_headroom", lambda state, phase="judging": Decimal(0))
        seal(toy, "judging")
    found = mismatches(toy, ["judging"])
    assert len(found) == 1 and "whose next request fit what the judging cap left" in found[0], found


# ---------------------------------------------------------------------------------------------------- the results


@pytest.fixture
def results(judged):
    """Both stores sealed and pushed (freeze point 5): the ledger may be copied beside the results."""
    judged.origin.push_point(5)
    return judged


def copy(toy, **changes) -> dict:
    return sealing.copy_ledger(toy.stage, **({"api": toy.api, "origin": toy.origin} | changes))


def test_the_ledger_is_copied_with_the_results(results) -> None:
    toy = results
    with open_ledger(toy.api) as ledger:  # the ledger grew after freeze point 5
        ledger.accept_for_phase("judging", "us_inference", "toy: accepted")
    done = copy(toy)
    out = toy.stage / "results"
    raw = (out / "ledger.jsonl").read_bytes()
    sealed = (folder(toy, "judging") / "ledger.jsonl").read_bytes()
    assert raw.startswith(sealed) and raw != sealed
    live = [json.loads(line) for line in (toy.api / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [json.loads(line) for line in raw.splitlines()] == [
        {k: v for k, v in e.items() if k != "request_id"} for e in live]
    used = [toy.authorizations[0], toy.authorizations[2], toy.authorizations[3]]
    assert (out / "authorizations.json").read_bytes() == sealing.pretty(used)
    assert done == {"ledger": {"file": "results/ledger.jsonl", "events": len(live), "sha256": file_sha256(
        out / "ledger.jsonl"), "sealed_events": sealed.count(b"\n")},
        "authorizations": {"file": "results/authorizations.json", "records": 3,
                           "sha256": file_sha256(out / "authorizations.json")}}
    assert copy(toy) == done  # the same ledger copies to the same bytes
    assert set(verify(toy)) == {"generation", "judging"}


def test_verify_checks_the_results_copy(results) -> None:
    copy(results)
    out = results.stage / "results"
    lines = (out / "ledger.jsonl").read_bytes().splitlines(keepends=True)
    (out / "ledger.jsonl").write_bytes(b"".join(lines[1:]))
    assert any("results/ledger.jsonl doesn't begin with store/judging/ledger.jsonl" in m for m in mismatches(results))
    copy(results)
    (out / "authorizations.json").unlink()
    assert any("results/authorizations.json doesn't exist" in m for m in mismatches(results))


def _still_sent(toy) -> None:
    with open_ledger(toy.api) as ledger:
        group = ledger.reserve("judging", "batch", [planned(unsent_line(toy))], record_sha256(toy.authorizations[3]))
        ledger.mark_sent(group, batch_id="msgbatch_toy_late")


def _flagged(toy) -> None:
    body = {**toy.built[toy.ids["t01-hhr-s0"]][1], "max_tokens": 1001}
    message = fake_message()
    message["usage"]["inference_geo"] = "us"
    with open_ledger(toy.api) as ledger:
        send(ledger, Store(toy.api / "store" / "pilot.jsonl"), "pilot", [(line_for(ARMS[0], "p03", 0, body), message)],
             toy.authorizations[0])


def _sealed_copy_rewritten(toy) -> None:
    rewrite_ledger_copy(toy, lambda events: events[1:], "judging")
    toy.origin.push_point(5)


COPY_REFUSALS = {
    "before freeze point 5 is pushed": (lambda toy: _unpushed(toy, "store/judging/SEALED.json"), {}, FreezeError,
                                        "freeze point 5"),
    "a request still out": (_still_sent, {}, SealError, "still reserved, sent or unknown"),
    "a flag nobody accepted": (_flagged, {}, SealError, "flags nobody has accepted"),
    "a ledger that doesn't begin with freeze point 5's copy": (_sealed_copy_rewritten, {}, SealError,
                                                              "doesn't begin with the copy sealed at freeze point 5"),
    "a folder outside the stage": (lambda toy: None, {"out": "outside"}, SealError, "isn't in the stage folder"),
    "a sealed store's folder": (lambda toy: None, {"out": "store/judging"}, SealError, "never change"),
}


@pytest.mark.parametrize("case", list(COPY_REFUSALS))
def test_every_copy_refusal_writes_nothing(case: str, results, tmp_path: Path) -> None:
    prepare, changes, error, match = COPY_REFUSALS[case]
    prepare(results)
    if changes.get("out") == "outside":
        changes = {"out": tmp_path / "elsewhere"}
    elif "out" in changes:
        changes = {"out": results.stage / changes["out"]}
    before = (folder(results, "judging") / "ledger.jsonl").read_bytes()
    with pytest.raises(error, match=match):
        copy(results, **changes)
    assert not (results.stage / "results").exists() and not (tmp_path / "elsewhere").exists()
    assert (folder(results, "judging") / "ledger.jsonl").read_bytes() == before


def test_a_copy_on_origin_main_is_never_replaced(results) -> None:
    copy(results)
    results.origin.push("results/ledger.jsonl", "results/authorizations.json")
    copy(results)  # the same bytes may be written again
    with open_ledger(results.api) as ledger:
        ledger.accept_for_phase("judging", "us_inference", "toy: accepted")
    before = (results.stage / "results" / "ledger.jsonl").read_bytes()
    with pytest.raises(SealError, match="on origin/main with other content"):
        copy(results)
    assert (results.stage / "results" / "ledger.jsonl").read_bytes() == before


# ---------------------------------------------------------------------------------------------------- the manifest

MANIFEST_KEYS = {"plan_sha256", "prompts", "schemas", "golden_prompts", "pricing_sha256", "requirements_lock_sha256",
                 "sealed", "freeze_point_2", "corpus_fingerprint", "sdk", "api_version", "models"}


def test_the_manifest_records_every_input_and_nothing_that_changes_between_runs(judged, monkeypatch) -> None:
    toy = judged
    manifest = sealing.manifest_inputs(toy.stage, corpus_fingerprint=FINGERPRINT)
    assert set(manifest) == MANIFEST_KEYS
    stage_files = {**FREEZE_FILES, **STAGE_FILES}
    assert manifest["plan_sha256"] == file_sha256(toy.stage / "PLAN.md")
    assert manifest["prompts"] == {rel: file_sha256(toy.stage / rel) for rel in sorted(stage_files)
                                   if rel.startswith("prompts/") and rel.endswith(".md")}
    assert set(manifest["prompts"]) == {"prompts/answer-closed-v1.md", "prompts/answer-v2.md", "prompts/judge-F-v1.md"}
    assert manifest["schemas"] == {"prompts/judge-F-v1.schema.json": file_sha256(
        toy.stage / "prompts" / "judge-F-v1.schema.json")}
    assert manifest["golden_prompts"] == {"../golden/prompts/v3-keys.md": file_sha256(
        toy.stage / "../golden/prompts/v3-keys.md")}  # the stage's own v3 worksheet prompts only
    assert manifest["pricing_sha256"] == file_sha256(toy.stage / "pricing.json")
    assert manifest["requirements_lock_sha256"] == file_sha256(toy.stage / "requirements-lock.txt")
    assert manifest["sealed"] == {f"store/{p}/SEALED.json": file_sha256(folder(toy, p) / "SEALED.json")
                                  for p in ("generation", "judging")}
    assert manifest["freeze_point_2"] == sealed_json(toy)["freeze_point_2"] == sealed_json(toy, "judging")[
        "freeze_point_2"]
    assert manifest["corpus_fingerprint"] == FINGERPRINT
    assert manifest["sdk"] == {"anthropic": importlib.metadata.version("anthropic")}
    assert manifest["api_version"] == "2026-10-21"
    assert manifest["models"] == {"generation": {"claude-haiku-5-5": 8},
                                  "judging": {"claude-haiku-5-5": 1, "claude-opus-5-5": 8}}
    text = json.dumps(manifest)
    for volatile in ("run_id", "created", "git_commit", "package_sha256", "2026-12"):
        assert volatile not in text
    monkeypatch.setenv("TZ", "Pacific/Kiritimati")
    assert sealing.manifest_inputs(toy.stage, corpus_fingerprint=FINGERPRINT) == manifest


def test_the_manifest_refuses_inputs_that_differ_from_the_sealed_stores(judged) -> None:
    with pytest.raises(StoreMismatch, match="another corpus"):
        sealing.manifest_inputs(judged.stage, corpus_fingerprint="another-corpus")
    (judged.stage / "../golden/v3.yaml").write_text("questions: [edited]\n", encoding="utf-8")
    with pytest.raises(StoreMismatch, match="freeze point 2"):
        sealing.manifest_inputs(judged.stage, corpus_fingerprint=FINGERPRINT)


def test_the_manifest_needs_both_stores_sealed(toy) -> None:
    with pytest.raises(StoreMismatch, match="store/judging/SEALED.json doesn't exist"):
        sealing.manifest_inputs(toy.stage, corpus_fingerprint=FINGERPRINT)


# ---------------------------------------------------------------------------------------------------- git


def test_each_authorization_names_its_list_by_phase() -> None:
    # A record names only its list's file name, so verify reads the list by the record's phase (cli4.REQUEST_LISTS).
    assert sealing.AUTHORIZED_LISTS == {phase: path.relative_to(cli4.STAGE).as_posix()
                                        for phase, path in cli4.REQUEST_LISTS.items()}


def head(repo: Path) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True,
                          text=True).stdout.strip()


def test_origin_reads_a_list_at_a_commit_and_whether_the_commit_is_pushed(tmp_path: Path) -> None:
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "--bare", "-b", "main", str(origin))
    repo = tmp_path / "repo"
    stage = repo / "Project" / "Stage 4"
    (stage / "plan").mkdir(parents=True)
    (stage / "plan" / "requests.jsonl").write_text("{\"line\": 1}\n", encoding="utf-8")
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "the list")
    git(repo, "remote", "add", "origin", str(origin))
    git(repo, "push", "-u", "origin", "main")
    first = head(repo)
    (stage / "plan" / "requests.jsonl").write_text("{\"line\": 2}\n", encoding="utf-8")
    git(repo, "commit", "-am", "another list, not pushed")
    second = head(repo)
    real = sealing.Origin(stage)
    real.check_remote()
    assert real.show(first, "plan/requests.jsonl") == b"{\"line\": 1}\n"
    assert real.show(second, "plan/requests.jsonl") == b"{\"line\": 2}\n"
    assert real.show(first, "plan/judge-requests.jsonl") is None
    assert real.show("--output=x", "plan/requests.jsonl") is None  # never passed to git as an option
    assert real.is_ancestor(first) and not real.is_ancestor(second)
    assert not real.is_ancestor("f" * 40)
    git(repo, "push", "origin", "main")
    assert real.is_ancestor(second)


@pytest.mark.parametrize("value", ["NaN", "sNaN"])
def test_a_judging_ledger_copy_number_that_cant_be_ordered_is_listed(value: str, judged) -> None:
    def change(events):
        [e for e in events if e["event"] == "settle" and e["group"].startswith("judging-")][-1]["cost"] = value
        return events

    rewrite_ledger_copy(judged, change, "judging")
    for offline in (True, False):
        assert mismatches(judged, ["judging"], offline) == [
            "store/judging/SEALED.json's budget_refused list can't be checked (InvalidOperation: "
            "[<class 'decimal.InvalidOperation'>])"]
