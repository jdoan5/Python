"""`store seal`, `store verify` and `store copy-ledger` on the toy stores (raglab/cli4_store.py).

No API, no network, no git and no key: the stage, origin/main, the requests
rebuilt, the judging world and the corpus fingerprint reach the commands
through cli4_store's hooks. What each check catches is tested on the library
(tests/test_sealing.py, tests/test_sealing_verify.py); here, that each command
runs them, prints counts and SHA-256s only, and refuses with exit code 1 and a
message saying what to do instead, writing nothing.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from raglab import cli, cli4, cli4_store, llm
from raglab.authorize import record_sha256
from tests.sealed_toy import FINGERPRINT, file_sha256, open_ledger, planned, toy_generation, toy_judging, unsent_line

runner = CliRunner()
JUDGING_WORLD = cli4_store.judging_world  # the hook's own default, before any test replaces it


@pytest.fixture
def env(tmp_path: Path, monkeypatch):
    """The toy golden generation run, freeze point 2 pushed, reached through the hooks; the working directory is
    elsewhere, so nothing can land beside the tests."""
    toy = toy_generation(tmp_path / "root", cli4.api_dir())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli4, "console", Console(width=250))
    monkeypatch.setattr(cli4_store, "stage_dir", lambda: toy.stage)
    monkeypatch.setattr(cli4_store, "origin_main", lambda: toy.origin)
    monkeypatch.setattr(cli4_store, "generation_built", lambda: toy.built)
    monkeypatch.setattr(cli4_store, "judging_world", lambda: toy.world)
    monkeypatch.setattr(cli4_store, "corpus_fingerprint", lambda: FINGERPRINT)
    return toy


@pytest.fixture
def judged(env):
    """The generation store sealed through the command, then judged (freeze points 3 and 4 pushed)."""
    assert store("seal", "--phase", "generation").exit_code == 0
    return toy_judging(env)


@pytest.fixture
def results(judged):
    """Both stores sealed through the command and freeze point 5 pushed: the ledger may be copied."""
    assert store("seal", "--phase", "judging").exit_code == 0
    judged.origin.push_point(5)
    return judged


def store(*args: str):
    return runner.invoke(cli.app, ["store", *args])


def said(r) -> str:
    return " ".join(r.output.split())  # Rich wraps a long path


def files(stage: Path) -> dict[str, bytes]:
    """Every file beside the toy's tests (the stage and golden/), by path: a refused command changes none."""
    return {p.relative_to(stage.parent).as_posix(): p.read_bytes() for p in sorted(stage.parent.rglob("*"))
            if p.is_file()}


def no_secret_shown(r, toy) -> None:
    for record in toy.authorizations:
        assert record["hmac"] not in r.output and record_sha256(record) not in r.output


# ---------------------------------------------------------------------------------------------------- what runs


def test_the_command_line_lists_store_and_its_commands() -> None:
    r = runner.invoke(cli.app, ["--help"])
    assert r.exit_code == 0 and "store" in r.output
    r = runner.invoke(cli.app, ["store", "--help"])
    assert r.exit_code == 0 and all(c in r.output for c in ("seal", "verify", "copy-ledger"))
    assert "--phase" in runner.invoke(cli.app, ["store", "seal", "--help"]).output
    r = runner.invoke(cli.app, ["store", "verify", "--help"])
    assert "--phase" in r.output and "--offline" in r.output
    assert "--out" in runner.invoke(cli.app, ["store", "copy-ledger", "--help"]).output


def test_store_seal_then_verify_the_generation_store(env) -> None:
    r = store("seal", "--phase", "generation")
    assert r.exit_code == 0, r.output
    sealed = env.stage / "store" / "generation" / "SEALED.json"
    data = json.loads(sealed.read_text(encoding="utf-8"))
    assert f"SEALED.json sha256 {file_sha256(sealed)}" in r.output
    assert (f"sealed store/generation/: {data['store']['records']} records of the 9 lines in plan/requests.jsonl"
            in said(r))
    assert "1 errored; 1 duplicate attempt(s)" in said(r) and "commit store/generation/ in freeze point 3" in said(r)
    no_secret_shown(r, env)
    r = store("verify")
    assert r.exit_code == 0, r.output
    assert "store/generation/ verified" in r.output and "store/judging/" not in r.output
    assert "origin/main and git's history" in r.output
    r = store("verify", "--offline")
    assert r.exit_code == 0 and "working tree only (offline)" in r.output, r.output
    no_secret_shown(r, env)


def test_store_seal_then_verify_the_judging_store(judged) -> None:
    r = store("seal", "--phase", "judging")
    assert r.exit_code == 0, r.output
    data = json.loads((judged.stage / "store" / "judging" / "SEALED.json").read_text(encoding="utf-8"))
    assert f"{len(data['budget_refused'])} judgments budget-refused" in said(r) and data["budget_refused"]
    assert "commit store/judging/ in freeze point 5" in said(r)
    no_secret_shown(r, judged)
    r = store("verify")  # judging is verified once its store exists
    assert r.exit_code == 0 and "store/generation/ verified" in r.output and "store/judging/ verified" in r.output
    r = store("verify", "--phase", "judging", "--offline")
    assert r.exit_code == 0 and "store/generation/" not in r.output, r.output


def test_store_copy_ledger_writes_the_copy_beside_the_results(results, tmp_path: Path) -> None:
    r = store("copy-ledger")  # --out results, relative to the stage folder, not the working directory
    assert r.exit_code == 0, r.output
    out = results.stage / "results"
    sealed = (results.stage / "store" / "judging" / "ledger.jsonl").read_bytes().count(b"\n")
    events = (out / "ledger.jsonl").read_bytes().count(b"\n")
    assert f"wrote results/ledger.jsonl: {events} events, the first {sealed} as freeze point 5 sealed them" in said(r)
    assert f"ledger sha256 {file_sha256(out / 'ledger.jsonl')}" in r.output
    assert f"authorizations sha256 {file_sha256(out / 'authorizations.json')}" in r.output
    assert not (tmp_path / "results").exists()
    no_secret_shown(r, results)
    r = store("verify")
    assert r.exit_code == 0, r.output


def test_the_worlds_are_built_only_when_their_phase_is_checked(results, monkeypatch) -> None:
    def never():
        raise AssertionError("built for a phase that isn't checked")

    monkeypatch.setattr(cli4_store, "generation_built", never)
    assert store("verify", "--phase", "judging").exit_code == 0
    shutil.rmtree(results.stage / "store" / "judging")  # no judging store, here or on origin/main
    for rel in [rel for rel in results.origin.pushed if rel.startswith("store/judging/")]:
        del results.origin.pushed[rel]
    monkeypatch.setattr(cli4_store, "judging_world", never)
    monkeypatch.setattr(cli4_store, "generation_built", lambda: results.built)
    r = store("verify")
    assert r.exit_code == 0 and "store/judging/" not in r.output, r.output


def test_no_store_command_reads_a_key(env, monkeypatch) -> None:
    def keychain():
        raise AssertionError("a store command read the key")

    monkeypatch.setattr(llm, "keychain_key", keychain)
    assert store("seal", "--phase", "generation").exit_code == 0
    toy_judging(env)
    for args in (("seal", "--phase", "judging"), ("verify",), ("verify", "--offline")):
        r = store(*args)
        assert r.exit_code == 0, (args, r.output)
    env.origin.push_point(5)
    assert store("copy-ledger").exit_code == 0


# ---------------------------------------------------------------------------------------------------- refusals


def _changed_after_its_push(toy, monkeypatch=None) -> None:
    (toy.stage / "../golden/v3-keys.json").write_text("{\"edited\": true}\n", encoding="utf-8")


def _sealed_then_pushed_otherwise(toy, monkeypatch) -> None:
    assert store("seal", "--phase", "generation").exit_code == 0
    toy.origin.pushed["store/generation/SEALED.json"] = "0" * 64


def _judged_without_its_world(toy, monkeypatch) -> None:
    assert store("seal", "--phase", "generation").exit_code == 0
    toy_judging(toy)
    monkeypatch.setattr(cli4_store, "judging_world", JUDGING_WORLD)


def _judging_still_out(toy, monkeypatch) -> None:
    assert store("seal", "--phase", "generation").exit_code == 0
    toy_judging(toy)
    with open_ledger(toy.api) as ledger:
        group = ledger.reserve("judging", "batch", [planned(unsent_line(toy))], record_sha256(toy.authorizations[3]))
        ledger.mark_sent(group, batch_id="msgbatch_toy_late")


SEAL_REFUSALS = {  # case: (prepare, phase, what the refusal says)
    "an unknown phase": (None, "pilot", "--phase must be one of generation, judging, not 'pilot'"),
    "a freeze point 2 file changed after its push": (_changed_after_its_push, "generation",
                                                     "needs freeze point 2 on origin/main"),
    "a SEALED.json on origin/main with other bytes": (_sealed_then_pushed_otherwise, "generation",
                                                      "SEALED.json is on origin/main with other content"),
    "judging before the golden judging world exists": (_judged_without_its_world, "judging",
                                                       "needs the golden judging world that `judge plan --set golden` "
                                                       "brings"),
    "a judging request still out": (_judging_still_out, "judging", "1 judging request(s) are still reserved, sent or "
                                                                   "unknown"),
}


@pytest.mark.parametrize("case", list(SEAL_REFUSALS))
def test_store_seal_refuses_and_writes_nothing(case: str, env, monkeypatch) -> None:
    prepare, phase, message = SEAL_REFUSALS[case]
    if prepare is not None:
        prepare(env, monkeypatch)
    before = files(env.stage)
    r = store("seal", "--phase", phase)
    assert r.exit_code == 1 and message in said(r), r.output
    assert files(env.stage) == before


def _sealed_then_edited(toy, monkeypatch) -> None:
    assert store("seal", "--phase", "generation").exit_code == 0
    _changed_after_its_push(toy)


def _sealed_then_stale(toy, monkeypatch=None) -> None:
    assert store("seal", "--phase", "generation").exit_code == 0
    toy.origin.stale = True


VERIFY_REFUSALS = {  # case: (prepare, arguments, what the refusal says)
    "an unknown phase": (None, ("--phase", "pilot"), "--phase must be one of generation, judging, not 'pilot'"),
    "nothing sealed yet": (None, (), "store/generation/SEALED.json doesn't exist: seal the store (store seal --phase "
                                     "generation)"),
    "a file changed since it was sealed": (_sealed_then_edited, ("--offline",),
                                           "../golden/v3-keys.json isn't the file store/generation/SEALED.json "
                                           "records"),
    "a local origin/main behind GitHub's": (_sealed_then_stale, (), "isn't what GitHub holds: fetch first"),
    "judging before the golden judging world exists": (_judged_without_its_world, ("--phase", "judging"),
                                                       "needs the golden judging world"),
}


@pytest.mark.parametrize("case", list(VERIFY_REFUSALS))
def test_store_verify_refuses_with_every_mismatch_and_writes_nothing(case: str, env, monkeypatch) -> None:
    prepare, args, message = VERIFY_REFUSALS[case]
    if prepare is not None:
        prepare(env, monkeypatch)
    before = files(env.stage)
    r = store("verify", *args)
    assert r.exit_code == 1 and message in said(r), r.output
    if case in ("nothing sealed yet", "a file changed since it was sealed"):
        assert "Restore what changed from origin/main" in said(r)  # what to do instead
    assert files(env.stage) == before


def test_a_stale_origin_main_doesnt_stop_the_offline_rebuild(env) -> None:
    _sealed_then_stale(env)
    assert store("verify", "--offline").exit_code == 0


COPY_REFUSALS = {  # case: (prepare, --out, what the refusal says)
    "before freeze point 5 is pushed": (lambda toy: toy.origin.pushed.pop("store/judging/SEALED.json"), None,
                                        "needs freeze point 5 on origin/main"),
    "a request still out": ("still out", None, "request(s) are still reserved, sent or unknown"),
    "a folder outside the stage": (None, "outside", "isn't in the stage folder"),
    "a sealed store's folder": (None, "store/judging", "holds the sealed stores, which never change"),
}


@pytest.mark.parametrize("case", list(COPY_REFUSALS))
def test_store_copy_ledger_refuses_and_writes_nothing(case: str, results, tmp_path: Path) -> None:
    prepare, out, message = COPY_REFUSALS[case]
    if prepare == "still out":
        with open_ledger(results.api) as ledger:
            group = ledger.reserve("judging", "batch", [planned(unsent_line(results))],
                                   record_sha256(results.authorizations[3]))
            ledger.mark_sent(group, batch_id="msgbatch_toy_late")
    elif prepare is not None:
        prepare(results)
    args = () if out is None else ("--out", str(tmp_path / "elsewhere") if out == "outside" else out)
    before = files(results.stage)
    r = store("copy-ledger", *args)
    assert r.exit_code == 1 and message in said(r), r.output
    assert files(results.stage) == before and not (tmp_path / "elsewhere").exists()


def test_a_ledger_number_that_isnt_one_stops_store_seal_with_a_message(env) -> None:
    path = cli4.api_dir() / "ledger.jsonl"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    next(e for e in events if e["event"] == "settle")["cost"] = "abc"
    raw = "".join(json.dumps(e, sort_keys=True, separators=(",", ":")) + "\n" for e in events).encode("utf-8")
    for copy in (path, Path(os.environ["RAGLAB_LEDGER_MIRROR"])):
        copy.write_bytes(raw)
    before = files(env.stage)
    r = store("seal", "--phase", "generation")
    assert r.exit_code == 1 and isinstance(r.exception, SystemExit), r.output
    assert "isn't a number" in said(r) and files(env.stage) == before
