"""Stage 4's sealed stores (PLAN.md, "Freeze points" and "Reproducibility"). Registered by cli.py. None calls the
API or reads the key.

  store seal --phase generation|judging    a phase's records, ledger and authorization records -> store/<phase>/
  store verify [--phase P] [--offline]     every check raglab/sealing.py makes; each mismatch is listed
  store copy-ledger [--out results]        the ledger and its authorization records, beside the results

`store seal` needs freeze point 2 on origin/main (for judging, 3 and 4 too), a
pilot report that agrees with it, and a phase with nothing reserved, sent or
unknown and no flag waiting (sealing.seal_store). It writes nothing until every
check has passed, and never replaces a SEALED.json, here or on origin/main, with
other bytes. Commit store/<phase>/ with its freeze point (3 or 5) once
`store verify` passes.

`store verify` first checks that the local origin/main is what GitHub holds,
then reads origin/main and git's history too; with --offline (the rebuild
test) it reads only the working tree (sealing.verify_store). With no --phase
it verifies the generation store, and the judging store once one is sealed.

`store copy-ledger` runs for the results (freeze point 6), once freeze point 5
is pushed and nothing is still in flight (sealing.copy_ledger).

The judging store is rebuilt from the golden judging world, which comes with
`judge plan --set golden`; until then `judging_world` refuses. The commands
print counts and SHA-256s, never a key, an HMAC or an authorization record.
Each step reaches git, the corpus and the code through the hooks below, which
tests replace.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

import typer
from rich.markup import escape

from raglab import cli4

if TYPE_CHECKING:
    from raglab.sealing import Built, JudgingWorld, Origin

store_app = typer.Typer(help="The sealed stores: seal a phase, verify the stores, copy the ledger with the results "
                             "(no API).", no_args_is_help=True)

COMMITTED_AT = {"generation": 3, "judging": 5}  # the freeze point each store is committed with (raglab/freeze.py)


def stage_dir() -> Path:
    """The stage folder: store/, plan/, PLAN.md and freeze point 2's files are read relative to it."""
    return cli4.STAGE


def origin_main() -> Origin:
    """origin/main and git's history as the freeze points read them (raglab/freeze.py)."""
    from raglab.sealing import Origin

    return Origin(stage_dir())


def generation_built() -> Built:
    """Every golden generation request rebuilt from the corpus and the code, by custom_id."""
    from raglab.sealing import golden_built

    return golden_built()


def judging_world() -> JudgingWorld:
    """The golden judging world: each judge request rebuilt from the sealed answers, what its output quotes, its
    check and the judgments budget-refused (sealing.JudgingWorld). sealing.seal_store and verify_store use it too
    when they are given none (sealing.golden_judging). It comes with `judge plan --set golden` (the next
    milestone); until then the judging store is neither sealed nor verified."""
    from raglab.sealing import SealError

    raise SealError("the judging store needs the golden judging world that `judge plan --set golden` brings (the "
                    "next milestone): seal and verify it with the code that has the golden judge commands")


def corpus_fingerprint() -> str:
    """The corpus fingerprint corpus.lock.json pins."""
    from raglab.sealing import pinned_fingerprint

    return pinned_fingerprint()


def _errors() -> tuple[type[Exception], ...]:
    """What a store command stops on with its message, each saying what to do instead."""
    from raglab.corpus import CorpusError
    from raglab.freeze import FreezeError
    from raglab.golden import GoldenError
    from raglab.ledger import LedgerError
    from raglab.models import ModelError
    from raglab.retrieval import RetrievalError
    from raglab.store import StoreError

    return (ValueError, OSError, KeyError, ArithmeticError, FreezeError, LedgerError, StoreError, ModelError,
            RetrievalError, GoldenError, CorpusError)


def _said(e: Exception) -> str:
    """A refusal's message; a ledger number that isn't one (decimal.InvalidOperation) names only its class."""
    if isinstance(e, ArithmeticError):
        return ("the ledger holds a cost or a bound that isn't a number: inspect data/api/ledger.jsonl and its "
                "mirror before anything else; nothing was written")
    return str(e)


def _phase(phase: str) -> None:
    from raglab.sealing import PHASES

    if phase not in PHASES:
        cli4._fail(f"--phase must be one of {', '.join(PHASES)}, not {phase!r}")


def _summary(sealed: Mapping) -> str:
    """A sealed store in counts: what it holds against its request list, and what the list leaves unanswered."""
    counts, listed = sealed["counts"], sealed["request_list"]
    if sealed["phase"] == "generation":
        by = counts["by_condition"]
        unanswered = f"{len(sealed['errored'])} errored"
    else:
        by = counts["by_judge"]
        unanswered = f"{len(sealed['budget_refused'])} judgments budget-refused"
    shown = ", ".join(f"{k} {n}" for k, n in by.items()) or "none"
    return (f"{sealed['store']['records']} records of the {listed['lines']} lines in {listed['path']} ({shown}); "
            f"{unanswered}; {counts['duplicates']} duplicate attempt(s); ledger {sealed['ledger']['events']} events; "
            f"{sealed['authorizations']['records']} authorization records")


@store_app.command("seal")
def store_seal(phase: str = typer.Option(..., "--phase", help="generation (freeze point 3) or judging (freeze point "
                                                               "5)")) -> None:
    """Seal a phase's store under store/<phase>/. No API key.

    Its records, the ledger as it stands and the authorization records the ledger names, each checked against the
    request list, the code and the ledger first: nothing is written unless every check passes."""
    from raglab.sealing import SEALED_FILE, pretty, seal_store

    _phase(phase)
    try:
        sealed = seal_store(phase, stage_dir(), cli4.api_dir(), origin=origin_main(), built=generation_built,
                            judging=judging_world, corpus_fingerprint=corpus_fingerprint())
    except _errors() as e:
        cli4._fail(_said(e))
    folder = f"store/{phase}/"
    cli4.console.print(f"sealed {folder}: {escape(_summary(sealed))}")
    cli4.console.print(f"{SEALED_FILE} sha256 {hashlib.sha256(pretty(sealed)).hexdigest()}")
    cli4.console.print(f"next: `store verify`, then commit {folder} in freeze point {COMMITTED_AT[phase]} "
                       "(raglab/freeze.py lists its files) and push it")


@store_app.command("verify")
def store_verify(phase: str | None = typer.Option(None, "--phase", help="generation or judging (default: every "
                                                                        "store sealed)"),
                 offline: bool = typer.Option(False, "--offline", help="read only the working tree, never "
                                                                       "origin/main or git's history (the rebuild "
                                                                       "test)")) -> None:
    """Check the sealed stores and list every mismatch. No API key.

    Each store is checked against its SEALED.json, the pinned corpus, the code and, unless --offline, origin/main
    and git's history."""
    from raglab.sealing import verify_store

    if phase is not None:
        _phase(phase)
    try:
        verified = verify_store(stage_dir(), [phase] if phase else None, offline, origin=origin_main(),
                                built=generation_built, judging=judging_world, corpus_fingerprint=corpus_fingerprint())
    except _errors() as e:
        cli4._fail(_said(e))
    for name, sealed in verified.items():
        cli4.console.print(f"store/{name}/ verified: {escape(_summary(sealed))}")
    cli4.console.print("checked against the working tree only (offline)" if offline else
                       "checked against the working tree, origin/main and git's history")


@store_app.command("copy-ledger")
def store_copy_ledger(out: Path = typer.Option(Path("results"), "--out", help="the results folder, relative to "
                                                                              "the stage folder")) -> None:
    """Copy the ledger and the authorization records it names beside the results. No API key.

    It writes ledger.jsonl and authorizations.json under --out (freeze point 6), once freeze point 5 is pushed and
    nothing is in flight."""
    from raglab.sealing import copy_ledger

    folder = out if out.is_absolute() else stage_dir() / out
    try:
        copied = copy_ledger(stage_dir(), folder, cli4.api_dir(), origin=origin_main())
    except _errors() as e:
        cli4._fail(_said(e))
    ledger, records = copied["ledger"], copied["authorizations"]
    cli4.console.print(f"wrote {escape(ledger['file'])}: {ledger['events']} events, the first "
                       f"{ledger['sealed_events']} as freeze point 5 sealed them")
    cli4.console.print(f"ledger sha256 {ledger['sha256']}")
    cli4.console.print(f"wrote {escape(records['file'])}: {records['records']} authorization records")
    cli4.console.print(f"authorizations sha256 {records['sha256']}")
    cli4.console.print("commit both with the results; `store verify` checks the copy")
