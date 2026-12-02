# RAG Eval Lab — Stage 4: answers with enforced citations

In progress. The pre-registered plan is [PLAN.md](PLAN.md); the results, the
tables and the chart land here when the stage is done.

## Deviations from the plan

The plan asks for every change to it, or to frozen code, after freeze point 1,
bug fixes included, with its date, reason and effect on link 1's difference
and verdict. Freeze point 1 is commit `a6b3acc0`, where the pilot's first
authorization was given on 2026-12-02. Dates are US Eastern time.

| change | why | effect on link 1 |
|---|---|---|
| Freeze point 1 (`a6b3acc0`, 2026-12-02) carries one change made after the plan's account of what ran before it, which ends on 2026-11-22: `authorize._read_tty` reads the terminal unbuffered, as the standard library's `getpass` does, with a test on a real pseudo-terminal. It is part of freeze point 1, not a change after it; it is listed so the record is complete. | The first `budget authorize --phase pilot` failed on macOS before it showed its phrase: a terminal can't seek, and the old code opened it in a mode that needs seeking. No authorization was recorded then. | none |
| 2026-12-02. Fixed after freeze point 1: token counting waits out transient failures. `plan4.count_one`, which `count_all` calls, waits as long as a 429's `retry-after` asks (a minute without one), up to 10 times per count, and retries a server error or a dropped connection after the runner's backoff (2, 4, 8, 16, 32 seconds); before, any of these stopped the command. `llm.retry_after_seconds` reads `retry-after` leniently (seconds or an HTTP date; a value that can't be read, isn't finite or isn't positive gives the caller's default wait; capped at 300 seconds). Every wait, and progress on counts of 100 or more distinct requests, is printed by `gen plan --count`, `gen submit`, `gen smoke`, `gen timing` and `judge submit`. Changed: `raglab/plan4.py`, `raglab/llm.py`, `raglab/cli4.py`, `raglab/cli4_judge.py`; tests added in `tests/test_plan4.py`, `tests/test_runner.py` and `tests/test_cli4.py`, including one that checks every count finishes before the first reservation. Nothing else under `raglab/` changed since `a6b3acc0`. | The pilot's first `gen submit` began counting the 120 distinct bodies of its 132 batch requests (each question's two `hhr-4.8k-med` samples share one), one call per body back to back, and the organization's limit of 100 count requests a minute refused it (HTTP 429). No billed request had been reserved or sent: counting comes first, and it is free. The SDK's own retries are off so that every billed attempt passes through the ledger; the runner already waited out rate limits on standard calls, but counting had no such wait. A `retry-after` that wasn't a plain number would have made a never-billed 429 on a standard call look like an interrupted send, left counted at its bound. | none on link 1's difference or verdict: a count is never billed, the counts are the same numbers, and no request, response, price or score changes. |

Because an authorization lapses when HEAD moves, the pilot was authorized a
second time, at the commit that carries the entry above. Freeze point 1 stays
`a6b3acc0`; the ledger shows the smoke test's 5 calls under the first
authorization and every later pilot call under the second. The smoke test's
output, `pilot/SMOKE.json` (no documentation text), is committed with that
entry, before any pilot batch is paid for.
