# RAG Eval Lab — Stage 5: a free regression gate

Stage 3 measured which retrieval pipeline works best on 98 labelled
questions. Stage 4's [plan](../Stage%204/PLAN.md) carried its pick forward:
heading chunks, hybrid retrieval and reranking, at a 4,800-character prompt
budget ("hhr"). Stage 5 keeps those numbers from quietly regressing.

On every pull request and push to `main` that touches this project, a GitHub
Actions workflow runs the tests and a **retrieval gate**. The gate scores hhr
and Stage 3's baseline on the 98 golden questions and compares the results
with the numbers Stage 3 committed.

The gate is free to run: CPU only, no API key or other secret in GitHub, no
LLM call. That is also its limit. It checks retrieval, not answers (see
[what was dropped](#what-was-dropped-and-why)).

## What the gate checks

- **Two configurations:**
  - heading+hybrid+rerank (hhr), the pipeline Stage 4's plan hands on;
  - Stage 3's baseline, RAG Mini Chat as it shipped: paragraph chunks,
    TF-IDF, no breadcrumb. Its chunker and retriever are shared code that hhr
    never runs, so a change there can't regress unseen.
- **Stage 3's own code and labels.** Apart from the new `gate.py`, the
  command line and the version string, every `raglab` module is
  byte-identical to Stage 3's, and a test checks it. The labels are
  `golden/v2.yaml`, as in Stage 3.
- **Five metrics,** Stage 3's headline set. Recall@5, MRR@10 and nDCG@10 say
  how well the answering sections are ranked. Recall and mean coverage in
  4.8k chars say what a 4,800-character prompt receives, the budget hhr
  carries into Stage 4. Code computes all five from fixed labels, so no judge
  is needed.
- **Every question.** Each question's five values are compared too. Every one
  that moved is listed, whether or not the gate fails.
- **The inputs.** `gate/expected.json` records the corpus fingerprint, the
  SHA-256 of the golden set and of `models.lock.json`, and the budget. If any
  of them differs, the gate stops rather than compare numbers that no longer
  apply.
- **The expectations themselves.** Every stored value must be a number from 0
  to 1, and each stored mean must equal the mean of its per-question values
  to within rounding. A damaged file stops the gate (exit 2) instead of
  reading as a pass or a regression.

Exit codes:

- **0:** passed, improvements included;
- **1:** a regression beyond the tolerance;
- **2:** the gate could not compare: missing or damaged expectations, changed
  inputs, no corpus, or no models when a vector or score isn't cached. In
  Actions, the reason goes to the run's summary page too.

## The numbers it expects

From `gate/expected.json`. `raglab gate derive` wrote it from Stage 3's
committed `results/` (run `20261121-163240-25ad5ed6`). A test re-derives it
from the run it names and requires the committed file byte for byte, and
another requires this table to match it.

| configuration | Recall@5 | MRR@10 | nDCG@10 | Recall in 4.8k chars | Mean coverage in 4.8k chars |
|---|---:|---:|---:|---:|---:|
| heading+hybrid+rerank | 0.618219 | 0.705863 | 0.605674 | 0.647049 | 0.583557 |
| baseline (RAG Mini Chat) | 0.258060 | 0.279146 | 0.243197 | 0.671689 | 0.231092 |

These are the means in Stage 3's `results/summary.json`; its README rounds
them to two places (hhr's MRR@10 is the 0.71 there). The file also holds
every question's five values for both configurations, from
`results/questions.jsonl`.

The gate reproduced every number exactly, with no question changed, on the
Apple M5 Max that produced Stage 3's results, in the environment its manifest
records. It did so twice: with the vector caches filled, and from an empty
cache.

## The tolerance

Each headline metric is a mean over the 98 questions of a per-question value
between 0 and 1. One question can therefore move any of them by at most
1/98 = 0.0102. That is the tolerance: a mean may fall by up to one question's
worth and the gate still passes. A larger fall fails it.

**Why allow anything.** CI runs on Linux x86_64, but the expectations come
from macOS arm64. Stage 3 promises byte-identical results only on the
environment it recorded. Elsewhere the last float bits can differ, and two
chunks whose scores are close enough can swap. A swap of a question's first
two sections moves its MRR@10 from 1 to 0.5, and the mean by 0.0051.

**How likely a swap is.** What Stage 3 measured suggests swaps are rare for
these two configurations, but doesn't rule them out:

- Its diagnostics (`results/summary.json`) found no two adjacent scores among
  either configuration's first ten chunks within 1e-6 of each other without
  being equal, on any question. They look no deeper, and the baseline's
  paragraph chunks are short, so its 4,800-character window reaches well past
  ten of them.
- Exact ties set the order of two of the first five chunks for no question
  under hhr, and for 39% of questions under the baseline. The baseline orders
  them by corpus position, and a tie stays a tie only if both scores come out
  identical on the other machine too.
- In 20 runs that moved every model score by one float32 unit in the last
  place, hhr's top 10 never changed (`results/perturbation.json`). Other
  hardware can differ by more than one unit.

**Rounding.** Values are stored to six decimal places, so a difference of up
to 2e-6 counts as rounding, not change.

**What it costs.** A real regression of up to one question's worth per
metric passes, such as one question losing every answer, though each change
is listed. For scale, Stage 3 found that 98 questions resolve differences of
about 0.08–0.11 MRR@10.

## What was dropped, and why

Stage 4's plan lists what Stage 5 inherits. Its golden run (98 questions,
generated answers, LLM judges) was not made: Stage 4 ships its 12-question
pilot instead. Stage 5 was also to be free, with no API key in GitHub. These
are the deviations from the plan:

| the plan: Stage 5 inherits | Stage 5 | why |
|---|---|---|
| hhr-4.8k-med | hhr's retrieval at the 4,800-character budget; no answers are generated | generating answers needs the API and a key in CI |
| the judge-free metrics and the code gate as the per-PR check | the five retrieval metrics on the 98 golden questions | the judge-free metrics and the code gate score generated answers, and none exist in CI |
| the measured cost of judging 98 answers as the nightly budget | no nightly judged run | the golden run that would have measured that cost was not made, and judging needs a key and money |
| the run-to-run flip rate as the gate's tolerance | one question's worth per metric (1/98) | the flip rate comes from repeated golden runs, which were not made. Retrieval repeats exactly on one machine, so the tolerance only has to absorb differences between machines |

So answer quality is not gated: support, correctness and citations. Stage
4's pilot measured those on 12 questions only.

## Run it locally

Set up the environment as Stage 3's README describes. Then, from `Stage 5`:

```bash
../.venv/bin/python -m raglab corpus fetch
```

```bash
../.venv/bin/python -m raglab models fetch
```

```bash
../.venv/bin/python -m raglab gate run
```

`gate run` prints the ten means against their expected values, then the
questions that moved: 40 changes in full, those under a failing mean first
and then the largest, and a count of the rest. With `GITHUB_STEP_SUMMARY` set,
as in Actions, it also appends the report as Markdown to the run's summary
page, with every change listed (past the first 40, in a collapsed section).
When it can't compare, it writes the reason there instead.

The other commands:

```
../.venv/bin/python -m pytest -q             # 414 tests; those needing the corpus or the models skip without them
../.venv/bin/python -m raglab gate derive    # rewrites gate/expected.json from ../Stage 3/results
```

On the M5 Max, `gate run` took 1.5 s with the vector caches filled and 101 s
from an empty cache, timed once each. The tests took about a minute with the
caches filled.

To change the expectations on purpose, after improving retrieval say, commit
the run they come from with them. On the recorded environment, write a run
into this stage (`eval run --out results`) and derive from it (`gate derive
--results results`). Then commit `results/` (its `manifest.json`,
`summary.json` and `questions.jsonl`), `gate/expected.json` and the change in
one pull request, so the review shows all three. The test that re-derives
`expected.json` reads the run it names, so that run must be committed, not
left in the git-ignored `runs/`. The means table above must be updated too; a
test checks it.

## The workflow

[`.github/workflows/rag-eval-lab.yml`](../../../.github/workflows/rag-eval-lab.yml),
at the repository root:

- **When:** pull requests and pushes to `main` that touch
  `Python Project 8/RAG Eval Lab/` or the workflow itself, and by hand
  (`workflow_dispatch`). A newer push to a pull request cancels its older
  run; a run on `main` is never cancelled once started.
- **Where:** `ubuntu-24.04` with Python 3.14. CPU-only PyTorch comes from the
  PyTorch index, then the rest of `requirements.txt` from PyPI, all as wheels,
  at the versions [`ci-constraints.txt`](ci-constraints.txt) pins: those Stage
  3's results were computed with, as `gate/expected.json` records them. A test
  checks that the two agree.
- **Steps:**
  1. fetch the corpus and the models, each only if the cached copy doesn't
     verify against its lock, with one retry a minute later;
  2. run the tests, but for two (below), with `RAGLAB_REQUIRE_CORPUS=1` and
     `RAGLAB_REQUIRE_MODELS=1`, so a missing input fails instead of skipping;
  3. run the gate. It runs even when a test failed, so both results show.
- **Tests that skip there.** Four tests require byte-identical results, so
  they run only on the recorded environment. Three compare with Stage 3's or
  Stage 2's committed numbers, or with the pool Stage 3 drew from rankings
  computed there; the fourth compares the cache with the models bit for bit.
  Elsewhere they skip, and the reason names each difference, such as
  `platform Linux x86_64 here, Darwin arm64 recorded`. A fifth, the
  cold-cache test, runs only when `RAGLAB_COLD=1`, as in Stage 3.
- **Tests left out of CI.** Two tests in `tests/test_evaluate.py` run only
  locally (the workflow passes `--deselect`):
  `test_real_scores_are_bounded_and_rankings_are_real_sections` and
  `test_the_real_evaluation_reproduces_byte_for_byte`. They score all 35
  configurations with the real models. From an empty cache, that means
  computing nearly every vector and score the local cache holds (20,962 and
  76,950). What CI runs computes 1,637 vectors and 9,947 scores, mostly
  hhr's.
- **Caches:** pip's, through `actions/setup-python`, and `data/`: the docs,
  the models, and the vector and score caches, 285.5 MB on the M5 Max. The data
  cache's key has three parts:
  - the OS;
  - the installed versions of the five libraries every cached number depends
    on (torch, transformers, sentence-transformers, tokenizers, safetensors);
  - a hash of `corpus.lock.json`, `models.lock.json`, `requirements.txt`,
    `ci-constraints.txt`, this stage's `raglab/*.py` and the golden sets,
    which decide what gets embedded and scored.

  When the key misses, the newest cache with the same OS and library versions
  is restored, and the run saves an updated one. The data cache is saved only
  after the tests and the gate have run.
- **Time, estimated:** no run on GitHub has been timed yet.
  - From an empty cache, the real-model tests CI runs took 116 s on the M5
    Max, and the gate 1.5 s after them (Linux simulated, timed once). A 4-vCPU
    Linux runner may be 3–6 times slower at this one-text-at-a-time
    inference, so with installs and downloads such a run should take roughly
    10–20 minutes.
  - With the cache restored, roughly 5–10 minutes, mostly installs.
  - The job times out at 90 minutes. A run that times out saves no cache, so
    the limit leaves a wide margin.

  With the versions pinned, the cache starts empty again only when the pin of
  one of those five libraries changes.

### Security choices

- **A read-only token, and no secrets.** `permissions: contents: read` covers
  the whole workflow. It is triggered by `pull_request`, never
  `pull_request_target`, so a fork's pull request runs with that read-only
  token.
- **No token left behind.** `actions/checkout` runs with
  `persist-credentials: false`, so the token isn't kept in the checkout's git
  config.
- **Pinned actions.** Every action is pinned by full commit SHA, with its
  version in a comment:
  - `actions/checkout` v7.0.1;
  - `actions/setup-python` v7.1.0;
  - `actions/cache` v6.1.0 (its restore and save actions).

  A `github-actions` entry in `.github/dependabot.yml` opens pull requests
  that move the pins, weekly.
- **Wheels only.** Packages install with `--only-binary :all:`, so no
  package's build script runs.
- **Checked inputs.** The corpus and both models are checked against their
  locks by SHA-256 before use. The models load offline (`HF_HUB_OFFLINE=1`),
  safetensors only, as in Stage 3. So a restored cache can't substitute other
  weights.
- **Scoped caches.** A pull request's run can write caches only for that pull
  request. Caches from `main` are shared with every run.

## What carried over from Stage 3, and what changed

```
raglab/
  gate.py          new: derives the expectations, scores the two configurations, compares, reports
  cli.py           Stage 3's commands, plus `gate run` and `gate derive`
  __init__.py      version 0.5.0
  ...              every other module byte-identical to Stage 3's (tests/test_gate.py checks)
gate/expected.json the expectations, derived from ../Stage 3/results
ci-constraints.txt the library versions CI installs: those Stage 3's results came from
tests/             414 tests: Stage 3's, adapted as below, plus 28 in test_gate.py
```

Stage 5 has no `PLAN.md`, `analysis/`, `results/` or `requirements-lock.txt`
of its own. The gate's rules are in this README and `raglab/gate.py`, and
nothing in this stage was pre-registered. Stage 3's lock pins macOS arm64
wheels only, so CI installs from `requirements.txt` under
`ci-constraints.txt`, which pins the library versions Stage 3's manifest
records.

Stage 3's tests changed as follows:

- **Dropped,** because Stage 5 doesn't carry the files they test. They stay
  in Stage 3's suite:
  - `test_plan.py`: Stage 3's plan, its analysis scripts and Stage 2's lock;
  - `test_v2_labels.py`, `test_pool_effects.py`, and the reliability-draws
    test in `test_evaluate.py`: Stage 3's analysis scripts;
  - the three tests that check Stage 3's README and `TABLES.md` hold the
    generated tables.
- **Skip outside the recorded environment:**
  - the check that reproduces Stage 2's numbers;
  - the check that every top-10 section is judged;
  - the fresh run against Stage 3's committed results. It now compares
    `summary.json` and `questions.jsonl` only, since the manifest names Stage
    5's code;
  - the exact check of the cache against the models.
- **Added:** the same cache check to within float32 noise (1e-5 on vectors),
  which runs everywhere. A restored cache may have been written on another
  runner's CPU.
- **Changed:** the manifest test expects no plan or lock hash, since Stage 5
  has neither file.

## Known limitations

- **Retrieval only.** The gate says nothing about the answers Stage 4
  generates, or their citations.
- **The expectations come from one Mac.** Until CI has run, it is unknown
  whether Linux moves any question. If it does, each move is listed. If
  moves keep appearing, expectations derived on Linux would be the fix, and
  that isn't done here.
- **CI's platform differs.** CI pins the library versions Stage 3's results
  came from, but runs them on Linux x86_64, with the CPU build of torch and
  the newest Python 3.14 that `actions/setup-python` offers, not on macOS
  arm64 with Python 3.14.7. The last float bits can still differ.
- **One question's worth.** A regression of up to one question's worth per
  metric passes, such as one question losing every answer, though each change
  is listed.
- **Improvements pass, and don't raise the floor.** A rise passes as
  `better`, and the expectations stay at Stage 3's numbers until they are
  re-derived from a committed run. So a later fall back to Stage 3's level
  passes too, and so would a scoring change that inflates the metrics; only
  the tests would catch that.
- **Two configurations.** In CI, the other 33 are covered only by the unit
  tests, which mostly use stand-in models. The two tests that score all 35
  with the real models run only locally, and the check that every top-10
  section is judged runs only on the recorded environment.
- **The cache is trusted to within float32 noise.** On a cache hit, vectors
  an earlier runner computed are reused. A test recomputes a seeded sample
  and requires it within 1e-5.
