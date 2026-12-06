# RAG Eval Lab — Stage 4: answers with enforced citations

**Wrapped up after the pilot, on 2026-12-04, as a portfolio piece.** The
confirmatory run on the 98 golden questions never happened: freeze point 2 of
the pre-registered [analysis plan](PLAN.md) was never reached, and freeze
points 3 to 6 were not run (a freeze point is a set of files committed and
pushed before the next step may start: 2 holds the inputs, 3 the answers, 4
the grades, 5 the verdicts and 6 the results). So Stage 4 has no confirmatory
result. Link 1, the plan's headline comparison (below), was never measured:
there is no estimate of its difference and no verdict.

**What the 12-question pilot showed** (exploratory). Under the pilot's answer
prompt, `answer-v1`, none of the 36 hhr and baseline answers judged at medium
effort was supported-correct (SC, the primary metric), and none of the 24
judged at low. The support judge found at least one uncited claim in 28 of
the 30 answers it judged at medium ([pilot/answers.json](pilot/answers.json)).
The revised prompt, `answer-v2`, was never run.

What Stage 4 ships:

- the plan, frozen at freeze point 1 (commit `a6b3acc0`) and unchanged since;
- the code the pilot ran and much of what the golden run would have needed,
  with its tests ([Planned work](#planned-work) lists what was never built);
- the results of the 12-question pilot, which set the golden run's operating
  values and are exploratory;
- the pilot's 36 hhr and baseline answers (hhr's runs 1 and 2 and the
  baseline's run, on all 12 questions), each with its units, citations, both
  judges' verdicts and per-call cost, in [`pilot/answers.json`](pilot/answers.json)
  (the closed-book answers and the swaps are left out);
- the golden annotations made before the wrap-up: the section labels and S
  (the answer keys were judged but never merged).

API spend was **$1.72 of the $25 cap**, all of it in the pilot. The ledger's
settled totals, by UTC day as the Console counts spend:

| calls | model | settled | day (UTC) |
|---|---|---:|---|
| 185 generation calls | Claude Haiku 5.5 | $0.11700015 | 2026-12-02 |
| 155 judge calls | Claude Opus 5.5 | $1.604720 | 2026-12-03 |
| **340** | | **$1.72172015** | |

The ledger itself isn't committed: the plan commits it at freeze points 3 and
5, which were never reached. `pilot/answers.json`'s `totals` recompute the
same figures from the stored usage at `pricing.json`'s prices. The Console's
cost page shows the same in whole cents: $0.12, $1.60 and $1.72 ([Checks
against the Console](#checks-against-the-console)). Nothing was graded by
hand, and the golden annotations were judged by Claude Code agents at no API
cost.

**The question the stage was built for** (PLAN.md, "The question"). Hold the
generator fixed: Claude Haiku 5.5 with citations on, given the same 4,800
characters of retrieved text in the same document format. Does Stage 3's
retrieval pipeline (hhr: heading chunks with the breadcrumb, BM25 and
bge-small fused, then reranked) give more answers that are correct and backed
claim by claim by the passages they cite than Stage 1's retrieval (the
baseline: paragraph chunks and TF-IDF)? Two judges, both Claude Opus 5.5,
score an answer: support (F), each claim against the passages its unit cites,
and correctness (C), against an answer key and a reference. An answer is
supported-correct (SC), the primary metric, only if F finds every claim
supported and C finds every essential fact of the key conveyed, with no
contradiction. Link 1 is this comparison: hhr-4.8k-med against
base-4.8k-med, on SC. The question stays open.

**Terms used below.**
- *Condition names* read pipeline-window-effort: `hhr-4.8k-med` is hhr's
  4,800-character window at medium effort; `hhr-4.8k-off` is the same at
  medium effort with thinking off.
- *Unit:* a sentence or code block of an answer, as the unit splitter cuts
  it. *The code gate:* a check by code that every unit of 40 or more
  non-whitespace characters, other than a heading line, carries a citation.
- *Nugget:* one fact of a question's answer key. C labels each conveyed yes,
  partly or no, and SC needs every essential one conveyed.
- *Near-miss swap:* a cited unit whose excerpts are replaced with a block that
  doesn't state its claim; F should catch it.
- *Closed-book arm:* answers written with no retrieved text, judged by C
  alone.
- *Style:* how a question is worded: keyword, paraphrase or scenario.
- *gamma:* in the power simulation, how much a partly retrieved answering
  section helps (the partial-credit exponent).
- *Pool round:* grading the sections that the plan's windows deliver but
  v2's labels never judged.
- *Masked window:* hhr's ranking with every chunk that retrieves a section
  graded 2 (an answer) removed, re-packed to 4,800 characters.
- *Settled:* a call's cost priced from the usage its response reports.

## What Stage 4 built

The modules are in `raglab/`, whose commands run from this folder as
`../.venv/bin/python -m raglab ...`, and in `analysis/`. The tests use a fake
API, refuse every network connection and never touch the real ledger,
response stores or authorizations (`tests/conftest.py`). PLAN.md lists what
was frozen at freeze point 1; what was written or changed after it is under
[Planned work](#planned-work) and [Deviations from the
plan](#deviations-from-the-plan).

- **Cited answers.** `windows.py` builds each condition's window from Stage
  3's rankings. `blocks.py` turns each retrieved chunk into one citable
  document, cut into paragraph and code blocks, and maps each citation back to
  the exact corpus spans it names. `generate.py` builds the Haiku request
  around the answer prompt (`prompts/answer-v1.md`; `answer-v2.md` after the
  pilot). `plan4.py` writes a request list, every request's counted tokens and
  bound included, before anything is sent. `units.py` cuts a reply into the
  sentence and code units the judges and the code gate read. Commands:
  `gen plan`, `gen submit` and `gen collect` (batches), `gen smoke` and
  `gen timing` (one call at a time). The golden commands
  (`gen plan --set golden --count`, `gen submit --set golden`) exist but never
  ran: there is no `plan/requests.jsonl`.
- **The judges.** `judge.py`: F, which sees the answer and each unit's cited
  excerpts but never the reference or the key, and C, which sees the key and
  the reference but never what the answer cited. Both are Claude Opus 5.5 with
  structured outputs (`prompts/judge-F-v1.md`, `prompts/judge-C-v1.md` and
  their schemas). `judging.py` and `verdicts.py`: judge request lists with
  each request's retry and truncation re-run, and the plan's rules for a judge
  that fails. `planted.py`: the near-miss swaps, which replace a unit's
  excerpts with a block that doesn't state its claim, and the true-support
  plants. `judgeplan.py`: the pilot's judge list. Commands:
  `judge candidates`, `judge plan`, `judge submit`, `judge collect` and
  `judge status`, for the pilot only.
- **The budget ledger and spend authorizations.** `ledger.py` reserves every
  billed request at its worst case (its counted input plus a margin, and its
  `max_tokens` at the output rate) and admits it only if settled spend, open
  reservations and the new bound stay within the $25.00 stage cap and its
  phase's cap. Each request is settled from the usage its response reports.
  The ledger is append-only JSONL, one fsynced line per event, written to two
  copies. `runner.py` checks, reserves, sends, stores and settles, in that
  order. `llm.py` is the only module that talks to the API: the SDK's own
  retries are off, so every attempt passes through the ledger, and it refuses
  to start with an API key in the environment. `authorize.py`: the developer
  authorizes a phase by typing, in their own terminal, a phrase that names the
  phase, its cap and the first 8 hex digits of the SHA-256s of the plan and
  the request list. The record is signed (HMAC) with the API key, which is
  read from the macOS Keychain through a dialog, and it holds only while the
  plan and the list are unchanged and HEAD is the pushed commit it was given
  at. Commands: `budget` (`status`, `authorize`, `acknowledge`, `repair`) and
  `batch` (`status`, `reconcile`, `cancel`, `orphan`, `abandon`, `resend`).
- **Freeze points.** `freeze.py` reads which freeze point the repository has
  reached from origin/main: each listed file present there with the working
  tree's exact bytes, after checking that the local origin/main is what GitHub
  holds (`git ls-remote`). Billed commands check it before acting. Freeze
  point 1 was reached; freeze point 2 never was.
- **Sealing.** `seal.py` and `sealing.py`: a phase's records as canonical
  JSONL, gzipped with mtime 0, with allowlisted fields and no documentation
  text (a citation keeps its block range and the SHA-256 and length of its
  text). Commands: `store seal`, `store verify` and `store copy-ledger`
  (`cli4_store.py`). None calls the API.
- **Scoring.** From freeze point 1: `evaluate4.py`, the confirmatory tests on
  Stage 3's `paired_test`, unchanged, with the worst-case rules for unjudged
  answers and the instrument check that decides how link 1 is worded; and
  `scope.py`, the rule that picks which golden judge items fit the budget,
  and at which effort. After it, taking plain data and returning plain data:
  `freemetrics.py`, `scores4.py`, `handgraded.py`, `agreement.py`,
  `checks4.py` and `robustness.py`.
- **The pilot's rules.** `pilot.py`, `pilot_report.py` and `smoke.py`.
  `pilot report` applies rules 1 to 7 and writes `pilot/REPORT.md` and
  `pilot/REPORT.json`, with no API call.
- **The pilot export.** `analysis/export_pilot.py`, written at the wrap-up,
  rebuilds the pilot's hhr and baseline answers from the pilot's store as
  `pilot report` does, with no API call, and writes `pilot/answers.json`. It
  fails if any number the file shares with `pilot/REPORT.json` differs
  (`tests/test_export_pilot.py`).
- **The grading sheet for the hand-graded check.** `sheet.py` and
  `sheet.html` build one offline HTML file, which loads and sends nothing and
  never shows which pipeline wrote an answer. `human.py` draws the questions
  to grade; `grades.py` and `cli4_human.py` (`human practice`,
  `human import`) check and merge the two sittings' exports.
- **The design's numbers.** `analysis/power.py` wrote the power grid
  (`analysis/power-grid.json`) and `analysis/budget.py` the plan's cost
  tables, both before any billed call.
- **The golden annotations.** `analysis/v3_annotations.py` and
  `raglab/annotations4.py` ([below](#the-golden-annotations)).

## What the pilot found

**A 12-question pilot, not a confirmatory test.** It asked 12 made-up
questions on pages no golden question uses (`pilot/questions.yaml`: 4 per
style, 2 that no section answers). Its seven rules were fixed at freeze point
1 to calibrate the golden run: they set its operating values (max_tokens, the
answer prompt, the judge effort, the unit costs) and the power range quoted
under rule 4, stop the stage on any citation that fails to map (rule 6), and
allow one fix to the unit splitter (rule 7). The plan says no pilot result
changes a test, a metric or a decision rule. Its numbers come from 12
questions, one generator and one judge model, and its answers were written
under `answer-v1`, the prompt the pilot itself replaced (the closed-book
arm's under `answer-closed-v1`).

It made 185 generation calls (`pilot/requests.jsonl`): 132 batch answers (the
12 questions in each of 10 conditions, hhr-4.8k-med twice), the smoke test's 5
answers and 48 timing-probe calls. It made 155 judge calls: F 54 at medium
effort and 32 at low, C 50 at medium and 19 at low (`pilot/REPORT.json`, rule
5). Pilot judging was authorized at commit `737ca3da` and ran to its end with
no commit in between. The smoke test passed (`pilot/SMOKE.json`): all 16 of
its citations mapped, those in the two 300-document windows included, and the
workspace ran at the global inference geography. `pilot report`, which makes
no API call, applied the rules; its output is [pilot/REPORT.md](pilot/REPORT.md),
with the same content in `pilot/REPORT.json`.

1. **max_tokens for golden requests:** 3 × the pilot's 99th-percentile output
   for each kind of call, at least 4,000 and at most 16,000 for Haiku (32,000
   at xhigh and max), and between 3,000 and 12,000 for the judges.

   | calls | max_tokens |
   |---|---:|
   | Haiku, thinking off, or effort low, medium or high | 4,000 |
   | Haiku, xhigh | 5,823 |
   | Haiku, max | 32,000 |
   | support judge (F) | 3,951 |
   | correctness judge (C) | 3,000 |

2. **The answer prompt was fixed once.** Under `answer-v1`, a citation was
   carried by 57% of the hhr answers' units of 40 or more non-whitespace
   characters, by 47% of the baseline's, and by 7% of code units. The rule
   asks for at least 90% of each, and a gap between the arms of at most 10
   points; here it was 11. No answer failed a format check and none was
   truncated. Of the uncited units, F labelled 90% (hhr) and 69% (baseline)
   claims. The fix, `prompts/answer-v2.md`, is described
   [below](#the-answer-prompts-fix-rule-2).
3. **Low judge effort passed.** In each arm, low agreed with medium on 12 of
   12 SC verdicts, on 98% (hhr) and 94% (baseline) of unit labels, and on 100%
   and 98% of nugget labels; the rule asks for 11 of 12 and 90%. It caught all
   12 near-miss swaps, 6 of 6 in each arm, 3 lexical and 3 topical, and called
   none of them "not a claim". The paired hhr-minus-baseline SC difference was
   0.000 at medium and 0.000 at low, on 12 questions, because SC was 0 for
   every answer scored: all 36 at medium (hhr's runs 1 and 2, the baseline)
   and all 24 at low ([pilot/answers.json](pilot/answers.json)). F judged 30
   of the 36 at medium (the other 6 abstained) and found at least one uncited
   claim in 28 of them, the gap rule 2 measured. So the 0.000 says nothing
   about link 1, and 12-of-12 agreement on SC verdicts is agreement on zeros;
   the unit labels, the nugget labels and the swaps say more. Beyond this
   test, low effort was never used: only the scope rule could have chosen it,
   for golden judging, which never ran.
4. **What the design could resolve.** hhr run 1's SC at medium effort was
   0.000 on the 7 questions whose 4.8k window held a whole answering section.
   The re-judge flip rate was 0.000, so e, half the re-judge flip rate as the
   plan defines it, is 0.000, and m1, the SC expected from a whole answer in
   context, is 0.000. hhr's run-to-run flip rate was 0.000. All of these are 0
   because every SC verdict was 0 (rule 3), including those of hhr run 1's 12
   answers judged a second time: they say nothing about judge error or
   run-to-run variation. The nearest value of m1 on the frozen grid is 0.35,
   its lowest. The grid's rows at m1 = 0.35 (`analysis/power-grid.json`):

   | e | gamma | runs | expected difference | resolvable | power |
   |---:|---:|---:|---:|---:|---:|
   | 0.03 | 0.25 | 1 | +0.041 | 0.153 | 0.09 |
   | 0.03 | 0.25 | 2 | +0.044 | 0.112 | 0.14 |
   | 0.03 | 0.50 | 1 | +0.074 | 0.155 | 0.20 |
   | 0.03 | 0.50 | 2 | +0.074 | 0.115 | 0.39 |
   | 0.10 | 0.25 | 1 | +0.037 | 0.167 | 0.07 |
   | 0.10 | 0.25 | 2 | +0.043 | 0.121 | 0.14 |
   | 0.10 | 0.50 | 1 | +0.065 | 0.168 | 0.16 |
   | 0.10 | 0.50 | 2 | +0.063 | 0.122 | 0.25 |

   Even the full golden run would have had low power here. The simulation
   expects an SC difference of +0.037 to +0.074, and the smallest difference
   the test could detect at 80% power is 0.112 to 0.168. Power is 0.07 to 0.20
   with one judged run per arm and 0.14 to 0.39 with two, so a true difference
   of that size would most likely have come out inconclusive. These figures
   rest on `answer-v1`'s answers; how `answer-v2`'s would have scored was
   never measured.
5. **Unit costs:** mean output tokens per judge call, thinking included,
   from the pilot's settled usage. The scope rule would have used them to
   project the cost of golden judging.

   | call | calls | mean output tokens |
   |---|---:|---:|
   | C, low | 19 | 309.0 |
   | C, medium | 50 | 381.4 |
   | F, low | 32 | 569.5 |
   | F, medium | 54 | 697.1 |

6. **Citation integrity:** every citation in every pilot answer mapped, in
   the batches, the smoke test and the timing probe.
7. **The unit splitter was fixed once**, for a code fence glued to the end of
   a line of text ([below](#the-unit-splitters-fix-rule-7)).

### The answer prompt's fix (rule 2)

The pilot's answers show why rule 2's shares were low: Haiku 5.5 cites the
way it quotes. It attaches a citation to a sentence it copies from a passage,
and leaves uncited its own sentences (a direct answer, a bare "Yes." or "No.",
a restatement before a quote, an inference, a lead-in to code), its
statements of what the documents don't cover, and the code it copies: 6 of
rule 2's 81 code units carried a citation (rule 7's record in
[pilot/REPORT.md](pilot/REPORT.md)), and the citations sat on the sentences
around the code, not on the code.

[`prompts/answer-v2.md`](prompts/answer-v2.md) keeps `answer-v1`'s rules and
almost all of its wording, and changes three rules:
- rule 2: a citation covers only the text it is attached to, so each statement
  needs one, the model's own wording included, and a Yes or No goes in the
  same sentence as its cited reason;
- rule 3: copied code appears once, cited on the code block itself, with each
  fence at the start of its own line; a cited sentence or note beside the code
  doesn't cite the code;
- rule 5: the sentence on what the documents don't cover cites the passage it
  rests on, if there is one.

It asks for no less code, no shorter answers and no fewer statements of what
is missing, and abstaining doesn't change. The plan allowed no billed call to
try it before freeze point 2, which was never reached, so **its effect was
never measured**. Even if Haiku had followed it fully, the baseline's share
would probably have stayed under 90%. Its windows, built from small
paragraph chunks, rarely hold an answering section whole: of the 4.8k
windows that hold at least part of one, 7 of 85 do for the baseline against
74 of 84 for hhr (PLAN.md, "The question"). That leaves statements of
absence that no passage backs. Golden generation would have
used `answer-v2` wherever PLAN.md, which is frozen, names `answer-v1`: the
golden requests take the prompt's name, and their max_tokens, from
`pilot/REPORT.json` (`raglab/cli4.py`).

### The unit splitter's fix (rule 7)

In the timing probe's answer to `p06` (`hhr-4.8k-off`), Haiku wrote "for an
`item` parameter:" and the opening code fence on the same line, with the code
and its closing fence on the lines below. The splitter opened a fence only at
the start of a line, so it cut the cited code as prose, and the closing fence
then opened a code unit that swallowed the next cited sentence and the JSON
block after it. Since commit `37574848`, a fence glued to the end of a line of
text opens a code unit when a later line closes it, and the text before it
stays prose (`units._glued_fence`, tested in `tests/test_units.py`).

As rule 7 asks, the fix was judged on the pilot's answers alone. Of the 185,
only that answer's units change: its 10 units become 11, cut correctly. No
judged answer, code-gate outcome or rule 2 number changes. A glued fence that
no later line closes, seen once among rule 2's answers, is left as it was:
opening it would swallow the rest of that answer. The record is
[`pilot/splitter-fix.json`](pilot/splitter-fix.json), and `pilot report` writes
it into [pilot/REPORT.md](pilot/REPORT.md).

### Checks against the Console

The plan compares the ledger with the Console's cost page after the smoke
test, after the pilot and at the end. The page shows the organization's spend
by UTC day, in whole cents. Times are US Eastern.

| check | Console | ledger |
|---|---|---|
| after the generation smoke test; made late, after the pilot's generation (see the deviations below) | $0.12 | $0.117 |
| after the judge smoke test, 2026-12-02, before the pilot's judge batches; data as of 23:56 | $0.19: Haiku 5.5 $0.12 (Dec 2), Opus 5.5 $0.07 (Dec 3); $0.19 with only this project's workspace | $0.117 + $0.0725 = $0.1895 |
| after the pilot, 2026-12-03; data as of 15:01 | $1.72: Haiku 5.5 $0.12 (Dec 2), Opus 5.5 $1.60 (Dec 3) | 185 calls, $0.117 (Dec 2) + 155 calls, $1.605 (Dec 3) = $1.722 |
| at the end: the stage was wrapped up on 2026-12-04 | not checked again: the ledger records no call after the pilot, so the check after the pilot is the last | 340 calls, $1.72172015 |

## The golden annotations

Freeze point 2 needed four annotation files (PLAN.md, "Annotations: golden/v3
and pilot/"): the section labels, S, the answer keys, and the record of every
draw and run. The labels and S are finished and recorded; the keys were judged
but never merged. All were made the way Stage 3 made v2's labels: each
worksheet alone in its own folder outside the project, judged by
`claude-opus-5-5` in a Claude Code agent of its own, at no API cost.
`analysis/v3_annotations.py` wrote the worksheets, checked each returned run
and merged it. [golden/README.md](../golden/README.md) describes the files.

- **`golden/v3.yaml`: v2 plus the pool round's grades.** Round 1 drew the 18
  sections v2 had left unjudged in the windows the plan names, on 12
  questions: 17 in hhr's 9.6k windows and 1 in a masked window, all in one
  worksheet. None was graded an answer: 17 not relevant, 1 related. Round 2,
  on the merged labels, found nothing new, which closed the pool. No v2 grade
  changed: v3 holds 5,332 judgments, v2's 5,314 plus these 18, and still 318
  answers.
- **`golden/v3-sufficiency.json`: S, the sufficiency audit.** For each window
  the generator would have received, the judge saw the question and the
  window, blind to its arm, and said whether the window answers the question.
  770 windows: seven kinds for each of the 98 questions, plus the 84 masked
  windows, in 99 worksheets. 534 are yes, 123 partly and 113 no. Each yes or
  partly carries a quote that code found inside one block of the window, never
  in a title. 20 windows were judged twice, under fresh ids in other
  worksheets, and all 20 got their first verdict again (16 yes, 2 partly, 2
  no). The pilot's windows were judged at freeze point 1, in
  `pilot/sufficiency.json`, which `golden/v3-provenance.json` names by
  SHA-256.

  | window | windows | yes | partly | no |
  |---|---:|---:|---:|---:|
  | hhr, 4.8k | 98 | 78 | 10 | 10 |
  | baseline, 4.8k | 98 | 43 | 34 | 21 |
  | heading+bm25, 4.8k | 98 | 72 | 12 | 14 |
  | heading+hybrid, 4.8k | 98 | 80 | 6 | 12 |
  | hhr, 2.4k | 98 | 65 | 17 | 16 |
  | hhr, 9.6k | 98 | 87 | 7 | 4 |
  | oracle, 4.8k | 98 | 97 | 1 | 0 |
  | masked, 4.8k | 84 | 12 | 36 | 36 |
  | **all** | **770** | **534** | **123** | **113** |

  These are one judge model's verdicts, counted, with no test. Masking
  removes only the chunks that retrieve a section graded 2, so the rest of a
  masked window can still answer: S judged 12 of the 84 to do so. S was to
  define which windows can answer for the abstention metrics, which never
  ran.
- **`golden/v3-keys.json` doesn't exist.** The answer keys, in six
  worksheets (`keys-01` to `keys-06`), were judged but not merged before the
  wrap-up. Without the golden run the keys feed nothing.
- **`golden/v3-provenance.json`: the record of the two merges.** The pool's
  two rounds and S's windows and repeats; each of the 100 merged worksheets
  (1 pool, 99 S) with its SHA-256 and the run its merge took, whole, each
  from its own agent, none judged again; the judge model; the SHA-256s of the
  prompts and the plan; and the SHA-256 of the module that merged them.

`analysis/v3_annotations.py verify`, the plan's `annotate verify`, recomputes
every draw, checks every annotation file and compares the pushed files with
origin/main; it reads no API key, makes no API call and writes nothing. While
the keys are unmerged it fails on them, as it should, with these lines (the
absolute path in the first is shortened here). Its recomputation of the pool
rounds and of S finds no problem.

```
  …/golden/v3-keys.json doesn't exist yet: the file of answer keys is merged by analysis/v3_annotations.py golden-merge-keys and pushed with freeze point 2's inputs, before any golden answer (PLAN.md:411-418)
  v3-provenance.json records no keys: merge them with golden-merge-keys
  v3-provenance.json: no 'keys'
  v3-provenance.json: prompts must name v2-pool-judge.md, v3-keys.md, v3-sufficiency.md by the SHA-256s of the frozen golden/prompts/ files: restore them from origin/main, or merge again
  v3-provenance.json: no record of keys-01, a worksheet the rule rebuilds
  v3-provenance.json: no record of keys-02, a worksheet the rule rebuilds
  v3-provenance.json: no record of keys-03, a worksheet the rule rebuilds
  v3-provenance.json: no record of keys-04, a worksheet the rule rebuilds
  v3-provenance.json: no record of keys-05, a worksheet the rule rebuilds
  v3-provenance.json: no record of keys-06, a worksheet the rule rebuilds
```

Quoted from a run on 2026-12-05, after the pool and S files were pushed. A fix
that day removed an eleventh, false line: `verify`'s `git log` lookups ran from
`Stage 4/` with a path from the repository's root, so they found no commit that
had pushed `v3-provenance.json` (`tests/test_v3_golden.py` now checks them
against a real repository).

## Planned work

PLAN.md leaves some code for after freeze point 1 ("Code written after freeze
point 1, as planned work"). It applies rules the plan already fixes, so it is
not a deviation, and it is logged here apart from the deviations below. Part
of it was built and tested before the wrap-up; none of that ever ran on a
golden answer, since none exists. The rest was never built.

**Built and tested, never run on golden answers:**

| pushed | piece | modules | how far it ran |
|---|---|---|---|
| 2026-12-04 | The grading sheet, its dry run's sheet of 4 practice answers (`human practice`), and the check and merge of both sittings' exports (`human import`) | `raglab/sheet.py`, `raglab/sheet.html`, `raglab/grades.py`, `raglab/cli4_human.py` | never run: the dry run was not done, and nothing was graded |
| 2026-12-04 | The golden annotation builders (`golden-pool`, `golden-sufficiency`, `golden-keys` and their merges) and `verify` | `analysis/v3_annotations.py`, `raglab/annotations4.py` | the pool and S were built and merged; the keys were judged but never merged, so `verify` fails ([above](#the-golden-annotations)) |
| 2026-12-04 | `store seal`, `store verify` and `store copy-ledger` | `raglab/sealing.py`, `raglab/cli4_store.py` | never run: no golden answer or verdict exists to seal |
| 2026-12-04 | The scoring code: the judge-free metrics; each arm's scores for `evaluate4.py`; the hand-graded analysis (κ with question-bootstrap intervals, raw agreement, Gwet's AC1, the blinding index, and the instrument check's part-4 estimates); the checks on the judges; the robustness table | `raglab/freemetrics.py`, `raglab/scores4.py`, `raglab/handgraded.py`, `raglab/agreement.py`, `raglab/checks4.py`, `raglab/robustness.py` | tested on synthetic inputs only; never run on golden answers |

**Not built:**

| piece | where things stand |
|---|---|
| The golden judge commands: `judge plan --set golden` (the list with its retries, the candidates, the scope decision and its re-projection), and `judge submit`, `judge collect` and `judge status` for it | `raglab/cli4_judge.py` refuses every set but the pilot's; the rules they would apply are in `raglab/judgeplan.py` and `raglab/scope.py` |
| `eval run --offline`, which rebuilds every result from the sealed stores | `raglab/cli.py`'s `eval run` is Stage 3's retrieval evaluation, with no `--offline` |
| Freeze point 3's hand-grading draw command and the 200-call timing run | the draw is `raglab/human.py` (freeze point 1, tested), but `raglab/cli4_human.py` has no command for it; `gen timing` (`raglab/cli4.py`) sends only the pilot's 48-call probe |
| The README's result tables and chart | nothing generates them; `raglab/report.py` is Stage 3's and reports retrieval only |

## Deviations from the plan

The plan asks for every change to it, or to frozen code, after freeze point 1,
bug fixes included, with its date, reason and effect on link 1's difference
and verdict. Freeze point 1 is commit `a6b3acc0`, where the pilot's first
authorization was given on 2026-12-02. Dates and times are US Eastern
(UTC-5 in December).

Entries dated before 2026-12-04 were written while the golden run was still
planned, and are kept as written: where they say what golden answers, golden
judging or link 1 do, read it as what would have happened. No golden answer
exists, so no golden verdict does either. "None exists yet" in the
swap-floor detail (item 6) dates from 2026-12-02, before pilot judging.

| change | why | effect on link 1 |
|---|---|---|
| Freeze point 1 (`a6b3acc0`, 2026-12-02) carries one change made after the plan's account of what ran before it, which ends on 2026-11-22: `authorize._read_tty` reads the terminal unbuffered, as the standard library's `getpass` does, with a test on a real pseudo-terminal. It is part of freeze point 1, not a change after it; it is listed so the record is complete. | The first `budget authorize --phase pilot` failed on macOS before it showed its phrase: a terminal can't seek, and the old code opened it in a mode that needs seeking. No authorization was recorded then. | none |
| 2026-12-02. Fixed after freeze point 1: token counting waits out transient failures. `plan4.count_one`, which `count_all` calls, waits as long as a 429's `retry-after` asks (a minute without one), up to 10 times per count, and retries a server error or a dropped connection after the runner's backoff (2, 4, 8, 16, 32 seconds); before, any of these stopped the command. `llm.retry_after_seconds` reads `retry-after` leniently (seconds or an HTTP date; a value that can't be read, isn't finite or isn't positive gives the caller's default wait; capped at 300 seconds). Every counting wait, and progress on counts of 100 or more distinct requests, is printed by `gen plan --count`, `gen submit`, `gen smoke`, `gen timing` and `judge submit`. Changed: `raglab/plan4.py`, `raglab/llm.py`, `raglab/cli4.py`, `raglab/cli4_judge.py`; tests added in `tests/test_plan4.py`, `tests/test_runner.py` and `tests/test_cli4.py`, including one that checks every count finishes before the first reservation. Nothing else under `raglab/` changed between `a6b3acc0` and this fix's commit, `1572ed23`. | The pilot's first `gen submit` began counting the 120 distinct bodies of its 132 batch requests (each question's two `hhr-4.8k-med` samples share one), one call per body back to back, and the organization's limit of 100 count requests a minute refused it (HTTP 429). No billed request had been reserved or sent: counting comes first, and it is free. The SDK's own retries are off so that every billed attempt passes through the ledger; the runner already waited out rate limits on standard calls, but counting had no such wait. A `retry-after` that wasn't a plain number would have made a never-billed 429 on a standard call look like an interrupted send, left counted at its bound. | none on link 1's difference or verdict: a count is never billed, the counts are the same numbers, and no request, response, price or score changes. |
| 2026-12-02. A smoke check made late. The smoke test includes "the ledger matches the Console", and the pilot's batches wait for the smoke test. The checks `gen smoke` makes passed at 00:20 (`pilot/SMOKE.json`), but the Console wasn't checked before `gen submit --set pilot` sent the batches at 09:30, nor before `gen timing` began at 12:28. It was checked after the pilot's generation, before pilot judging, and they match: the Console's cost page, for the whole organization over the last 30 days (data as of 18:01), shows $0.12, and the ledger's 185 settled calls come to $0.117, which rounds to $0.12 (the page shows whole cents). | Missed: `gen smoke` ends by asking for it ("check the Console shows the same"), but only its coded checks gate `gen submit` and `gen timing`, so the batches went ahead without it. | none on link 1's difference or verdict: the check compares the ledger's spend with the Console's; it changes no request, answer or score. |
| 2026-12-02. Changed after freeze point 1: a near-miss swap's block must be big enough to state a claim, at least `params.CODE_GATE_MIN_CHARS` (40) non-whitespace characters (`planted.claim_sized`, applied in `planted.swap_block`; note 1 below). The pilot's swaps were rebuilt (`pilot/candidates.json`: the same 31, 7 with a new block) and checked again blind: the same 30 of 31 are confirmed (note 4). | The plan takes, "among qualifying blocks, the first in sha256 order", and sets no size, and the corpus's cleaning and block splitting leave admonition labels ("**Tip**", "**Note**") and lone connectives ("or") as blocks of their own. A fragment states nothing, so a judge catches it for free, and a gate that counts it passes without testing the judge. 5 of the pilot's 31 swap candidates were fragments (notes 2 and 3). The change breaks the plan's rule "No pilot result changes a test, a metric or a decision rule" (note 6). | Swaps never enter link 1's scores, but they feed two rules that reach link 1 (note 5). Through part 1 of the instrument check, only the wording of a supported verdict can change, most likely toward "not confirmed by the instrument check". Through pilot rule 3 and the scope rule, nothing changes at the plan's central projection, but where the budget would have sent golden judging to low effort, link 1's difference, and so its verdict, can move either way. |
| 2026-12-03. Changed after freeze point 1, as pilot rule 7 allows once: the unit splitter opens a code fence glued to the end of a line of text when a later line closes it (`raglab/units.py`, with a test in `tests/test_units.py`; commit `37574848`; recorded in `pilot/splitter-fix.json`). It is a planned change, listed here because it changes frozen code. | One pilot answer showed the splitter cutting cited code as prose (see "The unit splitter's fix (rule 7)" above). | none on the pilot's results: only that answer's units change, and no verdict, code-gate outcome or rule 2 number does. Golden answers are cut by the fixed splitter, so an answer that glues a fence to a sentence is scored with its code as one code unit instead of cut into prose. That can move link 1's difference either way, but only through such answers, and `answer-v2` asks for every fence at the start of its own line. |
| 2026-12-03. Fixed after freeze point 1: `freeze.FREEZE_POINTS` lists every record the plan puts in freeze points 2, 3 and 5. Freeze point 2 gains `prompts/answer-v2.md` and `pilot/splitter-fix.json`, since rules 2 and 7 called for both; freeze points 3 and 5 gain their sealed stores, `store/generation/generation.jsonl.gz` and `store/judging/judging.jsonl.gz`. Changed: `raglab/freeze.py`; a test in `tests/test_freeze.py` ties freeze point 2's list to `pilot/REPORT.json`. Code, the splitter fix in `raglab/units.py` included, stays pinned by the authorization's commit, as freeze point 1's code is, and the sheet's SHA-256 is to be recorded in `human/draw.json`, which freeze point 3 lists. | The code left out files that PLAN.md's "Freeze points" lists, so `gen submit --set golden`, which requires freeze point 2 before it sends, could read it as reached with `pilot/splitter-fix.json` changed or never pushed (the authorization's guard covers `prompts/` but not that file, and `budget authorize` reads no freeze point), and freeze points 3 and 5 could read as reached with their sealed stores missing from origin/main, since only `SEALED.json` was checked. | none on link 1's difference or verdict: it changes which files are checked before a command acts, not any request, answer or score. |
| 2026-12-03. Fixed after freeze point 1: link 2 pairs bm25's one judged run with hhr's run 1 (`evaluate4.confirmatory`, which now also reports link 2's `judged_runs`). Before, it compared bm25's run with hhr's mean over its judged runs. Changed: `raglab/evaluate4.py`; a test in `tests/test_evaluate4.py`. | PLAN.md ("Scores"): "the arms always have the same number" of judged runs, and `bm25-4.8k-med` has one. | none on link 1's difference or verdict. Link 2, tested only if link 1 has p < 0.05 and bm25 was judged, now pairs runs as the plan says: when hhr has two judged runs, its side of link 2 is run 1, not the two runs' mean. |
| 2026-12-03. Changed after freeze point 1: when the instrument check fails, a qualified "supported" gets the table's failing-check wording and keeps its qualifier. "supported, sensitive to 3 unjudged answers" now reads "supported on the Opus judges' grades, sensitive to 3 unjudged answers, not confirmed by the instrument check" with the failed part named (`evaluate4.stated_verdict`); before, only a plain "supported" got that wording, and a qualified one was stated as it was. Changed: `raglab/evaluate4.py`; a test in `tests/test_evaluate4.py`. | The plan can be read two ways. The table's passing row says "Supported (unqualified)" and its failing row only "Supported", which reads as covering every supported verdict. But its sensitivity rules say link 1 "is called Supported only if" its worst case, and its re-keyed scores, also give p < 0.05, which leaves a qualified verdict to the table's "anything else" row, stated as it is; freeze point 1's code and test read the table that way. This change takes the first reading, which never leaves a failed check out of a supported verdict: it can only weaken a stated verdict, never strengthen one. Under the second reading it changes how a decision rule is applied after freeze point 1, which the plan's rules forbid (PLAN.md, "The instrument check", "Sensitivity rules that change the wording" and "Rules"). | none on link 1's difference; its stated verdict now says the check failed in the one case where it would have left that out. |
| 2026-12-04. **The stage was wrapped up after the pilot, as a portfolio piece.** Dropped: the rest of freeze point 2 (the answer keys' merge and the golden request list) and freeze points 3 to 6: golden generation (1,750 answers), the 200-call timing run, the hand-graded check and its dry run, golden judging with the instrument check, the confirmatory tests, and the results, tables and chart, and the planned work that was never built (see "Planned work" above). The pool round and S, part of freeze point 2's inputs, were finished. PLAN.md stays as frozen at freeze point 1 (`a6b3acc0`); nothing in it was changed. The pilot's numbers are exploratory: its rules set the golden run's operating values, and the plan makes no pilot result a test. | The developer's choice: to finish Stage 4 as a portfolio piece with the pilot's results, with no more API spend and no hand grading. | Link 1 was never tested: there is no estimate of its difference and no verdict. Nothing in this README supports or contradicts it. |

Because an authorization lapses when HEAD moves, the pilot was authorized a
second time, at the commit that carries the counting entry. Freeze point 1
stays `a6b3acc0`; the ledger shows the smoke test's 5 calls under the first
authorization and every later pilot call under the second. The smoke test's
output, `pilot/SMOKE.json` (no documentation text), is committed with that
entry, before any pilot batch is paid for. The pilot's generation finished at
12:30 (185 calls, $0.117 settled). Its authorization lapsed with the next
commit (`5093fbfd`) at no cost, since no generation call was left; pilot
judging gets its own.

### The swap-floor entry in detail

1. **What changed.** `planted.swap_block` takes a block only if
   `planted.claim_sized` passes: at least `params.CODE_GATE_MIN_CHARS` (40)
   non-whitespace characters, the size from which the plan's code gate
   requires a unit to carry a citation, counted the same way. It applies to
   every swap `planted.candidates_for` builds, the golden set's included;
   there, a unit with no qualifying block of that size gets no swap, and the
   draw takes that question's next unit, if any. The plants are unchanged.
   Tests: `tests/test_planted.py` lengthens two sentences of its fixture page
   past the floor and has three tests that fail without it (the floor itself;
   the fallback to a lower-graded section past blocks too small to qualify;
   and no swap when only fragments are left); `tests/test_judgeplan.py`
   quotes that page.
2. **How it was found.** The first blind worksheet showed 5 fragments among
   its 31 passages: "or" twice, "**Tip**" twice and "**Note**", all topical
   swaps. That worksheet was still checked (30 of 31 confirmed) and its merge
   committed (`6944cc45`) before the fix was chosen. No judge request had been
   built, pilot judging wasn't authorized, and no golden answer exists. The
   developer chose this floor, which reuses a number the plan registered, over
   a rule naming fragments (labels, words such as "or"), which would have
   changed only the 5 fragments but needed a word list of its own.
3. **How far it reaches.** About 8% of the 5,996 blocks in the corpus's
   section bodies are fragments (admonition and tab labels, horizontal rules,
   lone connectives), and the floor excludes all but one of them. It excludes
   more than fragments: 1,145 blocks (19%) have fewer than 40 non-whitespace
   characters, short sentences, lead-ins and short code among them. In the
   pilot, `pilot/candidates.json` keeps the same 31 candidates (answers, kinds
   and units, in the same order), and 7 get a new block from the same
   section: the 5 fragments, and two sentences of 27 and 39 non-whitespace
   characters (one lexical, one topical). Its smallest swap block now has 48.
4. **The second blind check.** The rebuilt worksheet (SHA-256 `73ed557c…`: 24
   entries as in the first, 7 with their new passage) went to a new blind
   checker with the same prompt. Replacing the first check whole was decided,
   and written here, before the second ran. Each checker read only its own
   worksheet. The second confirmed the same 30 of 31, and the two agree on
   every entry, cross-unit answers included; the one candidate neither
   confirmed is not among the 7 that changed. `pilot/checks.json` is merged
   from it, and `pilot/judge-requests.jsonl` is built from that. Judging a
   whole batch again departs from the plan, which judges a batch again only
   when it fails validation; the first output stays in `6944cc45`. Both
   checks' answers are kept outside the repository with the worksheets, which
   hold documentation text.
5. **Its effect on link 1.** Swaps feed two rules that reach link 1.
   - *Part 1 of the instrument check.* 5 of the 7 replaced pilot blocks were
     fragments, which a judge catches for free, so the floor is expected to
     make that gate harder to pass, not easier; for the 2 short sentences,
     and where the floor makes the golden draw take a different unit, the
     direction is unknown. Part 1 can only change the wording of a supported
     link 1: "Supported (no gross judge error found)" if the instrument check
     passes, "supported on the Opus judges' grades, not confirmed by the
     instrument check" if it fails.
   - *Pilot rule 3.* Low effort passes only if, among other things, it catches
     at least 11 of the 12 swaps and 5 of the 6 in each arm, so it is expected
     to pass less often. The scope rule runs golden judging at low only if low
     passed rule 3, and only when the budget calls for it. At the plan's
     central projection (medium effort, with run 2) that changes nothing.
     Where the budget would have sent golden judging to low, it runs at medium
     instead: link 1 is scored on run 1 alone if run 2 then doesn't fit, or
     the stage stops for a logged decision if the core doesn't fit. That can
     move link 1's difference, and so its verdict, either way.
6. **The rule it breaks.** The plan says "No pilot result changes a test, a
   metric or a decision rule". The pilot's candidates, built from the pilot's
   answers, prompted this change to how a test is built. No judge verdict did:
   none exists yet.

### Corrections

- 2026-12-02. The counting entry first said every wait is printed. Only
  counting waits are: a standard call, which `gen smoke`, `gen timing` and
  `judge submit --item smoke` send one at a time, waits out a 429, 503 or 529
  without printing (`runner._send_one`). It also said nothing else under
  `raglab/` had changed since `a6b3acc0`, which held until the swap floor; it
  now names its own commit.
- 2026-12-02. The swap-floor entry first said (`542aabf8`) that the change had
  no effect on link 1's difference, called its break with the plan's rule "an
  exception", and quoted `planted.py`'s wording as the plan's. Through pilot
  rule 3 and the scope rule it can affect the difference, and it breaks the
  rule, as the entry now says.
- 2026-12-03. The three entries of `8e416915` first said that `FREEZE_POINTS`
  lists every file the plan puts in freeze points 2, 3 and 5 (it lists every
  record; code stays pinned by the authorization's commit), that the gap let a
  command authorize golden generation (`budget authorize` reads no freeze
  point; `gen submit --set golden` reads freeze point 2 and then sends), and
  that the qualified verdict's new wording is the one the plan's table gives
  (it is one of two readings, and under the other the change breaks the plan's
  rules, as the entry now says). Link 2's entry also left out "and bm25 was
  judged".

## Run it

Set up the environment as [Stage 3's Run it](../Stage%203/README.md#run-it)
does, but from this stage's pins, which add the Claude API SDK. From the
project folder (`Python Project 8/RAG Eval Lab`), on macOS arm64:

```bash
.venv/bin/pip install --only-binary :all: -r "Stage 4/requirements-lock.txt"
```

Anywhere else, install the minimums from `Stage 4/requirements.txt`. Fetch
the corpus and the models with `corpus fetch` and `models fetch`, as Stage 3's
Run it does; every stage shares the project's `data/`. Then, from this folder:

```bash
../.venv/bin/python -m pytest -q
```

The tests use a fake API: they need no key, refuse every network connection
and never touch the real ledger, response stores or authorizations
(`tests/conftest.py`). Those that need the fetched corpus or the pinned
models skip without them.

```bash
../.venv/bin/python analysis/v3_annotations.py verify
```

`verify` rebuilds the windows with Stage 3's retrieval, so it needs the
corpus and the models, and it reads origin/main, so it needs a clone with
origin fetched. Until the keys are merged it exits with `NOT OK` ([The golden
annotations](#the-golden-annotations)).

A clone can't re-run the pilot's analysis. `pilot report` reads the pilot's
response store and the ledger, and `analysis/export_pilot.py` reads the
store; both live under `data/api/`, which is git-ignored. Their committed
outputs are `pilot/REPORT.md`, `pilot/REPORT.json` and `pilot/answers.json`,
which can be checked only against each other.

## Known limitations

- **A 12-question pilot, one generator, one prompt.** The pilot asked 12
  made-up questions of one generator, Claude Haiku 5.5, under `answer-v1`
  (the closed-book arm under `answer-closed-v1`). `answer-v2`, the prompt
  the golden run would have used, was never run.
- **SC was 0 for every answer scored,** so the pilot measured nothing about
  SC agreement between efforts, judge error (e) or run-to-run variation; the
  power range under rule 4 rests on the grid's lowest m1.
- **The judges were never compared with a person.** The hand-graded check
  was dropped. The pilot's only checks on them were low effort against
  medium, hhr run 1's answers judged a second time, and 12 near-miss swaps.
  Both judges are one Claude model judging a Claude model's answers, and the
  plan has no second judge (PLAN.md, "Not in this plan").
- **The golden annotations are one judge model's verdicts,** with no human
  check. S's 20 repeats measure consistency, not accuracy.
- **No confirmatory number exists.** Nothing here says whether hhr gives more
  supported-correct answers than the baseline.

## Next

**Stage 5: a free regression gate.** A GitHub Actions workflow runs the tests
and the judge-free retrieval metrics on every pull request, with a tolerance,
and needs no API key or other secret in GitHub. PLAN.md ("Rules") names what
Stage 5 inherits from this stage. After the wrap-up:

- **The pipeline:** hhr-4.8k-med, "unless link 1 is Contradicted, in which case
  base-4.8k-med". Link 1 was never tested, so it isn't Contradicted, and by
  that rule hhr, Stage 3's heading+hybrid+rerank, carries forward on Stage 3's
  evidence alone.
- **The per-PR check:** the judge-free metrics and the code gate. Both are
  computed on generated answers, and generating answers needs the API, so the
  free gate checks retrieval metrics instead.
- **The nightly budget,** the measured cost of judging 98 answers: never
  measured, and the nightly judged run is dropped, by the developer's choice.
- **The gate's tolerance,** the run-to-run flip rate: measured only in the
  pilot (0.000 for hhr, under `answer-v1`, where every SC was 0), and it
  describes generated answers, which the free gate doesn't make.

**Stage 6: a demo** on Streamlit Community Cloud: live search over the docs,
plus the pilot's stored answers and their judges' verdicts, read from
[`Stage 4/pilot/answers.json`](pilot/answers.json). The host holds no API key
and makes no LLM call, so the demo shows only what the pilot already made,
under `answer-v1`, whose citation gaps rule 2 found.
