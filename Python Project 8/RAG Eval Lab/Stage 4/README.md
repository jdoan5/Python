# RAG Eval Lab — Stage 4: answers with enforced citations

In progress. The pre-registered plan is [PLAN.md](PLAN.md); the results, the
tables and the chart land here when the stage is done.

## The pilot

The pilot is finished. It made 185 generation calls (Claude Haiku 5.5, $0.117)
on 2026-12-02 and 155 judge calls (Claude Opus 5.5, $1.605) from 2026-12-02 to
2026-12-03: $1.72 in all, against its $6.50 cap. Pilot judging was authorized
at commit `737ca3da` and ran to its end with no commit in between. `pilot
report`, which makes no API call, applied the plan's seven pilot rules; its
output is [pilot/REPORT.md](pilot/REPORT.md), with the same content in
`pilot/REPORT.json`. In brief:

- every citation in every pilot answer mapped to its documents (rule 6);
- low judge effort passed rule 3: in each arm it agreed with medium effort on
  12 of 12 SC verdicts, 94-98% of unit labels and 98-100% of nugget labels,
  and it caught all 12 planted swaps;
- under `answer-v1`, supported-correct (SC), the primary metric, was 0 for
  every pilot answer judged at medium effort: nearly every answer left a claim
  uncited. Rule 2 called for the answer prompt's one allowed fix;
- one pilot answer showed the unit splitter cutting code as prose, and rule 7's
  one allowed fix was made (below).

### The answer prompt's fix (rule 2)

Under `answer-v1`, only 7% of code units, and 57% (hhr) and 47% (baseline) of
units of 40 or more non-whitespace characters, carried a citation: an 11-point
gap between the arms, where rule 2 asks for at least 90% and at most 10
points. No answer failed a format check and none was truncated. The pilot's
answers show why: Haiku 5.5 cites the way it quotes. It attaches a citation to
a sentence it copies from a passage, and leaves uncited its own sentences (a
direct answer, a bare "Yes." or "No.", a restatement before a quote, an
inference, a lead-in to code), its statements of what the documents don't
cover, and the code it copies: 77 of the 81 code blocks were copied from the
documents, but the citations sat on the sentences around the code, not on the
code.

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
is missing, and abstaining doesn't change. No billed call could try it before
freeze point 2, so its effect shows first in the golden answers' judge-free
metrics. Even if Haiku follows it fully, the baseline's share will probably
stay under 90%, because its small windows leave statements of absence that no
passage backs. Golden generation uses `answer-v2` wherever PLAN.md, which is
frozen, names `answer-v1`. The plan asks for the fix and its reason in
`pilot/REPORT.md`; `pilot report` writes the prompt's name and rule 2's four
grounds there, and this section describes the change.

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
| at the end | due after golden judging | |

## Planned work

The plan leaves some code for after freeze point 1 ("Code written after
freeze point 1, as planned work"). Each piece applies rules the plan already
fixes and lands with its tests before the data it reads exists. It is not a
deviation, so it is logged here with the date it was pushed, apart from the
deviations below.

| pushed | piece | the plan wants it |
|---|---|---|
| 2026-12-04 | The grading sheet. `raglab/sheet.py` builds it from the page template `raglab/sheet.html` as one offline file: the page loads nothing and sends nothing, and it never shows which pipeline wrote an answer. `human practice` writes the dry run's sheet of 4 practice answers. `human import` checks the two sittings' exports and writes `human/dry-run.json` or `human/grades.json` (`raglab/cli4_human.py`, `raglab/grades.py`). The exports are not committed, only their SHA-256s. An answer with nothing to grade (refused, empty, truncated or errored) stays on the sheet, showing only its status, and gets null labels. Sitting 2, which shows the key and the reference, opens only after sitting 1 is finished. | before the pilot's dry run |
| 2026-12-04 | The golden annotation builders. `analysis/v3_annotations.py` writes the judges' worksheets and their manifests to a folder outside the project (`golden-pool`, one round at a time; `golden-sufficiency`; `golden-keys`, with the key rule's `--trim` fallback). It then checks each returned run and merges it (`golden-merge-pool`, `golden-merge-sufficiency`, `golden-merge-keys`, with `--rejudged` for a whole batch judged again). Every accepted run is recorded whole in `golden/v3-provenance.json`. `verify` (the plan's `annotate verify`) recomputes every draw and checks every committed annotation file; it reads no key and writes nothing. `raglab/annotations4.py` reads and checks the v3 files. | with freeze point 2's inputs, before any golden answer |
| 2026-12-04 | `store seal` and `store verify` (`raglab/sealing.py`, `raglab/cli4_store.py`). `store seal --phase generation\|judging` writes under `store/<phase>/` the phase's records, the whole ledger and the authorization records its reservations name (HMACs kept, the key never read), with freeze point 2's SHA-256s in its SEALED.json. `store verify` repeats every check and lists each mismatch. `store copy-ledger` puts the ledger and its authorization records beside the results. None of them calls the API. | with freeze point 2's inputs, before any golden answer |
| 2026-12-04 | The scoring code, plain data in and plain data out. The judge-free metrics (`raglab/freemetrics.py`). Each arm's scores for `evaluate4.py` (`raglab/scores4.py`). The hand-graded analysis: grades to SC, correct and claim support, κ with its question-bootstrap intervals, raw agreement, Gwet's AC1, the blinding index, and the instrument check's part-4 bootstrap and claim-level estimate (`raglab/handgraded.py`, `raglab/agreement.py`). The checks on the judges and the shape plants' claim-level paired change (`raglab/checks4.py`). The robustness table (`raglab/robustness.py`). `eval run --offline`, which runs them on the sealed stores, is still to come. | with freeze point 2's inputs, before any golden answer |

## Deviations from the plan

The plan asks for every change to it, or to frozen code, after freeze point 1,
bug fixes included, with its date, reason and effect on link 1's difference
and verdict. Freeze point 1 is commit `a6b3acc0`, where the pilot's first
authorization was given on 2026-12-02. Dates and times are US Eastern
(UTC-5 in December).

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
