# Golden set

The questions every stage of RAG Eval Lab is measured against, with graded
judgments of which FastAPI doc sections answer them.

| file | what it is |
|---|---|
| `v1.yaml` | 98 questions with 3,261 judgments `doc_id#anchor: grade`. Labelled against FastAPI 0.165.0; its fingerprint is in the file. The `rubric` key summarises the grades; the exact prompts are in `prompts/`. |
| `v1-regrade.json` | The 186 sections first judged from a truncated excerpt and re-judged on their full text: every grade, and the 28 that changed. |
| `v1-agreement.json` | A blind second judging of a stratified sample of v1's labels, so their reliability can be recomputed (`raglab golden agreement`). |
| `v1-unjudged-sample.json` | Sections that some configuration puts in its prompt but v1 leaves unjudged, judged separately to bound what they could change (`Stage 2/analysis/unjudged_sensitivity.py`). |
| `v2.yaml` | v1 plus Stage 3's judging round: 5,314 judgments, 318 of them answers. v1's labels are unchanged. |
| `v2-judgments.json` | Every grade that round produced, with its batch: the 2,053 new sections and the 200 hidden calibration items. |
| `v2-calibration.json` | The 200 hidden v1 labels judged again in that round: the drift between rounds. Their new grades never enter v2. |
| `v2-blind.json` | The blind round: 1,638 sections re-graded with only the question and the section in view. It feeds Stage 3's label check. |
| `v2-quote.json` | The quote-checking judge's 209 verdicts, each answer's quote checked against the section by code. |
| `v2-provenance.json` | How v2 was drawn: the pool and which configurations surfaced each section, the calibration rule, the prompts' hashes, the model, the batches and the plan's SHA-256. `Stage 3/analysis/v2_labels.py verify` recomputes its pool and calibration draws and the blind round's, and checks the label files against them. |
| `v3.yaml` | v2 plus Stage 4's pool round: 5,332 judgments, 318 of them answers. The round's 18 new grades are all non-answers, and v2's labels are unchanged. |
| `v3-sufficiency.json` | Stage 4's sufficiency audit (S): whether each window Stage 4's generator would have received answers its question (yes, partly or no), each yes or partly with a quote from the window. 770 windows, 20 of them judged twice. |
| `v3-provenance.json` | How v3 was drawn: the pool rounds and the windows that surfaced each section, S's windows, worksheets and repeats, every merged run as returned, the prompts' and the plan's SHA-256s, the model, and the SHA-256 of the code that merged them. `Stage 4/analysis/v3_annotations.py verify` recomputes the draws and checks the files. |
| `prompts/` | The judging prompts, word for word: v1's pool and blind prompts as Stage 2 ran them, and v2's, which add one sentence ("Open no file other than the input file."), plus v2's quote-checking prompt. Stage 4's worksheet prompts: `v3-sufficiency.md` (S), used for its pilot and for v3; `v3-keys.md` (the answer keys), used for its pilot, and for v3's keys, which were never merged; and `v3-swap-check.md` (the blind check of near-miss swaps), used in its pilot. |

**Grades.** 2 = the section answers the question on its own. 1 = related:
useful context, but not an answer. 0 = judged and rejected. A section that
appears nowhere is unjudged and scores as not relevant.

**How it was built** (details in [Stage 2's README](../Stage%202/README.md#how-the-golden-set-was-built)):

1. 100 target sections were drawn by a seeded, stratified sample (`raglab golden sample`),
   each with a pre-assigned style: keyword, paraphrase or scenario.
2. One question was written per section. Two sections had nothing to ask and are listed under
   `skipped`. The questions were then frozen; their fingerprint, `c4673ddd…`, is checked by a test.
3. Two pools of sections were judged against each question:
   - every section any of Stage 2's 12 configurations ranks in its top 10, which is the depth the
     rank metrics read;
   - every section on the question's target page. This is a design choice: the target's own page
     is the one place an answer can be found without relying on these retrievers. 60 of the 269
     answers come from this pool alone. Answers elsewhere that no configuration ranks in its top 10
     stay unjudged.
4. The first judging round showed sections cut at 1,800 characters. The 186 longer sections were
   judged again on their full text. Where the two grades differed, a blind tie-break was run and the
   final grade is the median of the three, so a grade changed only when the tie-break agreed with
   the full-text judgment (`v1-regrade.json`).

Judges saw the question, the question's known answers for reference, and the
section's text: full text throughout, except in that first round. They never
saw which configuration had found a section, or how many had. The questions
were written, and the sections judged, by Claude (an LLM) following that
procedure. `v1-agreement.json` measures how consistently: answer versus
not-an-answer κ = 0.92, reweighted to the whole label set.

**Changing it.** `golden validate` checks the file. `golden merge` adds
judgments; it changes an existing grade only with `--regrade`, and never a
target's. `golden pool` writes full-text worksheets for anything unjudged.
**v1 is frozen with Stage 2.** Stage 3's new retrievers surface sections
nobody judged, and those judgments go into a copy, `v2.yaml`, so Stage 2's
results stay reproducible from `v1.yaml`.

**v2 (Stage 3)** is v1 plus one judging round:

- **Prompt:** v1's, with one sentence added.
- **Judge:** claude-opus-5-5. v1's files name only "Claude", so whether that
  was the same model rests on the judging sessions' records.
- **References:** each question's v1 answers, except that each hidden
  calibration answer was withheld from its own question.

200 hidden v1 labels were mixed in to measure drift between the rounds. A
blind round then re-graded every label Stage 3's headline reads. The
procedure is fixed in [Stage 3's analysis plan](../Stage%203/PLAN.md), and
`Stage 3/analysis/v2_labels.py verify` checks the files it produces.

How far v2's new labels can be trusted is set out in
[Stage 3's README](../Stage%203/README.md#how-v2s-labels-were-built):

- **Drift between rounds:** none of 100 non-answers was promoted, and 2 of
  100 answers were demoted.
- **Blind agreement:** κ = 0.88 on answer versus not, over the headline's new
  labels.
- **Quote checks:** all 49 of v2's new answers came back as answers, each
  with a quote that code found in its section.

**v3 (Stage 4)** is v2 plus one pool round that added labels (a second found
nothing new), with the sufficiency audit beside it. v2 stays frozen with
Stage 3, so Stage 3 still reproduces byte for byte. The procedure is fixed
in [Stage 4's analysis plan](../Stage%204/PLAN.md) ("Annotations: golden/v3
and pilot/"), and `Stage 4/analysis/v3_annotations.py` wrote the worksheets
and merged the returned runs. v3 was to be frozen at Stage 4's freeze point
2, before any golden answer existed. Stage 4 was wrapped up after its pilot
instead, so no result has been computed on v3 ([Stage 4's
README](../Stage%204/README.md#the-golden-annotations)).

- **Judge:** claude-opus-5-5 in Claude Code, one agent per worksheet, at no
  API cost: 100 merged worksheets (1 pool, 99 S). The 6 key worksheets were
  judged but not merged. No batch was judged again.
- **Pool:** v2's pool prompt, word for word. Round 1 judged the 18 sections
  v2 had left unjudged in the windows Stage 4's plan names, on 12 questions:
  17 from the 9,600-character windows of hhr (Stage 3's heading+hybrid+rerank)
  and 1 from a masked window (hhr's ranking with every chunk that retrieves an
  answer removed). 17 were graded 0 and 1 was graded 1. Round 2, on the merged
  labels, found nothing new, which closed the pool.
- **S:** `prompts/v3-sufficiency.md`, with the judge blind to the pipeline.
  770 windows, seven kinds for each of the 98 questions plus 84 masked
  windows: 534 yes, 123 partly, 113 no. All 20 windows judged twice got their
  first verdict again.
- **Keys: not merged.** `v3-keys.json`, the answer keys with their reference
  lists, doesn't exist. The keys were judged, but not merged before the
  wrap-up, so `verify` reports them missing.
