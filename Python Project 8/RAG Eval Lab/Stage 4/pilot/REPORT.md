# Stage 4 pilot report

Freeze point 1: commit `a6b3acc0fbb0959c6aa2d0c3aa71c0ec403802ec`. Every rule below was fixed there (PLAN.md, "The pilot"); none changes a test, a metric or a decision rule.

**The stage is stopped:** rule 2 calls for a prompt fix: write prompts/answer-v2.md, log why, and run the report again

## Rule 1: max_tokens for golden requests

| calls | max_tokens |
|---|---:|
| Haiku, high | 4,000 |
| Haiku, low | 4,000 |
| Haiku, max | 32,000 |
| Haiku, medium | 4,000 |
| Haiku, off | 4,000 |
| Haiku, xhigh | 5,823 |
| correctness judge | 3,000 |
| support judge | 3,951 |

## Rule 2: the answer prompt

Prompt for golden generation: `None`.
Fix needed: yes (only 7% of code units carry a citation; only 57% of the hhr answers' units of 40+ characters carry a citation; only 47% of the baseline answers' units of 40+ characters carry a citation; the arms' cited shares differ by 11%). Answers failing a format check: 0 (one is allowed); truncated: 0.
Cited share of 40+ character units: hhr 57%, baseline 47%; code units 7%.
Uncited units F labels claims: hhr 90%, baseline 69%.

## Rule 3: low judge effort

Low effort passed: 12 of 12 swaps caught (0 waved through as not a claim). The paired hhr-minus-baseline SC difference is 0.000 at medium and 0.000 at low.

- hhr: units 98%, nuggets 100%, SC agrees on 12 of 12; swaps caught 6 of 6 (swap-lexical 3/3, swap-topical 3/3).
- baseline: units 94%, nuggets 98%, SC agrees on 12 of 12; swaps caught 6 of 6 (swap-lexical 3/3, swap-topical 3/3).

## Rule 4: what the design can resolve

Whole-window SC 0.000 on 7 questions; re-judge flip rate 0.000 (e = 0.000); m1 = 0.000, nearest grid value 0.35; hhr run-to-run flip rate 0.000.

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

## Rule 5: unit costs (mean output tokens per call)

| call | calls | mean output tokens |
|---|---:|---:|
| C-low | 19 | 309.0 |
| C-medium | 50 | 381.4 |
| F-low | 32 | 569.5 |
| F-medium | 54 | 697.1 |

## Rule 6: citation integrity

Every citation mapped.

## Rule 7: the unit splitter

No fix.
