"""Agreement between two raters on yes/no labels, with question-level bootstrap intervals.

PLAN.md, "The hand-graded check" (PLAN.md:779-787), reports the grader against the judges: Cohen's κ "with 95%
intervals from a question-level bootstrap", "raw agreement and Gwet's AC1 beside every κ", the blinding index,
and the grader's agreement with themselves on the practice answers. The instrument check's part 3
(PLAN.md:674-679) reads the same κ.

- κ is Stage 3's sample, unweighted Cohen's κ (stats.cohen_kappa) under evaluate4.kappa_or_none's rule: undefined
  (None) when either rater used a single value, since a κ that can't be computed fails part 3 (PLAN.md:678-679).
  stats.cohen_kappa alone would score that case 1.0 when both raters used the same single value, and 0.0 otherwise.
- Gwet's AC1 is (p_a - p_e) / (1 - p_e): p_a is the share of pairs labelled alike, and
  p_e = sum over the Q = 2 categories of pi_k (1 - pi_k) / (Q - 1), where pi_k is the mean of the two raters'
  shares of category k. Unlike κ it is defined whenever there is a pair, which is why it stands beside κ: with a
  few answers, one rater using one value is likely.
- Raw agreement is the share of pairs labelled alike.
- Intervals resample questions, never answers or units: a question's answers and units share its key, its
  windows and its difficulty. A statistic over the same questions always uses the same table of resampled
  questions (stats.bootstrap_indices: 10,000 resamples, seed 20261120), and its interval is the 95% percentile
  interval, as everywhere in Stage 3. PLAN.md:678-679 rules on the point estimate only, so the rule for a
  resample is stated here: a resample whose statistic is undefined (κ: a rater used a single value; any
  statistic: no pair) is dropped from the interval and counted. When the point estimate is undefined, every
  resample is too, and the interval is None.
- Bang's blinding index for an arm is (right - wrong) / n over that arm's n answers: "right" names the arm that
  produced the answer, "wrong" another arm, and the don't-know answer counts in n only. 1 means every answer was
  recognized, 0 guessing at chance or not at all, -1 every answer taken for another arm. It is per arm because
  the worry is one arm giving itself away (PLAN.md:722-724).
- Four practice answers can't carry a κ: the grader's agreement with themselves there is raw agreement with its
  counts, on labels of any kind.

Every function returns plain numbers (Python ints and floats, None where undefined), never NaN.
"""

from __future__ import annotations

from typing import Hashable, Sequence

import numpy as np

from raglab.evaluate4 import kappa_or_none
from raglab.stats import CONFIDENCE, RESAMPLES, SEED, _percentiles, bootstrap_indices

Pairs = tuple[Sequence[int], Sequence[int]]  # one question's labels from rater a and from rater b, item by item
STATISTICS = ("kappa", "raw", "ac1")
CATEGORIES = 2  # yes and no: AC1's Q


def binary(labels: Sequence[int], name: str = "labels") -> list[int]:
    """The labels as a list of ints 0 and 1.

    labels: a list, a tuple or a 1-D numpy vector. Only 0, 1, False and True (numpy's included) are labels:
        anything else, a float included, is refused (ValueError), as is a str or anything that isn't a sequence.
    name: what the error message calls the labels.
    """
    if isinstance(labels, np.ndarray) and labels.ndim == 1:
        labels = labels.tolist()
    if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence):
        raise ValueError(f"{name}: must be a list of yes/no labels")
    out = []
    for x in labels:
        if isinstance(x, (bool, np.bool_)) or (isinstance(x, (int, np.integer)) and x in (0, 1)):
            out.append(int(x))
        else:
            raise ValueError(f"{name}: {x!r} isn't a yes/no label (0, 1, False or True)")
    return out


def _pair(a: Sequence[int], b: Sequence[int], name: str = "labels") -> tuple[list[int], list[int]]:
    a, b = binary(a, f"{name}, rater a"), binary(b, f"{name}, rater b")
    if len(a) != len(b):
        raise ValueError(f"{name}: rater a gave {len(a)} labels and rater b {len(b)}; both label the same items")
    return a, b


def _table(a: Sequence[int], b: Sequence[int]) -> tuple[int, int, int, int]:
    """The 2x2 table of two aligned label lists: (both 1, a's 1 only, b's 1 only, both 0)."""
    both = sum(1 for x, y in zip(a, b) if x and y)
    a_only = sum(1 for x, y in zip(a, b) if x and not y)
    b_only = sum(1 for x, y in zip(a, b) if y and not x)
    return both, a_only, b_only, len(a) - both - a_only - b_only


def _from_tables(tables: np.ndarray) -> dict[str, np.ndarray]:
    """κ, raw agreement and AC1 from 2x2 tables shaped (..., 4) as `_table` orders them; NaN where undefined."""
    both, a_only, b_only, neither = np.moveaxis(np.asarray(tables, float), -1, 0)
    n = both + a_only + b_only + neither
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = (both + neither) / n
        a1, b1 = (both + a_only) / n, (both + b_only) / n
        chance = (1 - a1) * b1 + a1 * (1 - b1)  # disagreement expected by chance: κ's denominator
        kappa = 1 - (a_only + b_only) / n / chance
        pi = (a1 + b1) / 2  # the raters' mean share of 1s; the share of 0s is 1 - pi
        p_e = (pi * (1 - pi) + (1 - pi) * pi) / (CATEGORIES - 1)
        ac1 = (raw - p_e) / (1 - p_e)
    empty = n == 0
    one_value = (both + a_only == 0) | (b_only + neither == 0) | (both + b_only == 0) | (a_only + neither == 0)
    return {"kappa": np.where(one_value | empty, np.nan, kappa), "raw": np.where(empty, np.nan, raw),
            "ac1": np.where(empty, np.nan, ac1)}


def _value(x: np.ndarray) -> float | None:
    return None if np.isnan(x) else float(x)


def raw_agreement(a: Sequence[int], b: Sequence[int]) -> float | None:
    """The share of pairs both raters labelled alike; None with no pair.

    a, b: rater a's and rater b's labels, item by item: two equal-length lists, tuples or 1-D numpy vectors of
        0/1 or bool labels, as `binary` takes them.
    """
    a, b = _pair(a, b)
    return _value(_from_tables(np.array(_table(a, b)))["raw"])


def kappa(a: Sequence[int], b: Sequence[int]) -> float | None:
    """Cohen's κ (sample, unweighted); None when either rater used a single value or there is no pair. This is
    evaluate4.kappa_or_none, the κ the instrument check's part 3 reads.

    a, b: rater a's and rater b's labels, item by item: two equal-length lists, tuples or 1-D numpy vectors of
        0/1 or bool labels, as `binary` takes them.
    """
    a, b = _pair(a, b)
    return kappa_or_none(a, b)


def gwet_ac1(a: Sequence[int], b: Sequence[int]) -> float | None:
    """Gwet's AC1 on yes/no labels; None with no pair.

    a, b: rater a's and rater b's labels, item by item: two equal-length lists, tuples or 1-D numpy vectors of
        0/1 or bool labels, as `binary` takes them.
    """
    a, b = _pair(a, b)
    return _value(_from_tables(np.array(_table(a, b)))["ac1"])


def _interval(samples: np.ndarray) -> dict:
    """The 95% percentile interval of the resamples where the statistic is defined, and how many were dropped."""
    defined = samples[~np.isnan(samples)]
    lo, hi = _percentiles(defined, CONFIDENCE) if defined.size else (None, None)
    return {"lo": lo, "hi": hi, "dropped": int(samples.size - defined.size)}


def _groups(groups: Sequence, name: str) -> list:
    if isinstance(groups, (str, bytes)) or not isinstance(groups, Sequence):
        raise ValueError(f"{name}: must be a list with one entry per question")
    if not groups:
        raise ValueError(f"{name}: need at least one question to resample")
    return list(groups)


def agreement(groups: Sequence[Pairs], raters: tuple[str, str] = ("a", "b"), resamples: int = RESAMPLES,
              seed: int = SEED) -> dict:
    """κ, raw agreement and Gwet's AC1 between two raters' yes/no labels pooled over questions, each with its 95%
    question-bootstrap interval.

    groups: one entry per question, in a fixed order: (rater a's labels, rater b's labels), two equal-length lists
        (tuples, 1-D numpy vectors) of 0/1 or bool labels, item by item, as `binary` takes them. A question with no
        pair here still takes part in the resampling, as the question was drawn. At least one question.
    raters: the two raters' names, which name the table's cells.
    Returns {"n": pairs, "questions": questions holding a pair,
             "counts": {"both": both 1, "<a>_only": only a's 1, "<b>_only": only b's 1, "neither": both 0},
             "kappa" | "raw" | "ac1": {"value": float | None, "lo": float | None, "hi": float | None,
                                       "dropped": resamples where the statistic is undefined}}.
    """
    groups = _groups(groups, "agreement")
    if len(raters) != 2 or raters[0] == raters[1] or not all(isinstance(r, str) and r for r in raters):
        raise ValueError("raters: two different names")
    pairs = []
    for i, group in enumerate(groups):
        if isinstance(group, (str, bytes)) or not isinstance(group, Sequence) or len(group) != 2:
            raise ValueError(f"question {i + 1}: must be a pair (rater a's labels, rater b's labels)")
        pairs.append(_pair(group[0], group[1], f"question {i + 1}"))
    tables = np.array([_table(a, b) for a, b in pairs], dtype=np.int64).reshape(len(pairs), 4)
    total = tables.sum(axis=0)
    point = _from_tables(total)
    boots = _from_tables(tables[bootstrap_indices(len(pairs), resamples, seed)].sum(axis=1))
    a_all, b_all = [x for a, _ in pairs for x in a], [y for _, b in pairs for y in b]
    out: dict = {"n": int(total.sum()), "questions": sum(1 for a, _ in pairs if a),
                 "counts": {"both": int(total[0]), f"{raters[0]}_only": int(total[1]),
                            f"{raters[1]}_only": int(total[2]), "neither": int(total[3])}}
    for name in STATISTICS:
        value = kappa_or_none(a_all, b_all) if name == "kappa" else _value(point[name])
        out[name] = {"value": value, **_interval(boots[name])}
    return out


def bang_index(right: int, wrong: int, n: int) -> float | None:
    """Bang's blinding index of one arm, (right - wrong) / n; None when n is 0.

    right: the arm's answers whose guess named the arm; wrong: those whose guess named another arm; n: every answer
        of the arm guessed on, the don't-know guesses included.
    """
    return (right - wrong) / n if n else None


def blinding(groups: Sequence[Sequence[tuple[str, str]]], arms: Sequence[str], dont_know: str,
             resamples: int = RESAMPLES, seed: int = SEED) -> dict[str, dict]:
    """Bang's blinding index per arm, each with its 95% question-bootstrap interval.

    groups: one list per question, in a fixed order, of (arm, guess) pairs, one per answer guessed on: the arm
        that produced the answer, and the guess, which is one of `arms` or `dont_know`. At least one question.
    arms: the arms, distinct; `dont_know` is the guess that names none.
    Returns, in `arms` order, {arm: {"n": answers, "right": guesses naming it, "wrong": guesses naming another arm,
        "dont_know": don't-know guesses, "index": {"value", "lo", "hi", "dropped"}}}, "dropped" counting the
        resamples that hold none of the arm's answers.
    """
    groups = _groups(groups, "blinding")
    arms = list(arms)
    if not arms or len(set(arms)) != len(arms) or dont_know in arms:
        raise ValueError("arms: distinct arm names, none of them the don't-know guess")
    counts = np.zeros((len(groups), len(arms), 3), dtype=np.int64)  # right, wrong, don't know
    for i, group in enumerate(groups):
        if isinstance(group, (str, bytes)) or not isinstance(group, Sequence):
            raise ValueError(f"question {i + 1}: must list (arm, guess) pairs")
        for pair in group:
            if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
                raise ValueError(f"question {i + 1}: {pair!r} isn't an (arm, guess) pair")
            arm, guess = pair
            if arm not in arms:
                raise ValueError(f"question {i + 1}: {arm!r} isn't one of the arms {arms}")
            if guess != dont_know and guess not in arms:
                raise ValueError(f"question {i + 1}: the guess {guess!r} is neither an arm nor {dont_know!r}")
            counts[i, arms.index(arm), 0 if guess == arm else 2 if guess == dont_know else 1] += 1
    total = counts.sum(axis=0)
    boot = counts[bootstrap_indices(len(groups), resamples, seed)].sum(axis=1).astype(float)
    n = boot.sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        index = np.where(n > 0, (boot[..., 0] - boot[..., 1]) / n, np.nan)
    out = {}
    for j, arm in enumerate(arms):
        right, wrong, unsure = (int(x) for x in total[j])
        n_arm = right + wrong + unsure
        out[arm] = {"n": n_arm, "right": right, "wrong": wrong, "dont_know": unsure,
                    "index": {"value": bang_index(right, wrong, n_arm), **_interval(index[:, j])}}
    return out


def raw_counts(a: Sequence[Hashable], b: Sequence[Hashable]) -> dict:
    """Raw agreement with its counts, on labels of any kind compared for equality.

    a, b: rater a's and rater b's labels, item by item: two equal-length lists or tuples. A label is a str, a bool
        or an int, and labels of different types never agree (True isn't 1).
    Returns {"n": pairs, "agree": pairs labelled alike, "raw": agree / n, None with no pair}.
    """
    for name, labels in (("rater a", a), ("rater b", b)):
        if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence):
            raise ValueError(f"{name}: must be a list of labels")
        bad = [x for x in labels if not isinstance(x, (str, bool, int))]
        if bad:
            raise ValueError(f"{name}: {bad[0]!r} isn't a label (a str, a bool or an int)")
    if len(a) != len(b):
        raise ValueError(f"rater a gave {len(a)} labels and rater b {len(b)}; both label the same items")
    agree = sum(1 for x, y in zip(a, b) if type(x) is type(y) and x == y)
    return {"n": len(a), "agree": agree, "raw": agree / len(a) if a else None}
