"""Agreement between two raters (raglab/agreement.py): tables worked by hand, Stage 3's κ under evaluate4's rule,
and every bootstrap interval checked resample by resample."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from raglab import agreement
from raglab.evaluate4 import kappa_or_none
from raglab.stats import RESAMPLES, SEED, bootstrap_indices, cohen_kappa

STAGE = Path(__file__).resolve().parents[1]
FEW = 1500  # resamples for the checks that recompute every resample one by one


def labels(both: int, a_only: int, b_only: int, neither: int) -> tuple[list[int], list[int]]:
    """Two raters' labels making this 2x2 table."""
    a = [1] * both + [1] * a_only + [0] * b_only + [0] * neither
    b = [1] * both + [0] * a_only + [1] * b_only + [0] * neither
    return a, b


def close(x, y) -> bool:
    return x is None and y is None or x is not None and y is not None and abs(x - y) < 1e-12


# ---------------------------------------------------------------------------------------------------- point estimates


def test_a_table_worked_by_hand() -> None:
    # 12 pairs: 6 both yes, 2 only a's yes, 1 only b's yes, 3 both no. p_a = 9/12. Chance agreement for κ:
    # (8/12)(7/12) + (4/12)(5/12) = 19/36, so κ = (27/36 - 19/36) / (17/36) = 8/17. For AC1, pi = (8/12 + 7/12) / 2
    # = 5/8 and p_e = 2 (5/8)(3/8) = 15/32, so AC1 = (24/32 - 15/32) / (17/32) = 9/17.
    a, b = labels(6, 2, 1, 3)
    assert agreement.raw_agreement(a, b) == 0.75
    assert close(agreement.kappa(a, b), 8 / 17) and close(agreement.gwet_ac1(a, b), 9 / 17)
    assert agreement.kappa(a, b) == cohen_kappa(a, b, categories=(0, 1)) == kappa_or_none(a, b)


def test_high_agreement_with_a_rare_value_keeps_ac1_high_where_kappa_collapses() -> None:
    # 125 pairs, 118 both yes, 5 only a's, 2 only b's: p_a = 118/125. κ's chance agreement is
    # (123 * 120 + 2 * 5) / 125^2 = 14770/15625, so κ = -20/855 = -4/171. AC1: pi = 243/250,
    # p_e = 2 (243/250)(7/250) = 3402/62500, so AC1 = (59000 - 3402) / (62500 - 3402) = 27799/29549.
    a, b = labels(118, 5, 2, 0)
    assert agreement.raw_agreement(a, b) == 118 / 125
    assert close(agreement.kappa(a, b), float(Fraction(-4, 171)))
    assert close(agreement.gwet_ac1(a, b), float(Fraction(27799, 29549)))


def test_kappa_is_undefined_when_a_rater_uses_one_value_while_ac1_and_raw_agreement_stand() -> None:
    # a says yes four times: κ can't be computed (part 3 then fails). AC1: pi = 7/8, p_e = 7/32, (3/4 - 7/32) /
    # (25/32) = 17/25.
    assert agreement.kappa([1, 1, 1, 1], [1, 1, 1, 0]) is None
    assert close(agreement.gwet_ac1([1, 1, 1, 1], [1, 1, 1, 0]), 17 / 25)
    assert agreement.raw_agreement([1, 1, 1, 1], [1, 1, 1, 0]) == 0.75
    # Stage 3's cohen_kappa calls two identical one-value raters 1.0 and a one-value rater against a varying one (or
    # another one-value rater) 0.0; the rule here calls every such case undefined.
    assert cohen_kappa([1, 1], [1, 1], categories=(0, 1)) == 1.0 and agreement.kappa([1, 1], [1, 1]) is None
    assert cohen_kappa([1, 1, 1, 1], [1, 1, 1, 0], categories=(0, 1)) == 0.0
    assert cohen_kappa([1, 1], [0, 0], categories=(0, 1)) == 0.0 and agreement.kappa([1, 1], [0, 0]) is None
    assert agreement.gwet_ac1([1, 1], [1, 1]) == 1.0 and agreement.gwet_ac1([0, 0, 0], [0, 0, 0]) == 1.0


def test_no_pair_has_no_statistic() -> None:
    assert agreement.raw_agreement([], []) is None
    assert agreement.kappa([], []) is None
    assert agreement.gwet_ac1([], []) is None


def test_kappa_is_stage_3s_cohen_kappa_under_evaluate4s_rule_on_any_labels() -> None:
    rng = np.random.default_rng(7)
    defined = 0
    for _ in range(300):
        n = int(rng.integers(1, 30))
        a, b = rng.integers(0, 2, n).tolist(), rng.integers(0, 2, n).tolist()
        k = agreement.kappa(a, b)
        assert k == kappa_or_none(a, b)
        if len(set(a)) == 2 and len(set(b)) == 2:
            assert k == cohen_kappa(a, b, categories=(0, 1))
            defined += 1
        else:
            assert k is None
        assert -1 <= agreement.gwet_ac1(a, b) <= 1 and 0 <= agreement.raw_agreement(a, b) <= 1
    assert defined > 100


def test_yes_no_labels_may_be_bools_ints_or_a_numpy_vector_and_nothing_else() -> None:
    a, b = [True, False, True, True], [True, True, False, True]
    assert agreement.kappa(a, b) == agreement.kappa([1, 0, 1, 1], [1, 1, 0, 1])
    assert agreement.gwet_ac1(np.array([1, 0, 1, 1]), np.array([True, True, False, True])) == \
        agreement.gwet_ac1(a, b)
    for bad in ([1, 2], [0.0, 1.0], ["1", "0"], [None, 1], [np.float64(1.0), 0]):
        with pytest.raises(ValueError, match="isn't a yes/no label"):
            agreement.kappa(bad, [1, 0])
    for bad in ("10", 1, None, {1: 1}):
        with pytest.raises(ValueError, match="must be a list"):
            agreement.raw_agreement(bad, [1, 0])
    with pytest.raises(ValueError, match="rater a gave 1 labels and rater b 2"):
        agreement.gwet_ac1([1], [1, 0])


# ---------------------------------------------------------------------------------------------------- the bootstrap


GROUPS = [([1, 0, 1], [1, 0, 0]), ([1], [1]), ([0, 0], [0, 1]), ([], []), ([1, 1, 0, 1], [1, 1, 0, 0]),
          ([0], [0]), ([1, 0], [1, 0])]


def by_resample(groups, statistic, resamples: int = FEW, seed: int = SEED) -> tuple:
    """The statistic recomputed on every resample of the questions from its pooled labels, the slow way:
    (lo, hi, dropped)."""
    values = []
    for row in bootstrap_indices(len(groups), resamples, seed):
        a = [x for i in row for x in groups[i][0]]
        b = [y for i in row for y in groups[i][1]]
        values.append(statistic(a, b))
    defined = [v for v in values if v is not None]
    lo, hi = (float(x) for x in np.percentile(defined, [2.5, 97.5])) if defined else (None, None)
    return lo, hi, len(values) - len(defined)


@pytest.mark.parametrize("name, statistic", [("kappa", kappa_or_none), ("raw", agreement.raw_agreement),
                                             ("ac1", agreement.gwet_ac1)])
def test_every_resample_is_the_statistic_of_its_pooled_labels(name, statistic) -> None:
    out = agreement.agreement(GROUPS, resamples=FEW)
    lo, hi, dropped = by_resample(GROUPS, statistic)
    assert close(out[name]["lo"], lo) and close(out[name]["hi"], hi) and out[name]["dropped"] == dropped
    a = [x for g in GROUPS for x in g[0]]
    b = [y for g in GROUPS for y in g[1]]
    assert out[name]["value"] == statistic(a, b)


def test_the_point_estimates_counts_and_the_default_table() -> None:
    out = agreement.agreement(GROUPS, raters=("judges", "grader"))
    assert out["n"] == 13 and out["questions"] == 6  # the empty question holds no pair but is resampled
    assert out["counts"] == {"both": 5, "judges_only": 2, "grader_only": 1, "neither": 5}
    a = [x for g in GROUPS for x in g[0]]
    b = [y for g in GROUPS for y in g[1]]
    assert out["kappa"]["value"] == kappa_or_none(a, b) and out["raw"]["value"] == 10 / 13
    assert out["ac1"]["value"] == agreement.gwet_ac1(a, b)
    assert out == agreement.agreement(GROUPS, ("judges", "grader"), RESAMPLES, SEED)  # stats' 10,000 at 20261120
    assert out["kappa"]["lo"] <= out["kappa"]["value"] <= out["kappa"]["hi"]
    assert out["kappa"]["dropped"] > 0 and out["raw"]["dropped"] == out["ac1"]["dropped"]


def test_a_question_with_no_pair_still_takes_part_in_the_resampling() -> None:
    with_empty = agreement.agreement(GROUPS, resamples=FEW)
    without = agreement.agreement([g for g in GROUPS if g[0]], resamples=FEW)
    assert with_empty["n"] == without["n"] and with_empty["kappa"]["value"] == without["kappa"]["value"]
    assert with_empty["kappa"]["lo"] != without["kappa"]["lo"] or with_empty["kappa"]["hi"] != without["kappa"]["hi"]
    # A resample drawing only questions with no pair has no statistic at all: raw agreement and AC1 drop it too.
    sparse = [([1, 0], [1, 1]), ([], []), ([], [])]
    out = agreement.agreement(sparse, resamples=FEW)
    empty = sum(1 for row in bootstrap_indices(len(sparse), FEW, SEED) if all(i > 0 for i in row))
    assert empty > 0 and out["n"] == 2 and out["questions"] == 1
    for name, statistic in (("raw", agreement.raw_agreement), ("ac1", agreement.gwet_ac1)):
        lo, hi, dropped = by_resample(sparse, statistic)
        assert out[name]["dropped"] == dropped == empty
        assert close(out[name]["lo"], lo) and close(out[name]["hi"], hi)
    assert out["kappa"]["dropped"] == FEW  # rater b only ever says yes


def test_an_undefined_kappa_has_no_interval_and_every_resample_is_dropped() -> None:
    groups = [([0, 0], [0, 1]), ([0], [1]), ([0], [0])]  # rater a only ever says no
    out = agreement.agreement(groups, resamples=FEW)
    assert out["kappa"] == {"value": None, "lo": None, "hi": None, "dropped": FEW}
    assert out["raw"]["value"] == 0.5 and out["raw"]["dropped"] == 0 and out["ac1"]["value"] is not None
    nothing = agreement.agreement([([], []), ([], [])], resamples=FEW)
    for name in agreement.STATISTICS:
        assert nothing[name] == {"value": None, "lo": None, "hi": None, "dropped": FEW}
    assert nothing["n"] == nothing["questions"] == 0


@pytest.mark.parametrize("first", [([1, 0], [0, 0]), ([1, 0], [1, 1]), ([0, 0], [1, 0]), ([1, 1], [1, 0])],
                         ids=["b never says yes", "b never says no", "a never says yes", "a never says no"])
def test_kappa_drops_each_resample_where_either_rater_used_one_value(first) -> None:
    # A resample drawing question 1 and no question 2 leaves one rater with a single value while the other varies:
    # κ is undefined there (the 2x2 formula would give 0) and the resample is dropped. Over all three questions both
    # raters use both values, so the point estimate stands.
    groups = [first, ([1, 0], [1, 0]), ([], [])]
    out = agreement.agreement(groups, resamples=FEW)
    lo, hi, dropped = by_resample(groups, kappa_or_none)
    empty = sum(1 for row in bootstrap_indices(len(groups), FEW, SEED) if all(i == 2 for i in row))
    assert out["kappa"]["value"] == kappa_or_none(first[0] + [1, 0], first[1] + [1, 0]) is not None
    assert out["kappa"]["dropped"] == dropped > empty
    assert close(out["kappa"]["lo"], lo) and close(out["kappa"]["hi"], hi)


def test_the_resampled_questions_and_seed_decide_the_interval() -> None:
    one = agreement.agreement(GROUPS, resamples=FEW, seed=1)
    assert one == agreement.agreement(GROUPS, resamples=FEW, seed=1)
    assert one != agreement.agreement(GROUPS, resamples=FEW, seed=2)
    assert one["kappa"]["value"] == agreement.agreement(GROUPS, resamples=FEW, seed=2)["kappa"]["value"]


def test_malformed_groups_are_refused() -> None:
    with pytest.raises(ValueError, match="at least one question"):
        agreement.agreement([])
    with pytest.raises(ValueError, match="one entry per question"):
        agreement.agreement("ab")
    with pytest.raises(ValueError, match="question 2: must be a pair"):
        agreement.agreement([([1], [1]), ([1], [1], [0])])
    with pytest.raises(ValueError, match="question 1: must be a pair"):
        agreement.agreement(["ab"])
    with pytest.raises(ValueError, match="question 1, rater b: 2 isn't a yes/no label"):
        agreement.agreement([([1], [2])])
    with pytest.raises(ValueError, match="question 1: rater a gave 2 labels and rater b 1"):
        agreement.agreement([([1, 0], [1])])
    with pytest.raises(ValueError, match="two different names"):
        agreement.agreement(GROUPS, raters=("same", "same"))


# ---------------------------------------------------------------------------------------------------- blinding


ARMS = ("hhr-4.8k-med", "base-4.8k-med")
HHR, BASE = ARMS
CANT = "cant-tell"


def test_bangs_index_per_arm_counts_the_dont_know_answers_in_n_only() -> None:
    groups = [[(HHR, HHR), (BASE, BASE)], [(HHR, HHR), (BASE, CANT)], [(HHR, BASE), (BASE, CANT)], [(HHR, CANT)]]
    out = agreement.blinding(groups, ARMS, CANT, resamples=FEW)
    assert list(out) == list(ARMS)
    assert {k: out[HHR][k] for k in ("n", "right", "wrong", "dont_know")} == {"n": 4, "right": 2, "wrong": 1,
                                                                               "dont_know": 1}
    assert out[HHR]["index"]["value"] == (2 - 1) / 4 and out[BASE]["index"]["value"] == (1 - 0) / 3
    assert agreement.bang_index(5, 0, 5) == 1.0 and agreement.bang_index(0, 5, 5) == -1.0
    assert agreement.bang_index(0, 0, 5) == 0.0 and agreement.bang_index(2, 2, 6) == 0.0
    assert agreement.bang_index(0, 0, 0) is None


@pytest.mark.parametrize("seed", [None, 7], ids=["the default seed", "a seed passed"])
def test_the_blinding_interval_is_bangs_index_of_each_resample_and_an_absent_arm_is_dropped(seed) -> None:
    groups = [[(HHR, HHR), (BASE, HHR)], [(HHR, BASE)], [(HHR, HHR)], [(HHR, CANT), (BASE, BASE)], [(HHR, HHR)]]
    out = agreement.blinding(groups, ARMS, CANT, resamples=FEW, **({} if seed is None else {"seed": seed}))
    for arm in ARMS:
        values = []
        for row in bootstrap_indices(len(groups), FEW, SEED if seed is None else seed):
            mine = [guess for i in row for a, guess in groups[i] if a == arm]
            right = sum(g == arm for g in mine)
            wrong = sum(g not in (arm, CANT) for g in mine)
            values.append(agreement.bang_index(right, wrong, len(mine)))
        defined = [v for v in values if v is not None]
        lo, hi = np.percentile(defined, [2.5, 97.5])
        assert close(out[arm]["index"]["lo"], float(lo)) and close(out[arm]["index"]["hi"], float(hi))
        assert out[arm]["index"]["dropped"] == len(values) - len(defined)
    assert out[HHR]["index"]["dropped"] == 0 and out[BASE]["index"]["dropped"] > 0
    nobody = agreement.blinding([[(HHR, CANT)]], ARMS, CANT, resamples=FEW)[BASE]
    assert nobody == {"n": 0, "right": 0, "wrong": 0, "dont_know": 0,
                      "index": {"value": None, "lo": None, "hi": None, "dropped": FEW}}


def test_malformed_guesses_are_refused() -> None:
    with pytest.raises(ValueError, match="isn't one of the arms"):
        agreement.blinding([[("closed-med", HHR)]], ARMS, CANT)
    with pytest.raises(ValueError, match="neither an arm nor"):
        agreement.blinding([[(HHR, "hhr")]], ARMS, CANT)
    with pytest.raises(ValueError, match="isn't an \\(arm, guess\\) pair"):
        agreement.blinding([[(HHR,)]], ARMS, CANT)
    with pytest.raises(ValueError, match="isn't an \\(arm, guess\\) pair"):
        agreement.blinding([["ab"]], ARMS, CANT)
    with pytest.raises(ValueError, match="must list \\(arm, guess\\) pairs"):
        agreement.blinding([HHR], ARMS, CANT)
    with pytest.raises(ValueError, match="distinct arm names"):
        agreement.blinding([[(HHR, HHR)]], (HHR, HHR), CANT)
    with pytest.raises(ValueError, match="distinct arm names"):
        agreement.blinding([[(HHR, HHR)]], (HHR, CANT), CANT)
    with pytest.raises(ValueError, match="at least one question"):
        agreement.blinding([], ARMS, CANT)


# ---------------------------------------------------------------------------------------------------- practice


def test_raw_agreement_with_counts_takes_labels_of_any_kind() -> None:
    assert agreement.raw_counts(["yes", "no", "partly"], ["yes", "partly", "partly"]) == {"n": 3, "agree": 2,
                                                                                         "raw": 2 / 3}
    assert agreement.raw_counts([True, False], [True, True]) == {"n": 2, "agree": 1, "raw": 0.5}
    assert agreement.raw_counts([], []) == {"n": 0, "agree": 0, "raw": None}
    assert agreement.raw_counts([True], [1])["agree"] == 0  # a bool and an int are different labels
    with pytest.raises(ValueError, match="rater a gave 2 labels and rater b 1"):
        agreement.raw_counts(["yes", "no"], ["yes"])
    for bad in ([None], [0.5], [("a",)]):
        with pytest.raises(ValueError, match="isn't a label"):
            agreement.raw_counts(bad, ["yes"])
    with pytest.raises(ValueError, match="must be a list"):
        agreement.raw_counts("yes", "yes")


# ---------------------------------------------------------------------------------------------------- determinism


def numbers() -> dict:
    """Every kind of number this module gives, on fixed inputs: what the determinism test compares."""
    blind = [[(HHR, HHR), (BASE, CANT)], [(HHR, BASE), (BASE, BASE)], [(HHR, CANT)], [(BASE, HHR), (HHR, HHR)]]
    return {"agreement": agreement.agreement(GROUPS, ("judges", "grader")),
            "blinding": agreement.blinding(blind, ARMS, CANT),
            "raw": agreement.raw_counts(["a", "b", "c"], ["a", "c", "c"]),
            "scalars": [agreement.kappa(*labels(6, 2, 1, 3)), agreement.gwet_ac1(*labels(118, 5, 2, 0))]}


def _numbers_in_a_new_interpreter(hash_seed: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
    env.update({"PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(STAGE), "PYTHONDONTWRITEBYTECODE": "1"})
    code = "import json; from tests.test_agreement import numbers; print(json.dumps(numbers(), sort_keys=True))"
    done = subprocess.run([sys.executable, "-c", code], cwd=STAGE, env=env, capture_output=True, text=True,
                          timeout=600)
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_every_number_comes_out_the_same_on_every_run_whatever_the_hash_seed() -> None:
    here = json.dumps(numbers(), sort_keys=True, allow_nan=False) + "\n"
    assert here == json.dumps(numbers(), sort_keys=True, allow_nan=False) + "\n"
    assert _numbers_in_a_new_interpreter("0") == here == _numbers_in_a_new_interpreter("random")
