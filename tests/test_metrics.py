"""Hand-worked cases for matching and scores. Every expected number is derived in a comment."""

from __future__ import annotations

import pytest

from quadscore.geometry import box_to_quad
from quadscore.metrics import (
    Counts,
    Scores,
    evaluate_page,
    greedy_match,
    kendall_counts,
    levenshtein,
)
from quadscore.types import Word


def w(text: str, x0: float, y0: float, x1: float, y1: float, group: int = 0) -> Word:
    return Word(text=text, polygon=box_to_quad(x0, y0, x1, y1), group=group)


# --- matching -------------------------------------------------------------------------------


def test_match_respects_threshold() -> None:
    gts = [w("a", 0, 0, 2, 2), w("b", 10, 0, 12, 2)]
    # p0 vs g0: shifted by 1 in x -> intersection 2, union 6 -> IoU 1/3; p1 == g1; p2 far away
    preds = [w("a", 1, 0, 3, 2), w("b", 10, 0, 12, 2), w("c", 50, 50, 51, 51)]
    assert greedy_match(gts, preds, 0.5) == [(1, 1)]
    assert sorted(greedy_match(gts, preds, 0.3)) == [(0, 0), (1, 1)]


def test_match_threshold_is_inclusive() -> None:
    gts = [w("a", 0, 0, 2, 2)]
    preds = [w("a", 1, 0, 3, 2)]  # IoU exactly 1/3
    assert greedy_match(gts, preds, 1 / 3) == [(0, 0)]


def test_match_is_one_to_one_and_prefers_higher_iou() -> None:
    gts = [w("a", 0, 0, 2, 1)]
    # p0 covers 1.8 of 2 -> IoU 0.9; p1 is exact (IoU 1). Only the better one, p1, may match.
    preds = [w("a", 0, 0, 1.8, 1), w("a", 0, 0, 2, 1)]
    assert greedy_match(gts, preds, 0.5) == [(0, 1)]


def test_match_each_prediction_goes_to_its_best_ground_truth() -> None:
    # g0=[0,4], g1=[3,7] (height 1). p0=[0,4] matches g0 with IoU 1 and g1 with 1/7.
    # p1=[3,6.5]: IoU with g1 = 3.5/4 = 0.875, with g0 = 1/(4+3.5-1) = 0.154.
    gts = [w("a", 0, 0, 4, 1), w("b", 3, 0, 7, 1)]
    preds = [w("a", 0, 0, 4, 1), w("b", 3, 0, 6.5, 1)]
    assert sorted(greedy_match(gts, preds, 0.1)) == [(0, 0), (1, 1)]


def test_match_is_greedy_not_optimal() -> None:
    # Documented behaviour (as in ICDAR-style protocols): the highest IoU pair is taken first even
    # when another assignment would match more words.
    # g0=[0,10], g1=[10,20] (height 1); p0=[1,11]: IoU with g0 = 9/11, with g1 = 1/19.
    # p1=[0,9]: IoU with g0 = 0.9, with g1 = 0. Greedy: (g0,p1) at 0.9 first, then (g0,p0) is
    # blocked and (g1,p0) at 1/19 is below the threshold.
    gts = [w("a", 0, 0, 10, 1), w("b", 10, 0, 20, 1)]
    preds = [w("a", 1, 0, 11, 1), w("a", 0, 0, 9, 1)]
    assert greedy_match(gts, preds, 0.5) == [(0, 1)]


def test_match_empty_inputs() -> None:
    assert greedy_match([], [w("a", 0, 0, 1, 1)], 0.5) == []
    assert greedy_match([w("a", 0, 0, 1, 1)], [], 0.5) == []


# --- detection scores -----------------------------------------------------------------------


def test_scores_from_counts_hand_worked() -> None:
    # 4 GT, 5 predictions, 3 matched: P = 3/5, R = 3/4, F1 = 2*0.6*0.75/1.35 = 2/3
    s = Scores.from_counts(Counts(n_gt=4, n_pred=5, n_match=3))
    assert s.precision == pytest.approx(0.6)
    assert s.recall == pytest.approx(0.75)
    assert s.f1 == pytest.approx(2 / 3)


def test_scores_undefined_ratios_are_none_not_perfect() -> None:
    # Nothing to score: every ratio is undefined.
    both_empty = Scores.from_counts(Counts())
    assert (both_empty.precision, both_empty.recall, both_empty.f1) == (None, None, None)
    assert both_empty.word_accuracy is None
    # A silent engine: precision undefined (not 1.0), recall 0, so F1 is 0.
    nothing_predicted = Scores.from_counts(Counts(n_gt=3))
    assert (nothing_predicted.precision, nothing_predicted.recall, nothing_predicted.f1) == (
        None,
        0.0,
        0.0,
    )
    assert (nothing_predicted.word_accuracy, nothing_predicted.e2e_f1) == (0.0, 0.0)
    # Predictions on a page without ground truth: precision 0, recall undefined, F1 0.
    all_false = Scores.from_counts(Counts(n_pred=2))
    assert (all_false.precision, all_false.recall, all_false.f1) == (0.0, None, 0.0)


def test_counts_add_is_micro_average() -> None:
    # page 1: 1/2 matched of 2 GT; page 2: 3/3 of 4 GT -> micro P = 4/5, R = 4/6
    total = Counts(n_gt=2, n_pred=2, n_match=1) + Counts(n_gt=4, n_pred=3, n_match=3)
    s = Scores.from_counts(total)
    assert s.precision == pytest.approx(4 / 5)
    assert s.recall == pytest.approx(4 / 6)


# --- text -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b", "d"),
    [("", "", 0), ("abc", "", 3), ("", "ab", 2), ("kitten", "sitting", 3), ("flaw", "lawn", 2)],
)
def test_levenshtein(a: str, b: str, d: int) -> None:
    assert levenshtein(a, b) == d
    assert levenshtein(b, a) == d


def test_end_to_end_and_cer_hand_worked() -> None:
    gts = [w("kitten", 0, 0, 6, 1), w("abc", 10, 0, 13, 1), w("missed", 20, 0, 26, 1)]
    preds = [w("sitting", 0, 0, 6, 1), w("abc", 10, 0, 13, 1), w("extra", 40, 0, 45, 1)]
    c = evaluate_page(gts, preds, 0.5)
    # matched: (kitten, sitting) and (abc, abc); exact text: 1
    assert (c.n_gt, c.n_pred, c.n_match, c.n_text_exact) == (3, 3, 2, 1)
    # CER over matched pairs: (3 + 0) / (6 + 3) = 1/3
    s = Scores.from_counts(c)
    assert s.cer == pytest.approx(1 / 3)
    # word accuracy = exact / GT = 1/3; e2e precision = exact / predictions = 1/3
    assert s.word_accuracy == pytest.approx(1 / 3)
    assert s.e2e_precision == pytest.approx(1 / 3)
    assert s.e2e_f1 == pytest.approx(1 / 3)


def test_cer_undefined_without_matches() -> None:
    assert Scores.from_counts(Counts(n_gt=1, n_pred=1)).cer is None


# --- reading order --------------------------------------------------------------------------


def test_kendall_single_group_hand_worked() -> None:
    # GT order 0,1,2,3 placed by the engine at positions 0,2,1,3.
    # pairs (0,1)C (0,2)C (0,3)C (1,2)D (1,3)C (2,3)C -> C=5, D=1, tau = 4/6
    matches = [(0, 0), (1, 2), (2, 1), (3, 3)]
    c, d = kendall_counts(matches, groups=[0, 0, 0, 0])
    assert (c, d) == (5, 1)
    s = Scores.from_counts(Counts(concordant=c, discordant=d))
    assert s.kendall_tau == pytest.approx(4 / 6)


def test_kendall_only_compares_within_group() -> None:
    # group 7 = GT words 0,1 placed at 1,0 -> D; group 9 = GT words 2,3 placed at 2,3 -> C.
    # cross-group pairs are ignored because the dataset defines no order between groups.
    matches = [(0, 1), (1, 0), (2, 2), (3, 3)]
    assert kendall_counts(matches, groups=[7, 7, 9, 9]) == (1, 1)


def test_kendall_reversed_is_minus_one() -> None:
    matches = [(0, 2), (1, 1), (2, 0)]
    c, d = kendall_counts(matches, groups=[0, 0, 0])
    assert Scores.from_counts(Counts(concordant=c, discordant=d)).kendall_tau == -1.0


def test_kendall_undefined_with_fewer_than_two_matches() -> None:
    assert kendall_counts([(0, 0)], groups=[0]) == (0, 0)
    assert Scores.from_counts(Counts()).kendall_tau is None


def test_evaluate_page_counts_reading_order() -> None:
    gts = [w("a", 0, 0, 1, 1), w("b", 2, 0, 3, 1), w("c", 4, 0, 5, 1)]
    preds = [w("c", 4, 0, 5, 1), w("a", 0, 0, 1, 1), w("b", 2, 0, 3, 1)]
    c = evaluate_page(gts, preds, 0.5)
    # engine order: a at 1, b at 2, c at 0 -> (a,b)C (a,c)D (b,c)D
    assert (c.concordant, c.discordant) == (1, 2)


def test_counts_round_trip_dict() -> None:
    c = Counts(1, 2, 3, 4, 5, 6, 7, 8)
    assert Counts.from_dict(c.to_dict()) == c
