
from jazz_recogniser.matching.root_movement_similarity import (
    root_movement_similarity,
)


def test_identical_sequences_score_one():
    assert root_movement_similarity([5, 5, 7], [5, 5, 7]) == 1.0


def test_different_sequences_score_zero():
    assert root_movement_similarity([1, 2, 3], [4, 5, 6]) == 0.0


def test_partial_match():
    similarity = root_movement_similarity(
        [5, 5, 5, 7],
        [5, 5, 7],
    )

    assert similarity == 0.75


def test_order_matters():
    similarity = root_movement_similarity(
        [5, 7, 2],
        [2, 7, 5],
    )

    assert similarity < 1.0


def test_both_empty_sequences_score_one():
    assert root_movement_similarity([], []) == 1.0


def test_one_empty_sequence_scores_zero():
    assert root_movement_similarity([], [5, 7]) == 0.0
    assert root_movement_similarity([5, 7], []) == 0.0
