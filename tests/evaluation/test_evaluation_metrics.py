import pytest

from jazz_recogniser.evaluation.metrics import (
    chance_within,
    evaluate_predictions,
    expected_rank,
    expected_reciprocal_rank,
    summarise,
    target_position,
)


def ranked(*tune_ids):
    """Predictions with distinct scores, best first."""
    return [(tune_id, -float(i)) for i, tune_id in enumerate(tune_ids)]


def test_target_position_counts_better_and_tied():
    predictions = [("a", 3.0), ("b", 2.0), ("c", 2.0), ("t", 2.0), ("d", 1.0)]

    assert target_position(predictions, {"t"}) == (1, 3, 1)
    assert target_position(predictions, {"t", "c"}) == (1, 3, 2)
    assert target_position(predictions, {"z"}) is None


def test_distinct_scores_behave_like_plain_ranks():
    result = evaluate_predictions(ranked("a", "b", "t"), "t")

    assert result["rank"] == 3
    assert result["reciprocal_rank"] == pytest.approx(1 / 3)
    assert result["top1"] == 0.0
    assert result["top5"] == 1.0


def test_ties_use_expected_values():
    # t is tied with 9 others for positions 1-10.
    predictions = [(f"x{i}", 0.0) for i in range(9)] + [("t", 0.0)]

    result = evaluate_predictions(predictions, "t")

    assert result["rank"] == 5.5
    assert result["top1"] == pytest.approx(0.1)
    assert result["top5"] == pytest.approx(0.5)
    assert result["top50"] == 1.0
    assert result["reciprocal_rank"] == pytest.approx(
        sum(1 / i for i in range(1, 11)) / 10
    )


def test_listing_order_within_a_tie_does_not_matter():
    first = evaluate_predictions([("t", 0.0), ("a", 0.0), ("b", 0.0)], "t")
    last = evaluate_predictions([("a", 0.0), ("b", 0.0), ("t", 0.0)], "t")

    assert first == last


def test_chance_within_matches_hand_calculation():
    # 2 better, then a tie of 4 holding 1 target: positions 3-6 equally likely.
    assert chance_within((2, 4, 1), 2) == 0.0
    assert chance_within((2, 4, 1), 4) == pytest.approx(0.5)
    assert chance_within((2, 4, 1), 6) == 1.0
    # Two targets in a tie of 4, one slot: 1 - P(slot holds a non-target).
    assert chance_within((0, 4, 2), 1) == pytest.approx(0.5)
    # Two slots: 1 - C(2,2)/C(4,2) = 1 - 1/6.
    assert chance_within((0, 4, 2), 2) == pytest.approx(5 / 6)


def test_expected_rank_with_several_targets_in_a_tie():
    # First of 2 targets among 4 shuffled items: (4 + 1) / 3.
    assert expected_rank((0, 4, 2)) == pytest.approx(5 / 3)


def test_reciprocal_rank_needs_a_single_target():
    assert expected_reciprocal_rank((0, 1, 1)) == 1.0

    with pytest.raises(ValueError):
        expected_reciprocal_rank((0, 4, 2))


def test_contrafact_gets_family_credit_but_not_exact_credit():
    result = evaluate_predictions(
        ranked("ko_ko", "x", "cherokee"), "cherokee", {"cherokee", "ko_ko"}
    )

    assert result["rank"] == 3
    assert result["top1"] == 0.0
    assert result["family_rank"] == 1
    assert result["family_top1"] == 1.0


def test_family_always_includes_true_tune():
    result = evaluate_predictions(ranked("a", "b"), "b", family={"z"})

    assert result["family_rank"] == 2


def test_missing_tune_scores_zero():
    result = evaluate_predictions(ranked("a", "b"), "c")

    assert result["rank"] is None
    assert result["reciprocal_rank"] == 0.0
    assert result["top100"] == 0.0 and result["family_top100"] == 0.0


def test_summarise_accuracies_mrr_and_chance():
    results = [
        evaluate_predictions(ranked("t"), "t"),                         # rank 1
        evaluate_predictions(ranked("a", "b", "t"), "t"),               # rank 3
        evaluate_predictions(ranked("k", "t"), "t", {"t", "k"}),        # rank 2, family 1
        evaluate_predictions(ranked("a"), "t"),                         # not ranked
    ]

    summary = summarise(results, candidate_count=200)

    assert summary["recordings"] == 4
    assert summary["top1_accuracy"] == 0.25
    assert summary["top5_accuracy"] == 0.75
    assert summary["top100_accuracy"] == 0.75
    assert summary["family_top1_accuracy"] == 0.5
    assert summary["mean_reciprocal_rank"] == pytest.approx(
        (1 + 1 / 3 + 1 / 2 + 0) / 4
    )
    assert summary["median_rank"] == 2
    assert summary["not_ranked"] == 1
    assert summary["chance_top1"] == 0.005
    assert summary["chance_top50"] == 0.25
    assert summary["chance_top100"] == 0.5
    # Ranks 1, 3, 2 out of 200, plus an unranked recording counted as last.
    assert summary["mean_rank_percentile"] == pytest.approx(
        (1 / 200 + 3 / 200 + 2 / 200 + 1.0) / 4
    )


def test_chance_is_capped_for_small_candidate_sets():
    summary = summarise([evaluate_predictions(ranked("t"), "t")], candidate_count=3)

    assert summary["chance_top5"] == 1.0


def test_summarise_rejects_empty_results():
    with pytest.raises(ValueError):
        summarise([], candidate_count=5)
