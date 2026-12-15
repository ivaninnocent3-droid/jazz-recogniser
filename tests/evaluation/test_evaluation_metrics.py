import pytest

from jazz_recogniser.evaluation.metrics import (
    evaluate_ranking,
    rank_of,
    summarise,
)


def test_rank_of_is_one_based_and_none_when_absent():
    assert rank_of(["a", "b", "c"], {"b"}) == 2
    assert rank_of(["a", "b", "c"], {"c", "b"}) == 2
    assert rank_of(["a", "b"], {"z"}) is None


def test_exact_match_at_top():
    result = evaluate_ranking(["cherokee", "ko_ko"], "cherokee")

    assert result["rank"] == 1
    assert result["top1"] and result["top5"]
    assert result["reciprocal_rank"] == 1.0


def test_contrafact_gets_family_credit_but_not_exact_credit():
    ranking = ["ko_ko", "x", "cherokee"]

    result = evaluate_ranking(ranking, "cherokee", {"cherokee", "ko_ko"})

    assert result["rank"] == 3
    assert not result["top1"]
    assert result["top5"]
    assert result["family_rank"] == 1
    assert result["family_top1"]


def test_family_always_includes_true_tune():
    result = evaluate_ranking(["a", "b"], "b", family={"z"})

    assert result["family_rank"] == 2


def test_missing_tune_scores_zero():
    result = evaluate_ranking(["a", "b"], "c")

    assert result["rank"] is None
    assert result["reciprocal_rank"] == 0.0
    assert not result["top5"] and not result["family_top5"]


def test_summarise_accuracies_mrr_and_chance():
    results = [
        evaluate_ranking(["t"], "t"),                    # rank 1
        evaluate_ranking(["a", "b", "t"], "t"),          # rank 3
        evaluate_ranking(["k", "t"], "t", {"t", "k"}),   # rank 2, family 1
        evaluate_ranking(["a"], "t"),                    # not ranked
    ]

    summary = summarise(results, candidate_count=10)

    assert summary["recordings"] == 4
    assert summary["top1_accuracy"] == 0.25
    assert summary["top5_accuracy"] == 0.75
    assert summary["family_top1_accuracy"] == 0.5
    assert summary["mean_reciprocal_rank"] == pytest.approx(
        (1 + 1 / 3 + 1 / 2 + 0) / 4
    )
    assert summary["median_rank"] == 2
    assert summary["not_ranked"] == 1
    assert summary["chance_top1"] == 0.1
    assert summary["chance_top5"] == 0.5


def test_chance_is_capped_for_small_candidate_sets():
    summary = summarise([evaluate_ranking(["t"], "t")], candidate_count=3)

    assert summary["chance_top5"] == 1.0


def test_summarise_rejects_empty_results():
    with pytest.raises(ValueError):
        summarise([], candidate_count=5)
