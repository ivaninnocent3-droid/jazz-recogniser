"""Ranking metrics for tune identification.

A method returns (tune_id, score) predictions, higher score = better.
Tunes with equal scores are tied: metrics give the expected value under
a random tie-break, so a method cannot gain or lose from the order in
which it lists tied tunes. A tune tied with 9 others in positions 1-10,
for example, has an expected rank of 5.5 and a 0.5 chance of top 5.

"Family" metrics also give credit for ranking a tune with the same chord
changes as the true tune (a contrafact, e.g. Ko Ko for Cherokee), since
harmony alone cannot tell those apart.

top{k} for large k (50, 100) is the recall of a shortlist of k tunes:
how often the true tune survives a filter that keeps the top k.
"""

from math import comb
from statistics import median


TOP_K = (1, 5, 50, 100)


def target_position(
    predictions: list[tuple[str, float]],
    targets: set[str],
) -> tuple[int, int, int] | None:
    """Where the best-scoring target sits among the predictions.

    Returns (better, tied, targets_tied): the number of non-target tunes
    scoring strictly higher than the best target, the size of the tie
    group at that score (targets included), and how many targets are in
    it. None if no target was predicted.
    """

    scores = dict(predictions)
    target_scores = [scores[t] for t in targets if t in scores]

    if not target_scores:
        return None

    best = max(target_scores)

    better = sum(
        1 for tune_id, score in scores.items()
        if score > best and tune_id not in targets
    )
    tied = sum(1 for score in scores.values() if score == best)
    targets_tied = sum(
        1 for tune_id, score in scores.items()
        if score == best and tune_id in targets
    )

    return better, tied, targets_tied


def expected_rank(position: tuple[int, int, int]) -> float:
    """Expected rank of the first target after a random tie-break."""

    better, tied, targets_tied = position

    # The first of m targets among n shuffled items sits, on average,
    # at (n + 1) / (m + 1).
    return better + (tied + 1) / (targets_tied + 1)


def chance_within(position: tuple[int, int, int], k: int) -> float:
    """Probability that a target lands in the top k after a tie-break."""

    better, tied, targets_tied = position
    slots = k - better

    if slots <= 0:
        return 0.0

    if slots >= tied:
        return 1.0

    # One minus the chance that none of the targets fill the slots.
    return 1.0 - comb(tied - targets_tied, slots) / comb(tied, slots)


def expected_reciprocal_rank(position: tuple[int, int, int]) -> float:
    """Expected 1/rank of a single target after a random tie-break."""

    better, tied, targets_tied = position

    if targets_tied != 1:
        raise ValueError("Reciprocal rank is defined for a single target")

    return sum(1.0 / (better + i) for i in range(1, tied + 1)) / tied


def evaluate_predictions(
    predictions: list[tuple[str, float]],
    true_tune_id: str,
    family: set[str] | None = None,
) -> dict:
    """Score one recording's predictions against its label."""

    family = set(family or ()) | {true_tune_id}

    exact = target_position(predictions, {true_tune_id})
    group = target_position(predictions, family)

    result = {
        "rank": expected_rank(exact) if exact else None,
        "family_rank": expected_rank(group) if group else None,
        "reciprocal_rank": expected_reciprocal_rank(exact) if exact else 0.0,
    }

    for k in TOP_K:
        result[f"top{k}"] = chance_within(exact, k) if exact else 0.0
        result[f"family_top{k}"] = chance_within(group, k) if group else 0.0

    return result


def summarise(results: list[dict], candidate_count: int) -> dict:
    """Aggregate per-recording results.

    chance_top{k} is the top-k accuracy a random ranking would get over
    the same number of candidates, for context.
    """

    count = len(results)

    if count == 0:
        raise ValueError("No results to summarise")

    ranks = [r["rank"] for r in results if r["rank"] is not None]

    summary = {
        "recordings": count,
        "candidates": candidate_count,
        "mean_reciprocal_rank": (
            sum(r["reciprocal_rank"] for r in results) / count
        ),
        "median_rank": median(ranks) if ranks else None,
        "not_ranked": count - len(ranks),
        # Rank as a fraction of the candidates (unranked counts as last):
        # how much of the database a filter must keep to retain the tune.
        # A random ranking averages about 0.5.
        "mean_rank_percentile": sum(
            (r["rank"] / candidate_count) if r["rank"] is not None else 1.0
            for r in results
        ) / count,
    }

    for k in TOP_K:
        summary[f"top{k}_accuracy"] = (
            sum(r[f"top{k}"] for r in results) / count
        )
        summary[f"family_top{k}_accuracy"] = (
            sum(r[f"family_top{k}"] for r in results) / count
        )
        summary[f"chance_top{k}"] = min(1.0, k / candidate_count)

    return summary
