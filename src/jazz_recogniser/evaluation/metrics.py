"""Ranking metrics for tune identification.

A method returns tune IDs ranked best first. "Family" metrics also give
credit for ranking a tune with the same chord changes as the true tune
(a contrafact, e.g. Ko Ko for Cherokee), since harmony alone cannot tell
those apart.
"""

from statistics import median


TOP_K = (1, 5)


def rank_of(ranking: list[str], tune_ids: set[str]) -> int | None:
    """1-based rank of the first tune in tune_ids, or None if absent."""

    for index, tune_id in enumerate(ranking, start=1):
        if tune_id in tune_ids:
            return index

    return None


def evaluate_ranking(
    ranking: list[str],
    true_tune_id: str,
    family: set[str] | None = None,
) -> dict:
    """Score one recording's ranking against its label."""

    family = set(family or ()) | {true_tune_id}

    rank = rank_of(ranking, {true_tune_id})
    family_rank = rank_of(ranking, family)

    result = {
        "rank": rank,
        "family_rank": family_rank,
        "reciprocal_rank": 1.0 / rank if rank else 0.0,
    }

    for k in TOP_K:
        result[f"top{k}"] = rank is not None and rank <= k
        result[f"family_top{k}"] = (
            family_rank is not None and family_rank <= k
        )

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
