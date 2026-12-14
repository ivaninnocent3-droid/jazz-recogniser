
from collections import defaultdict
from pathlib import Path
import json
import random
import sys


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATABASE_DIR = (
    PROJECT_ROOT
    / "data"
    / "jazz_database"
    / "jazz_full_1460_rebuild_test"
)

SAMPLE_SIZE = 100
REPEATS = 1
RANDOM_SEED = 42

MOVEMENT_WEIGHT = 0.65
QUALITY_WEIGHT = 0.35

# Numerical tolerance for treating scores as equal.
TIE_TOLERANCE = 1e-12


# ============================================================
# IMPORTS
# ============================================================

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from jazz_recogniser.harmony.progression_fingerprint import (
    build_progression_fingerprint,
)


# ============================================================
# BUILDING SEQUENCES
# ============================================================

def build_sequences(events):
    """
    Build root movement and transition sequences.

    Crucially, only compare events that were adjacent in the
    original expanded progression.

    If an event is missing, a gap remains. We never invent a
    transition across that gap.
    """

    movements = []
    transitions = []

    for previous, current in zip(events, events[1:]):

        previous_index = previous["expanded_event_index"]
        current_index = current["expanded_event_index"]

        # Do not create a transition across a missing event.
        if current_index != previous_index + 1:
            continue

        movement = (
            current["root_pitch_class"]
            - previous["root_pitch_class"]
        ) % 12

        movements.append(movement)

        transitions.append(
            (
                movement,
                previous["quality"],
                current["quality"],
            )
        )

    return movements, transitions


# ============================================================
# SIMULATING RECOGNITION ERRORS
# ============================================================

def mutate_events(
    original_events,
    scenario,
    rng,
    available_qualities,
):
    """
    Create a corrupted copy of a tune's chord events.

    The original expanded_event_index is retained, allowing
    build_sequences() to identify gaps correctly.
    """

    events = [
        event.copy()
        for event in original_events
    ]

    rates = {
        "missing": 0.0,
        "quality": 0.0,
        "root": 0.0,
    }

    if scenario == "missing":
        rates["missing"] = 0.15

    elif scenario == "quality":
        rates["quality"] = 0.15

    elif scenario == "root":
        rates["root"] = 0.15

    elif scenario == "combined":
        rates["missing"] = 0.10
        rates["quality"] = 0.10
        rates["root"] = 0.10

    # --------------------------------------------------------
    # 1. Remove chord events
    # --------------------------------------------------------

    if rates["missing"] > 0 and len(events) > 2:

        number_to_remove = round(
            len(events) * rates["missing"]
        )

        number_to_remove = min(
            number_to_remove,
            len(events) - 2,
        )

        indices_to_remove = set(
            rng.sample(
                range(len(events)),
                number_to_remove,
            )
        )

        events = [
            event
            for index, event in enumerate(events)
            if index not in indices_to_remove
        ]

    # --------------------------------------------------------
    # 2. Change chord qualities
    # --------------------------------------------------------

    if rates["quality"] > 0:

        for event in events:

            if rng.random() < rates["quality"]:

                alternatives = [
                    quality
                    for quality in available_qualities
                    if quality != event["quality"]
                ]

                if alternatives:
                    event["quality"] = rng.choice(
                        alternatives
                    )

    # --------------------------------------------------------
    # 3. Change chord roots
    # --------------------------------------------------------

    if rates["root"] > 0:

        for event in events:

            if rng.random() < rates["root"]:

                # Change the root by a random non-zero
                # number of semitones.
                offset = rng.randint(1, 11)

                event["root_pitch_class"] = (
                    event["root_pitch_class"] + offset
                ) % 12

    return events


# ============================================================
# SEQUENCE SIMILARITY
# ============================================================

def root_token_similarity(a, b):
    """Exact root movement match."""

    return 1.0 if a == b else 0.0


def transition_token_similarity(a, b):
    """
    Compare two harmonic transitions.

    a and b contain:
        (root movement, previous quality, current quality)

    Root movement: 65%
    Chord qualities: 35%
    """

    movement_score = (
        1.0 if a[0] == b[0] else 0.0
    )

    previous_quality_score = (
        1.0 if a[1] == b[1] else 0.0
    )

    current_quality_score = (
        1.0 if a[2] == b[2] else 0.0
    )

    quality_score = (
        previous_quality_score
        + current_quality_score
    ) / 2

    return (
        MOVEMENT_WEIGHT * movement_score
        + QUALITY_WEIGHT * quality_score
    )


def weighted_lcs_similarity(
    sequence_a,
    sequence_b,
    token_similarity,
):
    """
    Weighted longest common subsequence similarity.

    Allows:
    - Missing events.
    - Partially matching transitions.
    - Different progression lengths.

    Returns a score between 0 and 1.
    """

    if not sequence_a and not sequence_b:
        return 1.0

    if not sequence_a or not sequence_b:
        return 0.0

    # Keep the shorter sequence as the DP row.
    if len(sequence_a) < len(sequence_b):
        sequence_a, sequence_b = sequence_b, sequence_a

    previous_row = [0.0] * (len(sequence_b) + 1)

    for item_a in sequence_a:

        current_row = [0.0]

        for j, item_b in enumerate(sequence_b, start=1):

            diagonal = (
                previous_row[j - 1]
                + token_similarity(item_a, item_b)
            )

            skip_a = previous_row[j]
            skip_b = current_row[j - 1]

            current_row.append(
                max(diagonal, skip_a, skip_b)
            )

        previous_row = current_row

    return (
        previous_row[-1]
        / max(len(sequence_a), len(sequence_b))
    )


# ============================================================
# TIE-AWARE RANKING
# ============================================================

def calculate_rank(scores, target_index):
    """
    Calculate the target's ranking, accounting for ties.

    Best rank:
        The target is placed first among tied candidates.

    Worst rank:
        The target is placed last among tied candidates.

    Average rank:
        The midpoint of those positions.
    """

    target_score = scores[target_index]

    greater = sum(
        score > target_score + TIE_TOLERANCE
        for score in scores
    )

    equal = sum(
        abs(score - target_score) <= TIE_TOLERANCE
        for score in scores
    )

    best_rank = greater + 1
    worst_rank = greater + equal

    average_rank = (
        best_rank + worst_rank
    ) / 2

    # Average reciprocal rank across the tied positions.
    tie_mrr = sum(
        1 / rank
        for rank in range(best_rank, worst_rank + 1)
    ) / equal

    return {
        "best_rank": best_rank,
        "worst_rank": worst_rank,
        "average_rank": average_rank,
        "target_score": target_score,
        "tie_count": equal,
        "best_reciprocal_rank": 1 / best_rank,
        "worst_reciprocal_rank": 1 / worst_rank,
        "tie_mrr": tie_mrr,
    }


# ============================================================
# RANKING CANDIDATES
# ============================================================

def rank_query(
    query_events,
    target_filename,
    candidates,
):
    """
    Rank every database tune against one query.

    Evaluates both root movement and ordered transition
    matching.
    """

    query_movements, query_transitions = build_sequences(
        query_events
    )

    movement_scores = []
    transition_scores = []

    target_index = None

    for index, candidate in enumerate(candidates):

        if candidate["filename"] == target_filename:
            target_index = index

        movement_score = weighted_lcs_similarity(
            query_movements,
            candidate["movements"],
            root_token_similarity,
        )

        transition_score = weighted_lcs_similarity(
            query_transitions,
            candidate["transitions"],
            transition_token_similarity,
        )

        movement_scores.append(movement_score)
        transition_scores.append(transition_score)

    if target_index is None:
        raise ValueError(
            f"Target chart not found: {target_filename}"
        )

    movement_result = calculate_rank(
        movement_scores,
        target_index,
    )

    transition_result = calculate_rank(
        transition_scores,
        target_index,
    )

    # Store the five highest-scoring candidates.
    top_candidates = sorted(
        range(len(candidates)),
        key=lambda i: transition_scores[i],
        reverse=True,
    )[:5]

    transition_result["top_candidates"] = [
        (
            candidates[i]["title"],
            transition_scores[i],
        )
        for i in top_candidates
    ]

    transition_result["target_title"] = next(
        candidate["title"]
        for candidate in candidates
        if candidate["filename"] == target_filename
    )

    return {
        "root_movement": movement_result,
        "transitions": transition_result,
    }


# ============================================================
# AGGREGATE METRICS
# ============================================================

def summarise_results(results):
    """Calculate aggregate retrieval metrics."""

    if not results:
        return None

    best_ranks = [
        result["best_rank"]
        for result in results
    ]

    worst_ranks = [
        result["worst_rank"]
        for result in results
    ]

    average_ranks = [
        result["average_rank"]
        for result in results
    ]

    def proportion_at_most(values, limit):
        return sum(
            value <= limit for value in values
        ) / len(values)

    return {
        "tests": len(results),

        "top1_best": proportion_at_most(
            best_ranks, 1
        ),

        "top1_worst": proportion_at_most(
            worst_ranks, 1
        ),

        "top5_best": proportion_at_most(
            best_ranks, 5
        ),

        "top5_worst": proportion_at_most(
            worst_ranks, 5
        ),

        "top10_best": proportion_at_most(
            best_ranks, 10
        ),

        "top10_worst": proportion_at_most(
            worst_ranks, 10
        ),

        "mean_best_rank": sum(best_ranks) / len(
            best_ranks
        ),

        "mean_worst_rank": sum(worst_ranks) / len(
            worst_ranks
        ),

        "mean_average_rank": sum(average_ranks) / len(
            average_ranks
        ),

        "mrr_best": sum(
            result["best_reciprocal_rank"]
            for result in results
        ) / len(results),

        "mrr_worst": sum(
            result["worst_reciprocal_rank"]
            for result in results
        ) / len(results),

        "mrr_tie_average": sum(
            result["tie_mrr"]
            for result in results
        ) / len(results),
    }


def print_summary(name, results):
    """Print aggregate metrics for one matching method."""

    metrics = summarise_results(results)

    if metrics is None:
        return

    print(f"\n{name}")

    print(f"  Tests:                  {metrics['tests']}")

    print(
        f"  Top 1 (best/worst):     "
        f"{metrics['top1_best']:.1%} / "
        f"{metrics['top1_worst']:.1%}"
    )

    print(
        f"  Top 5 (best/worst):     "
        f"{metrics['top5_best']:.1%} / "
        f"{metrics['top5_worst']:.1%}"
    )

    print(
        f"  Top 10 (best/worst):    "
        f"{metrics['top10_best']:.1%} / "
        f"{metrics['top10_worst']:.1%}"
    )

    print(
        f"  Mean best rank:         "
        f"{metrics['mean_best_rank']:.2f}"
    )

    print(
        f"  Mean worst rank:        "
        f"{metrics['mean_worst_rank']:.2f}"
    )

    print(
        f"  Mean average rank:      "
        f"{metrics['mean_average_rank']:.2f}"
    )

    print(
        f"  MRR (best/worst):       "
        f"{metrics['mrr_best']:.3f} / "
        f"{metrics['mrr_worst']:.3f}"
    )

    print(
        f"  MRR (tie average):      "
        f"{metrics['mrr_tie_average']:.3f}"
    )


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    rng = random.Random(RANDOM_SEED)

    if not DATABASE_DIR.exists():
        print(
            f"Database directory not found:\n{DATABASE_DIR}"
        )
        return

    print("=" * 65)
    print("HARMONIC FINGERPRINT ROBUSTNESS EVALUATION")
    print("=" * 65)

    print(f"\nDatabase: {DATABASE_DIR}")

    # --------------------------------------------------------
    # Load complete chart fingerprints
    # --------------------------------------------------------

    candidates = []
    skipped = 0
    failed = 0

    json_files = sorted(
        DATABASE_DIR.rglob("*.json")
    )

    print(f"JSON files found: {len(json_files)}")

    for path in json_files:

        try:
            with path.open("r", encoding="utf-8") as file:
                chart = json.load(file)

            if (
                not isinstance(chart, dict)
                or "sections" not in chart
                or "expanded_measures" not in chart
            ):
                skipped += 1
                continue

            fingerprint = build_progression_fingerprint(
                chart
            )

            # Only use complete fingerprints.
            if fingerprint["unsupported_symbols"]:
                skipped += 1
                continue

            events = fingerprint["events"]

            if len(events) < 2:
                skipped += 1
                continue

            movements, transitions = build_sequences(
                events
            )

            candidates.append({
                "title": chart.get("title", path.stem),
                "filename": path.name,
                "events": events,
                "movements": movements,
                "transitions": transitions,
            })

        except Exception as error:
            failed += 1
            print(
                f"Failed: {path.name}: {error}"
            )

    if len(candidates) < SAMPLE_SIZE:
        print(
            f"\nNot enough complete charts. "
            f"Found {len(candidates)}."
        )
        return

    # --------------------------------------------------------
    # Select test tunes
    # --------------------------------------------------------

    test_tunes = rng.sample(
        candidates,
        SAMPLE_SIZE,
    )

    available_qualities = sorted({
        event["quality"]
        for candidate in candidates
        for event in candidate["events"]
    })

    print("\n" + "=" * 65)
    print("DATABASE SUMMARY")
    print("=" * 65)

    print(f"Complete charts: {len(candidates)}")
    print(f"Skipped charts:  {skipped}")
    print(f"Failed charts:   {failed}")
    print(f"Test tunes:      {SAMPLE_SIZE}")
    print(f"Repeats:         {REPEATS}")
    print(f"Random seed:     {RANDOM_SEED}")

    print("\nSelected test tunes:")

    for tune in test_tunes:
        print(f"  - {tune['title']}")

    # --------------------------------------------------------
    # Prepare result storage
    # --------------------------------------------------------

    scenarios = [
        "missing",
        "quality",
        "root",
        "combined",
    ]

    all_results = defaultdict(
        lambda: {
            "root_movement": [],
            "transitions": [],
        }
    )

    # --------------------------------------------------------
    # Baseline: no errors
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("RUNNING BASELINE")
    print("=" * 65)

    for tune in test_tunes:

        result = rank_query(
            tune["events"],
            tune["filename"],
            candidates,
        )

        all_results["baseline"][
            "root_movement"
        ].append(
            result["root_movement"]
        )

        all_results["baseline"][
            "transitions"
        ].append(
            result["transitions"]
        )

    print(f"Completed {SAMPLE_SIZE} baseline tests.")

    # --------------------------------------------------------
    # Corrupted fingerprints
    # --------------------------------------------------------

    for scenario in scenarios:

        print("\n" + "=" * 65)
        print(f"RUNNING SCENARIO: {scenario.upper()}")
        print("=" * 65)

        for tune in test_tunes:

            for repeat in range(REPEATS):

                corrupted_events = mutate_events(
                    tune["events"],
                    scenario,
                    rng,
                    available_qualities,
                )

                result = rank_query(
                    corrupted_events,
                    tune["filename"],
                    candidates,
                )

                all_results[scenario][
                    "root_movement"
                ].append(
                    result["root_movement"]
                )

                all_results[scenario][
                    "transitions"
                ].append(
                    result["transitions"]
                )

        print(
            f"Completed {SAMPLE_SIZE * REPEATS} tests."
        )

    # --------------------------------------------------------
    # Final aggregate results
    # --------------------------------------------------------

    print("\n\n")
    print("=" * 65)
    print("FINAL RESULTS")
    print("=" * 65)

    for scenario in ["baseline"] + scenarios:

        print("\n" + "-" * 65)
        print(f"SCENARIO: {scenario.upper()}")
        print("-" * 65)

        print_summary(
            "Root movement matching",
            all_results[scenario]["root_movement"],
        )

        print_summary(
            "Ordered transition matching",
            all_results[scenario]["transitions"],
        )

    # --------------------------------------------------------
    # Difficult combined-error cases
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("DIFFICULT CASES: COMBINED ERRORS")
    print("=" * 65)

    difficult_cases = sorted(
        all_results["combined"]["transitions"],
        key=lambda result: result["average_rank"],
        reverse=True,
    )[:10]

    for index, result in enumerate(
        difficult_cases,
        start=1,
    ):

        print(f"\nCase {index}: {result['target_title']}")

        print(
            f"  Best rank: {result['best_rank']}"
        )

        print(
            f"  Worst rank: {result['worst_rank']}"
        )

        print(
            f"  Average rank: {result['average_rank']:.1f}"
        )

        print(
            f"  Score: {result['target_score']:.3f}"
        )

        print(
            f"  Number of tied candidates: "
            f"{result['tie_count']}"
        )

        print("  Highest-ranked candidates:")

        for title, score in result["top_candidates"]:
            print(f"    {score:.3f}  {title}")

    print("\n" + "=" * 65)
    print("ROBUSTNESS EVALUATION COMPLETE")
    print("=" * 65)


if __name__ == "__main__":
    main()
