
from collections import defaultdict
from itertools import combinations
from statistics import mean

from pathlib import Path

from jazz_recogniser.matching.tune_similarity import (
    load_tune_database,
    _combined_tonal_journey_similarity,
    _tonal_journey_similarity,
    _harmony_similarity,
)


DATABASE = Path("data/jazz_database/jazz_full_1460")

JOURNEY_THRESHOLD = 0.80
HARMONY_THRESHOLD = 0.50
MAX_EXAMPLES = 15


def episode_counts(tune):
    journey = tune["tonal_journey"]

    modulation = len(journey.get("episodes", []))
    tonicisation = len(
        journey.get("supported_tonicisation_episodes", [])
    )

    return modulation, tonicisation, modulation + tonicisation


def category(count_a, count_b):
    if count_a == 1 and count_b == 1:
        return "one_each"

    if count_a >= 2 and count_b >= 2:
        return "multiple_each"

    if count_a == 1 or count_b == 1:
        return "one_vs_multiple"

    return "other"


def print_group_summary(pairs, field):
    groups = defaultdict(list)

    for pair in pairs:
        count_a = pair[field][0]
        count_b = pair[field][1]
        groups[category(count_a, count_b)].append(pair)

    print(f"\nGROUPING BY {field.upper()}")
    print("-" * 65)

    for name in (
        "one_each",
        "multiple_each",
        "one_vs_multiple",
        "other",
    ):
        group = groups[name]

        if not group:
            continue

        scores = [p["journey"] for p in group]

        print(f"\n{name}: {len(group)} pairs")
        print(f"  Mean journey similarity: {mean(scores):.3f}")
        print(f"  Minimum: {min(scores):.3f}")
        print(f"  Maximum: {max(scores):.3f}")


def main():
    tunes = load_tune_database(DATABASE)

    active_tunes = [
        tune for tune in tunes
        if tune["tonal_journey"].get("episodes")
    ]

    pairs = []

    for a, b in combinations(active_tunes, 2):
        journey_score = _combined_tonal_journey_similarity(a, b)
        harmony_score = _harmony_similarity(a, b)

        if journey_score is None or harmony_score is None:
            continue

        if (
            journey_score >= JOURNEY_THRESHOLD
            and harmony_score <= HARMONY_THRESHOLD
        ):
            modulation_a, tonicisation_a, total_a = episode_counts(a)
            modulation_b, tonicisation_b, total_b = episode_counts(b)

            pairs.append({
                "a": a,
                "b": b,
                "journey": journey_score,
                "harmony": harmony_score,
                "modulation": (modulation_a, modulation_b),
                "tonicisation": (tonicisation_a, tonicisation_b),
                "total": (total_a, total_b),
            })

    pairs.sort(
        key=lambda p: p["journey"] - p["harmony"],
        reverse=True,
    )

    print("\nTONAL JOURNEY EPISODE AUDIT")
    print("===========================")
    print(f"Tunes analysed: {len(tunes)}")
    print(f"Tunes with modulation episodes: {len(active_tunes)}")
    print(f"Qualifying pairs: {len(pairs)}")

    print_group_summary(pairs, "modulation")
    print_group_summary(pairs, "total")

    multi_pairs = [
        p for p in pairs
        if p["modulation"][0] >= 2
        and p["modulation"][1] >= 2
    ]

    print("\n\nMULTI-MODULATION EXAMPLES")
    print("=========================")
    print(f"Pairs with 2+ modulation episodes each: {len(multi_pairs)}")

    for index, pair in enumerate(multi_pairs[:MAX_EXAMPLES], start=1):
        a = pair["a"]
        b = pair["b"]

        print(f"\n{index}. {a['title']} <-> {b['title']}")
        print(f"   Journey similarity: {pair['journey']:.3f}")
        print(f"   Harmony similarity: {pair['harmony']:.3f}")

        print(
            f"   Modulation episodes: "
            f"{pair['modulation'][0]} vs {pair['modulation'][1]}"
        )

        print(
            f"   Supported tonicisations: "
            f"{pair['tonicisation'][0]} vs {pair['tonicisation'][1]}"
        )

        print(
            f"   Total meaningful episodes: "
            f"{pair['total'][0]} vs {pair['total'][1]}"
        )

        for tune in (a, b):
            journey = tune["tonal_journey"]
            episodes = journey.get("episodes", [])

            print(f"\n   {tune['title']}:")

            for episode in episodes:
                print(
                    f"     {episode.get('target_key')} "
                    f"{episode.get('target_mode')}, "
                    f"bars {episode.get('start_bar')}-"
                    f"{episode.get('end_bar')}, "
                    f"relative interval "
                    f"{episode.get('relative_interval')}, "
                    f"position {episode.get('positions')}"
                )

    print("\nAUDIT COMPLETE")


if __name__ == "__main__":
    main()
