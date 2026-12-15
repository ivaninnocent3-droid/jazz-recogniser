
from itertools import combinations
from pathlib import Path

from jazz_recogniser.matching.tune_similarity import (
    load_tune_database,
    _tonal_journey_similarity,
    _harmony_similarity,
    compare_tune_features,
)


DATABASE = Path("data/jazz_database/jazz_full_1460")

JOURNEY_THRESHOLD = 0.80
LOW_HARMONY_THRESHOLD = 0.50
MAX_EXAMPLES = 25


def episode_type(episode):
    change_type = episode.get("change_type")

    if change_type:
        return change_type

    events = episode.get("events", [])

    if events:
        return events[0].get("type", "unknown")

    return "unknown"


def has_mode_change(tune):
    return any(
        episode_type(episode) == "mode_change"
        for episode in tune["tonal_journey"].get("episodes", [])
    )


def main():
    tunes = load_tune_database(DATABASE)

    mode_change_tunes = [
        tune for tune in tunes
        if has_mode_change(tune)
    ]

    active_tunes = [
        tune for tune in tunes
        if tune["tonal_journey"].get("episodes")
    ]

    print("\nTONAL JOURNEY SIMILARITY AUDIT")
    print("==============================")
    print(f"Total tunes: {len(tunes)}")
    print(f"Tunes with tonal episodes: {len(active_tunes)}")
    print(f"Tunes with mode changes: {len(mode_change_tunes)}")

    print("\nMODE-CHANGE TUNES")
    print("-----------------")

    for tune in mode_change_tunes:
        episodes = [
            episode
            for episode in tune["tonal_journey"]["episodes"]
            if episode_type(episode) == "mode_change"
        ]

        print(f"\n{tune['title']} ({tune['tune_id']})")

        for episode in episodes:
            print(
                f"  {episode['target_key']} "
                f"{episode['target_mode']}, "
                f"bars {episode['start_bar']}-"
                f"{episode['end_bar']}, "
                f"relative interval "
                f"{episode.get('relative_interval')}"
            )

    print("\nPAIRWISE COMPARISON")
    print("-------------------")

    pair_count = 0
    high_journey_count = 0
    high_journey_low_harmony_count = 0

    mode_pair_counts = {
        "both_mode_change": 0,
        "one_mode_change": 0,
        "neither_mode_change": 0,
    }

    interesting_pairs = []

    for a, b in combinations(active_tunes, 2):
        pair_count += 1

        journey_score = _tonal_journey_similarity(
            a,
            b,
            "episodes",
        )

        if journey_score is None:
            continue

        harmony_score = _harmony_similarity(a, b)

        if harmony_score is None:
            continue

        a_mode = has_mode_change(a)
        b_mode = has_mode_change(b)

        if a_mode and b_mode:
            pair_type = "both_mode_change"
        elif a_mode or b_mode:
            pair_type = "one_mode_change"
        else:
            pair_type = "neither_mode_change"

        if journey_score >= JOURNEY_THRESHOLD:
            high_journey_count += 1
            mode_pair_counts[pair_type] += 1

        if (
            journey_score >= JOURNEY_THRESHOLD
            and harmony_score <= LOW_HARMONY_THRESHOLD
        ):
            high_journey_low_harmony_count += 1

            interesting_pairs.append({
                "a": a,
                "b": b,
                "journey": journey_score,
                "harmony": harmony_score,
                "pair_type": pair_type,
            })

    interesting_pairs.sort(
        key=lambda pair: (
            pair["journey"] - pair["harmony"]
        ),
        reverse=True,
    )

    print(f"Pairs compared: {pair_count}")
    print(
        f"Pairs with tonal journey similarity >= "
        f"{JOURNEY_THRESHOLD}: {high_journey_count}"
    )
    print(
        f"High journey similarity and harmony <= "
        f"{LOW_HARMONY_THRESHOLD}: "
        f"{high_journey_low_harmony_count}"
    )

    print("\nHIGH-SIMILARITY PAIRS BY MODE-CHANGE STATUS")
    print("-------------------------------------------")

    for name, count in mode_pair_counts.items():
        print(f"{name}: {count}")

    print("\nSIMILAR JOURNEYS, DIFFERENT HARMONY")
    print("-----------------------------------")

    for pair in interesting_pairs[:MAX_EXAMPLES]:
        a = pair["a"]
        b = pair["b"]

        comparison = compare_tune_features(a, b)

        print(f"\n{a['title']}  <->  {b['title']}")
        print(f"  Mode-change relationship: {pair['pair_type']}")
        print(f"  Tonal journey: {pair['journey']:.3f}")
        print(f"  Harmony:      {pair['harmony']:.3f}")
        print(f"  Overall:      {comparison['overall']}")
        print(
            "  Components: "
            f"{comparison['components']}"
        )

    print("\nAUDIT COMPLETE")


if __name__ == "__main__":
    main()
