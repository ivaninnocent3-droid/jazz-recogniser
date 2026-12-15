
from collections import Counter

from jazz_recogniser.matching.tune_similarity import (
    load_tune_database,
)

DATABASE = "data/jazz_database/jazz_full_1460"


def main():
    tunes = load_tune_database(DATABASE)

    counts = Counter()
    categories = Counter()
    examples = {
        "supported_tonicisation_only": [],
        "cadence_events_only": [],
        "no_tonal_events": [],
    }

    for tune in tunes:
        journey = tune["tonal_journey"]

        events = journey.get("events", [])
        episodes = journey.get("episodes", [])
        tonicisations = journey.get("tonicisation_episodes", [])
        supported = journey.get("supported_tonicisation_episodes", [])
        cadence = journey.get("cadence_events", [])
        windows = journey.get("window_events", [])

        counts["analysed"] += journey.get("status") == "analysed"
        counts["tunes_with_events"] += bool(events)
        counts["tunes_with_modulations"] += bool(episodes)
        counts["tunes_with_tonicisations"] += bool(tonicisations)
        counts["tunes_with_supported_tonicisations"] += bool(supported)
        counts["tunes_with_cadence_events"] += bool(cadence)
        counts["tunes_with_window_events"] += bool(windows)

        counts["total_events"] += len(events)
        counts["total_modulation_episodes"] += len(episodes)
        counts["total_tonicisation_episodes"] += len(tonicisations)
        counts["total_supported_tonicisations"] += len(supported)

        if episodes and supported:
            categories["modulations_and_supported_tonicisations"] += 1
        elif episodes:
            categories["modulations_only"] += 1
        elif supported:
            categories["supported_tonicisations_only"] += 1
            examples["supported_tonicisation_only"].append(tune["title"])
        elif cadence:
            categories["cadence_events_without_supported_episodes"] += 1
            examples["cadence_events_only"].append(tune["title"])
        else:
            categories["no_tonal_events"] += 1
            examples["no_tonal_events"].append(tune["title"])

    print("\nTONAL ANALYSIS COVERAGE")
    print("=======================")

    print(f"Total tunes: {len(tunes)}")

    for key, value in counts.items():
        print(f"{key}: {int(value)}")

    print("\nMUTUALLY EXCLUSIVE TUNE CATEGORIES")
    print("---------------------------------")

    for key, value in categories.items():
        print(f"{key}: {value}")

    print("\nEXAMPLES")
    print("--------")

    for category, titles in examples.items():
        print(f"\n{category}: {len(titles)} tunes")

        for title in titles[:15]:
            print(f"  - {title}")

    print("\nAUDIT COMPLETE")


if __name__ == "__main__":
    main()
