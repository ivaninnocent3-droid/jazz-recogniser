
import json
from collections import Counter
from pathlib import Path

REPORT_PATH = Path(
    "reports/tune_similarity_tonal_improvements_v2.json"
)

with REPORT_PATH.open("r", encoding="utf-8") as file:
    report = json.load(file)

home_key_sources = Counter()
event_evidence_levels = Counter()

supported_episode_count = 0
supported_tune_count = 0
analysed_tune_count = 0
modulation_event_count = 0
modulation_episode_count = 0
tonicisation_event_count = 0
tonicisation_episode_count = 0

for tune in report["tunes"]:
    journey = tune.get("tonal_journey", {})

    if journey.get("status") != "analysed":
        continue

    analysed_tune_count += 1

    home_key_sources[journey.get("home_key_source")] += 1

    events = journey.get("events", [])

    event_evidence_levels.update(
        event.get("evidence_level", "unknown")
        for event in events
    )

    modulation_event_count += sum(
        event.get("type") == "modulation"
        for event in events
    )

    tonicisation_event_count += sum(
        event.get("type") == "tonicisation"
        for event in events
    )

    modulation_episode_count += len(
        journey.get("episodes", [])
    )

    tonicisation_episode_count += len(
        journey.get("tonicisation_episodes", [])
    )

    supported_episodes = journey.get(
        "supported_tonicisation_episodes", []
    )

    supported_episode_count += len(supported_episodes)

    if supported_episodes:
        supported_tune_count += 1


print("\nTONAL ANALYSIS SUMMARY")
print("======================")

print(f"Tunes in database: {len(report['tunes'])}")
print(f"Tunes successfully analysed: {analysed_tune_count}")

print("\nHOME KEY SOURCES")
print(home_key_sources)

print("\nEVENT EVIDENCE LEVELS")
print(event_evidence_levels)

print("\nTONAL EVENTS")
print(f"Modulation events: {modulation_event_count}")
print(f"Modulation episodes: {modulation_episode_count}")
print(f"Tonicisation events: {tonicisation_event_count}")
print(f"Tonicisation episodes: {tonicisation_episode_count}")

print("\nSUPPORTED TONICISATION")
print(f"Episodes: {supported_episode_count}")
print(f"Tunes: {supported_tune_count}")
