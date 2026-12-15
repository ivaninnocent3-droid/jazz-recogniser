
import json
from pathlib import Path
from collections import Counter

from jazz_recogniser.matching.tune_similarity import load_tune_database


DATABASE = Path("data/jazz_database/jazz_full_1460")
OUTPUT = Path("reports/tonal_analysis_coverage.json")

tunes = load_tune_database(DATABASE)

statuses = Counter()
home_key_sources = Counter()
event_type_counts = Counter()
evidence_level_counts = Counter()
episode_type_counts = Counter()

tunes_with_events = Counter()
tunes_with_episodes = Counter()

total_events = 0
total_episodes = 0
total_tonicisation_episodes = 0
total_supported_tonicisations = 0

no_event_examples = []
unknown_key_examples = []
mode_change_examples = []
tune_results = []

for tune in tunes:
    tonal = tune["tonal_journey"]

    status = tonal.get("status", "missing")
    source = tonal.get("home_key_source") or "none"

    events = tonal.get("events", [])
    episodes = tonal.get("episodes", [])
    tonicisation_episodes = tonal.get(
        "tonicisation_episodes", []
    )
    supported = tonal.get(
        "supported_tonicisation_episodes", []
    )

    statuses[status] += 1
    home_key_sources[source] += 1

    total_events += len(events)
    total_episodes += len(episodes)
    total_tonicisation_episodes += len(tonicisation_episodes)
    total_supported_tonicisations += len(supported)

    for event in events:
        event_type = event.get("type", "unknown")
        event_type_counts[event_type] += 1
        evidence_level_counts[
            event.get("evidence_level", "unknown")
        ] += 1

        tunes_with_events[event_type] += 1

    episode_records = []

    for episode in episodes:
        episode_type = episode.get("change_type")

        if episode_type is None:
            episode_events = episode.get("events", [])
            if episode_events:
                episode_type = episode_events[0].get(
                    "type", "unknown"
                )
            else:
                episode_type = "unknown"

        episode_type_counts[episode_type] += 1
        tunes_with_episodes[episode_type] += 1

        episode_records.append({
            "change_type": episode_type,
            "target_key": episode.get("target_key"),
            "target_pitch_class": episode.get(
                "target_pitch_class"
            ),
            "target_mode": episode.get("target_mode"),
            "relative_interval": episode.get(
                "relative_interval"
            ),
            "start_bar": episode.get("start_bar"),
            "end_bar": episode.get("end_bar"),
            "event_count": episode.get("event_count"),
            "positions": episode.get("positions", []),
            "events": episode.get("events", []),
        })

        if episode_type == "mode_change":
            mode_change_examples.append({
                "tune_id": tune["tune_id"],
                "title": tune["title"],
                "bar_count": tune["bar_count"],
                "home_key": tonal.get("home_key"),
                "episode": episode_records[-1],
            })

    record = {
        "tune_id": tune["tune_id"],
        "title": tune["title"],
        "bar_count": tune["bar_count"],
        "status": status,
        "home_key": tonal.get("home_key"),
        "home_key_source": source,
        "event_count": len(events),
        "event_type_counts": dict(Counter(
            event.get("type", "unknown")
            for event in events
        )),
        "tonal_episode_count": len(episodes),
        "tonal_episodes": episode_records,
        "tonicisation_episode_count": len(
            tonicisation_episodes
        ),
        "supported_tonicisation_episode_count": len(
            supported
        ),
    }

    tune_results.append(record)

    if status == "analysed" and not events:
        no_event_examples.append({
            "tune_id": tune["tune_id"],
            "title": tune["title"],
            "bar_count": tune["bar_count"],
            "home_key": tonal.get("home_key"),
        })

    if status == "unknown_home_key":
        unknown_key_examples.append({
            "tune_id": tune["tune_id"],
            "title": tune["title"],
            "bar_count": tune["bar_count"],
        })


# Strongest mode changes first, for manual inspection.
mode_change_examples.sort(
    key=lambda item: (
        item["episode"]["events"][0].get(
            "evidence_score", 0
        )
        if item["episode"]["events"]
        else 0
    ),
    reverse=True,
)

report = {
    "total_tunes": len(tunes),
    "status_counts": dict(statuses),
    "home_key_source_counts": dict(home_key_sources),
    "event_type_counts": dict(event_type_counts),
    "evidence_level_counts": dict(evidence_level_counts),
    "episode_type_counts": dict(episode_type_counts),
    "tunes_with_events_by_type": dict(tunes_with_events),
    "tunes_with_episodes_by_type": dict(tunes_with_episodes),
    "total_events": total_events,
    "total_tonal_episodes": total_episodes,
    "total_tonicisation_episodes": total_tonicisation_episodes,
    "total_supported_tonicisations": (
        total_supported_tonicisations
    ),
    "mode_change_episode_count": episode_type_counts[
        "mode_change"
    ],
    "modulation_episode_count": episode_type_counts[
        "modulation"
    ],
    "mode_change_examples": mode_change_examples,
    "examples_without_events": no_event_examples[:30],
    "examples_with_unknown_home_key": unknown_key_examples[:30],
    "tunes": tune_results,
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("\nTONAL ANALYSIS COVERAGE")
print("-----------------------")
print(f"Tunes analysed: {len(tunes)}")
print(f"Statuses: {dict(statuses)}")
print(f"Home key sources: {dict(home_key_sources)}")
print(f"Event types: {dict(event_type_counts)}")
print(f"Evidence levels: {dict(evidence_level_counts)}")
print(f"Episode types: {dict(episode_type_counts)}")
print(f"Tunes with events by type: {dict(tunes_with_events)}")
print(f"Tunes with episodes by type: {dict(tunes_with_episodes)}")
print(f"Total events: {total_events}")
print(f"Total tonal episodes: {total_episodes}")
print(f"Tonicisation episodes: {total_tonicisation_episodes}")
print(
    f"Supported tonicisation episodes: "
    f"{total_supported_tonicisations}"
)
print(
    f"Mode-change episodes: "
    f"{episode_type_counts['mode_change']}"
)
print(
    f"Modulation episodes: "
    f"{episode_type_counts['modulation']}"
)

print("\nTOP 15 MODE-CHANGE EXAMPLES")
print("---------------------------")

for item in mode_change_examples[:15]:
    episode = item["episode"]
    print(
        f'{item["title"]}: '
        f'{episode["target_key"]} {episode["target_mode"]}, '
        f'bars {episode["start_bar"]}-{episode["end_bar"]}'
    )

print(f"\nSaved to: {OUTPUT}")
print(f"File size: {OUTPUT.stat().st_size / 1024:.1f} KB")
