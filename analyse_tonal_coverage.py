import json
from pathlib import Path
from collections import Counter

from jazz_recogniser.matching.tune_similarity import load_tune_database

database = Path("data/jazz_database/jazz_full_1460")
output = Path("reports/tonal_analysis_coverage.json")

tunes = load_tune_database(database)

statuses = Counter()
home_key_sources = Counter()
event_types = Counter()
evidence_levels = Counter()

analysed_with_events = 0
analysed_without_events = 0
total_events = 0
total_modulation_episodes = 0
total_tonicisation_episodes = 0
total_supported_tonicisations = 0

no_event_examples = []
unknown_key_examples = []
tune_results = []

for tune in tunes:
    tonal = tune["tonal_journey"]

    status = tonal.get("status", "missing")
    source = tonal.get("home_key_source") or "none"
    events = tonal.get("events", [])

    statuses[status] += 1
    home_key_sources[source] += 1

    if status == "analysed":
        if events:
            analysed_with_events += 1
        else:
            analysed_without_events += 1

    for event in events:
        event_types[event.get("type", "unknown")] += 1
        evidence_levels[event.get("evidence_level", "unknown")] += 1

    modulation_episodes = tonal.get("episodes", [])
    tonicisation_episodes = tonal.get("tonicisation_episodes", [])
    supported = tonal.get("supported_tonicisation_episodes", [])

    total_events += len(events)
    total_modulation_episodes += len(modulation_episodes)
    total_tonicisation_episodes += len(tonicisation_episodes)
    total_supported_tonicisations += len(supported)

    record = {
        "tune_id": tune["tune_id"],
        "title": tune["title"],
        "bar_count": tune["bar_count"],
        "status": status,
        "home_key": tonal.get("home_key"),
        "home_key_source": source,
        "event_count": len(events),
        "modulation_episodes": len(modulation_episodes),
        "tonicisation_episodes": len(tonicisation_episodes),
        "supported_tonicisation_episodes": len(supported),
        "events": [
            {
                "type": e.get("type"),
                "evidence_level": e.get("evidence_level"),
                "target_key": e.get("target_key"),
                "target_mode": e.get("target_mode"),
                "bar_number": e.get("bar_number"),
                "evidence_score": e.get("evidence_score"),
            }
            for e in events
        ],
    }

    tune_results.append(record)

    if status == "analysed" and not events:
        no_event_examples.append({
            "tune_id": tune["tune_id"],
            "title": tune["title"],
            "bar_count": tune["bar_count"],
            "home_key": tonal.get("home_key"),
            "home_key_source": source,
        })

    if status == "unknown_home_key":
        unknown_key_examples.append({
            "tune_id": tune["tune_id"],
            "title": tune["title"],
            "bar_count": tune["bar_count"],
        })

report = {
    "total_tunes": len(tunes),
    "status_counts": dict(statuses),
    "home_key_source_counts": dict(home_key_sources),
    "analysed_with_events": analysed_with_events,
    "analysed_without_events": analysed_without_events,
    "event_type_counts": dict(event_types),
    "evidence_level_counts": dict(evidence_levels),
    "total_events": total_events,
    "total_modulation_episodes": total_modulation_episodes,
    "total_tonicisation_episodes": total_tonicisation_episodes,
    "total_supported_tonicisations": total_supported_tonicisations,
    "examples_without_events": no_event_examples[:30],
    "examples_with_unknown_home_key": unknown_key_examples[:30],
    "tunes": tune_results,
}

output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("\nTONAL ANALYSIS COVERAGE")
print("-----------------------")
print(f"Tunes analysed: {len(tunes)}")
print(f"Statuses: {dict(statuses)}")
print(f"Home key sources: {dict(home_key_sources)}")
print(f"Analysed with events: {analysed_with_events}")
print(f"Analysed without events: {analysed_without_events}")
print(f"Event types: {dict(event_types)}")
print(f"Evidence levels: {dict(evidence_levels)}")
print(f"Modulation episodes: {total_modulation_episodes}")
print(f"Tonicisation episodes: {total_tonicisation_episodes}")
print(f"Supported tonicisations: {total_supported_tonicisations}")
print(f"\nSaved to: {output}")
print(f"File size: {output.stat().st_size / 1024:.1f} KB")
