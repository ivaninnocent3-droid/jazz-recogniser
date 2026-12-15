
import json
from pathlib import Path
from collections import Counter, defaultdict

V2_PATH = Path(
    "reports/tune_similarity_tonal_improvements_v2.json"
)
V3_PATH = Path(
    "reports/tune_similarity_tonal_improvements_v3.json"
)


def load_report(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. Check the report filename."
        )

    with path.open(encoding="utf-8") as f:
        return json.load(f)


def analyse_report(report):
    result = {
        "tunes": 0,
        "analysed": 0,
        "event_levels": Counter(),
        "supported_events": 0,
        "supported_episodes": 0,
        "tunes_with_supported": set(),
        "repeated_events": 0,
        "repeated_tunes": set(),
        "repeated_examples": [],
    }

    for tune in report["tunes"]:
        result["tunes"] += 1
        title = tune["title"]
        journey = tune.get("tonal_journey") or {}

        if journey.get("home_key") is not None:
            result["analysed"] += 1

        events = journey.get("events", [])
        supported_episodes = journey.get(
            "supported_tonicisation_episodes", []
        )

        result["supported_episodes"] += len(supported_episodes)

        if supported_episodes:
            result["tunes_with_supported"].add(title)

        for event in events:
            level = event.get("evidence_level", "unknown")
            result["event_levels"][level] += 1

            if level == "supported_tonicisation":
                result["supported_events"] += 1

            if event.get("repeated_minor_ii_v_i"):
                result["repeated_events"] += 1
                result["repeated_tunes"].add(title)

                result["repeated_examples"].append({
                    "title": title,
                    "bar": event.get("bar_number"),
                    "target": event.get("target_key"),
                    "count": event.get("minor_ii_v_i_count"),
                    "level": level,
                })

    return result


def supported_event_keys(report):
    supported = set()

    for tune in report["tunes"]:
        title = tune["title"]
        journey = tune.get("tonal_journey") or {}

        for event in journey.get("events", []):
            if event.get("evidence_level") == "supported_tonicisation":
                supported.add((
                    title,
                    event.get("target_pitch_class"),
                    event.get("target_mode"),
                    event.get("bar_number"),
                ))

    return supported


v2 = load_report(V2_PATH)
v3 = load_report(V3_PATH)

old = analyse_report(v2)
new = analyse_report(v3)

print("\n========== DATABASE COMPARISON ==========")

for label, stats in [("V2", old), ("V3", new)]:
    print(f"\n{label}")
    print("Tunes:", stats["tunes"])
    print("Successfully analysed:", stats["analysed"])
    print("Supported tonicisation events:", stats["supported_events"])
    print("Supported tonicisation episodes:", stats["supported_episodes"])
    print("Tunes with supported episodes:", len(stats["tunes_with_supported"]))
    print("Repeated iiø–V–i detections:", stats["repeated_events"])
    print("Tunes with repeated detections:", len(stats["repeated_tunes"]))
    print("Event classifications:", dict(stats["event_levels"]))

print("\n========== CHANGE FROM V2 TO V3 ==========")

print(
    "Change in supported events:",
    new["supported_events"] - old["supported_events"]
)
print(
    "Change in supported episodes:",
    new["supported_episodes"] - old["supported_episodes"]
)
print(
    "Change in tunes with supported episodes:",
    len(new["tunes_with_supported"]) - len(old["tunes_with_supported"])
)

old_supported = supported_event_keys(v2)
new_supported = supported_event_keys(v3)

newly_supported = sorted(new_supported - old_supported)

print("\n========== NEWLY SUPPORTED EVENTS ==========")
print("Number:", len(newly_supported))

for title, pitch_class, mode, bar in newly_supported:
    print(f"{title}: {mode} target (pitch class {pitch_class}), bar {bar}")

print("\n========== REPEATED PATTERN DETECTIONS ==========")

for item in sorted(
    new["repeated_examples"],
    key=lambda x: (x["title"], x["bar"] or 0)
):
    print(
        f'{item["title"]}: bar {item["bar"]}, '
        f'{item["target"]}, count={item["count"]}, '
        f'classification={item["level"]}'
    )
