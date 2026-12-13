
import json
from pathlib import Path

REPORT_PATH = Path(
    "reports/tune_similarity_tonal_improvements_v3.json"
)

TUNES_TO_INSPECT = [
    "It Could Happen To You",
    "When I Fall In Love",
    "There Is No Greater Love",
    "How Deep Is The Ocean",
    "I Didn't Know What Time It Was",
]

with REPORT_PATH.open("r", encoding="utf-8") as file:
    report = json.load(file)

for requested_title in TUNES_TO_INSPECT:
    matches = [
        tune for tune in report["tunes"]
        if tune["title"].casefold() == requested_title.casefold()
    ]

    if not matches:
        print(f"\nNOT FOUND: {requested_title}")
        continue

    for tune in matches:
        journey = tune["tonal_journey"]

        print("\n" + "=" * 65)
        print(tune["title"])
        print(f"Home key: {journey.get('home_key')}")
        print(f"Status: {journey.get('status')}")

        print("\nEvents:")

        for event in journey.get("events", []):
            print(
                f"Bar {event.get('bar_number'):>3} | "
                f"{event.get('target_key', '?'):<8} | "
                f"{event.get('evidence_level', '?'):<32} | "
                f"score={event.get('evidence_score', 0):.3f} | "
                f"home_predominant="
                f"{event.get('functions_as_home_predominant')}"
            )

        print("\nSupported tonicisation episodes:")

        for episode in journey.get(
            "supported_tonicisation_episodes", []
        ):
            print(
                f"  {episode.get('target_key', '?')} | "
                f"bars {episode.get('start_bar')}–"
                f"{episode.get('end_bar')}"
            )
