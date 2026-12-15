
import json
from pathlib import Path

path = Path(
    "reports/tune_similarity_tonal_improvements_v3.json"
)

with path.open(encoding="utf-8") as f:
    report = json.load(f)

for tune in report["tunes"]:
    if "miss jones" in tune["title"].casefold():
        print(repr(tune["title"]))

    journey = tune["tonal_journey"]

    print("HOME KEY:", journey.get("home_key"))
    print("HOME KEY SOURCE:", journey.get("home_key_source"))

    for event in journey.get("events", []):
        if event.get("target_pitch_class") == 7:
            print("\nEVENT:")
            for key, value in event.items():
                print(f"  {key}: {value}")
