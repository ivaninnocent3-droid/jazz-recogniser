
import json
from pathlib import Path

path = Path(
    "reports/tune_similarity_tonal_improvements_v2.json"
)

with path.open(encoding="utf-8") as f:
    report = json.load(f)

for tune in report["tunes"]:
    if tune["title"].casefold() != "four brothers":
        continue

    journey = tune["tonal_journey"]

    print("TITLE:", tune["title"])
    print("HOME KEY:", journey.get("home_key"))
    print("HOME KEY SOURCE:", journey.get("home_key_source"))
    print("HOME KEY INFERENCE:", journey.get("home_key_inference"))

    print("\nALL EVENTS:")
    for event in journey.get("events", []):
        print(json.dumps(event, indent=2))

    print("\nSUPPORTED TONICISATION EPISODES:")
    print(json.dumps(
        journey.get("supported_tonicisation_episodes", []),
        indent=2
    ))
