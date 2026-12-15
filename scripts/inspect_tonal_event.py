import json
import sys
from pathlib import Path
from pprint import pprint

sys.path.insert(0, str(Path("src").resolve()))

from jazz_recogniser.matching.tune_similarity import extract_tune_features

chart_path = Path(
    "data/jazz_database/jazz_full_1460/get_happy.json"
)

with chart_path.open(encoding="utf-8") as f:
    tune = json.load(f)

features = extract_tune_features(tune)
journey = features["tonal_journey"]

print("Tune:", features["title"])
print("Home key:", journey["home_key"])
print("Home key source:", journey["home_key_source"])

print("\nEvents:")
print("\nAll events:")
for event in journey["events"]:
    pprint(event)
print("\nSupported tonicisation episodes:")
for episode in journey["supported_tonicisation_episodes"]:
    pprint(episode)
print("\nModulation episodes:")
for episode in journey["episodes"]:
    pprint(episode)

