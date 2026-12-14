
import json
from pathlib import Path

from jazz_recogniser.database.ireal_import import (
    parse_ireal_tune,
    import_tune,
)

chart_path = (
    Path(__file__).parent.parent
    / "data"
    / "jazz_database"
    / "jazz_full_1460"
    / "a_child_is_born.json"
)

chart = json.loads(chart_path.read_text(encoding="utf-8"))
record = chart["source_record"]

tune = parse_ireal_tune(record)
imported = import_tune(record, tune)

print("CURRENT IMPORTER OUTPUT")

print("\nSection chords:")
for section in imported.sections:
    for bar in section.bars:
        for chord in bar.chords:
            if "D7" in chord.symbol:
                print(chord)

print("\nExpanded measures:")
for index, measure in enumerate(imported.expanded_measures, start=1):
    for symbol in measure:
        if "D7" in symbol:
            print(f"Measure {index}: {symbol}")

print("\nSaved database output:")
for section in chart["sections"]:
    for bar in section["bars"]:
        for chord in bar["chords"]:
            if "D7" in chord["symbol"]:
                print(chord["symbol"])

for index, measure in enumerate(chart["expanded_measures"], start=1):
    for symbol in measure:
        if "D7" in symbol:
            print(f"Measure {index}: {symbol}")
