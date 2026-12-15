"""Rebuild the default tune database from the iReal Pro export.

Run from anywhere: paths are resolved against the project root, and the
import report records them relative to it.
"""

import json
import os
from pathlib import Path
import sys

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))
os.chdir(project_root)

from jazz_recogniser.database.ireal_import import import_playlist


playlist = Path("data") / "ireal_exports" / "Jazz_full_1460.html"

output = Path("data") / "jazz_database" / "jazz_full_1460"

print("Rebuilding into:", output)

report = import_playlist(
    html_path=playlist,
    output_directory=output,
)

print("\nREBUILD SUMMARY")
print("----------------")
print("Records found:", report["records_found"])
print("Tunes imported:", report["tunes_imported"])
print("Decode failures:", len(report["decode_failures"]))
print("Export failures:", len(report["export_failures"]))

# Inspect the previously problematic tune.
target = output / "a_child_is_born.json"

if target.exists():
    chart = json.loads(target.read_text(encoding="utf-8"))

    print("\nA CHILD IS BORN")
    print("---------------")

    for index, measure in enumerate(
        chart["expanded_measures"], start=1
    ):
        for symbol in measure:
            if "D7" in symbol:
                print(f"Measure {index}: {symbol}")
else:
    print("\na_child_is_born.json was not generated.")
