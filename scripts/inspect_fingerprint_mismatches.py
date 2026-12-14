
import json
from pathlib import Path

DATABASE_DIR = (
    Path(__file__).parent.parent
    / "data"
    / "jazz_database"
    / "jazz_full_1460"
)

shown = 0

for path in sorted(DATABASE_DIR.glob("*.json")):
    if path.name == "import_report.json":
        continue

    chart = json.loads(path.read_text(encoding="utf-8"))

    section_symbols = {
        chord["symbol"]
        for section in chart.get("sections", [])
        for bar in section.get("bars", [])
        for chord in bar.get("chords", [])
    }

    expanded_symbols = {
        symbol
        for measure in chart.get("expanded_measures", [])
        for symbol in measure
    }

    missing = sorted(expanded_symbols - section_symbols)

    if not missing:
        continue

    record_parts = chart.get("source_record", "").split("=")

    print(f"\n{chart.get('title', path.stem)} ({path.name})")
    print("Key:", chart.get("key"))
    print("Missing from sections:", missing)
    print("Section symbols:", sorted(section_symbols))
    print("Expanded symbols:", sorted(expanded_symbols))
    print("Source record fields 4-5:", record_parts[4:6])

    shown += 1

    if shown == 8:
        break
