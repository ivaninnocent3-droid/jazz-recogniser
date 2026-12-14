
import json
from collections import Counter, defaultdict
from pathlib import Path

from jazz_recogniser.database.ireal_import import (
    normalise_ireal_chord_symbol,
)
from jazz_recogniser.harmony.chord import parse_chord_symbol


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATABASE_DIR = (
    PROJECT_ROOT
    / "data"
    / "jazz_database"
    / "jazz_full_1460_rebuild_test"
)


def build_section_lookup(chart):
    """Build the same lookup currently used by the fingerprint builder."""

    lookup = {}

    for section in chart["sections"]:
        for bar in section["bars"]:
            for chord_event in bar["chords"]:
                original = chord_event["symbol"]
                normalised = chord_event.get("normalised_symbol")

                if (
                    chord_event.get("parse_status") == "supported"
                    and normalised
                ):
                    lookup[original] = normalised

    return lookup


def main():
    counts = Counter()
    examples = defaultdict(list)
    failures = []

    chart_files = sorted(DATABASE_DIR.glob("*.json"))

    for path in chart_files:
        if path.name == "import_report.json":
            continue

        try:
            chart = json.loads(path.read_text(encoding="utf-8"))
            lookup = build_section_lookup(chart)

            for measure in chart["expanded_measures"]:
                for symbol in measure:

                    if symbol in lookup:
                        counts["section_lookup_supported"] += 1
                        continue

                    try:
                        normalised = normalise_ireal_chord_symbol(symbol)
                        parse_chord_symbol(normalised)

                        counts["direct_normalisation_supported"] += 1

                        if len(examples[symbol]) < 3:
                            examples[symbol].append(chart["title"])

                    except ValueError as error:
                        counts["still_unsupported"] += 1

                        if len(examples[symbol]) < 3:
                            examples[symbol].append(
                                f"{chart['title']} ({error})"
                            )

        except Exception as error:
            failures.append((path.name, str(error)))

    print("\nCHORD EVENT CLASSIFICATION")
    print("--------------------------")

    total = sum(counts.values())

    for category, count in counts.items():
        percentage = count / total * 100 if total else 0
        print(f"{category}: {count} ({percentage:.1f}%)")

    print(f"Total expanded chord events: {total}")

    print("\nSYMBOLS STILL UNSUPPORTED")
    print("-------------------------")

    unsupported_symbols = [
        (symbol, len(titles), titles)
        for symbol, titles in examples.items()
        if any("(" in title for title in titles)
    ]

    # Recount unsupported symbols independently so that the output
    # includes their total occurrence counts.
    unsupported_counts = Counter()

    for path in chart_files:
        if path.name == "import_report.json":
            continue

        chart = json.loads(path.read_text(encoding="utf-8"))
        lookup = build_section_lookup(chart)

        for measure in chart["expanded_measures"]:
            for symbol in measure:
                if symbol in lookup:
                    continue

                try:
                    normalised = normalise_ireal_chord_symbol(symbol)
                    parse_chord_symbol(normalised)
                except ValueError:
                    unsupported_counts[symbol] += 1

    for symbol, count in unsupported_counts.most_common():
        print(f"{symbol}: {count}")

    print("\nPROCESSING FAILURES")
    print("-------------------")

    for filename, error in failures:
        print(f"{filename}: {error}")

    print("\nSUMMARY")
    print("-------")
    print(f"Charts processed: {len(chart_files) - 1}")
    print(f"Unique unsupported symbols: {len(unsupported_counts)}")


if __name__ == "__main__":
    main()
