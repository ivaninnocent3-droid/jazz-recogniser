
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from jazz_recogniser.harmony.progression_fingerprint import (
    build_progression_fingerprint,
)


DATABASE_DIR = (
    Path(__file__).parent.parent
    / "data"
    / "jazz_database"
    / "jazz_full_1460_rebuild_test"
)


def load_fingerprints():
    fingerprints = []
    failures = []

    for path in sorted(DATABASE_DIR.glob("*.json")):
        try:
            with path.open(encoding="utf-8") as file:
                chart = json.load(file)

            fingerprint = build_progression_fingerprint(chart)

            fingerprints.append({
                "title": chart.get("title", path.stem),
                "filename": path.name,
                "fingerprint": fingerprint,
            })

        except Exception as error:
            failures.append({
                "filename": path.name,
                "error": str(error),
            })

    return fingerprints, failures


def exact_progression_groups(records):
    groups = defaultdict(list)

    for record in records:
        fingerprint = record["fingerprint"]

        if fingerprint["unsupported_symbols"]:
            continue

        signature = (
            tuple(fingerprint["root_movement_sequence"]),
            tuple(
                event["quality"]
                for event in fingerprint["events"]
            ),
        )

        groups[signature].append(record)

    return [
        group
        for group in groups.values()
        if len(group) > 1
    ]


def cosine_similarity(first, second):
    dot_product = sum(
        value * second.get(key, 0)
        for key, value in first.items()
    )

    first_norm = math.sqrt(sum(
        value * value for value in first.values()
    ))

    second_norm = math.sqrt(sum(
        value * value for value in second.values()
    ))

    if first_norm == 0 or second_norm == 0:
        return 0.0

    return dot_product / (first_norm * second_norm)


def histogram_similarity(first, second):
    """Compare movement and quality distributions separately."""
    first_fp = first["fingerprint"]
    second_fp = second["fingerprint"]

    movement_similarity = cosine_similarity(
        first_fp["root_movement_counts"],
        second_fp["root_movement_counts"],
    )

    quality_similarity = cosine_similarity(
        first_fp["quality_counts"],
        second_fp["quality_counts"],
    )

    return (
        movement_similarity + quality_similarity
    ) / 2


def main():
    records, failures = load_fingerprints()

    complete = [
        record
        for record in records
        if not record["fingerprint"]["unsupported_symbols"]
    ]

    incomplete = [
        record
        for record in records
        if record["fingerprint"]["unsupported_symbols"]
    ]

    print("\nDATABASE COVERAGE")
    print("-----------------")
    print(f"Chart files processed: {len(records) + len(failures)}")
    print(f"Successfully fingerprinted: {len(records)}")
    print(f"Failed to process: {len(failures)}")
    print(f"Complete fingerprints: {len(complete)}")
    print(f"Fingerprints with unsupported chords: {len(incomplete)}")

    if incomplete:
        print("\nMOST COMMON UNSUPPORTED SYMBOLS")
        print("--------------------------------")

        unsupported_counts = defaultdict(int)

        for record in incomplete:
            for symbol in record["fingerprint"]["unsupported_symbols"]:
                unsupported_counts[symbol] += 1

        for symbol, count in sorted(
            unsupported_counts.items(),
            key=lambda item: (-item[1], item[0]),
        )[:20]:
            print(f"{symbol}: {count}")

    if failures:
        print("\nPROCESSING FAILURES")
        print("-------------------")

        for failure in failures[:20]:
            print(f"{failure['filename']}: {failure['error']}")

    print("\nEXACT PROGRESSION DUPLICATES")
    print("----------------------------")

    duplicate_groups = exact_progression_groups(records)

    print(f"Duplicate groups: {len(duplicate_groups)}")

    for group in sorted(
        duplicate_groups,
        key=lambda group: (-len(group), group[0]["title"]),
    )[:20]:
        titles = ", ".join(record["title"] for record in group)
        print(f"{len(group)} charts: {titles}")

    print("\nMOST SIMILAR PROGRESSION DISTRIBUTIONS")
    print("--------------------------------------")
    print("(Complete fingerprints only; order is not considered here.)")

    best_pairs = []

    for first, second in combinations(complete, 2):
        similarity = histogram_similarity(first, second)

        best_pairs.append((
            similarity,
            first["title"],
            second["title"],
        ))

    best_pairs.sort(reverse=True)

    for similarity, first_title, second_title in best_pairs[:20]:
        print(
            f"{similarity:.3f} | "
            f"{first_title} <> {second_title}"
        )


if __name__ == "__main__":
    main()
