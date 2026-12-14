
from collections import defaultdict
from pathlib import Path
import json
import sys


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_DIR = (
    PROJECT_ROOT
    / "data"
    / "jazz_database"
    / "jazz_full_1460_rebuild_test"
)

# Allow importing the package directly from src/
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from jazz_recogniser.harmony.progression_fingerprint import (
    build_progression_fingerprint,
)


def make_transition_signature(fingerprint):
    """Ordered sequence of harmonic transitions."""
    return tuple(
        (
            transition["root_movement"],
            transition["from_quality"],
            transition["to_quality"],
        )
        for transition in fingerprint["transitions"]
    )


def make_quality_signature(fingerprint):
    """Ordered sequence of chord qualities."""
    return tuple(
        event["quality"]
        for event in fingerprint["events"]
    )


def make_motif_signature(fingerprint):
    """Motifs, including their patterns and occurrence counts."""
    motifs = []

    for motif in fingerprint["motifs"]:
        pattern = tuple(
            (
                item["root_movement"],
                item["from_quality"],
                item["to_quality"],
            )
            for item in motif["pattern"]
        )

        motifs.append(
            (
                motif["length"],
                pattern,
                motif["count"],
            )
        )

    return tuple(sorted(motifs))


def group_by_signature(charts, signature_function):
    """Group charts that have exactly the same signature."""
    groups = defaultdict(list)

    for chart in charts:
        signature = signature_function(chart["fingerprint"])
        groups[signature].append(chart)

    return groups


def print_results(name, groups):
    """Print statistics and examples of exact collisions."""
    duplicate_groups = [
        group for group in groups.values()
        if len(group) > 1
    ]

    duplicate_groups.sort(key=len, reverse=True)

    charts_in_collisions = sum(
        len(group) for group in duplicate_groups
    )

    largest_group = (
        len(duplicate_groups[0])
        if duplicate_groups else 1
    )

    print()
    print("=" * 65)
    print(name)
    print("=" * 65)

    print(f"Unique signatures:          {len(groups)}")
    print(f"Duplicate groups:           {len(duplicate_groups)}")
    print(f"Charts in duplicate groups: {charts_in_collisions}")
    print(f"Uniquely identified charts: {len(groups) - len(duplicate_groups)}")
    print(f"Largest duplicate group:    {largest_group}")

    if not duplicate_groups:
        print("\nNo exact collisions.")
        return

    print("\nLargest collision groups:")

    for group in duplicate_groups[:20]:
        titles = sorted(
            chart["title"] for chart in group
        )

        print(f"\n  {len(group)} charts:")
        for title in titles:
            print(f"    - {title}")


def main():
    if not DATABASE_DIR.exists():
        print(f"Database directory not found:\n{DATABASE_DIR}")
        return

    from jazz_recogniser.harmony.progression_fingerprint import (
        build_progression_fingerprint,
    )

    charts = []
    skipped = 0
    failed = 0

    json_files = sorted(DATABASE_DIR.rglob("*.json"))

    print(f"Scanning: {DATABASE_DIR}")
    print(f"JSON files found: {len(json_files)}")

    for path in json_files:
        try:
            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)

            # Ignore reports and other JSON files that aren't charts.
            if (
                not isinstance(data, dict)
                or "sections" not in data
                or "expanded_measures" not in data
            ):
                skipped += 1
                continue

            fingerprint = build_progression_fingerprint(data)

            charts.append(
                {
                    "title": data.get("title", path.stem),
                    "filename": path.name,
                    "fingerprint": fingerprint,
                }
            )

        except Exception as error:
            failed += 1
            print(f"Failed: {path.name}: {error}")

    complete_charts = [
        chart for chart in charts
        if not chart["fingerprint"]["unsupported_symbols"]
    ]

    incomplete_charts = [
        chart for chart in charts
        if chart["fingerprint"]["unsupported_symbols"]
    ]

    print("\n" + "=" * 65)
    print("DATABASE SUMMARY")
    print("=" * 65)
    print(f"Charts fingerprinted:       {len(charts)}")
    print(f"Complete fingerprints:      {len(complete_charts)}")
    print(f"Incomplete fingerprints:    {len(incomplete_charts)}")
    print(f"Skipped non-chart JSON:     {skipped}")
    print(f"Failed to process:          {failed}")

    if not complete_charts:
        print("\nNo complete fingerprints available for comparison.")
        return

    # 1. Root movement alone
    root_movement_groups = group_by_signature(
        complete_charts,
        lambda fp: tuple(
            transition["root_movement"]
            for transition in fp["transitions"]
        ),
    )

    # 2. Chord qualities alone
    quality_groups = group_by_signature(
        complete_charts,
        make_quality_signature,
    )

    # 3. Ordered harmonic transitions
    transition_groups = group_by_signature(
        complete_charts,
        make_transition_signature,
    )

    # 4. Harmonic motifs
    motif_groups = group_by_signature(
        complete_charts,
        make_motif_signature,
    )

    # 5. Ordered transitions combined with motifs
    combined_groups = group_by_signature(
        complete_charts,
        lambda fp: (
            make_transition_signature(fp),
            make_motif_signature(fp),
        ),
    )

    print_results("1. ROOT MOVEMENT SEQUENCES", root_movement_groups)
    print_results("2. CHORD QUALITY SEQUENCES", quality_groups)
    print_results("3. ORDERED HARMONIC TRANSITIONS", transition_groups)
    print_results("4. HARMONIC MOTIFS", motif_groups)
    print_results("5. TRANSITIONS + MOTIFS", combined_groups)

    print("\n" + "=" * 65)
    print("Evaluation complete.")


if __name__ == "__main__":
    main()
