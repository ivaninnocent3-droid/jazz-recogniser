import argparse
import json
from collections import defaultdict
from pathlib import Path

from jazz_recogniser.database.validation import validate_tune
from jazz_recogniser.harmony.progression import (
    extract_chord_progression,
)
from jazz_recogniser.harmony.harmonic_map import (
    analyse_harmonic_map,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TUNE_DIRECTORY = PROJECT_ROOT / "data" / "tunes"
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "harmonic_analysis.md"


def load_tune(file_path: Path) -> dict:
    """Load a tune JSON file."""

    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def format_key(key) -> str:
    """Format a candidate key."""

    return f"{key.tonic} {key.mode}"


def format_chord_timeline(events) -> str:
    """Group chord events by section and bar."""

    grouped = defaultdict(list)

    for event in events:
        grouped[(event.section_id, event.bar_number)].append(event)

    lines = []

    for (section_id, bar_number), chords in grouped.items():
        chord_text = " | ".join(
            f"beat {event.beat:g}: {event.symbol}"
            for event in chords
        )

        lines.append(
            f"- Section {section_id}, bar {bar_number}: {chord_text}"
        )

    return "\n".join(lines)


def format_tonal_regions(harmonic_map) -> str:
    """Describe the tonal regions and their candidate keys."""

    if not harmonic_map.tonal_regions:
        return "No tonal regions identified."

    lines = []

    for index, region in enumerate(harmonic_map.tonal_regions):
        events = harmonic_map.events[
            region.start_event_index:region.end_event_index
        ]

        if events:
            first_event = events[0]
            last_event = events[-1]

            location = (
                f"{first_event.section_id}, bar "
                f"{first_event.bar_number} to "
                f"{last_event.section_id}, bar "
                f"{last_event.bar_number}"
            )
        else:
            location = "Unknown"

        lines.append(f"### Region {index + 1}")

        lines.append(f"- Location: {location}")
        lines.append(
            f"- Event indices: "
            f"{region.start_event_index}–{region.end_event_index - 1}"
        )

        lines.append("- Candidate keys:")

        for hypothesis in region.candidates[:5]:
            lines.append(
                f"  - {format_key(hypothesis.key)} "
                f"(score: {hypothesis.score:.3f})"
            )

        lines.append("")

    return "\n".join(lines)


def format_event_compatibilities(harmonic_map) -> str:
    """Show the strongest candidate keys for each chord."""

    lines = []

    for event in harmonic_map.events:
        compatibilities = sorted(
            event.key_compatibilities,
            key=lambda item: item.compatibility,
            reverse=True,
        )

        top_keys = ", ".join(
            f"{format_key(item.key)} "
            f"({item.compatibility:.2f})"
            for item in compatibilities[:3]
        )

        lines.append(
            f"- {event.section_id}, bar {event.bar_number}, "
            f"{event.symbol}: {top_keys}"
        )

    return "\n".join(lines)


def format_dominant_resolutions(harmonic_map) -> str:
    """Describe detected dominant resolutions."""

    if not harmonic_map.dominant_resolutions:
        return "No dominant resolutions detected."

    lines = []

    for resolution in harmonic_map.dominant_resolutions:
        source = harmonic_map.events[
            resolution.from_event_index
        ]

        target = harmonic_map.events[
            resolution.to_event_index
        ]

        lines.append(
            f"- {source.symbol} -> {target.symbol}: "
            f"root movement {resolution.root_motion_semitones} "
            f"semitones; {resolution.resolution_type}"
        )

    return "\n".join(lines)


def format_tonicisations(harmonic_map) -> str:
    """Describe candidate tonicisations."""

    if not harmonic_map.tonicisations:
        return "No candidate tonicisations detected."

    lines = []

    for tonicisation in harmonic_map.tonicisations:
        source = harmonic_map.events[
            tonicisation.dominant_event_index
        ]

        target = harmonic_map.events[
            tonicisation.resolution_event_index
        ]

        lines.append(
            f"- {source.symbol} -> {target.symbol}: "
            f"possible tonicisation of "
            f"{format_key(tonicisation.target_key)}"
        )

        if tonicisation.evidence:
            lines.append(
                f"  - Evidence: {', '.join(tonicisation.evidence)}"
            )

        if tonicisation.contrast is not None:
            lines.append(
                f"  - Contrast with surrounding key: "
                f"{tonicisation.contrast:.3f}"
            )

    return "\n".join(lines)


def analyse_chart(chart: dict) -> str:
    """Validate and analyse one chart."""

    errors = validate_tune({
        "tune_id": chart.get("chart_id", "unknown"),
        "title": chart.get("title", "Unknown"),
        "composer": "Unknown",
        "charts": [chart],
    })

    if errors:
        return (
            "### Validation errors\n\n"
            + "\n".join(f"- {error}" for error in errors)
        )

    progression = extract_chord_progression(chart)

    harmonic_map = analyse_harmonic_map(progression)

    sections = [
        f"## {chart['title']}",
        "",
        f"- Chart ID: `{chart['chart_id']}`",
        f"- Reference key: {chart['key']}",
        f"- Time signature: {chart['time_signature']}",
        f"- Number of chord events: {len(harmonic_map.events)}",
        "",
        "### Chord progression",
        "",
        format_chord_timeline(harmonic_map.events),
        "",
        "### Tonal regions",
        "",
        format_tonal_regions(harmonic_map),
        "",
        "### Individual chord compatibility",
        "",
        format_event_compatibilities(harmonic_map),
        "",
        "### Dominant resolutions",
        "",
        format_dominant_resolutions(harmonic_map),
        "",
        "### Candidate tonicisations",
        "",
        format_tonicisations(harmonic_map),
        "",
        "### Confirmed modulations",
        "",
    ]

    if harmonic_map.modulations:
        for modulation in harmonic_map.modulations:
            sections.append(
                f"- Region {modulation.from_region_index + 1} "
                f"to region {modulation.to_region_index + 1}: "
                f"{', '.join(modulation.evidence)}"
            )
    else:
        sections.append(
            "No confirmed modulations recorded by the current "
            "harmonic-map pipeline."
        )

    return "\n".join(sections)


def analyse_tune_file(file_path: Path) -> str:
    """Analyse every chart belonging to one tune."""

    tune = load_tune(file_path)

    errors = validate_tune(tune)

    if errors:
        return (
            f"# {tune.get('title', file_path.stem)}\n\n"
            "## Tune validation errors\n\n"
            + "\n".join(f"- {error}" for error in errors)
        )

    sections = [
        f"# {tune['title']}",
        "",
        f"Composer: {tune['composer']}",
        "",
    ]

    for chart in tune["charts"]:
        sections.append(analyse_chart(chart))

    return "\n".join(sections)


def main():
    parser = argparse.ArgumentParser(
        description="Analyse jazz tune charts and generate a report."
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Where to save the Markdown report.",
    )

    parser.add_argument(
        "--tunes",
        nargs="*",
        help="Optional tune IDs to analyse.",
    )

    args = parser.parse_args()

    tune_files = sorted(TUNE_DIRECTORY.glob("*.json"))

    if args.tunes:
        requested = set(args.tunes)

        tune_files = [
            path for path in tune_files
            if path.stem in requested
        ]

    if not tune_files:
        raise SystemExit("No tune JSON files found.")

    report_sections = [
        "# Jazz Recogniser – Harmonic Analysis",
        "",
        f"Tunes analysed: {len(tune_files)}",
        "",
    ]

    for file_path in tune_files:
        print(f"Analysing {file_path.name}...")

        try:
            report = analyse_tune_file(file_path)
        except Exception as error:
            report = (
                f"# {file_path.stem}\n\n"
                f"## Analysis error\n\n"
                f"`{type(error).__name__}: {error}`"
            )

        report_sections.extend([report, "", "---", ""])

    args.output.parent.mkdir(parents=True, exist_ok=True)

    args.output.write_text(
        "\n".join(report_sections),
        encoding="utf-8",
    )

    print()
    print(f"Report saved to: {args.output}")


if __name__ == "__main__":
    main()