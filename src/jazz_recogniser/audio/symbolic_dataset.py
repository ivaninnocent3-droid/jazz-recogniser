
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from collections import Counter

from jazz_recogniser.harmony.chord import (
    chord_to_pitch_classes,
    parse_chord_symbol,
)
from jazz_recogniser.harmony.tonal_analysis import (
    analyse_tonal_journey,
)
from jazz_recogniser.harmony.pitch import note_to_pitch_class


NUMBER_OF_TRANSPOSITIONS = 12
DATASET_VERSION = 1


def _is_pitch_class(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value < 12
    )


def _get_source_symbol_map(tune: dict) -> dict[str, dict]:
    """
    Map original chord symbols to their imported normalised forms.

    This is particularly useful for repeat-expanded measures,
    which contain original iReal symbols rather than necessarily
    containing their normalised equivalents.
    """

    result = {}

    for section in tune.get("sections", []):
        for bar in section.get("bars", []):
            for chord in bar.get("chords", []):
                symbol = chord.get("symbol")

                if not isinstance(symbol, str):
                    continue

                existing = result.get(symbol)

                # Prefer a supported normalised representation.
                if (
                    existing is None
                    or (
                        existing.get("parse_status") != "supported"
                        and chord.get("parse_status") == "supported"
                    )
                ):
                    result[symbol] = chord

    return result


def _parse_chord_event(
    symbol: str,
    source_chord: dict | None = None,
) -> dict:
    """
    Parse a chord while preserving unsupported symbols.

    Imported normalised symbols are preferred because raw iReal
    notation is not always accepted by parse_chord_symbol().
    """

    source_chord = source_chord or {}

    if source_chord.get("parse_status") == "unsupported":
        return {
            "symbol": symbol,
            "normalised_symbol": source_chord.get(
                "normalised_symbol"
            ),
            "parse_status": "unsupported",
            "unsupported_reason": "Unsupported by database importer",
        }

    candidates = []

    normalised = source_chord.get("normalised_symbol")

    if isinstance(normalised, str) and normalised.strip():
        candidates.append(normalised.strip())

    if symbol not in candidates:
        candidates.append(symbol)

    parsed = None
    parsed_symbol = None
    errors = []

    for candidate in candidates:
        try:
            parsed = parse_chord_symbol(candidate)
            parsed_symbol = candidate
            break
        except ValueError as error:
            errors.append(str(error))

    if parsed is None:
        return {
            "symbol": symbol,
            "normalised_symbol": normalised,
            "parse_status": "unsupported",
            "unsupported_reason": (
                errors[-1] if errors else "Could not parse chord"
            ),
        }

    try:
        pitch_classes = chord_to_pitch_classes(parsed)

        bass_pitch_class = (
            note_to_pitch_class(parsed.bass)
            if parsed.bass is not None
            else None
        )

    except (ValueError, TypeError) as error:
        return {
            "symbol": symbol,
            "normalised_symbol": parsed_symbol,
            "parse_status": "unsupported",
            "unsupported_reason": (
                f"Could not convert chord to pitch classes: {error}"
            ),
        }

    return {
        "symbol": symbol,
        "normalised_symbol": parsed_symbol,
        "parse_status": "supported",
        "root_pitch_class": parsed.root_pitch_class,
        "quality": parsed.quality,
        "alterations": list(parsed.alterations),
        "extensions": list(parsed.extensions),
        "pitch_classes": list(pitch_classes),
        "bass_pitch_class": bass_pitch_class,
        "is_altered": parsed.is_altered,
    }


def _flatten_chart_bars(tune: dict) -> tuple[list[dict], list[dict], list[str]]:
    """
    Flatten sections into an ordered list of bars.

    Expanded measures are used only when their count matches the
    number of source bars. Otherwise, source bar chord lists are
    used and a warning is recorded.
    """

    warnings = []
    source_bars = []
    sections = []

    for section in tune.get("sections", []):
        section_bars = section.get("bars", [])

        if not isinstance(section_bars, list):
            warnings.append(
                f"Section {section.get('section_id')} has invalid bars"
            )
            continue

        start_bar = len(source_bars) + 1

        for section_index, bar in enumerate(section_bars):
            source_bars.append({
                "section_id": section.get("section_id"),
                "section_label": section.get("label"),
                "section_bar_index": section_index,
                "section_bar_count": len(section_bars),
                "bar": bar,
            })

        end_bar = len(source_bars)

        if end_bar >= start_bar:
            sections.append({
                "section_id": section.get("section_id"),
                "label": section.get("label"),
                "start_bar": start_bar,
                "end_bar": end_bar,
            })

    expanded_measures = tune.get("expanded_measures")

    use_expanded = (
        isinstance(expanded_measures, list)
        and len(expanded_measures) == len(source_bars)
        and all(isinstance(measure, list) for measure in expanded_measures)
    )

    if isinstance(expanded_measures, list) and not use_expanded:
        warnings.append(
            "Expanded-measure count did not match source bars; "
            "source chord lists were used instead"
        )

    source_symbol_map = _get_source_symbol_map(tune)

    flattened = []

    for index, source in enumerate(source_bars):
        bar = source["bar"]

        if use_expanded:
            symbols = expanded_measures[index]

            chord_sources = [
                source_symbol_map.get(symbol)
                for symbol in symbols
            ]

        else:
            source_chords = bar.get("chords", [])

            symbols = [
                chord.get("symbol")
                for chord in source_chords
                if isinstance(chord.get("symbol"), str)
            ]

            chord_sources = [
                chord
                for chord in source_chords
                if isinstance(chord.get("symbol"), str)
            ]

        chord_events = []

        for symbol, chord_source in zip(symbols, chord_sources):
            if not isinstance(symbol, str):
                continue

            chord_events.append(
                _parse_chord_event(symbol, chord_source)
            )

        section_bar_index = source["section_bar_index"]
        section_bar_count = source["section_bar_count"]

        section_position = (
            section_bar_index / max(section_bar_count - 1, 1)
        )

        flattened.append({
            "bar_number": index + 1,
            "section_id": source["section_id"],
            "section_label": source["section_label"],
            "section_position": round(section_position, 4),
            "repeat_symbol": bar.get("repeat_symbol"),
            "chords": chord_events,
        })

    return flattened, sections, warnings


def _build_tonal_progression(bars: list[dict]) -> list[dict]:
    """
    Build the input expected by the existing tonal analyser.

    Chords within a bar retain their original order. No beat-level
    timing is invented because the imported charts do not
    consistently provide it.
    """

    progression = []

    for bar in bars:
        supported_chords = [
            chord
            for chord in bar["chords"]
            if chord["parse_status"] == "supported"
        ]

        for chord_index, chord in enumerate(supported_chords):
            progression.append({
                "symbol": chord["normalised_symbol"],
                "root_pitch_class": chord["root_pitch_class"],
                "quality": chord["quality"],
                "alterations": chord["alterations"],
                "extensions": chord["extensions"],
                "pitch_classes": chord["pitch_classes"],
                "bar_number": bar["bar_number"],
                "section_label": bar["section_label"],
                "section_position": bar["section_position"],
                "chord_index": chord_index,
            })

    return progression


def _make_relative_tonal_events(
    tonal_analysis: dict,
) -> list[dict]:
    """
    Convert tonal events into labels relative to the home tonic.

    Absolute target keys are deliberately not used as labels.
    """

    relative_events = []

    for event in tonal_analysis.get("events", []):
        target_interval = event.get("relative_interval")

        if (
            not isinstance(target_interval, int)
            or isinstance(target_interval, bool)
        ):
            continue

        relative_events.append({
            "type": event.get("type"),
            "target_interval": target_interval % 12,
            "target_mode": event.get("target_mode"),
            "bar_number": event.get("bar_number"),
            "position": event.get("position"),
            "duration_bars": event.get("duration_bars"),
            "strength": event.get("strength"),
            "evidence_level": event.get("evidence_level"),
            "evidence_score": event.get("evidence_score"),
            "target_tonic_bars": event.get("target_tonic_bars"),
            "home_tonic_bars": event.get("home_tonic_bars"),
            "target_scale_fit": event.get("target_scale_fit"),
            "has_new_key_evidence": event.get(
                "has_new_key_evidence"
            ),
            "reinforcing_cadence": event.get(
                "reinforcing_cadence"
            ),
            "section_label": event.get("section_label"),
            "section_position": event.get("section_position"),
        })

    return relative_events


def _transpose_bar(
    bar: dict,
    shift: int,
    reference_root: int,
) -> dict:
    """Create a transposed copy of a bar with relative labels."""

    transposed_chords = []

    for chord in bar["chords"]:
        result = {
            "symbol": chord["symbol"],
            "normalised_symbol": chord["normalised_symbol"],
            "parse_status": chord["parse_status"],
        }

        if chord["parse_status"] != "supported":
            result["unsupported_reason"] = chord.get(
                "unsupported_reason"
            )
            transposed_chords.append(result)
            continue

        root = chord["root_pitch_class"]
        pitch_classes = chord["pitch_classes"]
        bass = chord["bass_pitch_class"]

        result.update({
            # Absolute values are retained for audio rendering.
            "root_pitch_class": (root + shift) % 12,
            "pitch_classes": [
                (pitch + shift) % 12
                for pitch in pitch_classes
            ],

            # These are the transposition-independent labels.
            "root_interval": (root - reference_root) % 12,
            "relative_pitch_classes": [
                (pitch - reference_root) % 12
                for pitch in pitch_classes
            ],

            "quality": chord["quality"],
            "alterations": chord["alterations"],
            "extensions": chord["extensions"],
            "is_altered": chord["is_altered"],
        })

        if bass is not None:
            result["bass_pitch_class"] = (bass + shift) % 12
            result["relative_bass_interval"] = (
                bass - reference_root
            ) % 12
        else:
            result["bass_pitch_class"] = None
            result["relative_bass_interval"] = None

        transposed_chords.append(result)

    return {
        "bar_number": bar["bar_number"],
        "section_id": bar["section_id"],
        "section_label": bar["section_label"],
        "section_position": bar["section_position"],
        "repeat_symbol": bar["repeat_symbol"],
        "chords": transposed_chords,
    }


def build_tune_examples(tune: dict) -> list[dict]:
    """
    Build twelve transposed, transposition-independent examples
    from one imported tune.
    """

    required_fields = ("tune_id", "title", "sections")

    missing = [
        field for field in required_fields
        if field not in tune
    ]

    if missing:
        raise ValueError(
            f"Tune is missing required fields: {', '.join(missing)}"
        )

    bars, sections, warnings = _flatten_chart_bars(tune)

    if not bars:
        raise ValueError("Tune contains no usable bars")

    progression = _build_tonal_progression(bars)

    tonal_analysis = analyse_tonal_journey(
        progression=progression,
        home_key=tune.get("key"),
        bar_count=len(bars),
    )

    analysed_home_key = tonal_analysis.get("home_key")

    if analysed_home_key is not None:
        reference_root = analysed_home_key["pitch_class"]
        reference_mode = analysed_home_key["mode"]
        reference_source = tonal_analysis["home_key_source"]

    else:
        first_supported = next(
            (
                chord
                for bar in bars
                for chord in bar["chords"]
                if chord["parse_status"] == "supported"
            ),
            None,
        )

        if first_supported is not None:
            reference_root = first_supported["root_pitch_class"]
            reference_source = "first_supported_chord"
        else:
            reference_root = 0
            reference_source = "no_pitch_reference"

        reference_mode = None

    relative_events = _make_relative_tonal_events(
        tonal_analysis
    )

    examples = []

    for shift in range(NUMBER_OF_TRANSPOSITIONS):
        transposed_reference_root = (
            reference_root + shift
        ) % 12

        transposed_bars = [
            _transpose_bar(
                bar=bar,
                shift=shift,
                reference_root=reference_root,
            )
            for bar in bars
        ]

        examples.append({
            "dataset_version": DATASET_VERSION,
            "tune_id": tune["tune_id"],
            "title": tune["title"],
            "composer": tune.get("composer"),
            "style": tune.get("style"),

            "transposition_semitones": shift,

            "reference": {
                "type": reference_source,
                "mode": reference_mode,

                # Rendering metadata, not a transposition-dependent
                # harmonic label.
                "rendering_root_pitch_class": (
                    transposed_reference_root
                ),
            },

            "time_signature": tune.get("time_signature"),
            "bar_count": len(bars),
            "sections": sections,
            "bars": transposed_bars,

            "tonal_analysis": {
                "status": tonal_analysis["status"],
                "reference_mode": reference_mode,
                "reference_source": reference_source,
                "events": relative_events,
            },

            "annotation_quality": {
                "timing_precision": "bar_order_only",
                "supported_chords": sum(
                    chord["parse_status"] == "supported"
                    for bar in transposed_bars
                    for chord in bar["chords"]
                ),
                "unsupported_chords": sum(
                    chord["parse_status"] != "supported"
                    for bar in transposed_bars
                    for chord in bar["chords"]
                ),
                "warnings": warnings,
            },
        })

    return examples


def generate_symbolic_dataset(
    input_directory: str | Path,
    output_path: str | Path,
) -> dict:
    """
    Generate a JSONL dataset containing twelve transpositions
    of every valid tune JSON file.

    Chord coverage statistics are counted once per original chart.
    Separate statistics record the total across all transpositions.
    """

    input_directory = Path(input_directory)
    output_path = Path(output_path)

    if not input_directory.is_dir():
        raise ValueError(
            f"Input directory does not exist: {input_directory}"
        )

    # Import reports are metadata, not tune charts.
    # Keep other JSON files so genuine malformed tune files are
    # still reported as failures rather than silently ignored.
    tune_files = sorted(
        path
        for path in input_directory.rglob("*.json")
        if path.name.casefold() != "import_report.json"
    )

    if not tune_files:
        raise ValueError(
            f"No JSON tune files found in {input_directory}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    summary = {
        "dataset_version": DATASET_VERSION,
        "input_directory": str(input_directory),
        "output_path": str(output_path),

        "source_files": len(tune_files),
        "processed_tunes": 0,
        "failed_tunes": 0,
        "generated_examples": 0,

        # These counts refer to original chart annotations.
        "supported_chords": 0,
        "unsupported_chords": 0,

        # These counts include all 12 transpositions.
        "transposed_supported_chord_instances": 0,
        "transposed_unsupported_chord_instances": 0,

        # Frequency breakdowns from original charts.
        "unsupported_chords_by_symbol": [],
        "unsupported_chords_by_reason": [],

        "failures": [],
    }

    unsupported_symbols = Counter()
    unsupported_reasons = Counter()

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    try:
        with temporary_path.open("w", encoding="utf-8") as output:
            for tune_path in tune_files:
                try:
                    with tune_path.open(encoding="utf-8") as source:
                        tune = json.load(source)

                    examples = build_tune_examples(tune)

                    if not examples:
                        raise ValueError(
                            "Tune generated no training examples"
                        )

                    # Count annotations from the original chart once.
                    # Every transposition has the same chord annotations,
                    # so using the first example avoids multiplying
                    # these statistics by twelve.
                    original_bars = examples[0]["bars"]

                    for bar in original_bars:
                        for chord in bar["chords"]:
                            if chord["parse_status"] == "supported":
                                summary["supported_chords"] += 1
                            else:
                                summary["unsupported_chords"] += 1

                                symbol = (
                                    chord.get("symbol")
                                    or chord.get("normalised_symbol")
                                    or "<unknown>"
                                )

                                reason = (
                                    chord.get("unsupported_reason")
                                    or "Unknown reason"
                                )

                                unsupported_symbols[symbol] += 1
                                unsupported_reasons[reason] += 1

                    # Write every transposed example and count the
                    # total chord instances across all examples.
                    for example in examples:
                        output.write(
                            json.dumps(
                                example,
                                ensure_ascii=False,
                                separators=(",", ":"),
                            )
                            + "\n"
                        )

                        summary["generated_examples"] += 1

                        quality = example["annotation_quality"]

                        summary[
                            "transposed_supported_chord_instances"
                        ] += quality["supported_chords"]

                        summary[
                            "transposed_unsupported_chord_instances"
                        ] += quality["unsupported_chords"]

                    summary["processed_tunes"] += 1

                except Exception as error:
                    summary["failed_tunes"] += 1

                    summary["failures"].append({
                        "file": str(tune_path),
                        "error": str(error),
                    })

        temporary_path.replace(output_path)

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    # Sort by frequency (most common first), then alphabetically.
    summary["unsupported_chords_by_symbol"] = [
        {
            "symbol": symbol,
            "count": count,
        }
        for symbol, count in sorted(
            unsupported_symbols.items(),
            key=lambda item: (-item[1], item[0]),
        )
    ]

    summary["unsupported_chords_by_reason"] = [
        {
            "reason": reason,
            "count": count,
        }
        for reason, count in sorted(
            unsupported_reasons.items(),
            key=lambda item: (-item[1], item[0]),
        )
    ]

    report_path = output_path.with_name(
        output_path.stem + "_report.json"
    )

    with report_path.open("w", encoding="utf-8") as report:
        json.dump(
            summary,
            report,
            indent=2,
            ensure_ascii=False,
        )

    return summary

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate transposed symbolic jazz training data."
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing imported tune JSON files",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSONL dataset path",
    )

    args = parser.parse_args()

    summary = generate_symbolic_dataset(
        input_directory=args.input_dir,
        output_path=args.output,
    )

    print(json.dumps(summary, indent=2))

    if summary["failed_tunes"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
