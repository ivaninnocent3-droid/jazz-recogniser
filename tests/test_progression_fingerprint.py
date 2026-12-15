
import copy
import json
import re
from pathlib import Path

from jazz_recogniser.harmony.progression_fingerprint import (
    build_progression_fingerprint,
)


# Copies of two tunes from the generated database (data/jazz_database/
# jazz_full_1460), which is not tracked in git.
DATA_DIR = Path(__file__).parent / "fixtures" / "imported_tunes"


def load_chart(filename):
    with (DATA_DIR / filename).open(encoding="utf-8") as file:
        return json.load(file)


def transpose_chart(chart, semitones):
    """Transpose all normalised chord symbols in a chart."""
    result = copy.deepcopy(chart)

    pitch_classes = [
        "C", "C#", "D", "D#", "E", "F",
        "F#", "G", "G#", "A", "A#", "B",
    ]

    def transpose_symbol(symbol):
        match = re.match(r"^([A-G][#b]?)(.*)$", symbol)

        if not match:
            raise ValueError(f"Cannot transpose {symbol}")

        root, suffix = match.groups()

        root_to_pc = {
            "C": 0, "B#": 0,
            "C#": 1, "Db": 1,
            "D": 2,
            "D#": 3, "Eb": 3,
            "E": 4, "Fb": 4,
            "F": 5, "E#": 5,
            "F#": 6, "Gb": 6,
            "G": 7,
            "G#": 8, "Ab": 8,
            "A": 9,
            "A#": 10, "Bb": 10,
            "B": 11, "Cb": 11,
        }

        new_root = pitch_classes[
            (root_to_pc[root] + semitones) % 12
        ]

        return new_root + suffix

    for section in result["sections"]:
        for bar in section["bars"]:
            for event in bar["chords"]:
                event["normalised_symbol"] = transpose_symbol(
                    event["normalised_symbol"]
                )

    return result


def test_autumn_leaves_fingerprint_is_complete():
    chart = load_chart("autumn_leaves.json")

    fingerprint = build_progression_fingerprint(chart)

    expected_count = sum(
        len(measure)
        for measure in chart["expanded_measures"]
    )

    assert fingerprint["event_count"] == expected_count
    assert fingerprint["unsupported_symbols"] == []
    assert len(fingerprint["root_movement_sequence"]) == (
        expected_count - 1
    )


def test_blue_bossa_fingerprint_is_complete():
    chart = load_chart("blue_bossa.json")

    fingerprint = build_progression_fingerprint(chart)

    expected_count = sum(
        len(measure)
        for measure in chart["expanded_measures"]
    )

    assert fingerprint["event_count"] == expected_count
    assert fingerprint["unsupported_symbols"] == []
    assert len(fingerprint["root_movement_sequence"]) == (
        expected_count - 1
    )


def test_multiple_chords_in_one_measure_keep_their_order():
    chart = load_chart("autumn_leaves.json")

    fingerprint = build_progression_fingerprint(chart)

    measure_27 = [
        event["symbol"]
        for event in fingerprint["events"]
        if event["measure"] == 27
    ]

    assert measure_27 == ["Gm7", "Gb7"]


def test_fingerprint_is_transposition_independent():
    chart = load_chart("autumn_leaves.json")

    original = build_progression_fingerprint(chart)

    transposed_chart = transpose_chart(chart, 5)
    transposed = build_progression_fingerprint(transposed_chart)

    assert (
        original["root_movement_sequence"]
        == transposed["root_movement_sequence"]
    )

    assert (
        original["root_movement_counts"]
        == transposed["root_movement_counts"]
    )

    assert original["quality_counts"] == transposed["quality_counts"]
    assert original["transitions"] == transposed["transitions"]
    assert original["motifs"] == transposed["motifs"]


def test_absolute_roots_change_after_transposition():
    chart = load_chart("autumn_leaves.json")

    original = build_progression_fingerprint(chart)

    transposed_chart = transpose_chart(chart, 5)
    transposed = build_progression_fingerprint(transposed_chart)

    assert (
        original["events"][0]["root_pitch_class"]
        != transposed["events"][0]["root_pitch_class"]
    )


def test_fingerprint_does_not_modify_original_chart():
    chart = load_chart("blue_bossa.json")
    original_copy = copy.deepcopy(chart)

    build_progression_fingerprint(chart)

    assert chart == original_copy


def test_direct_normalisation_fallback_handles_missing_section_lookup():
    chart = {
        "sections": [],
        "expanded_measures": [
            ["C-7", "F7", "Bb^7"],
        ],
    }

    fingerprint = build_progression_fingerprint(chart)

    assert fingerprint["unsupported_symbols"] == []
    assert fingerprint["event_count"] == 3
    assert [
        event["symbol"] for event in fingerprint["events"]
    ] == ["Cm7", "F7", "Bbmaj7"]
    assert fingerprint["root_movement_sequence"] == [5, 5]


def test_unsupported_chord_breaks_progression_continuity():
    chart = {
        "sections": [],
        "expanded_measures": [
            ["C-7", "E7at", "F7", "Bb^7"],
        ],
    }

    fingerprint = build_progression_fingerprint(chart)

    assert fingerprint["unsupported_symbols"] == ["E7at"]
    assert fingerprint["event_count"] == 3

    # No movement is inferred across the unsupported E7at.
    assert fingerprint["root_movement_sequence"] == [5]

    # Only the genuine F7 -> Bbmaj7 transition is retained.
    assert len(fingerprint["transitions"]) == 1
    assert fingerprint["transitions"][0]["from_quality"] == "dominant7"
    assert fingerprint["transitions"][0]["to_quality"] == "major7"
