
import pytest

from jazz_recogniser.harmony.transposition import transpose_chord_event

import json
from pathlib import Path

from jazz_recogniser.harmony.progression import extract_chord_progression
from jazz_recogniser.harmony.transposition import transpose_progression

@pytest.fixture
def cm7_event():
    return {
        "section_id": "A1",
        "bar_number": 1,
        "beat": 1,
        "duration": 4,
        "symbol": "Cm7",
        "root": "C",
        "root_pitch_class": 0,
        "quality": "minor7",
        "alterations": (),
        "pitch_classes": (0, 3, 7, 10),
    }


def test_transpose_up_two_semitones(cm7_event):
    result = transpose_chord_event(cm7_event, 2)

    assert result["root"] == "D"
    assert result["root_pitch_class"] == 2
    assert result["pitch_classes"] == (2, 5, 9, 0)


def test_transpose_down_three_semitones(cm7_event):
    result = transpose_chord_event(cm7_event, -3)

    assert result["root"] == "A"
    assert result["root_pitch_class"] == 9
    assert result["pitch_classes"] == (9, 0, 4, 7)


def test_transposition_preserves_chord_information(cm7_event):
    result = transpose_chord_event(cm7_event, 5)

    assert result["quality"] == cm7_event["quality"]
    assert result["alterations"] == cm7_event["alterations"]
    assert result["section_id"] == cm7_event["section_id"]
    assert result["bar_number"] == cm7_event["bar_number"]
    assert result["beat"] == cm7_event["beat"]
    assert result["duration"] == cm7_event["duration"]


def test_transposition_does_not_modify_original(cm7_event):
    original = cm7_event.copy()

    transpose_chord_event(cm7_event, 4)

    assert cm7_event == original


def test_transposition_wraps_around_pitch_classes(cm7_event):
    result = transpose_chord_event(cm7_event, 14)

    assert result["root_pitch_class"] == 2
    assert result["pitch_classes"] == (2, 5, 9, 0)


def test_transposition_requires_integer():
    event = {
        "root_pitch_class": 0,
        "pitch_classes": (0, 4, 7),
    }

    with pytest.raises(ValueError):
        transpose_chord_event(event, 1.5)


from jazz_recogniser.harmony.transposition import transpose_progression


def test_transpose_entire_progression():
    progression = {
        "chart_id": "test",
        "progression": [
            {
                "symbol": "Cm7",
                "root": "C",
                "root_pitch_class": 0,
                "pitch_classes": (0, 3, 7, 10),
            },
            {
                "symbol": "F7",
                "root": "F",
                "root_pitch_class": 5,
                "pitch_classes": (5, 9, 0, 3),
            },
        ],
    }

    result = transpose_progression(progression, -3)

    chords = result["progression"]

    assert chords[0]["symbol"] == "A" + "m7"
    assert chords[1]["symbol"] == "D7"

    assert chords[0]["original_symbol"] == "Cm7"
    assert chords[1]["original_symbol"] == "F7"


def test_transpose_preserves_progression_structure():
    progression = {
        "chart_id": "test",
        "progression": [
            {
                "section_id": "A1",
                "bar_number": 1,
                "beat": 1,
                "duration": 4,
                "symbol": "Cm7",
                "root": "C",
                "root_pitch_class": 0,
                "pitch_classes": (0, 3, 7, 10),
            }
        ],
    }

    result = transpose_progression(progression, 5)

    original_chord = progression["progression"][0]
    transposed_chord = result["progression"][0]

    assert transposed_chord["section_id"] == original_chord["section_id"]
    assert transposed_chord["bar_number"] == original_chord["bar_number"]
    assert transposed_chord["beat"] == original_chord["beat"]
    assert transposed_chord["duration"] == original_chord["duration"]


def test_transpose_progression_does_not_modify_original():
    progression = {
        "chart_id": "test",
        "progression": [
            {
                "symbol": "Cm7",
                "root": "C",
                "root_pitch_class": 0,
                "pitch_classes": (0, 3, 7, 10),
            }
        ],
    }

    original = {
        "chart_id": progression["chart_id"],
        "progression": [
            chord.copy() for chord in progression["progression"]
        ],
    }

    transpose_progression(progression, -3)

    assert progression == original

def load_autumn_leaves():
    path = Path(__file__).parent.parent / "data" / "tunes" / "autumn_leaves.json"

    with path.open(encoding="utf-8") as file:
        tune = json.load(file)

    return tune["charts"][0]

def test_autumn_leaves_transposes_from_g_minor_to_e_minor():
    chart = load_autumn_leaves()

    original = extract_chord_progression(chart)
    transposed = transpose_progression(original, -3)

    original_chords = original["progression"]
    transposed_chords = transposed["progression"]

    # The progression should contain exactly the same number of events.
    assert len(transposed_chords) == len(original_chords)

    # Check the first seven chords.
    expected_symbols = [
        "Am7",
        "D7",
        "Gmaj7",
        "Cmaj7",
        "F#m7b5",
        "B7b13",
        "Em6",
    ]

    actual_symbols = [
        chord["symbol"] for chord in transposed_chords[:7]
    ]

    assert actual_symbols == expected_symbols

    # Every chord should retain its original location and duration.
    for original_chord, transposed_chord in zip(
        original_chords, transposed_chords
    ):
        assert transposed_chord["section_id"] == original_chord["section_id"]
        assert transposed_chord["bar_number"] == original_chord["bar_number"]
        assert transposed_chord["beat"] == original_chord["beat"]
        assert transposed_chord["duration"] == original_chord["duration"]

    # The original chart and progression should remain unchanged.
    assert original["progression"][0]["symbol"] == "Cm7"
    assert chart["sections"][0]["bars"][0]["chords"][0]["symbol"] == "Cm7"