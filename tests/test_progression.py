
import json
from pathlib import Path

from jazz_recogniser.harmony.progression import extract_chord_progression


def load_autumn_leaves():
    path = Path(__file__).parent.parent / "data" / "tunes" / "autumn_leaves.json"

    with path.open(encoding="utf-8") as file:
        tune = json.load(file)

    return tune["charts"][0]


def test_progression_contains_all_chords():
    chart = load_autumn_leaves()
    result = extract_chord_progression(chart)

    expected_count = sum(
        len(bar["chords"])
        for section in chart["sections"]
        for bar in section["bars"]
    )

    assert len(result["progression"]) == expected_count


def test_progression_preserves_first_chord_information():
    chart = load_autumn_leaves()
    result = extract_chord_progression(chart)

    first = result["progression"][0]

    assert first["section_id"] == "A1"
    assert first["bar_number"] == 1
    assert first["beat"] == 1
    assert first["duration"] == 4
    assert first["symbol"] == "Cm7"
    assert first["root_pitch_class"] == 0
    assert first["quality"] == "minor7"
    assert first["pitch_classes"] == (0, 3, 7, 10)


def test_progression_preserves_multiple_chords_in_one_bar():
    chart = load_autumn_leaves()
    result = extract_chord_progression(chart)

    # Bar 27 contains Gm7 followed by Gb7.
    chords = [
        chord for chord in result["progression"]
        if chord["section_id"] == "C" and chord["bar_number"] == 27
    ]

    assert len(chords) == 2
    assert chords[0]["symbol"] == "Gm7"
    assert chords[1]["symbol"] == "Gb7"
    assert chords[0]["beat"] == 1
    assert chords[1]["beat"] == 3
    assert chords[0]["duration"] == 2
    assert chords[1]["duration"] == 2


def test_progression_does_not_modify_original_chart():
    chart = load_autumn_leaves()
    original_copy = json.loads(json.dumps(chart))

    extract_chord_progression(chart)

    assert chart == original_copy
