
import pytest

from jazz_recogniser.harmony.chord import (
    parse_chord_symbol,
    chord_to_pitch_classes,
)


@pytest.mark.parametrize(
    "symbol, expected",
    [
        ("C", (0, 4, 7)),
        ("Cm", (0, 3, 7)),
        ("C7", (0, 4, 7, 10)),
        ("Cmaj7", (0, 4, 7, 11)),
        ("Am7b5", (9, 0, 3, 7)),
        ("D7b13", (2, 6, 9, 0, 10)),
        ("C7b9", (0, 4, 7, 10, 1)),
        ("C7#9", (0, 4, 7, 10, 3)),
        ("C7#11", (0, 4, 7, 10, 6)),
        ("C7b5", (0, 4, 6, 10)),
        ("C7#5", (0, 4, 8, 10)),
    ],
)
def test_chord_to_pitch_classes(symbol, expected):
    chord = parse_chord_symbol(symbol)

    assert chord_to_pitch_classes(chord) == expected


def test_alteration_does_not_duplicate_pitch_class():
    chord = parse_chord_symbol("C7#9")

    pitch_classes = chord_to_pitch_classes(chord)

    assert len(pitch_classes) == len(set(pitch_classes))


def test_unknown_quality_raises_error():
    chord = parse_chord_symbol("C")

    # Create a deliberately invalid chord object.
    from dataclasses import replace
    invalid_chord = replace(chord, quality="unknown")

    with pytest.raises(KeyError):
        chord_to_pitch_classes(invalid_chord)
