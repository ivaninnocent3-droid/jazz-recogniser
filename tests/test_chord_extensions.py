
import pytest

from jazz_recogniser.harmony.chord import (
    chord_to_pitch_classes,
    parse_chord_symbol,
)

from jazz_recogniser.harmony.roman_numerals import (
    build_scale_pitch_classes,
    chord_scale_compatibility,
)


@pytest.mark.parametrize(
    ("symbol", "quality"),
    [
        ("Bdim7", "diminished7"),
        ("Dm11", "minor7"),
        ("A13", "dominant7"),
        ("C7alt", "dominant7"),
        ("Bb7sus4", "dominant7sus4"),
        ("Dbmmaj7", "minor_major7"),
        ("Bm7/A", "minor7"),
    ],
)
def test_extended_chord_symbols_parse(symbol, quality):

    assert parse_chord_symbol(symbol).quality == quality


def test_diminished_seventh_pitch_classes():

    chord = parse_chord_symbol("Bdim7")

    assert chord_to_pitch_classes(chord) == (
        11, 2, 5, 8
    )


def test_minor_eleventh_contains_ninth_and_eleventh():

    chord = parse_chord_symbol("Dm11")

    pitch_classes = chord_to_pitch_classes(chord)

    assert 4 in pitch_classes
    assert 0 in pitch_classes
    assert 5 in pitch_classes


def test_dominant_thirteenth_contains_ninth_and_thirteenth():

    chord = parse_chord_symbol("A13")

    pitch_classes = chord_to_pitch_classes(chord)

    assert 11 in pitch_classes
    assert 7 in pitch_classes


def test_slash_bass_is_included_in_pitch_classes():

    chord = parse_chord_symbol("Bm7/A")

    assert 9 in chord_to_pitch_classes(chord)


def test_altered_dominant_flag_is_preserved():

    chord = parse_chord_symbol("C7alt")

    assert chord.is_altered is True


def test_extended_chord_scale_compatibility():

    chord = parse_chord_symbol("A13")

    c_major = build_scale_pitch_classes(
        "C",
        (0, 2, 4, 5, 7, 9, 11),
    )

    score = chord_scale_compatibility(chord, c_major)

    assert 0.0 <= score <= 1.0
