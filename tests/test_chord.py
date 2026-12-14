
import pytest

from jazz_recogniser.harmony.chord import (
    parse_chord_symbol,
    chord_to_pitch_classes,
)


@pytest.mark.parametrize(
    "symbol, root, pitch_class, quality, alterations",
    [
        ("Cm7", "C", 0, "minor7", ()),
        ("F7", "F", 5, "dominant7", ()),
        ("Bbmaj7", "Bb", 10, "major7", ()),
        ("Ebmaj7", "Eb", 3, "major7", ()),
        ("Am7b5", "A", 9, "half_diminished7", ()),
        ("D7b13", "D", 2, "dominant7", ("b13",)),
        ("Gm6", "G", 7, "minor6", ()),
        ("Gm7", "G", 7, "minor7", ()),
        ("Gb7", "Gb", 6, "dominant7", ()),
        ("Fm7", "F", 5, "minor7", ()),
        ("E7", "E", 4, "dominant7", ()),
    ],
)
def test_parse_chord_symbol(
    symbol, root, pitch_class, quality, alterations
):
    chord = parse_chord_symbol(symbol)

    assert chord.root == root
    assert chord.root_pitch_class == pitch_class
    assert chord.quality == quality
    assert chord.alterations == alterations


def test_parse_multiple_alterations():
    chord = parse_chord_symbol("C7#11b9")

    assert chord.quality == "dominant7"
    assert chord.alterations == ("#11", "b9")


@pytest.mark.parametrize(
    "symbol",
    [
        "",
        "H7",
        "C7xyz",
        "C7#7",
        "C##7",
    ],
)
def test_invalid_chord_symbols(symbol):
    with pytest.raises(ValueError):
        parse_chord_symbol(symbol)


def test_non_string_chord_symbol():
    with pytest.raises(ValueError):
        parse_chord_symbol(123)

def test_dominant_thirteenth_chord():
    chord = parse_chord_symbol("C13")

    assert chord.root == "C"
    assert chord.quality == "dominant7"
    assert 13 in chord.extensions



@pytest.mark.parametrize(
    "symbol, quality, alterations, extensions",
    [
        ("C7sus49", "dominant7sus4", (), (9,)),
        ("C7sus413", "dominant7sus4", (), (9, 13)),
        ("C7sus4b9", "dominant7sus4", ("b9",), ()),
        ("C7sus4b13", "dominant7sus4", ("b13",), ()),
        ("Cmb6", "minor", ("b6",), ()),
        ("Cm7b6", "minor7", ("b6",), ()),
    ],
)
def test_parse_suspended_and_flat_sixth_chords(
    symbol, quality, alterations, extensions
):
    chord = parse_chord_symbol(symbol)

    assert chord.quality == quality
    assert chord.alterations == alterations
    assert chord.extensions == extensions


def test_parse_dominant_sus_add3():

    chord = parse_chord_symbol("F#7sus4add3")

    assert chord.quality == "dominant7sus4add3"

    intervals = chord_to_pitch_classes(chord)

    assert intervals == (6, 10, 11, 1, 4)


def test_parse_minor_major_ninth():

    chord = parse_chord_symbol("Fmmaj9")

    assert chord.quality == "minor_major7"
    assert chord.extensions == (9,)

    intervals = chord_to_pitch_classes(chord)

    assert intervals == (5, 8, 0, 4, 7)


def test_parse_minor_major_seventh_still_works():

    chord = parse_chord_symbol("Dbmmaj7")

    assert chord.quality == "minor_major7"
    assert chord.extensions == ()


def test_parse_flat_sixth():

    chord = parse_chord_symbol("Cm7b6")

    assert chord.alterations == ("b6",)

def test_parse_major_add9_slash_chord():
    chord = parse_chord_symbol("Fadd9/A")

    assert chord.root == "F"
    assert chord.root_pitch_class == 5
    assert chord.quality == "major_add9"
    assert chord.extensions == ()
    assert chord.bass == "A"


def test_major_add9_pitch_classes():
    chord = parse_chord_symbol("Fadd9/A")

    assert chord_to_pitch_classes(chord) == (5, 9, 0, 7)