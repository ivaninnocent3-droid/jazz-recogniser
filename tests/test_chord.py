
import pytest

from jazz_recogniser.harmony.chord import parse_chord_symbol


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