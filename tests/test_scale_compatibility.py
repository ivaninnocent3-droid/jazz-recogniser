
import pytest

from jazz_recogniser.harmony.chord import parse_chord_symbol
from jazz_recogniser.harmony.roman_numerals import (
    MAJOR_SCALE_INTERVALS,
    MINOR_SCALE_INTERVALS,
    build_scale_pitch_classes,
    chord_scale_compatibility,
    get_chord_tone_weights,
)


# --------------------------------------------------
# Different chord qualities
# --------------------------------------------------

@pytest.mark.parametrize(
    "symbol, expected_score",
    [
        ("C", 1.0),
        ("Cm", 5 / 8),
        ("Cdim", 4 / 8),
        ("Caug", 7 / 8),
        ("Cm7", 8 / 11),
        ("Cmaj7", 8 / 11),
        ("C7", 1.0),
    ]
)
def test_chord_qualities_in_f_major(symbol, expected_score):
    chord = parse_chord_symbol(symbol)
    f_major = build_scale_pitch_classes("F", MAJOR_SCALE_INTERVALS)

    score = chord_scale_compatibility(chord, f_major)

    assert score == pytest.approx(expected_score)


# --------------------------------------------------
# Different minor scales
# --------------------------------------------------

@pytest.mark.parametrize(
    "scale_name, expected_score",
    [
        ("natural_minor", 8 / 11),
        ("harmonic_minor", 1.0),
        ("melodic_minor", 1.0),
    ],
)
def test_e7_compatibility_across_a_minor_scales(
    scale_name,
    expected_score,
):
    chord = parse_chord_symbol("E7")

    a_minor = build_scale_pitch_classes(
        "A",
        MINOR_SCALE_INTERVALS[scale_name],
    )

    score = chord_scale_compatibility(chord, a_minor)

    assert score == pytest.approx(expected_score)


# --------------------------------------------------
# Suspended chords
# --------------------------------------------------

@pytest.mark.parametrize(
    "symbol, expected_score",
    [
        ("Csus2", 1.0),
        ("Csus4", 5 / 8),
    ],
)
def test_suspended_chords_in_g_major(symbol, expected_score):
    chord = parse_chord_symbol(symbol)
    g_major = build_scale_pitch_classes("G", MAJOR_SCALE_INTERVALS)

    score = chord_scale_compatibility(chord, g_major)

    assert score == pytest.approx(expected_score)

# --------------------------------------------------
# Sixth chords
# --------------------------------------------------

@pytest.mark.parametrize(
    "symbol, expected_score",
    [
        ("C6", 1.0),
        ("Cm6", 7 / 10),
    ],
)
def test_sixth_chords_in_f_major(symbol, expected_score):
    chord = parse_chord_symbol(symbol)
    f_major = build_scale_pitch_classes("F", MAJOR_SCALE_INTERVALS)

    score = chord_scale_compatibility(chord, f_major)

    assert score == pytest.approx(expected_score)

# --------------------------------------------------
# Enharmonic equivalence
# --------------------------------------------------

def test_enharmonic_roots_have_equal_scale_compatibility():
    c_sharp_chord = parse_chord_symbol("C#7")
    d_flat_chord = parse_chord_symbol("Db7")

    c_major = build_scale_pitch_classes("C", MAJOR_SCALE_INTERVALS)

    c_sharp_score = chord_scale_compatibility(c_sharp_chord, c_major)
    d_flat_score = chord_scale_compatibility(d_flat_chord, c_major)

    assert c_sharp_score == pytest.approx(d_flat_score)


def test_enharmonic_root_spelling_is_preserved():
    c_sharp_chord = parse_chord_symbol("C#7")
    d_flat_chord = parse_chord_symbol("Db7")

    assert c_sharp_chord.root == "C#"
    assert d_flat_chord.root == "Db"

# --------------------------------------------------
# Chord tone weights
# --------------------------------------------------

@pytest.mark.parametrize(
    "symbol, expected_weights",
    [
        ("C", [4, 3, 1]),
        ("Cm", [4, 3, 1]),
        ("Cdim", [4, 3, 1]),
        ("Caug", [4, 3, 1]),
        ("Cmaj7", [4, 3, 1, 3]),
        ("Cm7", [4, 3, 1, 3]),
        ("C7", [4, 3, 1, 3]),
        ("C6", [4, 3, 1, 2]),
        ("Cm6", [4, 3, 1, 2]),
        ("Csus2", [4, 3, 1]),
        ("Csus4", [4, 3, 1]),
        ("C7b5", [4, 3, 1, 3]),
        ("C7#5", [4, 3, 1, 3]),
        ("C7b9", [4, 3, 1, 3, 0.5]),
        ("C7#9", [4, 3, 1, 3, 0.5]),
        ("C7#11", [4, 3, 1, 3, 0.5]),
        ("C7b13", [4, 3, 1, 3, 0.5]),
        ("C7b9#11", [4, 3, 1, 3, 0.5, 0.5]),
    ],
)
def test_chord_tone_weights(symbol, expected_weights):
    chord = parse_chord_symbol(symbol)

    assert get_chord_tone_weights(chord) == expected_weights