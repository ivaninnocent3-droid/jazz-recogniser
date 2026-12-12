
import pytest

from jazz_recogniser.harmony.chord import parse_chord_symbol
from jazz_recogniser.harmony.roman_numerals import chord_scale_compatibility
from jazz_recogniser.harmony.roman_numerals import (
    build_roman_numeral,
    build_scale_pitch_classes,
    chord_is_diatonic,
    interpret_chord_in_key,
    interpret_chord_in_minor_key,
)


# --------------------------------------------------
# Roman numeral construction
# --------------------------------------------------

@pytest.mark.parametrize(
    "degree, quality, expected",
    [
        (1, "major7", "Imaj7"),
        (2, "minor7", "ii7"),
        (5, "dominant7", "V7"),
        (7, "half_diminished7", "viiø7"),
        (7, "diminished7", "vii°7"),
        (3, "augmented", "III+"),
        (6, "minor_major7", "vimaj7"),
    ],
)
def test_build_roman_numeral(degree, quality, expected):
    assert build_roman_numeral(degree, quality) == expected


@pytest.mark.parametrize(
    "symbol, expected_score",
    [
        ("C7", 1.0),
        ("C7b9", 11 / 11.5),
        ("C7#11", 11 / 11.5),
        ("C7b13", 11 / 11.5),
        ("C7b5", 10 / 11),
    ],
)
def test_chord_scale_compatibility_in_f_major(symbol, expected_score):
    chord = parse_chord_symbol(symbol)
    f_major = build_scale_pitch_classes("F", (0, 2, 4, 5, 7, 9, 11))

    assert chord_scale_compatibility(chord, f_major) == pytest.approx(expected_score)


def test_unknown_chord_quality_returns_none():
    assert build_roman_numeral(1, "unknown") is None


# --------------------------------------------------
# Diatonic chords in major keys
# --------------------------------------------------

@pytest.mark.parametrize(
    "symbol, expected",
    [
        ("Dm7", "ii7"),
        ("G7", "V7"),
        ("Cmaj7", "Imaj7"),
    ],
)
def test_diatonic_chords_in_c_major(symbol, expected):
    chord = parse_chord_symbol(symbol)
    scale = build_scale_pitch_classes("C", (0, 2, 4, 5, 7, 9, 11))

    interpretations = interpret_chord_in_key(
        chord, "C", scale
    )

    assert any(
        interpretation.roman_numeral == expected
        and interpretation.interpretation_type == "diatonic"
        for interpretation in interpretations
    )


def test_non_diatonic_chord_is_not_labelled_diatonic():
    chord = parse_chord_symbol("D7")
    scale = build_scale_pitch_classes("C", (0, 2, 4, 5, 7, 9, 11))

    interpretations = interpret_chord_in_key(chord, "C", scale)

    assert not any(
        interpretation.interpretation_type == "diatonic"
        for interpretation in interpretations
    )


# --------------------------------------------------
# Secondary dominants
# --------------------------------------------------

@pytest.mark.parametrize(
    "symbol, expected",
    [
        ("D7", "V7/V"),
        ("A7", "V7/ii"),
        ("E7", "V7/vi"),
    ],
)
def test_secondary_dominants_in_c_major(symbol, expected):
    chord = parse_chord_symbol(symbol)
    scale = build_scale_pitch_classes("C", (0, 2, 4, 5, 7, 9, 11))

    interpretations = interpret_chord_in_key(
        chord, "C", scale
    )

    assert any(
        interpretation.roman_numeral == expected
        and interpretation.interpretation_type == "secondary_dominant"
        for interpretation in interpretations
    )


def test_dominant_of_tonic_is_not_secondary_dominant():
    chord = parse_chord_symbol("G7")
    scale = build_scale_pitch_classes("C", (0, 2, 4, 5, 7, 9, 11))

    interpretations = interpret_chord_in_key(chord, "C", scale)

    assert not any(
        interpretation.interpretation_type == "secondary_dominant"
        for interpretation in interpretations
    )


# --------------------------------------------------
# Minor-key interpretations
# --------------------------------------------------

def test_d_minor_seventh_in_a_minor():
    chord = parse_chord_symbol("Dm7")

    interpretations = interpret_chord_in_minor_key(chord, "A")

    diatonic_scales = {
        interpretation.scale_name
        for interpretation in interpretations
        if interpretation.interpretation_type == "diatonic"
    }

    assert "natural_minor" in diatonic_scales
    assert "harmonic_minor" in diatonic_scales
    assert "melodic_minor" not in diatonic_scales


def test_e_dominant_seventh_in_a_minor():
    chord = parse_chord_symbol("E7")

    interpretations = interpret_chord_in_minor_key(chord, "A")

    diatonic_scales = {
        interpretation.scale_name
        for interpretation in interpretations
        if interpretation.interpretation_type == "diatonic"
    }

    assert "natural_minor" not in diatonic_scales
    assert "harmonic_minor" in diatonic_scales
    assert "melodic_minor" in diatonic_scales


def test_g_dominant_seventh_has_multiple_minor_interpretations():
    chord = parse_chord_symbol("G7")

    interpretations = interpret_chord_in_minor_key(chord, "A")

    assert any(
        interpretation.roman_numeral == "VII7"
        and interpretation.scale_name == "natural_minor"
        and interpretation.interpretation_type == "diatonic"
        for interpretation in interpretations
    )

    assert any(
        interpretation.roman_numeral == "V7/III"
        and interpretation.interpretation_type == "secondary_dominant"
        for interpretation in interpretations
    )


# --------------------------------------------------
# Chords with no valid interpretation
# --------------------------------------------------

def test_chord_with_no_valid_interpretation_in_c_major():
    chord = parse_chord_symbol("C#7")
    scale = build_scale_pitch_classes("C", (0, 2, 4, 5, 7, 9, 11))

    interpretations = interpret_chord_in_key(chord, "C", scale)

    assert interpretations == ()


def test_chord_with_no_valid_interpretation_in_a_minor():
    chord = parse_chord_symbol("C#7")

    interpretations = interpret_chord_in_minor_key(chord, "A")

    assert interpretations == ()


# --------------------------------------------------
# Altered chord compatibility
# --------------------------------------------------

@pytest.mark.parametrize(
    "symbol",
    [
        "C7b9",
        "C7#11",
        "C7b13",
    ],
)
def test_altered_dominant_is_not_diatonic_in_f_major(symbol):
    chord = parse_chord_symbol(symbol)

    # C7 without alterations is diatonic in F major.
    scale = build_scale_pitch_classes(
        "F",
        (0, 2, 4, 5, 7, 9, 11),
    )

    assert not chord_is_diatonic(chord, scale)


def test_unaltered_dominant_is_diatonic_in_f_major():
    chord = parse_chord_symbol("C7")

    scale = build_scale_pitch_classes(
        "F",
        (0, 2, 4, 5, 7, 9, 11),
    )

    assert chord_is_diatonic(chord, scale)
