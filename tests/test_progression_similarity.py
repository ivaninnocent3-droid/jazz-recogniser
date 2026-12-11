
import pytest

from jazz_recogniser.matching.progression_similarity import (
    progression_similarity,
)


def make_progression(chords):
    return {"progression": chords}


def make_chord(root, pitch_classes):
    return {
        "root_pitch_class": root,
        "pitch_classes": pitch_classes,
    }


def test_identical_progressions_have_similarity_one():
    progression = make_progression([
        make_chord(0, (0, 3, 7, 10)),
        make_chord(5, (5, 9, 0, 3)),
    ])

    assert progression_similarity(progression, progression) == 1.0


def test_transposed_progressions_have_similarity_one():
    original = make_progression([
        make_chord(0, (0, 3, 7, 10)),
        make_chord(5, (5, 9, 0, 3)),
    ])

    transposed = make_progression([
        make_chord(9, (9, 0, 4, 7)),
        make_chord(2, (2, 6, 9, 0)),
    ])

    assert progression_similarity(original, transposed) == 1.0


def test_different_progressions_have_lower_similarity():
    original = make_progression([
        make_chord(0, (0, 3, 7, 10)),
        make_chord(5, (5, 9, 0, 3)),
    ])

    different = make_progression([
        make_chord(0, (0, 4, 7, 11)),
        make_chord(5, (5, 8, 0, 4)),
    ])

    assert progression_similarity(original, different) < 1.0


def test_progression_comparison_is_symmetric():
    a = make_progression([
        make_chord(0, (0, 3, 7, 10)),
    ])

    b = make_progression([
        make_chord(0, (0, 4, 7, 10)),
    ])

    assert progression_similarity(a, b) == progression_similarity(b, a)


def test_different_progression_lengths_raise_error():
    a = make_progression([
        make_chord(0, (0, 3, 7, 10)),
    ])

    b = make_progression([
        make_chord(0, (0, 3, 7, 10)),
        make_chord(5, (5, 9, 0, 3)),
    ])

    with pytest.raises(ValueError):
        progression_similarity(a, b)


def test_empty_progressions_have_similarity_one():
    empty = make_progression([])

    assert progression_similarity(empty, empty) == 1.0
