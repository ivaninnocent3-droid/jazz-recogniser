
import pytest

from jazz_recogniser.harmony.similarity import (
    normalise_chord,
    chord_similarity,
)


def make_chord(root, pitch_classes):
    return {
        "root_pitch_class": root,
        "pitch_classes": pitch_classes,
    }


def test_normalise_chord():
    cm7 = make_chord(0, (0, 3, 7, 10))

    assert normalise_chord(cm7) == frozenset({0, 3, 7, 10})


def test_transposed_chords_have_identical_normalisation():
    cm7 = make_chord(0, (0, 3, 7, 10))
    am7 = make_chord(9, (9, 0, 4, 7))

    assert normalise_chord(cm7) == normalise_chord(am7)


def test_identical_chords_have_similarity_one():
    cm7 = make_chord(0, (0, 3, 7, 10))

    assert chord_similarity(cm7, cm7) == 1.0


def test_transposed_chords_have_similarity_one():
    cm7 = make_chord(0, (0, 3, 7, 10))
    am7 = make_chord(9, (9, 0, 4, 7))

    assert chord_similarity(cm7, am7) == 1.0


def test_different_chord_qualities_have_lower_similarity():
    cm7 = make_chord(0, (0, 3, 7, 10))
    c7 = make_chord(0, (0, 4, 7, 10))

    assert chord_similarity(cm7, c7) == pytest.approx(0.6)


def test_similarity_is_symmetric():
    cm7 = make_chord(0, (0, 3, 7, 10))
    c7 = make_chord(0, (0, 4, 7, 10))

    assert chord_similarity(cm7, c7) == chord_similarity(c7, cm7)
