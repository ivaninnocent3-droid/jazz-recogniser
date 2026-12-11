
import pytest

from jazz_recogniser.harmony.pitch import (
    note_to_pitch_class,
    pitch_class_to_note,
)


@pytest.mark.parametrize(
    "note, expected",
    [
        ("C", 0),
        ("D", 2),
        ("E", 4),
        ("F", 5),
        ("G", 7),
        ("A", 9),
        ("B", 11),
        ("C#", 1),
        ("Db", 1),
        ("D#", 3),
        ("Eb", 3),
        ("F#", 6),
        ("Gb", 6),
        ("G#", 8),
        ("Ab", 8),
        ("A#", 10),
        ("Bb", 10),
        ("B#", 0),
        ("Cb", 11),
        ("E#", 5),
        ("Fb", 4),
        ("D♭", 1),
        ("F♯", 6),
    ],
)
def test_note_to_pitch_class(note, expected):
    assert note_to_pitch_class(note) == expected


@pytest.mark.parametrize(
    "pitch_class, expected",
    [
        (0, "C"),
        (1, "C#"),
        (2, "D"),
        (3, "D#"),
        (4, "E"),
        (5, "F"),
        (6, "F#"),
        (7, "G"),
        (8, "G#"),
        (9, "A"),
        (10, "A#"),
        (11, "B"),
    ],
)
def test_pitch_class_to_note(pitch_class, expected):
    assert pitch_class_to_note(pitch_class) == expected


@pytest.mark.parametrize("note", ["H", "C##", "Dbb", "", "C4"])
def test_invalid_note_names(note):
    with pytest.raises(ValueError):
        note_to_pitch_class(note)


def test_pitch_class_wraps_around():
    assert pitch_class_to_note(12) == "C"
    assert pitch_class_to_note(-1) == "B"
