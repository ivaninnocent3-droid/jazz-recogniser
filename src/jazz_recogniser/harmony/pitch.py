
import re


NATURAL_PITCH_CLASSES = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}

SHARP_NOTES = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B"
]


def note_to_pitch_class(note: str) -> int:
    """Convert a note name into its pitch class (0–11).

    Supports natural notes, sharps, flats and Unicode accidentals.
    """
    if not isinstance(note, str):
        raise ValueError("Note must be a string")

    note = note.strip().replace("♯", "#").replace("♭", "b")

    match = re.fullmatch(r"([A-Ga-g])([#b]?)", note)

    if not match:
        raise ValueError(f"Invalid note name: {note}")

    letter = match.group(1).upper()
    accidental = match.group(2)

    pitch_class = NATURAL_PITCH_CLASSES[letter]

    if accidental == "#":
        pitch_class += 1
    elif accidental == "b":
        pitch_class -= 1

    return pitch_class % 12


def pitch_class_to_note(pitch_class: int) -> str:
    """Convert a pitch class into its canonical sharp-based note name."""
    if not isinstance(pitch_class, int) or isinstance(pitch_class, bool):
        raise ValueError("Pitch class must be an integer")

    return SHARP_NOTES[pitch_class % 12]
