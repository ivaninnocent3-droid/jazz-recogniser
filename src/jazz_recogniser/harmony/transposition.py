
from jazz_recogniser.harmony.pitch import pitch_class_to_note


def transpose_chord_event(chord_event: dict, semitones: int) -> dict:
    """Return a transposed copy of a chord event."""
    if not isinstance(semitones, int) or isinstance(semitones, bool):
        raise ValueError("Semitones must be an integer")

    shift = semitones % 12

    transposed = chord_event.copy()

    # Preserve the original chord symbol.
    original_symbol = chord_event["symbol"]
    original_root = chord_event["root"]
    suffix = original_symbol[len(original_root):]

    transposed["original_symbol"] = original_symbol

    # Transpose the root.
    new_root_pitch_class = (
        chord_event["root_pitch_class"] + shift
    ) % 12

    new_root = pitch_class_to_note(new_root_pitch_class)

    transposed["root_pitch_class"] = new_root_pitch_class
    transposed["root"] = new_root

    # Update the chord symbol while preserving its suffix.
    transposed["symbol"] = new_root + suffix

    # Transpose every note in the chord.
    transposed["pitch_classes"] = tuple(
        (pitch_class + shift) % 12
        for pitch_class in chord_event["pitch_classes"]
    )

    return transposed


def transpose_progression(progression: dict, semitones: int) -> dict:
    """Return a transposed copy of an entire chord progression."""
    if not isinstance(semitones, int) or isinstance(semitones, bool):
        raise ValueError("Semitones must be an integer")

    transposed_chords = [
        transpose_chord_event(chord, semitones)
        for chord in progression["progression"]
    ]

    return {
        "chart_id": progression["chart_id"],
        "progression": transposed_chords,
    }
