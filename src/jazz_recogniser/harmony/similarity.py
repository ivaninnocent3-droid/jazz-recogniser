
def normalise_chord(chord: dict) -> frozenset[int]:
    """Represent a chord as intervals relative to its root.

    This makes the representation independent of transposition.
    """
    root = chord["root_pitch_class"]

    return frozenset(
        (pitch_class - root) % 12
        for pitch_class in chord["pitch_classes"]
    )


def chord_similarity(chord_a: dict, chord_b: dict) -> float:
    """Calculate transposition-independent chord similarity."""
    intervals_a = normalise_chord(chord_a)
    intervals_b = normalise_chord(chord_b)

    intersection = intervals_a & intervals_b
    union = intervals_a | intervals_b

    if not union:
        return 1.0

    return len(intersection) / len(union)
