
from jazz_recogniser.harmony.similarity import chord_similarity


def progression_similarity(
    progression_a: dict,
    progression_b: dict,
) -> float:
    """Compare two equally sized progressions in order."""

    chords_a = progression_a["progression"]
    chords_b = progression_b["progression"]

    if len(chords_a) != len(chords_b):
        raise ValueError(
            "Progressions must have the same number of chords"
        )

    if not chords_a:
        return 1.0

    similarities = [
        chord_similarity(chord_a, chord_b)
        for chord_a, chord_b in zip(chords_a, chords_b)
    ]

    return sum(similarities) / len(similarities)
