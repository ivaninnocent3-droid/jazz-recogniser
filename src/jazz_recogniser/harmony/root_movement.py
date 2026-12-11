
def extract_root_movements(progression: dict) -> list[int]:
    """Extract intervals between consecutive chord roots.

    The intervals are measured in semitones modulo 12,
    making the representation transposition-independent.
    """

    chords = progression["progression"]

    movements = []

    for current, following in zip(chords, chords[1:]):
        interval = (
            following["root_pitch_class"]
            - current["root_pitch_class"]
        ) % 12

        movements.append(interval)

    return movements
