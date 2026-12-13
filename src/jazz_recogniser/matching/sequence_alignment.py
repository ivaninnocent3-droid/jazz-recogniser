
from jazz_recogniser.harmony.similarity import chord_similarity


def align_progressions(
    progression_a: dict,
    progression_b: dict,
) -> float:
    """
    Compare progressions using weighted longest-common-subsequence
    alignment.

    Chord similarity is transposition-independent.
    Unmatched chords contribute zero, and the result is normalised
    by the longer progression.
    """

    chords_a = progression_a["progression"]
    chords_b = progression_b["progression"]

    rows = len(chords_a)
    columns = len(chords_b)

    if rows == 0 or columns == 0:
        return 1.0 if rows == columns else 0.0

    previous = [0.0] * (columns + 1)

    for i in range(1, rows + 1):
        current = [0.0]

        for j in range(1, columns + 1):
            match = (
                previous[j - 1]
                + chord_similarity(
                    chords_a[i - 1],
                    chords_b[j - 1],
                )
            )

            skip_a = previous[j]
            skip_b = current[j - 1]

            current.append(max(match, skip_a, skip_b))

        previous = current

    return previous[-1] / max(rows, columns)
