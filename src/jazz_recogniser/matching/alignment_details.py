
import math

from jazz_recogniser.harmony.similarity import chord_similarity


def align_progressions_with_details(
    progression_a: dict,
    progression_b: dict,
    gap_penalty: float = 0.4,
) -> dict:
    """Align two progressions and return the score and alignment details."""

    chords_a = progression_a["progression"]
    chords_b = progression_b["progression"]

    rows = len(chords_a) + 1
    columns = len(chords_b) + 1

    scores = [
        [0.0 for _ in range(columns)]
        for _ in range(rows)
    ]

    for i in range(1, rows):
        scores[i][0] = scores[i - 1][0] - gap_penalty

    for j in range(1, columns):
        scores[0][j] = scores[0][j - 1] - gap_penalty

    for i in range(1, rows):
        for j in range(1, columns):
            match_score = (
                scores[i - 1][j - 1]
                + chord_similarity(chords_a[i - 1], chords_b[j - 1])
            )

            skip_a = scores[i - 1][j] - gap_penalty
            skip_b = scores[i][j - 1] - gap_penalty

            scores[i][j] = max(match_score, skip_a, skip_b)

    maximum_score = min(len(chords_a), len(chords_b))

    if maximum_score == 0:
        similarity = 1.0 if not chords_a and not chords_b else 0.0
    else:
        similarity = scores[-1][-1] / maximum_score

    # Trace backwards through the matrix.
    alignment = []
    i = len(chords_a)
    j = len(chords_b)

    while i > 0 or j > 0:

        if i > 0 and j > 0:
            match_score = (
                scores[i - 1][j - 1]
                + chord_similarity(chords_a[i - 1], chords_b[j - 1])
            )

            if math.isclose(scores[i][j], match_score):
                alignment.append({
                    "type": "match",
                    "chord_a": chords_a[i - 1],
                    "chord_b": chords_b[j - 1],
                    "similarity": chord_similarity(
                        chords_a[i - 1],
                        chords_b[j - 1],
                    ),
                })
                i -= 1
                j -= 1
                continue

        if i > 0:
            skip_a = scores[i - 1][j] - gap_penalty

            if math.isclose(scores[i][j], skip_a):
                alignment.append({
                    "type": "skip_a",
                    "chord_a": chords_a[i - 1],
                })
                i -= 1
                continue

        if j > 0:
            alignment.append({
                "type": "skip_b",
                "chord_b": chords_b[j - 1],
            })
            j -= 1

    alignment.reverse()

    return {
        "similarity": similarity,
        "alignment": alignment,
    }
