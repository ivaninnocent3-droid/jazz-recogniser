from jazz_recogniser.harmony.similarity import chord_similarity


def align_progressions(
    progression_a: dict,
    progression_b: dict,
    gap_penalty: float = 0.4,
) -> float:
    """Compare progressions using dynamic sequence alignment."""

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

            scores[i][j] = max(
                match_score,
                skip_a,
                skip_b,
            )

    maximum_score = min(rows - 1, columns - 1)

    if maximum_score == 0:
        if not chords_a and not chords_b:
            return 1.0
        return 0.0

    return scores[-1][-1] / maximum_score