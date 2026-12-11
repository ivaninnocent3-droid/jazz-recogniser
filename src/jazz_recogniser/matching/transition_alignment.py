
from jazz_recogniser.harmony.similarity import chord_similarity
from jazz_recogniser.harmony.transition_similarity import transition_similarity



def build_transition_alignment_matrices(
    progression_a: dict,
    progression_b: dict,
    gap_penalty: float = 0.4,
) -> dict:
    """Build dynamic programming matrices for transition alignment."""

    chords_a = progression_a["progression"]
    chords_b = progression_b["progression"]

    rows = len(chords_a) + 1
    columns = len(chords_b) + 1

    negative_infinity = float("-inf")

    match_scores = [
        [negative_infinity for _ in range(columns)]
        for _ in range(rows)
    ]

    skip_a_scores = [
        [negative_infinity for _ in range(columns)]
        for _ in range(rows)
    ]

    skip_b_scores = [
        [negative_infinity for _ in range(columns)]
        for _ in range(rows)
    ]

    # Starting point.
    match_scores[0][0] = 0.0

    # Initialise leading gaps.
    for i in range(1, rows):
        skip_a_scores[i][0] = -i * gap_penalty

    for j in range(1, columns):
        skip_b_scores[0][j] = -j * gap_penalty

    for i in range(1, rows):
        for j in range(1, columns):

            # Compare the current pair of chords.
            chord_score = chord_similarity(
                chords_a[i - 1],
                chords_b[j - 1],
            )

            # Calculate the best way to match these chords.
            possible_matches = [
                skip_a_scores[i - 1][j - 1] + chord_score,
                skip_b_scores[i - 1][j - 1] + chord_score,
            ]

            if i == 1 and j == 1:
                possible_matches.append(
                    match_scores[0][0] + chord_score
                )

            elif i > 1 and j > 1:
                transition_score = transition_similarity(
                    (chords_a[i - 2], chords_a[i - 1]),
                    (chords_b[j - 2], chords_b[j - 1]),
                )

                possible_matches.append(
                    match_scores[i - 1][j - 1]
                    + transition_score
                )

            match_scores[i][j] = max(possible_matches)

            # Skip a chord from progression A.
            skip_a_scores[i][j] = max(
                match_scores[i - 1][j],
                skip_a_scores[i - 1][j],
                skip_b_scores[i - 1][j],
            ) - gap_penalty

            # Skip a chord from progression B.
            skip_b_scores[i][j] = max(
                match_scores[i][j - 1],
                skip_a_scores[i][j - 1],
                skip_b_scores[i][j - 1],
            ) - gap_penalty

    return {
        "match": match_scores,
        "skip_a": skip_a_scores,
        "skip_b": skip_b_scores,
    }

def trace_transition_alignment(progression_a, progression_b, matrices):
    chords_a = progression_a["progression"]
    chords_b = progression_b["progression"]

    match_scores = matrices["match"]
    skip_a_scores = matrices["skip_a"]
    skip_b_scores = matrices["skip_b"]

    i = len(chords_a)
    j = len(chords_b)

    # Choose the best ending state.
    final_scores = {
        "match": match_scores[i][j],
        "skip_a": skip_a_scores[i][j],
        "skip_b": skip_b_scores[i][j],
    }
    state = max(final_scores, key=final_scores.get)

    alignment = []

    while i > 0 or j > 0:

        if state == "match":
            chord_a = chords_a[i - 1]
            chord_b = chords_b[j - 1]

            # Determine how this match was reached.
            candidates = []

            if i > 1 and j > 1:
                transition_score = transition_similarity(
                    (chords_a[i - 2], chord_a),
                    (chords_b[j - 2], chord_b),
                )
                candidates.append((
                    match_scores[i - 1][j - 1] + transition_score,
                    "match",
                    transition_score,
                ))

            chord_score = chord_similarity(chord_a, chord_b)

            candidates.append((
                skip_a_scores[i - 1][j - 1] + chord_score,
                "skip_a",
                chord_score,
            ))
            candidates.append((
                skip_b_scores[i - 1][j - 1] + chord_score,
                "skip_b",
                chord_score,
            ))

            if i == 1 and j == 1:
                candidates.append((0.0 + chord_score, "start", chord_score))

            # Prefer continuing a match when scores are tied.
            best = max(candidates, key=lambda candidate: candidate[0])

            alignment.append({
                "type": "match",
                "chord_a": chord_a,
                "chord_b": chord_b,
                "similarity": best[2],
            })

            state = best[1]
            i -= 1
            j -= 1

        elif state == "skip_a":
            alignment.append({
                "type": "skip_a",
                "chord_a": chords_a[i - 1],
            })

            previous_scores = {
                "match": match_scores[i - 1][j],
                "skip_a": skip_a_scores[i - 1][j],
                "skip_b": skip_b_scores[i - 1][j],
            }
            state = max(previous_scores, key=previous_scores.get)
            i -= 1

        elif state == "skip_b":
            alignment.append({
                "type": "skip_b",
                "chord_b": chords_b[j - 1],
            })

            previous_scores = {
                "match": match_scores[i][j - 1],
                "skip_a": skip_a_scores[i][j - 1],
                "skip_b": skip_b_scores[i][j - 1],
            }
            state = max(previous_scores, key=previous_scores.get)
            j -= 1

    alignment.reverse()

    return {
        "score": final_scores[max(final_scores, key=final_scores.get)],
        "alignment": alignment,
    }


def normalise_transition_alignment_score(
    raw_score: float,
    progression_a: dict,
    progression_b: dict,
) -> float:
    length_a = len(progression_a["progression"])
    length_b = len(progression_b["progression"])

    longest_length = max(length_a, length_b)

    if longest_length == 0:
        return 1.0

    return max(0.0, min(1.0, raw_score / longest_length))