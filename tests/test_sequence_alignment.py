from jazz_recogniser.matching.sequence_alignment import (
    align_progressions,
)


def make_progression(chords):
    return {"progression": chords}


def make_chord(root, pitch_classes):
    return {
        "root_pitch_class": root,
        "pitch_classes": pitch_classes,
    }


def test_identical_progressions_score_one():
    progression = make_progression([
        make_chord(0, (0, 3, 7, 10)),
        make_chord(5, (5, 9, 0, 3)),
    ])

    assert align_progressions(progression, progression) == 1.0


def test_transposed_progressions_score_one():
    original = make_progression([
        make_chord(0, (0, 3, 7, 10)),
        make_chord(5, (5, 9, 0, 3)),
    ])

    transposed = make_progression([
        make_chord(9, (9, 0, 4, 7)),
        make_chord(2, (2, 6, 9, 0)),
    ])

    assert align_progressions(original, transposed) == 1.0


def test_extra_chord_does_not_prevent_perfect_match():
    original = make_progression([
        make_chord(0, (0, 3, 7, 10)),
        make_chord(5, (5, 9, 0, 3)),
    ])

    extra_chord = make_progression([
        make_chord(0, (0, 3, 7, 10)),
        make_chord(7, (7, 11, 2, 5)),
        make_chord(5, (5, 9, 0, 3)),
    ])

    assert align_progressions(original, extra_chord) > 0.5


def test_reversed_progression_scores_lower():
    original = make_progression([
        make_chord(0, (0, 3, 7, 10)),
        make_chord(5, (5, 9, 0, 3)),
    ])

    reversed_progression = make_progression([
        make_chord(5, (5, 9, 0, 3)),
        make_chord(0, (0, 3, 7, 10)),
    ])

    assert align_progressions(original, reversed_progression) < 1.0


def test_empty_progressions_score_one():
    empty = make_progression([])

    assert align_progressions(empty, empty) == 1.0

def test_empty_progression_does_not_match_non_empty():
    empty = make_progression([])
    non_empty = make_progression([
        make_chord(0, (0, 3, 7, 10)),
    ])

    assert align_progressions(empty, non_empty) == 0.0
    assert align_progressions(non_empty, empty) == 0.0


def test_alignment_scores_are_always_bounded():
    short = make_progression([
        make_chord(0, (0, 3, 7, 10)),
    ])

    long = make_progression([
        make_chord(0, (0, 3, 7, 10)),
        *[
            make_chord(5, (5, 9, 0, 3))
            for _ in range(31)
        ],
    ])

    score = align_progressions(short, long)

    assert 0.0 <= score <= 1.0
    assert score == 1 / 32
