
from jazz_recogniser.harmony.chord import (
    parse_chord_symbol,
    chord_to_pitch_classes,
)
from jazz_recogniser.matching.transition_alignment import (
    build_transition_alignment_matrices,
    normalise_transition_alignment_score,
    trace_transition_alignment,
)


def make_chord(symbol):
    chord = parse_chord_symbol(symbol)

    return {
        "root_pitch_class": chord.root_pitch_class,
        "pitch_classes": chord_to_pitch_classes(chord),
    }


def make_progression(symbols):
    return {
        "progression": [
            make_chord(symbol)
            for symbol in symbols
        ]
    }


def test_identical_transposed_progressions_match():
    progression_a = make_progression(["Cm7", "F7"])
    progression_b = make_progression(["Dm7", "G7"])

    matrices = build_transition_alignment_matrices(
        progression_a,
        progression_b,
    )

    assert matrices["match"][2][2] == 2.0


def test_matrix_dimensions():
    progression_a = make_progression(["Cm7", "F7", "Bbmaj7"])
    progression_b = make_progression(["Dm7", "G7"])

    matrices = build_transition_alignment_matrices(
        progression_a,
        progression_b,
    )

    assert len(matrices["match"]) == 4
    assert len(matrices["match"][0]) == 3


def test_leading_gaps_are_initialised():
    progression_a = make_progression(["Cm7", "F7"])
    progression_b = make_progression(["Dm7"])

    matrices = build_transition_alignment_matrices(
        progression_a,
        progression_b,
        gap_penalty=0.4,
    )

    assert matrices["skip_a"][1][0] == -0.4
    assert matrices["skip_a"][2][0] == -0.8
    assert matrices["skip_b"][0][1] == -0.4


def test_empty_progressions_produce_valid_matrices():
    empty = make_progression([])

    matrices = build_transition_alignment_matrices(
        empty,
        empty,
    )

    assert matrices["match"] == [[0.0]]
    assert matrices["skip_a"] == [[float("-inf")]]
    assert matrices["skip_b"] == [[float("-inf")]]


def test_inserted_chord_does_not_break_earlier_matching():
    progression_a = make_progression([
        "Cm7",
        "F7",
        "Bbmaj7",
    ])

    progression_b = make_progression([
        "Dm7",
        "G7",
        "Cmaj7",
        "Fmaj7",
    ])

    matrices = build_transition_alignment_matrices(
        progression_a,
        progression_b,
    )

    assert matrices["match"][3][3] == 3.0

def test_trace_perfect_alignment():
    progression = make_progression(["Cm7", "F7", "Bbmaj7"])

    matrices = build_transition_alignment_matrices(
        progression, progression,
    )
    result = trace_transition_alignment(
        progression, progression, matrices,
    )

    assert result["score"] == 3.0
    assert len(result["alignment"]) == 3
    assert all(
        item["type"] == "match"
        for item in result["alignment"]
    )

def test_trace_transposed_alignment():
    progression_a = make_progression(["Cm7", "F7", "Bbmaj7"])
    progression_b = make_progression(["Dm7", "G7", "Cmaj7"])

    matrices = build_transition_alignment_matrices(
        progression_a, progression_b,
    )
    result = trace_transition_alignment(
        progression_a, progression_b, matrices,
    )

    assert result["score"] == 3.0
    assert all(
        item["type"] == "match"
        for item in result["alignment"]
    )

def test_trace_unequal_lengths():
    progression_a = make_progression(["Cm7", "F7", "Bbmaj7"])
    progression_b = make_progression(["Cm7", "F7"])

    matrices = build_transition_alignment_matrices(
        progression_a, progression_b,
    )
    result = trace_transition_alignment(
        progression_a, progression_b, matrices,
    )

    assert len(result["alignment"]) == 3
    assert sum(
        item["type"] == "match"
        for item in result["alignment"]
    ) == 2
    assert sum(
        item["type"] == "skip_a"
        for item in result["alignment"]
    ) == 1

def test_trace_empty_progressions():
    progression_a = make_progression([])
    progression_b = make_progression([])

    matrices = build_transition_alignment_matrices(
        progression_a, progression_b,
    )
    result = trace_transition_alignment(
        progression_a, progression_b, matrices,
    )

    assert result["score"] == 0.0
    assert result["alignment"] == []

import pytest


def test_trace_score_matches_reconstructed_alignment():
    progression_a = make_progression(["Cm7", "F7", "Bbmaj7"])
    progression_b = make_progression(["Dm7", "G7", "Cmaj7", "Fmaj7"])

    matrices = build_transition_alignment_matrices(
        progression_a, progression_b,
    )
    result = trace_transition_alignment(
        progression_a, progression_b, matrices,
    )

    reconstructed_score = sum(
        item["similarity"]
        for item in result["alignment"]
        if item["type"] == "match"
    ) - 0.4 * sum(
        item["type"] in ("skip_a", "skip_b")
        for item in result["alignment"]
    )

    assert result["score"] == pytest.approx(reconstructed_score)

def test_trace_alignment_with_gap_in_middle():
    progression_a = make_progression([
        "Cm7",
        "F7",
        "Bbmaj7",
        "Ebmaj7",
    ])

    progression_b = make_progression([
        "Dm7",
        "G7",
        "Ab7",       # Extra chord
        "Cmaj7",
        "Fmaj7",
    ])

    matrices = build_transition_alignment_matrices(
        progression_a, progression_b,
    )

    result = trace_transition_alignment(
        progression_a, progression_b, matrices,
    )

    alignment = result["alignment"]

    assert sum(
        item["type"] == "match"
        for item in alignment
    ) == 4

    assert sum(
        item["type"] == "skip_b"
        for item in alignment
    ) == 1

    assert [item["type"] for item in alignment] == [
        "match",
        "match",
        "skip_b",
        "match",
        "match",
    ]

def test_normalised_score_for_perfect_alignment():
    progression = make_progression(["Cm7", "F7", "Bbmaj7"])

    score = normalise_transition_alignment_score(
        3.0, progression, progression,
    )

    assert score == 1.0


def test_normalised_score_penalises_extra_chords():
    progression_a = make_progression(["Cm7", "F7"])
    progression_b = make_progression(["Dm7", "G7", "Ab7"])

    score = normalise_transition_alignment_score(
        1.6, progression_a, progression_b,
    )

    assert abs(score - (1.6 / 3)) < 1e-9


def test_normalised_score_never_goes_below_zero():
    progression_a = make_progression(["Cm7"])
    progression_b = make_progression(["F#maj7"])

    score = normalise_transition_alignment_score(
        -0.4, progression_a, progression_b,
    )

    assert score == 0.0