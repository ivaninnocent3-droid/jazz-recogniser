
from jazz_recogniser.harmony.chord import (
    parse_chord_symbol,
    chord_to_pitch_classes,
)
from jazz_recogniser.matching.alignment_details import (
    align_progressions_with_details,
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


def test_identical_progressions_align_perfectly():
    progression = make_progression(["Cm7", "F7", "Bbmaj7"])

    result = align_progressions_with_details(
        progression,
        progression,
    )

    assert result["similarity"] == 1.0
    assert len(result["alignment"]) == 3
    assert all(
        item["type"] == "match"
        for item in result["alignment"]
    )


def test_transposed_progressions_align_perfectly():
    progression_a = make_progression(["Cm7", "F7", "Bbmaj7"])
    progression_b = make_progression([
        "Dm7",
        "G7",
        "Cmaj7",
    ])

    result = align_progressions_with_details(
        progression_a,
        progression_b,
    )

    assert result["similarity"] == 1.0
    assert all(
        item["type"] == "match"
        for item in result["alignment"]
    )


def test_inserted_chord_is_identified_as_skip_b():
    progression_a = make_progression([
        "Cm7",
        "F7",
        "Bbmaj7",
    ])

    progression_b = make_progression([
        "Dm7",
        "G7",
        "Cdim",
        "Cmaj7",
    ])

    result = align_progressions_with_details(
        progression_a,
        progression_b,
    )

    alignment = result["alignment"]

    assert [item["type"] for item in alignment] == [
        "match",
        "match",
        "skip_b",
        "match",
    ]

    assert alignment[2]["chord_b"] == make_chord("Cdim")
    assert result["similarity"] == 0.8666666666666667


def test_missing_chord_is_identified_as_skip_a():
    progression_a = make_progression([
        "Cm7",
        "Ab7",
        "F7",
    ])

    progression_b = make_progression([
        "Dm7",
        "G7",
    ])

    result = align_progressions_with_details(
        progression_a,
        progression_b,
    )

    alignment = result["alignment"]

    assert [item["type"] for item in alignment] == [
        "match",
        "skip_a",
        "match",
    ]

    assert alignment[1]["chord_a"] == make_chord("Ab7")
    assert result["similarity"] == 0.8


def test_match_contains_chords_and_similarity():
    progression_a = make_progression(["Cm7"])
    progression_b = make_progression(["Dm7"])

    result = align_progressions_with_details(
        progression_a,
        progression_b,
    )

    match = result["alignment"][0]

    assert match["type"] == "match"
    assert match["chord_a"] == make_chord("Cm7")
    assert match["chord_b"] == make_chord("Dm7")
    assert match["similarity"] == 1.0


def test_unrelated_chords_have_zero_similarity():
    progression_a = make_progression(["C"])
    progression_b = make_progression(["Cdim"])

    result = align_progressions_with_details(
        progression_a,
        progression_b,
    )

    assert result["similarity"] == 0.2
    assert result["alignment"][0]["similarity"] == 0.2


def test_empty_progressions_align_perfectly():
    empty = make_progression([])

    result = align_progressions_with_details(empty, empty)

    assert result["similarity"] == 1.0
    assert result["alignment"] == []


def test_empty_progression_does_not_match_non_empty():
    empty = make_progression([])
    non_empty = make_progression(["Cm7"])

    result = align_progressions_with_details(empty, non_empty)

    assert result["similarity"] == 0.0
    assert result["alignment"] == [
        {
            "type": "skip_b",
            "chord_b": make_chord("Cm7"),
        }
    ]


def test_alignment_score_can_be_reconstructed():
    progression_a = make_progression([
        "Cm7",
        "F7",
        "Bbmaj7",
    ])

    progression_b = make_progression([
        "Dm7",
        "G7",
        "Ab7",
        "Cmaj7",
    ])

    gap_penalty = 0.4

    result = align_progressions_with_details(
        progression_a,
        progression_b,
        gap_penalty=gap_penalty,
    )

    reconstructed_score = sum(
        item["similarity"]
        for item in result["alignment"]
        if item["type"] == "match"
    ) - gap_penalty * sum(
        item["type"] in ("skip_a", "skip_b")
        for item in result["alignment"]
    )

    expected_similarity = reconstructed_score / 3

    assert result["similarity"] == expected_similarity
