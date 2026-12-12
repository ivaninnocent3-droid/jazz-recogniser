import pytest

from jazz_recogniser.harmony.key_analysis import (
    CandidateKey,
    score_progression_against_candidate_keys,
    score_progression_against_minor_key,
    score_progression_against_scale,
    score_progression_against_keys,
    generate_candidate_keys,
)
from jazz_recogniser.harmony.roman_numerals import MAJOR_SCALE_INTERVALS



def test_scores_each_chord_against_candidate_scale():
    progression = {
        "chart_id": "test-chart",
        "progression": [
            {
                "section_id": "A",
                "bar_number": 1,
                "beat": 1,
                "duration": 4,
                "symbol": "Dm7",
            },
            {
                "section_id": "A",
                "bar_number": 2,
                "beat": 1,
                "duration": 4,
                "symbol": "G7",
            },
        ],
    }

    result = score_progression_against_scale(
        progression,
        "C",
        MAJOR_SCALE_INTERVALS,
    )

    assert result["chart_id"] == "test-chart"
    assert result["tonic"] == "C"
    assert result["scale_name"] == "major"

    assert len(result["chords"]) == 2

    assert result["chords"][0]["symbol"] == "Dm7"
    assert result["chords"][0]["bar_number"] == 1
    assert result["chords"][0]["compatibility"] == pytest.approx(1.0)

    assert result["chords"][1]["symbol"] == "G7"
    assert result["chords"][1]["bar_number"] == 2
    assert result["chords"][1]["compatibility"] == pytest.approx(1.0)

def test_different_keys_produce_different_compatibility_scores():
    progression = {
        "chart_id": "test-chart",
        "progression": [
            {
                "section_id": "A",
                "bar_number": 1,
                "beat": 1,
                "duration": 4,
                "symbol": "Dm7",
            },
            {
                "section_id": "A",
                "bar_number": 2,
                "beat": 1,
                "duration": 4,
                "symbol": "G7",
            },
        ],
    }

    c_major = score_progression_against_scale(
        progression, "C", MAJOR_SCALE_INTERVALS
    )
    d_major = score_progression_against_scale(
        progression, "D", MAJOR_SCALE_INTERVALS
    )

    c_scores = [
        chord["compatibility"] for chord in c_major["chords"]
    ]
    d_scores = [
        chord["compatibility"] for chord in d_major["chords"]
    ]

    assert c_scores != d_scores
    assert c_scores == pytest.approx([1.0, 1.0])

def test_duration_weighted_compatibility():
    progression = {
        "chart_id": "test-chart",
        "progression": [
            {
                "section_id": "A",
                "bar_number": 1,
                "beat": 1,
                "duration": 4,
                "symbol": "Dm7",
            },
            {
                "section_id": "A",
                "bar_number": 2,
                "beat": 1,
                "duration": 1,
                "symbol": "F#7",
            },
        ],
    }

    result = score_progression_against_scale(
        progression,
        "C",
        MAJOR_SCALE_INTERVALS,
    )

    assert result["chords"][0]["compatibility"] == pytest.approx(1.0)
    assert result["chords"][1]["compatibility"] == pytest.approx(3 / 11)

    expected_score = (4 * 1.0 + 1 * (3 / 11)) / 5

    assert result["duration_weighted_compatibility"] == pytest.approx(
        expected_score
    )

def test_includes_harmonic_interpretations():
    progression = {
        "chart_id": "test-chart",
        "progression": [
            {"section_id": "A", "bar_number": 1, "beat": 1, "duration": 4, "symbol": "Dm7"},
            {"section_id": "A", "bar_number": 2, "beat": 1, "duration": 4, "symbol": "A7"},
        ],
    }

    result = score_progression_against_scale(
        progression,
        "C",
        MAJOR_SCALE_INTERVALS,
    )

    dm7_interpretations = result["chords"][0]["interpretations"]
    a7_interpretations = result["chords"][1]["interpretations"]

    assert any(
        interpretation["roman_numeral"] == "ii7"
        and interpretation["interpretation_type"] == "diatonic"
        for interpretation in dm7_interpretations
    )

    assert any(
        interpretation["roman_numeral"] == "V7/ii"
        and interpretation["interpretation_type"] == "secondary_dominant"
        for interpretation in a7_interpretations
    )

def test_scores_progression_against_multiple_candidate_keys():
    progression = {
        "chart_id": "test-chart",
        "progression": [
            {"section_id": "A", "bar_number": 1, "beat": 1, "duration": 4, "symbol": "Dm7"},
            {"section_id": "A", "bar_number": 2, "beat": 1, "duration": 4, "symbol": "G7"},
            {"section_id": "A", "bar_number": 3, "beat": 1, "duration": 4, "symbol": "Cmaj7"},
        ],
    }

    results = score_progression_against_candidate_keys(
        progression,
        ("C", "G", "F"),
    )

    assert len(results) == 3
    assert [result["tonic"] for result in results] == ["C", "G", "F"]

    for result in results:
        assert result["scale_name"] == "major"
        assert result["chart_id"] == "test-chart"
        assert len(result["chords"]) == 3
        assert result["duration_weighted_compatibility"] is not None

    # The entire progression is diatonic in C major.
    assert results[0]["duration_weighted_compatibility"] == pytest.approx(1.0)

def test_scores_progression_against_all_minor_scales():
    progression = {
        "chart_id": "minor-test",
        "progression": [
            {"section_id": "A", "bar_number": 1, "beat": 1, "duration": 4, "symbol": "Dm7"},
            {"section_id": "A", "bar_number": 2, "beat": 1, "duration": 4, "symbol": "E7"},
            {"section_id": "A", "bar_number": 3, "beat": 1, "duration": 4, "symbol": "Am7"},
        ],
    }

    results = score_progression_against_minor_key(
        progression,
        "A",
    )

    assert len(results) == 3

    assert [result["scale_name"] for result in results] == [
        "natural_minor",
        "harmonic_minor",
        "melodic_minor",
    ]

    # E7 contains G#, which is absent from natural A minor.
    assert results[0]["chords"][1]["compatibility"] == pytest.approx(8 / 11)

    # G# belongs to both harmonic and melodic A minor.
    assert results[1]["chords"][1]["compatibility"] == pytest.approx(1.0)
    assert results[2]["chords"][1]["compatibility"] == pytest.approx(1.0)

def test_candidate_key_creation():
    major_key = CandidateKey(tonic="C", mode="major")
    minor_key = CandidateKey(tonic="A", mode="minor")

    assert major_key.tonic == "C"
    assert major_key.mode == "major"

    assert minor_key.tonic == "A"
    assert minor_key.mode == "minor"


def test_candidate_key_rejects_invalid_mode():
    with pytest.raises(ValueError):
        CandidateKey(tonic="C", mode="dorian")

def test_scores_progression_against_mixed_candidate_keys():
    progression = {
        "chart_id": "mixed-test",
        "progression": [
            {"section_id": "A", "bar_number": 1, "beat": 1, "duration": 4, "symbol": "Am7"},
            {"section_id": "A", "bar_number": 2, "beat": 1, "duration": 4, "symbol": "E7"},
            {"section_id": "A", "bar_number": 3, "beat": 1, "duration": 4, "symbol": "Dm7"},
        ],
    }

    candidate_keys = (
        CandidateKey(tonic="C", mode="major"),
        CandidateKey(tonic="A", mode="minor"),
    )

    results = score_progression_against_keys(
        progression,
        candidate_keys,
    )

    assert len(results) == 2

    assert results[0]["tonic"] == "C"
    assert results[0]["mode"] == "major"

    assert results[1]["tonic"] == "A"
    assert results[1]["mode"] == "minor"
    assert results[1]["scale_name"] == "minor"
    minor_result = results[1]

    assert set(minor_result["chords"][0]["scale_compatibilities"]) == {
        "natural_minor",
        "harmonic_minor",
        "melodic_minor",
    }
    assert [(result["tonic"], result["scale_name"]) for result in results] == [
        ("C", "major"),
        ("A", "minor"),
    ]

    for result in results:
        assert result["chart_id"] == "mixed-test"
        assert len(result["chords"]) == 3

def test_generates_all_major_and_minor_candidate_keys():
    candidate_keys = generate_candidate_keys()

    assert len(candidate_keys) == 24

    assert sum(
        key.mode == "major" for key in candidate_keys
    ) == 12

    assert sum(
        key.mode == "minor" for key in candidate_keys
    ) == 12

    assert len({
        (key.tonic, key.mode) for key in candidate_keys
    }) == 24