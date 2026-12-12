import pytest

from jazz_recogniser.harmony.key_analysis import (
    score_progression_against_scale,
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