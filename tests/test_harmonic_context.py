import pytest

from jazz_recogniser.harmony.harmonic_context import (
    analyse_resolution_aftermath,
    detect_dominant_resolutions,
)

def test_detects_dominant_resolutions():
    progression = {
        "chart_id": "resolution-test",
        "progression": [
            {"section_id": "A", "bar_number": 1, "beat": 1, "duration": 4, "symbol": "G7"},
            {"section_id": "A", "bar_number": 2, "beat": 1, "duration": 4, "symbol": "Cmaj7"},
            {"section_id": "A", "bar_number": 3, "beat": 1, "duration": 4, "symbol": "E7"},
            {"section_id": "A", "bar_number": 4, "beat": 1, "duration": 4, "symbol": "Am7"},
            {"section_id": "A", "bar_number": 5, "beat": 1, "duration": 4, "symbol": "D7"},
            {"section_id": "A", "bar_number": 6, "beat": 1, "duration": 4, "symbol": "G7"},
        ],
    }

    resolutions = detect_dominant_resolutions(progression)

    assert len(resolutions) == 3

    assert [
        (resolution["from"]["symbol"], resolution["to"]["symbol"])
        for resolution in resolutions
    ] == [
        ("G7", "Cmaj7"),
        ("E7", "Am7"),
        ("D7", "G7"),
    ]

    assert all(
        resolution["root_motion_semitones"] == 5
        for resolution in resolutions
    )

def test_ignores_dominant_without_resolution():
    progression = {
        "chart_id": "no-resolution",
        "progression": [
            {"section_id": "A", "bar_number": 1, "beat": 1, "duration": 4, "symbol": "G7"},
            {"section_id": "A", "bar_number": 2, "beat": 1, "duration": 4, "symbol": "Fmaj7"},
        ],
    }

    resolutions = detect_dominant_resolutions(progression)

    assert resolutions == []


def test_ignores_non_dominant_chords():
    progression = {
        "chart_id": "non-dominant",
        "progression": [
            {"section_id": "A", "bar_number": 1, "beat": 1, "duration": 4, "symbol": "Gmaj7"},
            {"section_id": "A", "bar_number": 2, "beat": 1, "duration": 4, "symbol": "Cmaj7"},
        ],
    }

    resolutions = detect_dominant_resolutions(progression)

    assert resolutions == []

def test_detects_resolutions_across_section_boundaries():
    progression = {
        "chart_id": "section-boundary",
        "progression": [
            {"section_id": "A", "bar_number": 7, "beat": 1, "duration": 4, "symbol": "G7"},
            {"section_id": "B", "bar_number": 1, "beat": 1, "duration": 4, "symbol": "Cmaj7"},
        ],
    }

    resolutions = detect_dominant_resolutions(progression)

    assert len(resolutions) == 1
    assert resolutions[0]["from"]["section_id"] == "A"
    assert resolutions[0]["to"]["section_id"] == "B"

def test_classifies_major_tonic_resolution():
    progression = {
        "chart_id": "major-resolution",
        "progression": [
            {"section_id": "A", "bar_number": 1, "beat": 1, "duration": 4, "symbol": "G7"},
            {"section_id": "A", "bar_number": 2, "beat": 1, "duration": 4, "symbol": "Cmaj7"},
        ],
    }

    resolutions = detect_dominant_resolutions(progression)

    assert resolutions[0]["resolution_type"] == "major_tonic"


def test_classifies_minor_tonic_resolution():
    progression = {
        "chart_id": "minor-resolution",
        "progression": [
            {"section_id": "A", "bar_number": 1, "beat": 1, "duration": 4, "symbol": "E7"},
            {"section_id": "A", "bar_number": 2, "beat": 1, "duration": 4, "symbol": "Am7"},
        ],
    }

    resolutions = detect_dominant_resolutions(progression)

    assert resolutions[0]["resolution_type"] == "minor_tonic"

def test_classifies_dominant_to_dominant_resolution():
    progression = {
        "chart_id": "dominant-resolution",
        "progression": [
            {"section_id": "A", "bar_number": 1, "beat": 1, "duration": 4, "symbol": "D7"},
            {"section_id": "A", "bar_number": 2, "beat": 1, "duration": 4, "symbol": "G7"},
        ],
    }

    resolutions = detect_dominant_resolutions(progression)

    assert resolutions[0]["resolution_type"] == "dominant"

@pytest.mark.parametrize(
    "target_symbol",
    ["Cdim", "Caug", "Csus4"],
)
def test_classifies_unusual_targets_as_other(target_symbol):
    progression = {
        "chart_id": "unusual-target",
        "progression": [
            {"section_id": "A", "bar_number": 1, "beat": 1, "duration": 4, "symbol": "G7"},
            {"section_id": "A", "bar_number": 2, "beat": 1, "duration": 4, "symbol": target_symbol},
        ],
    }

    resolutions = detect_dominant_resolutions(progression)

    assert len(resolutions) == 1
    assert resolutions[0]["resolution_type"] == "other"

def test_aftermath_detects_next_dominant_resolution():
    progression = {
        "chart_id": "chain",
        "progression": [
            {"section_id": "A", "bar_number": 1, "beat": 1, "duration": 4, "symbol": "D7"},
            {"section_id": "A", "bar_number": 2, "beat": 1, "duration": 4, "symbol": "G7"},
            {"section_id": "A", "bar_number": 3, "beat": 1, "duration": 4, "symbol": "Cmaj7"},
        ],
    }

    resolutions = detect_dominant_resolutions(progression)
    aftermath = analyse_resolution_aftermath(progression, resolutions)

    assert aftermath[0]["outcome"] == "next_dominant_resolution"

def test_aftermath_detects_movement_elsewhere():
    progression = {
        "chart_id": "movement",
        "progression": [
            {"section_id": "A", "bar_number": 1, "beat": 1, "duration": 4, "symbol": "G7"},
            {"section_id": "A", "bar_number": 2, "beat": 1, "duration": 4, "symbol": "Cmaj7"},
            {"section_id": "A", "bar_number": 3, "beat": 1, "duration": 4, "symbol": "Dm7"},
        ],
    }

    resolutions = detect_dominant_resolutions(progression)
    aftermath = analyse_resolution_aftermath(progression, resolutions)

    assert aftermath[0]["outcome"] == "moves_elsewhere"

def test_aftermath_combines_repeated_target_chords():
    progression = {
        "chart_id": "repetition",
        "progression": [
            {"section_id": "A", "bar_number": 1, "beat": 1, "duration": 4, "symbol": "G7"},
            {"section_id": "A", "bar_number": 2, "beat": 1, "duration": 4, "symbol": "Cmaj7"},
            {"section_id": "A", "bar_number": 3, "beat": 1, "duration": 4, "symbol": "Cmaj7"},
            {"section_id": "A", "bar_number": 4, "beat": 1, "duration": 4, "symbol": "Cmaj7"},
            {"section_id": "A", "bar_number": 5, "beat": 1, "duration": 4, "symbol": "Dm7"},
        ],
    }

    resolutions = detect_dominant_resolutions(progression)
    aftermath = analyse_resolution_aftermath(progression, resolutions)

    assert len(aftermath) == 1

    result = aftermath[0]

    assert result["target_duration"] == 12
    assert result["target_event_count"] == 3
    assert result["following_chord"]["symbol"] == "Dm7"
    assert result["outcome"] == "moves_elsewhere"

def test_aftermath_detects_resolution_after_repeated_target():
    progression = {
        "chart_id": "repeated-chain",
        "progression": [
            {"section_id": "A", "bar_number": 1, "beat": 1, "duration": 4, "symbol": "D7"},
            {"section_id": "A", "bar_number": 2, "beat": 1, "duration": 2, "symbol": "G7"},
            {"section_id": "A", "bar_number": 2, "beat": 3, "duration": 2, "symbol": "G7"},
            {"section_id": "A", "bar_number": 3, "beat": 1, "duration": 4, "symbol": "Cmaj7"},
        ],
    }

    resolutions = detect_dominant_resolutions(progression)
    aftermath = analyse_resolution_aftermath(progression, resolutions)

    assert len(aftermath) == 2

    # D7 resolves to the two repeated G7 events.
    assert aftermath[0]["target_duration"] == 4
    assert aftermath[0]["target_event_count"] == 2
    assert aftermath[0]["outcome"] == "next_dominant_resolution"
    assert aftermath[0]["dominant_duration"] == 4

    # The final G7 resolves to Cmaj7.
    assert aftermath[1]["target_duration"] == 4
    assert aftermath[1]["target_event_count"] == 1

def test_aftermath_sums_different_repeated_chord_durations():
    progression = {
        "chart_id": "variable-durations",
        "progression": [
            {"section_id": "A", "bar_number": 1, "beat": 1, "duration": 1, "symbol": "G7"},
            {"section_id": "A", "bar_number": 1, "beat": 2, "duration": 2, "symbol": "Cmaj7"},
            {"section_id": "A", "bar_number": 2, "beat": 1, "duration": 6, "symbol": "Cmaj7"},
            {"section_id": "A", "bar_number": 4, "beat": 1, "duration": 4, "symbol": "Dm7"},
        ],
    }

    resolutions = detect_dominant_resolutions(progression)
    aftermath = analyse_resolution_aftermath(progression, resolutions)

    assert len(aftermath) == 1
    assert aftermath[0]["target_duration"] == 8
    assert aftermath[0]["target_event_count"] == 2
    assert aftermath[0]["dominant_duration"] == 1
    assert aftermath[0]["target_to_dominant_duration_ratio"] == 8

def test_detects_tritone_substitution_resolution():
    progression = {
        "chart_id": "tritone-substitution",
        "progression": [
            {
                "section_id": "A",
                "bar_number": 1,
                "beat": 1,
                "duration": 4,
                "symbol": "Db7",
            },
            {
                "section_id": "A",
                "bar_number": 2,
                "beat": 1,
                "duration": 4,
                "symbol": "Cmaj7",
            },
        ],
    }

    resolutions = detect_dominant_resolutions(progression)

    assert len(resolutions) == 1

    assert resolutions[0]["from"]["symbol"] == "Db7"
    assert resolutions[0]["to"]["symbol"] == "Cmaj7"
    assert resolutions[0]["resolution_type"] == "major_tonic"

def test_ignores_dominant_chord_without_both_guide_tones():
    progression = {
        "chart_id": "unresolved-dominant",
        "progression": [
            {
                "section_id": "A",
                "bar_number": 1,
                "beat": 1,
                "duration": 4,
                "symbol": "F7",
            },
            {
                "section_id": "A",
                "bar_number": 2,
                "beat": 1,
                "duration": 4,
                "symbol": "Cmaj7",
            },
        ],
    }

    resolutions = detect_dominant_resolutions(progression)

    assert resolutions == []