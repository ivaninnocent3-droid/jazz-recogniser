
import pytest

from jazz_recogniser.harmony.chord import (
    chord_to_pitch_classes,
    parse_chord_symbol,
)
from jazz_recogniser.harmony.tonal_analysis import (
    analyse_tonal_journey,
)
from jazz_recogniser.matching.tune_similarity import (
    extract_tune_features,
)


def make_chord(symbol, bar_number):
    chord = parse_chord_symbol(symbol)

    return {
        "symbol": symbol,
        "root_pitch_class": chord.root_pitch_class,
        "pitch_classes": chord_to_pitch_classes(chord),
        "quality": chord.quality,
        "bar_number": bar_number,
    }


def test_detects_tonicisation_of_ii():
    progression = [
        make_chord("Cmaj7", 1),
        make_chord("A7", 2),
        make_chord("Dm7", 2),
        make_chord("G7", 3),
        make_chord("Cmaj7", 4),
    ]

    result = analyse_tonal_journey(
        progression,
        home_key="C",
        bar_count=4,
    )

    assert len(result["events"]) == 1

    event = result["events"][0]

    assert event["type"] == "tonicisation"
    assert event["target_key"] == "D"
    assert event["relative_interval"] == 2
    assert event["bar_number"] == 2


def test_does_not_classify_home_dominant_as_tonicisation():
    progression = [
        make_chord("Dm7", 1),
        make_chord("G7", 2),
        make_chord("Cmaj7", 3),
    ]

    result = analyse_tonal_journey(
        progression,
        home_key="C",
        bar_count=3,
    )

    assert result["events"] == []


def test_tonal_journey_is_transposition_independent():
    progression_c = [
        make_chord("Cmaj7", 1),
        make_chord("A7", 2),
        make_chord("Dm7", 2),
        make_chord("G7", 3),
        make_chord("Cmaj7", 4),
    ]

    progression_d = [
        make_chord("Dmaj7", 1),
        make_chord("B7", 2),
        make_chord("Em7", 2),
        make_chord("A7", 3),
        make_chord("Dmaj7", 4),
    ]

    result_c = analyse_tonal_journey(
        progression_c,
        home_key="C",
        bar_count=4,
    )

    result_d = analyse_tonal_journey(
        progression_d,
        home_key="D",
        bar_count=4,
    )

    event_c = result_c["events"][0]
    event_d = result_d["events"][0]

    assert event_c["relative_interval"] == event_d["relative_interval"]
    assert event_c["position"] == event_d["position"]
    assert event_c["type"] == event_d["type"]



def test_detects_a_more_established_modulation():
    progression = [
        make_chord("Cmaj7", 1),
        make_chord("D7", 2),
        make_chord("Gmaj7", 2),
        make_chord("Em7", 3),
        make_chord("Am7", 4),
        make_chord("D7", 4),
        make_chord("Gmaj7", 5),
    ]

    result = analyse_tonal_journey(
        progression,
        home_key="C",
        bar_count=5,
    )

    assert any(
        event["type"] == "modulation"
        and event["target_key"] == "G"
        for event in result["events"]
    )



def test_event_position_is_normalised():
    progression = [
        make_chord("Cmaj7", 1),
        make_chord("A7", 5),
        make_chord("Dm7", 5),
        make_chord("G7", 7),
        make_chord("Cmaj7", 8),
    ]

    result = analyse_tonal_journey(
        progression,
        home_key="C",
        bar_count=8,
    )

    assert result["events"][0]["position"] == pytest.approx(round(4 / 7, 4))


def test_missing_or_invalid_home_key_returns_unknown():
    progression = [
        make_chord("A7", 1),
        make_chord("Dm7", 2),
    ]

    result = analyse_tonal_journey(
        progression,
        home_key=None,
        bar_count=2,
    )

    assert result["status"] == "unknown_home_key"
    assert result["events"] == []


def test_minor_tonicisation_is_identified():
    progression = [
        make_chord("Cmaj7", 1),
        make_chord("E7", 2),
        make_chord("Am7", 2),
        make_chord("Dm7", 3),
    ]

    result = analyse_tonal_journey(
        progression,
        home_key="C",
        bar_count=3,
    )

    assert result["events"][0]["target_key"] == "A"
    assert result["events"][0]["target_mode"] == "minor"
    assert result["events"][0]["relative_interval"] == 9


def test_tune_feature_extraction_includes_tonal_journey():
    tune = {
        "tune_id": "tonal_test",
        "title": "Tonal Test",
        "key": "C",
        "sections": [{
            "section_id": "A-1",
            "label": "A",
            "bars": [
                {
                    "bar_number": 1,
                    "chords": [{"symbol": "Cmaj7"}],
                },
                {
                    "bar_number": 2,
                    "chords": [{"symbol": "A7"}],
                },
                {
                    "bar_number": 3,
                    "chords": [{"symbol": "Dm7"}],
                },
                {
                    "bar_number": 4,
                    "chords": [{"symbol": "G7"}],
                },
            ],
        }],
    }

    features = extract_tune_features(tune)

    journey = features["tonal_journey"]

    assert journey["status"] == "analysed"
    assert journey["home_key"]["note"] == "C"
    assert len(journey["events"]) == 1
    assert journey["events"][0]["target_key"] == "D"
    assert journey["events"][0]["relative_interval"] == 2

def test_does_not_count_dominant_chain_as_tonicisations():
    progression = [
        make_chord("D7", 1),
        make_chord("G7", 2),
        make_chord("C7", 3),
        make_chord("F7", 4),
        make_chord("Bb7", 5),
    ]

    result = analyse_tonal_journey(
        progression,
        home_key="C",
        bar_count=5,
    )

    assert result["events"] == []


def test_does_not_treat_half_diminished_chord_as_tonic():
    progression = [
        make_chord("D7", 1),
        make_chord("Gm7b5", 2),
    ]

    result = analyse_tonal_journey(
        progression,
        home_key="C",
        bar_count=2,
    )

    assert result["events"] == []


def test_still_detects_dominant_resolving_to_major_tonic():
    progression = [
        make_chord("Cmaj7", 1),
        make_chord("D7", 2),
        make_chord("Gmaj7", 2),
    ]

    result = analyse_tonal_journey(
        progression,
        home_key="C",
        bar_count=2,
    )

    assert len(result["events"]) == 1
    assert result["events"][0]["target_key"] == "G"


def test_single_resolution_does_not_establish_modulation():
    progression = [
        make_chord("Cmaj7", 1),
        make_chord("D7", 2),
        make_chord("Gmaj7", 2),
        make_chord("Em7", 3),
        make_chord("Am7", 4),
        make_chord("Cmaj7", 5),
    ]

    result = analyse_tonal_journey(
        progression,
        home_key="C",
        bar_count=5,
    )

    assert result["events"]

    assert all(
        event["type"] == "tonicisation"
        for event in result["events"]
    )


def test_reinforcing_cadence_supports_modulation():
    progression = [
        make_chord("Cmaj7", 1),
        make_chord("D7", 2),
        make_chord("Gmaj7", 2),
        make_chord("Em7", 3),
        make_chord("Am7", 4),
        make_chord("D7", 4),
        make_chord("Gmaj7", 5),
    ]

    result = analyse_tonal_journey(
        progression,
        home_key="C",
        bar_count=5,
    )

    assert any(
        event["type"] == "modulation"
        and event["target_key"] == "G"
        for event in result["events"]
    )
