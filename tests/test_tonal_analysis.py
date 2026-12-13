
import pytest

from jazz_recogniser.harmony.chord import (
    chord_to_pitch_classes,
    parse_chord_symbol,
)
from jazz_recogniser.matching.tune_similarity import (
    extract_tune_features,
    _tonal_journey_similarity,
)
from jazz_recogniser.harmony.tonal_analysis import (
    analyse_tonal_journey,
    analyse_tonic_centre_support,
    analyse_window_tonal_centres,
    extract_tonal_episodes,
    extract_tonicisation_episodes,
    _functions_as_home_key_predominant,
    _parse_key,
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

def make_sustained_key_change(
    home_chords,
    target_chords,
    home_bars=6,
    target_bars=12,
):
    """
    Construct a progression with an initial home-key section
    followed by a sustained target-key section.

    Each item in home_chords and target_chords is a chord symbol.
    """

    progression = []

    for bar in range(1, home_bars + 1):
        symbol = home_chords[(bar - 1) % len(home_chords)]
        progression.append(make_chord(symbol, bar))

    for offset in range(target_bars):
        bar = home_bars + offset + 1
        symbol = target_chords[offset % len(target_chords)]
        progression.append(make_chord(symbol, bar))

    return progression


def make_window_test_progression():
    """
    C major followed by a sustained G major area.

    The G major section deliberately avoids D7-G V-I resolutions.
    G is emphasised more frequently than the other possible tonics.
    """

    return make_sustained_key_change(
        home_chords=[
            "Cmaj7",
            "Dm7",
            "Em7",
            "Fmaj7",
            "G7",
            "Cmaj7",
        ],
        target_chords=[
            "Gmaj7",
            "Em7",
            "Gmaj7",
            "Am7",
            "Gmaj7",
            "Em7",
        ],
    )


def test_window_detector_finds_sustained_major_key_without_cadence():
    progression = make_window_test_progression()

    result = analyse_window_tonal_centres(
        progression=progression,
        home_root=0,
        home_mode="major",
        bar_count=18,
    )

    assert result["events"]

    event = result["events"][0]

    assert event["type"] == "modulation"
    assert event["target_pitch_class"] == 7
    assert event["target_mode"] == "major"
    assert event["detection_source"] == "window"
    assert event["duration_bars"] >= 8


def test_window_detector_finds_sustained_minor_key():
    progression = make_sustained_key_change(
        home_chords=[
            "Cmaj7",
            "Dm7",
            "Em7",
            "Fmaj7",
            "G7",
            "Cmaj7",
        ],
        target_chords=[
            "Am7",
            "Cmaj7",
            "Am7",
            "G7",
            "Am7",
            "Cmaj7",
        ],
    )

    result = analyse_window_tonal_centres(
        progression=progression,
        home_root=0,
        home_mode="major",
        bar_count=18,
    )

    assert result["events"]

    assert any(
        event["target_pitch_class"] == 9
        and event["target_mode"] == "minor"
        for event in result["events"]
    )


def test_window_detector_distinguishes_same_root_mode_change():
    progression = make_sustained_key_change(
        home_chords=[
            "Dm7",
            "G7",
            "Cmaj7",
            "Am7",
            "Dm7",
            "G7",
        ],
        target_chords=[
            "Dmaj7",
            "Bm7",
            "Dmaj7",
            "Em7",
            "Dmaj7",
            "A7",
        ],
    )

    result = analyse_window_tonal_centres(
        progression=progression,
        home_root=2,
        home_mode="minor",
        bar_count=18,
    )

    assert any(
        event["target_pitch_class"] == 2
        and event["target_mode"] == "major"
        for event in result["events"]
    )


def test_window_detector_rejects_single_tonic_chord():
    progression = [
        make_chord("Cmaj7", 1),
        make_chord("Dm7", 2),
        make_chord("Em7", 3),
        make_chord("Fmaj7", 4),
        make_chord("G7", 5),
        make_chord("Cmaj7", 6),
        make_chord("Gmaj7", 7),
        make_chord("Dm7", 8),
        make_chord("Em7", 9),
        make_chord("Fmaj7", 10),
        make_chord("Am7", 11),
        make_chord("Dm7", 12),
        make_chord("Em7", 13),
        make_chord("Fmaj7", 14),
        make_chord("G7", 15),
        make_chord("Cmaj7", 16),
    ]

    result = analyse_window_tonal_centres(
        progression=progression,
        home_root=0,
        home_mode="major",
        bar_count=16,
    )

    assert all(
        event["target_pitch_class"] != 7
        for event in result["events"]
    )


def test_window_detector_rejects_short_progressions():
    progression = [
        make_chord("Cmaj7", 1),
        make_chord("Dm7", 2),
        make_chord("G7", 3),
        make_chord("Gmaj7", 4),
        make_chord("Em7", 5),
    ]

    result = analyse_window_tonal_centres(
        progression=progression,
        home_root=0,
        home_mode="major",
        bar_count=5,
    )

    assert result["events"] == []
    assert result["windows"] == []


def test_window_detector_preserves_empty_bars():
    progression = [
        make_chord("Cmaj7", 1),
        make_chord("Dm7", 2),
        make_chord("Em7", 3),
        make_chord("Fmaj7", 4),
        make_chord("G7", 5),
        make_chord("Cmaj7", 6),
        make_chord("Gmaj7", 7),
        make_chord("Em7", 9),
        make_chord("Am7", 11),
        make_chord("Cmaj7", 13),
        make_chord("Gmaj7", 15),
        make_chord("Em7", 17),
        make_chord("Am7", 18),
    ]

    result = analyse_window_tonal_centres(
        progression=progression,
        home_root=0,
        home_mode="major",
        bar_count=18,
    )

    first_window = result["windows"][0]

    assert first_window["start_bar"] == 1
    assert first_window["end_bar"] == 6


def test_window_detector_handles_multiple_chords_per_bar():
    progression = [
        make_chord("Cmaj7", 1),
        make_chord("Dm7", 2),
        make_chord("Em7", 3),
        make_chord("Fmaj7", 4),
        make_chord("G7", 5),
        make_chord("Cmaj7", 6),
    ]

    target_chords = [
        ("Gmaj7", 7),
        ("Em7", 7),
        ("Gmaj7", 8),
        ("Am7", 8),
        ("Gmaj7", 9),
        ("Em7", 10),
        ("Gmaj7", 11),
        ("Cmaj7", 12),
        ("Gmaj7", 13),
        ("Em7", 14),
        ("Gmaj7", 15),
        ("Am7", 16),
        ("Gmaj7", 17),
        ("Em7", 18),
    ]

    progression.extend(
        make_chord(symbol, bar)
        for symbol, bar in target_chords
    )

    result = analyse_window_tonal_centres(
        progression=progression,
        home_root=0,
        home_mode="major",
        bar_count=18,
    )

    assert result["events"]

    assert all(
        event["target_pitch_class"] == 7
        for event in result["events"]
    )


def test_window_detector_is_transposition_independent():
    progression_c = make_window_test_progression()

    progression_d = make_sustained_key_change(
        home_chords=[
            "Dmaj7",
            "Em7",
            "F#m7",
            "Gmaj7",
            "A7",
            "Dmaj7",
        ],
        target_chords=[
            "Amaj7",
            "F#m7",
            "Amaj7",
            "Bm7",
            "Amaj7",
            "F#m7",
        ],
    )

    result_c = analyse_window_tonal_centres(
        progression=progression_c,
        home_root=0,
        home_mode="major",
        bar_count=18,
    )

    result_d = analyse_window_tonal_centres(
        progression=progression_d,
        home_root=2,
        home_mode="major",
        bar_count=18,
    )

    assert result_c["events"]
    assert result_d["events"]

    assert (
        result_c["events"][0]["relative_interval"]
        == result_d["events"][0]["relative_interval"]
    )

    assert (
        result_c["events"][0]["target_mode"]
        == result_d["events"][0]["target_mode"]
    )


def test_window_detector_does_not_detect_home_key_as_modulation():
    progression = [
        make_chord("Cmaj7", bar)
        for bar in range(1, 19)
    ]

    result = analyse_window_tonal_centres(
        progression=progression,
        home_root=0,
        home_mode="major",
        bar_count=18,
    )

    assert result["events"] == []


def test_window_detector_returns_diagnostics_for_each_window():
    progression = make_window_test_progression()

    result = analyse_window_tonal_centres(
        progression=progression,
        home_root=0,
        home_mode="major",
        bar_count=18,
    )

    assert result["windows"]

    for window in result["windows"]:
        assert "best_candidate" in window
        assert "second_best_score" in window
        assert "margin" in window
        assert "home_key_score" in window
        assert "accepted" in window
        assert len(window["top_candidates"]) == 3

def test_cadence_detector_output_is_preserved_separately():
    progression = [
        make_chord("Cmaj7", 1),
        make_chord("A7", 2),
        make_chord("Dm7", 2),
        make_chord("G7", 3),
        make_chord("Cmaj7", 4),
    ]

    result = analyse_tonal_journey(
        progression=progression,
        home_key="C",
        bar_count=4,
    )

    assert len(result["cadence_events"]) == 1

    event = result["cadence_events"][0]

    assert event["type"] == "tonicisation"
    assert event["target_pitch_class"] == 2
    assert event["target_mode"] == "minor"
    assert event["evidence_level"] == "isolated_cadence"

    assert result["window_events"] == []

    assert len(result["events"]) == 1
    assert result["events"][0]["detection_source"] == "cadence"


def test_combined_journey_includes_window_modulation():
    progression = make_window_test_progression()

    result = analyse_tonal_journey(
        progression=progression,
        home_key="C",
        bar_count=18,
    )

    assert result["window_events"]

    assert any(
        event["target_pitch_class"] == 7
        and event["target_mode"] == "major"
        for event in result["events"]
    )

    assert any(
        event["target_pitch_class"] == 7
        for event in result["episodes"]
    )


def test_combined_journey_merges_matching_cadence_and_window_events():
    progression = make_sustained_key_change(
        home_chords=[
            "Cmaj7",
            "Dm7",
            "Em7",
            "Fmaj7",
            "G7",
            "Cmaj7",
        ],
        target_chords=[
            "D7",
            "Gmaj7",
            "Em7",
            "Gmaj7",
            "Am7",
            "Gmaj7",
        ],
    )

    result = analyse_tonal_journey(
        progression=progression,
        home_key="C",
        bar_count=18,
    )

    assert result["cadence_events"]
    assert result["window_events"]

    matching = [
        event
        for event in result["events"]
        if (
            event["target_pitch_class"] == 7
            and event["target_mode"] == "major"
        )
    ]

    assert len(matching) == 1

    assert "window" in matching[0]["detection_sources"]
    assert "cadence" in matching[0]["detection_sources"]
    assert matching[0]["cadence_evidence"]


def test_combined_journey_keeps_different_modes_separate():
    progression = make_sustained_key_change(
        home_chords=[
            "Dm7",
            "G7",
            "Cmaj7",
            "Am7",
            "Dm7",
            "G7",
        ],
        target_chords=[
            "Dmaj7",
            "Bm7",
            "Em7",
            "A7",
            "Dmaj7",
            "Bm7",
        ],
    )

    result = analyse_tonal_journey(
        progression=progression,
        home_key="D-",
        bar_count=18,
    )

    assert any(
        event["target_pitch_class"] == 2
        and event["target_mode"] == "major"
        for event in result["events"]
    )

    assert all(
        not (
            event["target_pitch_class"] == 2
            and event["target_mode"] == "minor"
        )
        for event in result["window_events"]
    )


def test_combined_journey_sorts_events_by_bar():
    progression = make_window_test_progression()

    result = analyse_tonal_journey(
        progression=progression,
        home_key="C",
        bar_count=18,
    )

    bars = [
        event["bar_number"]
        for event in result["events"]
    ]

    assert bars == sorted(bars)


def test_combined_journey_retains_unknown_home_key_behaviour():
    result = analyse_tonal_journey(
        progression=[],
        home_key=None,
        bar_count=0,
    )

    assert result["status"] == "unknown_home_key"
    assert result["cadence_events"] == []
    assert result["window_events"] == []
    assert result["events"] == []
    assert result["episodes"] == []
    assert result["tonicisation_episodes"] == []
    assert result["supported_tonicisation_episodes"] == []


def test_combined_journey_does_not_duplicate_cadence_events():
    progression = [
        make_chord("Cmaj7", 1),
        make_chord("A7", 2),
        make_chord("Dm7", 2),
        make_chord("G7", 3),
        make_chord("Cmaj7", 4),
    ]

    result = analyse_tonal_journey(
        progression=progression,
        home_key="C",
        bar_count=4,
    )

    assert len(result["cadence_events"]) == 1
    assert len(result["events"]) == 1

def test_window_detector_does_not_infer_a_blues_key_change():
    progression = []

    for bar in range(1, 19):
        symbol = "C7" if bar % 4 in (1, 2) else "F7"
        progression.append(make_chord(symbol, bar))

    result = analyse_window_tonal_centres(
        progression=progression,
        home_root=0,
        home_mode="major",
        bar_count=18,
    )

    assert result["events"] == []


def test_window_detector_recognises_dominant_seventh_blues_home():
    progression = [
        make_chord("C7", bar)
        for bar in range(1, 19)
    ]

    result = analyse_window_tonal_centres(
        progression=progression,
        home_root=0,
        home_mode="major",
        bar_count=18,
    )

    assert result["windows"]

    for window in result["windows"]:
        assert window["home_key_score"] >= 0.50
        assert window["best_candidate"]["pitch_class"] == 0
        assert window["best_candidate"]["mode"] == "major"

    assert result["events"] == []


def test_window_detector_reports_relative_key_ambiguity():
    progression = [
        make_chord("D#m7", 1),
        make_chord("F#maj7", 2),
        make_chord("D#m7", 3),
        make_chord("F#maj7", 4),
        make_chord("D#m7", 5),
        make_chord("F#maj7", 6),
    ]

    result = analyse_window_tonal_centres(
        progression=progression,
        home_root=3,
        home_mode="minor",
        bar_count=6,
    )

    first_window = result["windows"][0]

    assert first_window["is_ambiguous"]

    ambiguous_keys = {
        (
            candidate["pitch_class"],
            candidate["mode"],
        )
        for candidate in first_window["ambiguous_candidates"]
    }

    assert (3, "minor") in ambiguous_keys
    assert (6, "major") in ambiguous_keys

    assert result["events"] == []


def test_window_detector_does_not_invent_change_in_modal_progression():
    progression = [
        make_chord("Dm7", bar)
        for bar in range(1, 19)
    ]

    result = analyse_window_tonal_centres(
        progression=progression,
        home_root=2,
        home_mode="minor",
        bar_count=18,
    )

    assert result["events"] == []

@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("F-", (5, "minor")),
        ("Eb-", (3, "minor")),
        ("D-", (2, "minor")),
        ("F#-", (6, "minor")),
        ("Bb-", (10, "minor")),
    ],
)
def test_parse_ireal_trailing_hyphen_as_minor(key, expected):
    assert _parse_key(key) == expected


@pytest.mark.parametrize(
    ("key", "expected_pitch_class"),
    [
        ("C", 0),
        ("F major", 5),
        ("Ebmaj", 3),
        ("Gm", 7),
    ],
)
def test_existing_key_notations_remain_supported(key, expected_pitch_class):
    parsed = _parse_key(key)

    assert parsed is not None
    assert parsed[0] == expected_pitch_class


@pytest.mark.parametrize(
    ("key", "expected_pitch_class"),
    [
        ("Eb-", 3),
        ("D-", 2),
        ("F#-", 6),
    ],
)
def test_ireal_minor_key_is_used_as_provided_home_key(
    key,
    expected_pitch_class,
):
    progression = [
        make_chord("Cmaj7", 1),
        make_chord("Cmaj7", 2),
    ]

    result = analyse_tonal_journey(
        progression,
        home_key=key,
        bar_count=2,
    )

    assert result["status"] == "analysed"
    assert result["home_key_source"] == "provided"
    assert result["home_key"]["pitch_class"] == expected_pitch_class
    assert result["home_key"]["mode"] == "minor"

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
        make_chord("Gmaj7", 3),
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
        make_chord("Gmaj7", 3),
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


def test_many_chords_in_two_bars_do_not_establish_modulation():
    progression = [
        make_chord("Cmaj7", 1),
        make_chord("D7", 2),
        make_chord("Gmaj7", 2),
        make_chord("Em7", 2),
        make_chord("Am7", 2),
        make_chord("D7", 2),
        make_chord("Gmaj7", 2),
    ]

    result = analyse_tonal_journey(
        progression,
        home_key="C",
        bar_count=2,
    )

    assert result["events"]

    assert all(
        event["type"] == "tonicisation"
        for event in result["events"]
    )


def test_cadence_outside_four_bar_window_does_not_establish_modulation():
    progression = [
        make_chord("Cmaj7", 1),
        make_chord("D7", 2),
        make_chord("Gmaj7", 2),
        make_chord("Em7", 3),
        make_chord("Am7", 4),
        make_chord("Cmaj7", 5),
        make_chord("D7", 6),
        make_chord("Gmaj7", 7),
    ]

    result = analyse_tonal_journey(
        progression,
        home_key="C",
        bar_count=7,
    )

    first_event = result["events"][0]

    assert first_event["type"] == "tonicisation"
    assert first_event["duration_bars"] == 4


def test_tonic_centre_support_compares_target_and_home():
    progression = [
        make_chord("F6", 1),
        make_chord("F7", 2),
        make_chord("Bb6", 2),
        make_chord("C7", 3),
        make_chord("F6", 3),
    ]

    result = analyse_tonic_centre_support(
        progression=progression,
        home_root=5,       # F
        home_mode="major",
        target_root=10,    # Bb
        target_mode="major",
        start_bar=1,
        end_bar=3,
    )

    assert result["target_tonic_bars"] == 1
    assert result["home_tonic_bars"] == 2

    assert result["target_cadence_count"] == 1
    assert result["home_cadence_count"] == 1

    assert len(result["per_bar"]) == 3


def test_tonic_centre_support_preserves_empty_bars():
    progression = [
        make_chord("F6", 1),
        make_chord("Bb6", 3),
    ]

    result = analyse_tonic_centre_support(
        progression=progression,
        home_root=5,
        home_mode="major",
        target_root=10,
        target_mode="major",
        start_bar=1,
        end_bar=4,
    )

    assert len(result["per_bar"]) == 4
    assert result["per_bar"][1]["chords"] == []
    assert result["per_bar"][3]["chords"] == []



def make_tonal_event(
    bar_number,
    target_pitch_class=8,
    target_key="G#",
    target_mode="major",
    event_type="modulation",
):
    return {
        "type": event_type,
        "target_key": target_key,
        "target_pitch_class": target_pitch_class,
        "target_mode": target_mode,
        "bar_number": bar_number,
        "position": bar_number / 32,
    }


def test_groups_nearby_modulations_into_one_episode():
    events = [
        make_tonal_event(11),
        make_tonal_event(12),
    ]

    episodes = extract_tonal_episodes(events)

    assert len(episodes) == 1

    episode = episodes[0]

    assert episode["target_pitch_class"] == 8
    assert episode["target_mode"] == "major"
    assert episode["start_bar"] == 11
    assert episode["end_bar"] == 12
    assert episode["event_count"] == 2
    assert len(episode["events"]) == 2
    assert episode["positions"] == [11 / 32, 12 / 32]


def test_keeps_distant_repeated_modulations_as_separate_episodes():
    events = [
        make_tonal_event(5),
        make_tonal_event(21),
    ]

    episodes = extract_tonal_episodes(events)

    assert len(episodes) == 2
    assert episodes[0]["start_bar"] == 5
    assert episodes[1]["start_bar"] == 21


def test_does_not_group_different_target_keys_or_modes():
    events = [
        make_tonal_event(5, target_pitch_class=8, target_mode="major"),
        make_tonal_event(6, target_pitch_class=2, target_key="D"),
        make_tonal_event(7, target_pitch_class=8, target_mode="minor"),
    ]

    episodes = extract_tonal_episodes(events)

    assert len(episodes) == 3


def test_ignores_tonicisation_events():
    events = [
        make_tonal_event(5, event_type="tonicisation"),
        make_tonal_event(6),
    ]

    episodes = extract_tonal_episodes(events)

    assert len(episodes) == 1
    assert episodes[0]["start_bar"] == 6


def test_episode_extraction_sorts_events_by_bar():
    events = [
        make_tonal_event(12),
        make_tonal_event(11),
    ]

    episodes = extract_tonal_episodes(events)

    assert len(episodes) == 1
    assert [
        event["bar_number"]
        for event in episodes[0]["events"]
    ] == [11, 12]


def make_tonal_journey(episodes, status="analysed"):
    return {
        "status": status,
        "episodes": episodes,
    }


def make_episode(interval, mode, position):
    return {
        "relative_interval": interval,
        "target_mode": mode,
        "positions": [position],
    }


def make_tonal_features(episodes, status="analysed"):
    return {
        "tonal_journey": make_tonal_journey(
            episodes,
            status,
        ),
    }


def test_tonal_journey_similarity_is_transposition_independent():
    a = make_tonal_features([
        make_episode(7, "major", 0.25),
        make_episode(2, "minor", 0.75),
    ])

    b = make_tonal_features([
        make_episode(7, "major", 0.25),
        make_episode(2, "minor", 0.75),
    ])

    assert _tonal_journey_similarity(a, b) == pytest.approx(1.0)


def test_different_relative_destinations_reduce_similarity():
    a = make_tonal_features([
        make_episode(7, "major", 0.25),
    ])

    b = make_tonal_features([
        make_episode(5, "major", 0.25),
    ])

    assert _tonal_journey_similarity(a, b) == pytest.approx(0.5)


def test_different_modes_reduce_similarity():
    a = make_tonal_features([
        make_episode(7, "major", 0.25),
    ])

    b = make_tonal_features([
        make_episode(7, "minor", 0.25),
    ])

    assert _tonal_journey_similarity(a, b) == pytest.approx(0.75)


def test_different_modulation_positions_reduce_similarity():
    a = make_tonal_features([
        make_episode(7, "major", 0.10),
    ])

    b = make_tonal_features([
        make_episode(7, "major", 0.60),
    ])

    assert _tonal_journey_similarity(a, b) == pytest.approx(0.75)


def test_missing_modulation_episodes_are_penalised():
    a = make_tonal_features([
        make_episode(7, "major", 0.25),
        make_episode(2, "minor", 0.75),
    ])

    b = make_tonal_features([
        make_episode(7, "major", 0.25),
    ])

    assert _tonal_journey_similarity(a, b) == pytest.approx(0.5)


def test_episode_order_is_preserved():
    a = make_tonal_features([
        make_episode(7, "major", 0.20),
        make_episode(2, "minor", 0.80),
    ])

    b = make_tonal_features([
        make_episode(2, "minor", 0.20),
        make_episode(7, "major", 0.80),
    ])

    assert _tonal_journey_similarity(a, b) == pytest.approx(0.375)


def test_both_empty_tonal_journeys_return_unknown():
    a = make_tonal_features([])
    b = make_tonal_features([])

    assert _tonal_journey_similarity(a, b) is None


def test_one_empty_tonal_journey_scores_zero():
    a = make_tonal_features([
        make_episode(7, "major", 0.25),
    ])

    b = make_tonal_features([])

    assert _tonal_journey_similarity(a, b) == 0.0


def test_unknown_home_key_returns_unknown_similarity():
    a = make_tonal_features(
        [],
        status="unknown_home_key",
    )

    b = make_tonal_features([
        make_episode(7, "major", 0.25),
    ])

    assert _tonal_journey_similarity(a, b) is None


def make_tonicisation_event(
    bar: int,
    interval: int = 5,
    mode: str = "major",
    duration: int = 4,
) -> dict:
    return {
        "type": "tonicisation",
        "target_key": "Bb",
        "target_pitch_class": 10,
        "target_mode": mode,
        "relative_interval": interval,
        "bar_number": bar,
        "position": (bar - 1) / 31,
        "duration_bars": duration,
    }


def test_groups_overlapping_tonicisation_detections():
    events = [
        make_tonicisation_event(5),
        make_tonicisation_event(8),
    ]

    episodes = extract_tonicisation_episodes(events)

    assert len(episodes) == 1
    assert episodes[0]["event_count"] == 2
    assert episodes[0]["start_bar"] == 5
    assert episodes[0]["end_bar"] == 8


def test_keeps_non_overlapping_tonicisations_separate():
    events = [
        make_tonicisation_event(5, duration=4),
        make_tonicisation_event(9, duration=4),
    ]

    episodes = extract_tonicisation_episodes(events)

    assert len(episodes) == 2


def test_keeps_different_tonicisation_destinations_separate():
    events = [
        make_tonicisation_event(5, interval=5),
        make_tonicisation_event(7, interval=9),
    ]

    episodes = extract_tonicisation_episodes(events)

    assert len(episodes) == 2


def test_ignores_modulation_events():
    events = [
        make_tonicisation_event(5),
        {
            **make_tonicisation_event(7),
            "type": "modulation",
        },
    ]

    episodes = extract_tonicisation_episodes(events)

    assert len(episodes) == 1
    assert episodes[0]["event_count"] == 1


def test_infers_home_key_from_repeated_modal_tonic():
    progression = []

    for bar in range(1, 17):
        progression.append(make_chord("Dm7", bar))

    for bar in range(17, 25):
        progression.append(make_chord("Ebm7", bar))

    for bar in range(25, 33):
        progression.append(make_chord("Dm7", bar))

    result = analyse_tonal_journey(
        progression,
        home_key=None,
        bar_count=32,
    )

    assert result["status"] == "analysed"
    assert result["home_key_source"] == "inferred"
    assert result["home_key"]["note"] == "D"
    assert result["home_key"]["mode"] == "minor"


def test_does_not_infer_ambiguous_modal_progression():
    progression = []

    for bar in range(1, 9):
        progression.append(make_chord("Dm7", bar))

    for bar in range(9, 17):
        progression.append(make_chord("Ebm7", bar))

    result = analyse_tonal_journey(
        progression,
        home_key=None,
        bar_count=16,
    )

    assert result["status"] == "unknown_home_key"
    assert result["home_key"] is None


def test_does_not_infer_home_key_from_dominant_seventh_blues():
    progression = [
        make_chord("C7", 1),
        make_chord("F7", 2),
        make_chord("C7", 3),
        make_chord("C7", 4),
        make_chord("F7", 5),
        make_chord("F7", 6),
        make_chord("C7", 7),
        make_chord("C7", 8),
        make_chord("G7", 9),
        make_chord("F7", 10),
        make_chord("C7", 11),
        make_chord("G7", 12),
    ]

    result = analyse_tonal_journey(
        progression,
        home_key=None,
        bar_count=12,
    )

    assert result["status"] == "unknown_home_key"


def test_explicit_home_key_takes_priority_over_inference():
    progression = [
        make_chord("Dm7", 1),
        make_chord("Dm7", 2),
        make_chord("Dm7", 3),
    ]

    result = analyse_tonal_journey(
        progression,
        home_key="C",
        bar_count=3,
    )

    assert result["home_key"]["note"] == "C"
    assert result["home_key_source"] == "provided"


def test_isolated_secondary_dominant_is_not_supported_tonicisation():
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

    event = result["events"][0]

    assert event["type"] == "tonicisation"
    assert event["evidence_level"] == "isolated_cadence"
    assert event["target_tonic_bars"] == 1


def test_repeated_target_tonic_without_reinforcing_cadence_is_not_supported():
    progression = [
        make_chord("Cmaj7", 1),
        make_chord("D7", 2),
        make_chord("Gmaj7", 2),
        make_chord("Gmaj7", 3),
        make_chord("Dm7", 4),
    ]

    result = analyse_tonal_journey(
        progression,
        home_key="C",
        bar_count=4,
    )

    event = result["events"][0]

    assert event["type"] == "tonicisation"
    assert event["evidence_level"] == "isolated_cadence"
    assert event["target_tonic_bars"] == 2
    assert event["has_new_key_evidence"] is True


def test_reinforcing_cadence_produces_supported_tonicisation():
    progression = [
        make_chord("Cmaj7", 1),
        make_chord("D7", 2),
        make_chord("Gmaj7", 2),
        make_chord("D7", 3),
        make_chord("Gmaj7", 3),
        make_chord("Em7", 4),
        make_chord("Am7", 5),
    ]

    result = analyse_tonal_journey(
        progression,
        home_key="C",
        bar_count=5,
    )

    # Inspect the first D7 -> Gmaj7 resolution.
    event = next(
        event
        for event in result["events"]
        if event["bar_number"] == 2
    )

    assert event["type"] == "tonicisation"
    assert event["evidence_level"] == "supported_tonicisation"
    assert event["reinforcing_cadence"] is True
    assert event["target_tonic_bars"] >= 2
    assert event["target_scale_fit"] >= 0.60

def make_progression(bars):
    """Build a tonal-analysis progression from bar/chord pairs."""

    progression = []

    for bar_number, symbols in bars:
        for symbol in symbols:
            chord = parse_chord_symbol(symbol)

            progression.append({
                "symbol": symbol,
                "root_pitch_class": chord.root_pitch_class,
                "quality": chord.quality,
                "pitch_classes": list(
                    chord_to_pitch_classes(chord)
                ),
                "bar_number": bar_number,
            })

    return progression


def test_line_for_lyons_does_not_treat_a_minor_as_a_tonic_centre():
    progression = make_progression([
        (3, ["Bm7", "E7"]),
        (4, ["Am7", "D7"]),
        (5, ["Gmaj7", "E7"]),
        (6, ["Am7", "D7"]),
        (7, ["G6", "E7"]),
        (8, ["Am7", "D7"]),
        (9, ["G6"]),
    ])

    result = analyse_tonal_journey(
        progression=progression,
        home_key="G",
        bar_count=9,
    )

    a_minor_events = [
        event
        for event in result["events"]
        if (
            event["target_pitch_class"] == 9
            and event["target_mode"] == "minor"
        )
    ]

    assert a_minor_events

    assert all(
        event["functions_as_home_predominant"]
        for event in a_minor_events
    )

    assert all(
        event["evidence_level"] == "home_key_functional_resolution"
        for event in a_minor_events
    )

    assert not result["supported_tonicisation_episodes"]


def test_my_romance_preserves_genuine_a_minor_tonicisation():
    progression = make_progression([
        (4, ["Cmaj7", "E7"]),
        (5, ["Am7", "E7"]),
        (6, ["Am7", "A7"]),
        (7, ["Dm7", "G7"]),
        (8, ["Cmaj7", "C7"]),
    ])

    result = analyse_tonal_journey(
        progression=progression,
        home_key="C",
        bar_count=8,
    )

    a_minor_events = [
        event
        for event in result["events"]
        if (
            event["target_pitch_class"] == 9
            and event["target_mode"] == "minor"
        )
    ]

    assert a_minor_events

    assert any(
        not event["functions_as_home_predominant"]
        for event in a_minor_events
    )

    assert result["supported_tonicisation_episodes"]


def test_home_key_predominant_flag_is_false_for_relative_minor():
    progression = make_progression([
        (1, ["Cmaj7", "E7"]),
        (2, ["Am7", "E7"]),
        (3, ["Am7", "A7"]),
        (4, ["Dm7", "G7"]),
        (5, ["Cmaj7"]),
    ])

    result = analyse_tonal_journey(
        progression=progression,
        home_key="C",
        bar_count=5,
    )

    a_minor_events = [
        event
        for event in result["events"]
        if event["target_mode"] == "minor"
        and event["target_pitch_class"] == 9
    ]

    assert a_minor_events

    assert not any(
        event["functions_as_home_predominant"]
        for event in a_minor_events
    )


def test_repeated_minor_ii_v_i_supports_tonicisation():
    progression = [
        make_chord("Bbmaj7", 1),

        make_chord("Am7b5", 2),
        make_chord("D7b9", 2),
        make_chord("Gm6", 3),

        make_chord("Am7b5", 4),
        make_chord("D7b9", 4),
        make_chord("Gm6", 5),

        make_chord("Am7b5", 6),
        make_chord("D7b9", 6),
        make_chord("Gm6", 7),
    ]

    result = analyse_tonal_journey(
        progression,
        home_key="Bb",
        bar_count=7,
    )

    g_minor_events = [
        event for event in result["events"]
        if event["target_pitch_class"] == 7
        and event["target_mode"] == "minor"
    ]

    assert g_minor_events

    assert any(
        event["evidence_level"] == "supported_tonicisation"
        and event["repeated_minor_ii_v_i"] is True
        and event["minor_ii_v_i_count"] >= 2
        for event in g_minor_events
    )


def test_home_key_predominant_uses_the_local_ii_v_i_context():
    progression = [
        make_chord("A7", 1),
        make_chord("Am7", 2),
        make_chord("D7", 3),
        make_chord("Gmaj7", 4),
    ]

    result = _functions_as_home_key_predominant(
        progression=progression,
        target_index=1,
        target_root=9,
        target_mode="minor",
        home_root=7,
        home_mode="major",
    )

    assert result is True


def test_home_key_predominant_rejects_unrelated_following_chords():
    progression = [
        make_chord("A7", 1),
        make_chord("Am7", 2),
        make_chord("E7", 3),
        make_chord("Am7", 4),
    ]

    result = _functions_as_home_key_predominant(
        progression=progression,
        target_index=1,
        target_root=9,
        target_mode="minor",
        home_root=7,
        home_mode="major",
    )

    assert result is False

def test_tonal_event_preserves_section_metadata_in_episode():
    progression = [
        make_chord("Cmaj7", 1),
        make_chord("D7", 2),
        make_chord("Gmaj7", 2),
        make_chord("Gmaj7", 3),
        make_chord("Em7", 3),
        make_chord("Am7", 4),
        make_chord("D7", 4),
        make_chord("Gmaj7", 5),
    ]

    # Mark the first G major tonic chord as belonging to section B.
    progression[2]["section_label"] = "B"
    progression[2]["section_position"] = 0.25

    result = analyse_tonal_journey(
        progression,
        home_key="C",
        bar_count=5,
    )

    # Find the modulation event resolving to G major in bar 2.
    event = next(
        event
        for event in result["events"]
        if (
            event["target_pitch_class"] == 7
            and event["bar_number"] == 2
        )
    )

    # Check that the event retained its section metadata.
    assert event["section_label"] == "B"
    assert event["section_position"] == 0.25

    # Check that episode extraction retained it too.
    episode = next(
        episode
        for episode in result["episodes"]
        if episode["target_pitch_class"] == 7
    )

    assert episode["section_visits"] == [
        {
            "section_label": "B",
            "section_position": 0.25,
        }
    ]


def test_modulation_episode_preserves_full_event_boundaries():
    events = [
        {
            "type": "modulation",
            "target_key": "E",
            "target_pitch_class": 4,
            "target_mode": "major",
            "relative_interval": 7,
            "bar_number": 31,
            "end_bar": 38,
            "position": 0.5,
            "duration_bars": 8,
        },
    ]

    episodes = extract_tonal_episodes(events)

    assert len(episodes) == 1
    assert episodes[0]["start_bar"] == 31
    assert episodes[0]["end_bar"] == 38


def test_merged_modulation_episodes_extend_to_latest_event_end():
    events = [
        {
            "type": "modulation",
            "target_key": "E",
            "target_pitch_class": 4,
            "target_mode": "major",
            "relative_interval": 7,
            "bar_number": 10,
            "end_bar": 17,
            "position": 0.3,
        },
        {
            "type": "modulation",
            "target_key": "E",
            "target_pitch_class": 4,
            "target_mode": "major",
            "relative_interval": 7,
            "bar_number": 16,
            "end_bar": 23,
            "position": 0.5,
        },
    ]

    episodes = extract_tonal_episodes(events)

    assert len(episodes) == 1
    assert episodes[0]["start_bar"] == 10
    assert episodes[0]["end_bar"] == 23
    assert episodes[0]["event_count"] == 2


def test_mode_change_is_preserved_as_separate_tonal_episode():
    events = [
        {
            "type": "mode_change",
            "target_key": "G#",
            "target_pitch_class": 8,
            "target_mode": "minor",
            "relative_interval": 0,
            "bar_number": 1,
            "end_bar": 8,
            "position": 0.0,
        },
    ]

    episodes = extract_tonal_episodes(events)

    assert len(episodes) == 1
    assert episodes[0]["change_type"] == "mode_change"
    assert episodes[0]["target_pitch_class"] == 8
    assert episodes[0]["target_mode"] == "minor"
    assert episodes[0]["start_bar"] == 1
    assert episodes[0]["end_bar"] == 8
