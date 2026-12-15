
import numpy as np
import pytest

from jazz_recogniser.audio.features import AudioFeatures
from jazz_recogniser.audio.voice_leading import (
    analyse_voice_leading_features,
    midi_note_name,
    _match_pitch_activity,
)


FIRST_MIDI_NOTE = 24
PITCH_BIN_COUNT = 84


def make_features(
    pitch_events,
    frame_count=20,
    frame_step=0.1,
):
    """
    Build synthetic CQT features.

    pitch_events maps MIDI note numbers to frame ranges and
    magnitudes. For example:

        {60: [(0, 10, 1.0)]}

    means C4 is active in frames 0 to 9.
    """

    times = np.arange(frame_count) * frame_step
    magnitudes = np.zeros(
        (PITCH_BIN_COUNT, frame_count),
        dtype=np.float64,
    )

    for midi_note, events in pitch_events.items():
        index = midi_note - FIRST_MIDI_NOTE

        for start, end, magnitude in events:
            magnitudes[index, start:end] = magnitude

    return AudioFeatures(
        sample_rate=22050,
        hop_length=round(frame_step * 22050),
        cqt=np.log1p(magnitudes),
        chroma=np.zeros((12, frame_count)),
        pitch_relationships=np.zeros(
            (12, 12, frame_count)
        ),
        times=times,
    )


def test_midi_note_names():
    assert midi_note_name(24) == "C1"
    assert midi_note_name(60) == "C4"
    assert midi_note_name(61) == "C#4"
    assert midi_note_name(69) == "A4"
    assert midi_note_name(107) == "B7"


def test_identical_pitch_profiles_are_stationary():
    profile = np.zeros(PITCH_BIN_COUNT)
    profile[60 - FIRST_MIDI_NOTE] = 1.0

    result = _match_pitch_activity(
        previous_profile=profile,
        current_profile=profile.copy(),
        movement_temperature=3.0,
    )

    assert result["profile_change"] == pytest.approx(0.0)
    assert result["stationary_activity"] == pytest.approx(1.0)
    assert result["moving_activity"] == pytest.approx(0.0)
    assert result["new_activity"] == pytest.approx(0.0)
    assert result["released_activity"] == pytest.approx(0.0)

    assert result["movements"][0]["from_note"] == "C4"
    assert result["movements"][0]["to_note"] == "C4"


def test_semitone_movement_is_detected():
    previous = np.zeros(PITCH_BIN_COUNT)
    current = np.zeros(PITCH_BIN_COUNT)

    previous[60 - FIRST_MIDI_NOTE] = 1.0
    current[61 - FIRST_MIDI_NOTE] = 1.0

    result = _match_pitch_activity(
        previous,
        current,
        movement_temperature=3.0,
    )

    assert result["moving_activity"] == pytest.approx(1.0)
    assert result["stationary_activity"] == pytest.approx(0.0)

    movement = result["movements"][0]

    assert movement["from_note"] == "C4"
    assert movement["to_note"] == "C#4"
    assert movement["interval_semitones"] == 1


def test_new_pitch_activity_is_reported():
    previous = np.zeros(PITCH_BIN_COUNT)
    current = np.zeros(PITCH_BIN_COUNT)

    previous[60 - FIRST_MIDI_NOTE] = 1.0

    # C4 remains, while G4 enters.
    current[60 - FIRST_MIDI_NOTE] = 0.5
    current[67 - FIRST_MIDI_NOTE] = 0.5

    result = _match_pitch_activity(
        previous,
        current,
        movement_temperature=3.0,
    )

    assert result["stationary_activity"] == pytest.approx(0.5)
    assert result["new_activity"] == pytest.approx(0.5)

    assert result["new_notes"][0]["note"] == "G4"


def test_disappearing_pitch_activity_is_reported():
    previous = np.zeros(PITCH_BIN_COUNT)
    current = np.zeros(PITCH_BIN_COUNT)

    previous[60 - FIRST_MIDI_NOTE] = 0.5
    previous[67 - FIRST_MIDI_NOTE] = 0.5

    current[60 - FIRST_MIDI_NOTE] = 1.0

    result = _match_pitch_activity(
        previous,
        current,
        movement_temperature=3.0,
    )

    assert result["released_activity"] == pytest.approx(0.5)
    assert result["released_notes"][0]["note"] == "G4"


def test_silence_produces_no_pitch_movements():
    profile = np.zeros(PITCH_BIN_COUNT)

    result = _match_pitch_activity(
        profile,
        profile.copy(),
        movement_temperature=3.0,
    )

    assert result["matched_activity"] == 0.0
    assert result["moving_activity"] == 0.0
    assert result["stationary_activity"] == 0.0
    assert result["new_activity"] == 0.0
    assert result["released_activity"] == 0.0
    assert result["movements"] == []


def test_analysis_preserves_all_84_pitch_bins():
    features = make_features(
        {
            60: [(0, 20, 1.0)],
            64: [(0, 20, 0.8)],
            67: [(0, 20, 0.6)],
        }
    )

    result = analyse_voice_leading_features(
        features,
        window_seconds=0.5,
        hop_seconds=0.5,
    )

    assert result["cqt_bins"] == 84

    for window in result["windows"]:
        assert len(window["note_profile"]) == 84
        assert len(window["pitch_class_profile"]) == 12


def test_analysis_detects_a_change_between_windows():
    features = make_features(
        {
            60: [(0, 10, 1.0)],
            61: [(10, 20, 1.0)],
        }
    )

    result = analyse_voice_leading_features(
        features,
        window_seconds=0.5,
        hop_seconds=0.5,
    )

    assert len(result["windows"]) == 4
    assert len(result["transitions"]) == 3

    # The first transition is between two C4 windows.
    # The second is where the pitch changes from C4 to C#4.
    transition = result["transitions"][1]

    assert transition["moving_activity"] > 0
    assert transition["profile_change"] > 0

    movement = next(
        movement
        for movement in transition["movements"]
        if movement["activity"] > 0
    )

    assert movement["from_note"] == "C4"
    assert movement["to_note"] == "C#4"

def test_windows_cover_the_end_of_the_recording():
    features = make_features(
        {60: [(0, 20, 1.0)]},
        frame_count=20,
    )

    result = analyse_voice_leading_features(
        features,
        window_seconds=0.5,
        hop_seconds=0.3,
    )

    last_window = result["windows"][-1]

    assert last_window["end_seconds"] == pytest.approx(2.0)


def test_octave_changes_are_retained():
    previous = np.zeros(PITCH_BIN_COUNT)
    current = np.zeros(PITCH_BIN_COUNT)

    previous[60 - FIRST_MIDI_NOTE] = 1.0
    current[72 - FIRST_MIDI_NOTE] = 1.0

    result = _match_pitch_activity(
        previous,
        current,
        movement_temperature=3.0,
    )

    movement = result["movements"][0]

    assert movement["from_note"] == "C4"
    assert movement["to_note"] == "C5"
    assert movement["interval_semitones"] == 12


def test_invalid_window_parameters_are_rejected():
    features = make_features(
        {60: [(0, 20, 1.0)]}
    )

    with pytest.raises(ValueError):
        analyse_voice_leading_features(
            features,
            window_seconds=0,
        )

    with pytest.raises(ValueError):
        analyse_voice_leading_features(
            features,
            hop_seconds=0,
        )


def test_invalid_movement_temperature_is_rejected():
    features = make_features(
        {60: [(0, 20, 1.0)]}
    )

    with pytest.raises(ValueError):
        analyse_voice_leading_features(
            features,
            movement_temperature=0,
        )
