
import numpy as np
import pytest

from jazz_recogniser.audio.features import AudioFeatures
from jazz_recogniser.audio.chord_evidence import (
    analyse_audio_features,
    build_chord_templates,
    rank_chords_for_chroma,
)


def test_chord_templates_cover_all_twelve_roots():
    templates = build_chord_templates()

    roots = {
        template.root_pitch_class
        for template in templates
    }

    assert roots == set(range(12))


def test_c_major_chroma_ranks_c_major_first():
    chroma = np.zeros(12)

    # C major: C, E, G
    chroma[[0, 4, 7]] = 1.0

    results = rank_chords_for_chroma(chroma)

    assert results
    assert results[0]["symbol"] == "C"
    assert results[0]["root_pitch_class"] == 0


def test_transposed_chroma_ranks_transposed_chord_first():
    chroma = np.zeros(12)

    # C major, transposed upwards by two semitones: D, F#, A
    chroma[[2, 6, 9]] = 1.0

    results = rank_chords_for_chroma(chroma)

    assert results
    assert results[0]["symbol"] == "D"
    assert results[0]["root_pitch_class"] == 2


def test_silent_chroma_returns_no_candidates():
    results = rank_chords_for_chroma(np.zeros(12))

    assert results == []


def test_invalid_chroma_shape_is_rejected():
    with pytest.raises(ValueError):
        rank_chords_for_chroma(np.zeros(10))


def test_negative_chroma_is_rejected():
    chroma = np.ones(12)
    chroma[0] = -1.0

    with pytest.raises(ValueError):
        rank_chords_for_chroma(chroma)


def test_top_n_limits_number_of_candidates():
    chroma = np.ones(12)

    results = rank_chords_for_chroma(
        chroma,
        top_n=3,
    )

    assert len(results) == 3


def test_audio_analysis_returns_overlapping_windows():
    frame_count = 40

    chroma = np.zeros((12, frame_count))
    chroma[[0, 4, 7], :] = 1.0 / 3.0

    cqt = np.ones((84, frame_count))

    times = np.arange(frame_count) * 0.1

    features = AudioFeatures(
        sample_rate=22050,
        hop_length=2205,
        cqt=cqt,
        chroma=chroma,
        pitch_relationships=np.zeros((12, 12, frame_count)),
        times=times,
    )

    result = analyse_audio_features(
        features,
        window_seconds=1.0,
        hop_seconds=0.5,
        top_n=3,
    )

    assert result["window_count"] > 1
    assert result["windows"][0]["candidates"][0]["symbol"] == "C"

    first_start = result["windows"][0]["start_seconds"]
    second_start = result["windows"][1]["start_seconds"]

    assert second_start > first_start


def test_silent_audio_windows_have_no_chord_candidates():
    frame_count = 20

    features = AudioFeatures(
        sample_rate=22050,
        hop_length=512,
        cqt=np.zeros((84, frame_count)),
        chroma=np.zeros((12, frame_count)),
        pitch_relationships=np.zeros((12, 12, frame_count)),
        times=np.arange(frame_count) * 512 / 22050,
    )

    result = analyse_audio_features(features)

    assert result["windows"]

    for window in result["windows"]:
        assert window["candidates"] == []
        assert window["active"] is False
