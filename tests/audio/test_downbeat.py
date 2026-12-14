
import numpy as np
import pytest

from jazz_recogniser.audio.downbeat import (
    _confidence_from_margin,
    _standardise_phase_scores,
    estimate_downbeat_phase,
)
from jazz_recogniser.audio.features import AudioFeatures


def make_features(duration=10.0, frame_step=0.01):
    times = np.arange(0.0, duration, frame_step)

    cqt = np.zeros((84, len(times)), dtype=np.float64)

    chroma = np.zeros((12, len(times)), dtype=np.float64)
    chroma[0, :] = 1.0

    relationships = np.zeros(
        (12, 12, len(times)),
        dtype=np.float64,
    )

    return AudioFeatures(
        sample_rate=22050,
        hop_length=512,
        cqt=cqt,
        chroma=chroma,
        pitch_relationships=relationships,
        times=times,
    )


def test_standardise_phase_scores_centres_values():
    result = _standardise_phase_scores(
        np.array([1.0, 2.0, 3.0, 4.0])
    )

    assert np.mean(result) == pytest.approx(0.0)
    assert np.std(result) == pytest.approx(1.0)


def test_equal_phase_scores_remain_zero():
    result = _standardise_phase_scores(
        np.array([2.0, 2.0, 2.0, 2.0])
    )

    np.testing.assert_array_equal(
        result,
        np.zeros(4),
    )


def test_confidence_labels_use_score_margin():
    assert _confidence_from_margin(0.1) == "low"
    assert _confidence_from_margin(0.5) == "moderate"
    assert _confidence_from_margin(1.0) == "strong"


def test_onset_strength_can_identify_phase_two():
    beat_times = np.arange(0.1, 8.1, 0.5)

    strengths = np.zeros(len(beat_times))
    strengths[[3, 7, 11, 15]] = 10.0

    features = make_features(duration=9.0)

    result = estimate_downbeat_phase(
        beat_times=beat_times,
        beat_strengths=strengths,
        features=features,
    )

    assert result[0].first_beat_in_bar == 2


def test_constant_evidence_does_not_favour_a_phase():
    beat_times = np.arange(0.1, 8.1, 0.5)
    strengths = np.ones(len(beat_times))

    features = make_features(duration=9.0)

    result = estimate_downbeat_phase(
        beat_times=beat_times,
        beat_strengths=strengths,
        features=features,
    )

    scores = [phase.score for phase in result]

    np.testing.assert_allclose(
        scores,
        np.zeros(4),
        atol=1e-10,
    )


def test_too_few_beats_are_rejected():
    beat_times = np.arange(0.1, 3.1, 0.5)
    strengths = np.ones(len(beat_times))

    with pytest.raises(ValueError):
        estimate_downbeat_phase(
            beat_times=beat_times,
            beat_strengths=strengths,
            features=make_features(),
        )


def test_mismatched_beat_strengths_are_rejected():
    beat_times = np.arange(0.1, 8.1, 0.5)
    strengths = np.ones(len(beat_times) - 1)

    with pytest.raises(ValueError):
        estimate_downbeat_phase(
            beat_times=beat_times,
            beat_strengths=strengths,
            features=make_features(),
        )


def test_invalid_feature_chroma_shape_is_rejected():
    features = make_features()

    invalid_features = AudioFeatures(
        sample_rate=features.sample_rate,
        hop_length=features.hop_length,
        cqt=features.cqt,
        chroma=np.zeros((10, features.chroma.shape[1])),
        pitch_relationships=features.pitch_relationships,
        times=features.times,
    )

    with pytest.raises(ValueError):
        estimate_downbeat_phase(
            beat_times=np.arange(0.1, 8.1, 0.5),
            beat_strengths=np.ones(16),
            features=invalid_features,
        )
