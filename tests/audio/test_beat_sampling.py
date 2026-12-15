
import numpy as np
import pytest

from jazz_recogniser.audio.features import AudioFeatures
from jazz_recogniser.audio.beat_sampling import (
    sample_harmonic_features,
)


def make_features(frame_count=101, frame_step=0.1):
    times = np.arange(frame_count) * frame_step

    # Seven octaves, twelve pitch classes.
    cqt = np.zeros((84, frame_count))

    # Simulate C major: C, E, G.
    cqt[[0, 4, 7], :] = np.log1p(1.0)

    chroma = np.zeros((12, frame_count))
    chroma[[0, 4, 7], :] = 1.0 / 3.0

    return AudioFeatures(
        sample_rate=22050,
        hop_length=round(frame_step * 22050),
        cqt=cqt,
        chroma=chroma,
        pitch_relationships=np.zeros((12, 12, frame_count)),
        times=times,
    )


def test_generates_beat_and_half_beat_samples():
    features = make_features()

    beat_times = np.array([1.0, 2.0, 3.0])

    samples = sample_harmonic_features(
        features,
        beat_times,
    )

    assert len(samples) == 5

    assert [
        sample.subdivision for sample in samples
    ] == [
        "beat",
        "half_beat",
        "beat",
        "half_beat",
        "beat",
    ]

    np.testing.assert_allclose(
        [sample.time_seconds for sample in samples],
        [1.0, 1.5, 2.0, 2.5, 3.0],
    )


def test_samples_retain_c_major_pitch_evidence():
    features = make_features()

    samples = sample_harmonic_features(
        features,
        np.array([1.0, 2.0]),
    )

    for sample in samples:
        assert sample.chroma.shape == (12,)

        assert sample.chroma[0] > 0
        assert sample.chroma[4] > 0
        assert sample.chroma[7] > 0

        assert sample.activity > 0


def test_samples_retain_octave_information():
    features = make_features()

    samples = sample_harmonic_features(
        features,
        np.array([1.0, 2.0]),
    )

    assert samples[0].cqt.shape == (84,)


def test_relationships_have_correct_shape():
    features = make_features()

    samples = sample_harmonic_features(
        features,
        np.array([1.0, 2.0]),
    )

    assert samples[0].pitch_relationships.shape == (12, 12)


def test_original_features_are_not_modified():
    features = make_features()

    original_cqt = features.cqt.copy()
    original_chroma = features.chroma.copy()

    sample_harmonic_features(
        features,
        np.array([1.0, 2.0]),
    )

    np.testing.assert_array_equal(features.cqt, original_cqt)
    np.testing.assert_array_equal(features.chroma, original_chroma)


def test_invalid_beat_times_are_rejected():
    features = make_features()

    with pytest.raises(ValueError):
        sample_harmonic_features(
            features,
            np.array([1.0, 1.0, 2.0]),
        )


def test_empty_beat_times_are_rejected():
    features = make_features()

    with pytest.raises(ValueError):
        sample_harmonic_features(
            features,
            np.array([]),
        )
