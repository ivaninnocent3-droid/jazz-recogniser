import numpy as np
import pytest

from jazz_recogniser.audio.pitch_evidence import (
    FREQUENCY_BINS,
    PITCH_BINS,
    FrequencyEvidence,
    PitchEvidence,
    build_pitch_evidence,
    build_temporal_evidence,
)


def make_frequency_evidence(frame_count=5):
    times = np.arange(frame_count, dtype=np.float64) * 0.01

    magnitudes = np.zeros(
        (FREQUENCY_BINS, frame_count),
        dtype=np.float64,
    )

    frequencies = np.geomspace(
        32.7,
        7900.0,
        FREQUENCY_BINS,
    )

    return FrequencyEvidence(
        magnitudes=magnitudes,
        frequencies=frequencies,
        times=times,
    )


def make_pitch_evidence(frame_count=5):
    times = np.arange(frame_count, dtype=np.float64) * 0.1

    strengths = np.zeros(
        (PITCH_BINS, frame_count),
        dtype=np.float64,
    )

    offsets = np.zeros_like(strengths)

    return PitchEvidence(
        strengths=strengths,
        mean_frequency_offsets_cents=offsets,
        times=times,
    )


def test_frequency_evidence_has_expected_dimensions():
    evidence = make_frequency_evidence()

    assert evidence.magnitudes.shape == (252, 5)
    assert evidence.frequencies.shape == (252,)
    assert evidence.times.shape == (5,)


def test_pitch_evidence_has_expected_dimensions():
    frequency_evidence = make_frequency_evidence()

    result = build_pitch_evidence(frequency_evidence)

    assert result.strengths.shape == (85, 5)
    assert result.mean_frequency_offsets_cents.shape == (85, 5)


def test_exact_semitone_frequency_is_assigned_to_one_pitch():
    evidence = make_frequency_evidence()

    # C1 is pitch index 0.
    # A4 is 45 semitones above C1.
    a4_frequency_bin = 45 * 3

    evidence.magnitudes[a4_frequency_bin, :] = 1.0

    result = build_pitch_evidence(evidence)

    np.testing.assert_allclose(
        result.strengths[45],
        1.0,
    )

    assert np.all(result.strengths[44] == 0)
    assert np.all(result.strengths[46] == 0)


def test_intermediate_frequency_is_softly_distributed():
    evidence = make_frequency_evidence()

    # One-third of the way from A4 to A#4.
    a4_intermediate_bin = 45 * 3 + 1

    evidence.magnitudes[a4_intermediate_bin, :] = 3.0

    result = build_pitch_evidence(evidence)

    np.testing.assert_allclose(
        result.strengths[45],
        2.0,
    )

    np.testing.assert_allclose(
        result.strengths[46],
        1.0,
    )


def test_pitch_aggregation_preserves_total_magnitude():
    evidence = make_frequency_evidence()

    rng = np.random.default_rng(42)

    evidence.magnitudes[:] = rng.random(
        evidence.magnitudes.shape
    )

    result = build_pitch_evidence(evidence)

    np.testing.assert_allclose(
        result.strengths.sum(axis=0),
        evidence.magnitudes.sum(axis=0),
    )


def test_pitch_aggregation_does_not_modify_frequency_evidence():
    evidence = make_frequency_evidence()

    evidence.magnitudes[135, :] = 2.0
    original = evidence.magnitudes.copy()

    build_pitch_evidence(evidence)

    np.testing.assert_array_equal(
        evidence.magnitudes,
        original,
    )


def test_silent_frequency_evidence_produces_zero_pitch_evidence():
    evidence = make_frequency_evidence()

    result = build_pitch_evidence(evidence)

    assert np.all(result.strengths == 0)
    assert np.all(result.mean_frequency_offsets_cents == 0)


def test_pitch_evidence_rejects_incorrect_shape():
    evidence = make_pitch_evidence()

    invalid = PitchEvidence(
        strengths=np.zeros((12, 5)),
        mean_frequency_offsets_cents=np.zeros((12, 5)),
        times=evidence.times,
    )

    with pytest.raises(ValueError):
        build_temporal_evidence(invalid)


def test_temporal_evidence_has_expected_dimensions():
    evidence = make_pitch_evidence()

    evidence.strengths[45, :] = 1.0
    evidence.strengths[48, :] = 0.5

    result = build_temporal_evidence(evidence)

    assert result.magnitudes.shape == (85, 5)
    assert result.relative_strengths.shape == (85, 5)
    assert result.attacks.shape == (85, 5)
    assert result.decays.shape == (85, 5)
    assert result.persistence.shape == (85, 5)


def test_relative_strengths_sum_to_one_in_active_frames():
    evidence = make_pitch_evidence()

    evidence.strengths[45, :] = 1.0
    evidence.strengths[48, :] = 1.0

    result = build_temporal_evidence(evidence)

    np.testing.assert_allclose(
        result.relative_strengths.sum(axis=0),
        1.0,
    )


def test_silent_frames_remain_zero():
    evidence = make_pitch_evidence()

    result = build_temporal_evidence(evidence)

    assert np.all(result.relative_strengths == 0)
    assert np.all(result.attacks == 0)
    assert np.all(result.decays == 0)
    assert np.all(result.persistence == 0)


def test_attack_is_detected_when_relative_strength_increases():
    evidence = make_pitch_evidence(frame_count=4)

    evidence.strengths[45] = [0.0, 1.0, 1.0, 1.0]
    evidence.strengths[48] = [1.0, 1.0, 1.0, 1.0]

    result = build_temporal_evidence(evidence)

    assert result.attacks[45, 1] > 0
    assert result.decays[45, 1] == 0


def test_decay_is_detected_when_relative_strength_decreases():
    evidence = make_pitch_evidence(frame_count=4)

    evidence.strengths[45] = [1.0, 0.0, 0.0, 0.0]
    evidence.strengths[48] = [1.0, 1.0, 1.0, 1.0]

    result = build_temporal_evidence(evidence)

    assert result.decays[45, 1] > 0
    assert result.attacks[45, 1] == 0


def test_sustained_pitch_has_stable_persistence():
    evidence = make_pitch_evidence(frame_count=10)

    evidence.strengths[45, :] = 1.0

    result = build_temporal_evidence(
        evidence,
        persistence_window_seconds=0.3,
    )

    np.testing.assert_allclose(
        result.persistence[45],
        1.0,
    )


def test_persistence_window_must_be_positive():
    evidence = make_pitch_evidence()

    with pytest.raises(ValueError):
        build_temporal_evidence(
            evidence,
            persistence_window_seconds=0,
        )


def test_temporal_analysis_requires_multiple_frames():
    evidence = make_pitch_evidence(frame_count=1)

    with pytest.raises(ValueError):
        build_temporal_evidence(evidence)


def test_pitch_evidence_rejects_non_increasing_times():
    evidence = make_pitch_evidence()

    invalid = PitchEvidence(
        strengths=evidence.strengths,
        mean_frequency_offsets_cents=(
            evidence.mean_frequency_offsets_cents
        ),
        times=np.array([0.0, 0.1, 0.2, 0.2, 0.4]),
    )

    with pytest.raises(ValueError):
        build_temporal_evidence(invalid)