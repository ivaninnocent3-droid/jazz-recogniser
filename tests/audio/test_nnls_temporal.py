import numpy as np
import pytest

from jazz_recogniser.audio.nnls_evidence import (
    PITCH_BINS,
    NNLSEvidence,
)
from jazz_recogniser.audio.nnls_temporal import (
    NNLSTemporalEvidence,
    _calculate_persistence,
    build_nnls_temporal_evidence,
)


def make_nnls_evidence(frame_count=5):
    frame_step_seconds = 0.1

    times = (
        np.arange(frame_count, dtype=np.float64)
        * frame_step_seconds
    )

    activations = np.zeros(
        (frame_count, PITCH_BINS),
        dtype=np.float64,
    )

    return NNLSEvidence(
        activations=activations,
        times=times,
        sample_rate=22050,
        frame_step_seconds=frame_step_seconds,
    )


def test_temporal_evidence_has_expected_dimensions():
    evidence = make_nnls_evidence()

    result = build_nnls_temporal_evidence(evidence)

    assert isinstance(result, NNLSTemporalEvidence)

    assert result.activations.shape == (5, 84)
    assert result.relative_strengths.shape == (5, 84)
    assert result.pitch_changes_per_second.shape == (5, 84)
    assert result.attacks.shape == (5, 84)
    assert result.decays.shape == (5, 84)
    assert result.persistence.shape == (5, 84)
    assert result.times.shape == (5,)


def test_original_activations_are_preserved():
    evidence = make_nnls_evidence()

    evidence.activations[0, 45] = 2.0
    evidence.activations[1, 46] = 3.0

    original = evidence.activations.copy()

    result = build_nnls_temporal_evidence(evidence)

    np.testing.assert_array_equal(
        result.activations,
        original,
    )

    np.testing.assert_array_equal(
        evidence.activations,
        original,
    )


def test_relative_strengths_sum_to_one_in_active_frames():
    evidence = make_nnls_evidence()

    evidence.activations[0, 10] = 1.0
    evidence.activations[0, 20] = 1.0
    evidence.activations[0, 30] = 2.0

    evidence.activations[1, 10] = 3.0
    evidence.activations[1, 20] = 1.0

    result = build_nnls_temporal_evidence(evidence)

    np.testing.assert_allclose(
        result.relative_strengths[:2].sum(axis=1),
        1.0,
    )


def test_relative_strengths_preserve_proportions():
    evidence = make_nnls_evidence()

    evidence.activations[0, 10] = 2.0
    evidence.activations[0, 20] = 1.0
    evidence.activations[0, 30] = 1.0

    result = build_nnls_temporal_evidence(evidence)

    assert result.relative_strengths[0, 10] == pytest.approx(0.5)
    assert result.relative_strengths[0, 20] == pytest.approx(0.25)
    assert result.relative_strengths[0, 30] == pytest.approx(0.25)


def test_silent_frames_remain_zero():
    evidence = make_nnls_evidence()

    result = build_nnls_temporal_evidence(evidence)

    assert np.all(result.relative_strengths == 0)
    assert np.all(result.pitch_changes_per_second == 0)
    assert np.all(result.attacks == 0)
    assert np.all(result.decays == 0)
    assert np.all(result.persistence == 0)


def test_pitch_change_is_calculated_per_second():
    evidence = make_nnls_evidence(frame_count=3)

    # Pitch 45 gains relative strength from 0 to 0.5.
    evidence.activations[:, 45] = [0.0, 1.0, 1.0]

    # Pitch 46 remains active, so pitch 45's relative
    # strength changes from 0 to 0.5 and then remains there.
    evidence.activations[:, 46] = [1.0, 1.0, 1.0]

    result = build_nnls_temporal_evidence(evidence)

    # At t=0.1, pitch 45 changes from 0 to 0.5
    # over 0.1 seconds: rate = 5.0 per second.
    assert result.pitch_changes_per_second[1, 45] == pytest.approx(5.0)

    # At t=0.2, its relative strength remains unchanged.
    assert result.pitch_changes_per_second[2, 45] == pytest.approx(0.0)


def test_first_frame_has_no_pitch_change():
    evidence = make_nnls_evidence()

    evidence.activations[:, 45] = [1.0, 2.0, 3.0, 4.0, 5.0]

    result = build_nnls_temporal_evidence(evidence)

    assert np.all(
        result.pitch_changes_per_second[0] == 0
    )


def test_attack_is_detected_when_relative_strength_increases():
    evidence = make_nnls_evidence(frame_count=4)

    evidence.activations[:, 45] = [0.0, 1.0, 1.0, 1.0]
    evidence.activations[:, 46] = [1.0, 1.0, 1.0, 1.0]

    result = build_nnls_temporal_evidence(evidence)

    assert result.attacks[1, 45] > 0
    assert result.decays[1, 45] == 0


def test_decay_is_detected_when_relative_strength_decreases():
    evidence = make_nnls_evidence(frame_count=4)

    evidence.activations[:, 45] = [1.0, 0.0, 0.0, 0.0]
    evidence.activations[:, 46] = [1.0, 1.0, 1.0, 1.0]

    result = build_nnls_temporal_evidence(evidence)

    assert result.decays[1, 45] > 0
    assert result.attacks[1, 45] == 0


def test_attacks_and_decays_are_non_negative():
    evidence = make_nnls_evidence()

    rng = np.random.default_rng(42)

    evidence.activations[:] = rng.random(
        evidence.activations.shape
    )

    result = build_nnls_temporal_evidence(evidence)

    assert np.all(result.attacks >= 0)
    assert np.all(result.decays >= 0)


def test_pitch_changes_equal_attacks_minus_decays():
    evidence = make_nnls_evidence()

    rng = np.random.default_rng(42)

    evidence.activations[:] = rng.random(
        evidence.activations.shape
    )

    result = build_nnls_temporal_evidence(evidence)

    np.testing.assert_allclose(
        result.pitch_changes_per_second,
        result.attacks - result.decays,
    )


def test_multiple_pitch_changes_are_retained_simultaneously():
    evidence = make_nnls_evidence(frame_count=3)

    # Pitch 40 becomes relatively stronger.
    evidence.activations[:, 40] = [0.0, 2.0, 2.0]

    # Pitch 50 becomes relatively weaker.
    evidence.activations[:, 50] = [2.0, 0.0, 0.0]

    result = build_nnls_temporal_evidence(evidence)

    assert result.attacks[1, 40] > 0
    assert result.decays[1, 50] > 0


def test_sustained_pitch_has_stable_persistence():
    evidence = make_nnls_evidence(frame_count=10)

    evidence.activations[:, 45] = 1.0

    result = build_nnls_temporal_evidence(
        evidence,
        persistence_window_seconds=0.3,
    )

    np.testing.assert_allclose(
        result.persistence[:, 45],
        1.0,
    )


def test_persistence_is_lower_for_intermittent_activity():
    evidence = make_nnls_evidence(frame_count=9)

    evidence.activations[:, 45] = [
        1.0, 1.0, 1.0,
        0.0, 0.0, 0.0,
        1.0, 1.0, 1.0,
    ]

    evidence.activations[:, 46] = 1.0

    result = build_nnls_temporal_evidence(
        evidence,
        persistence_window_seconds=0.3,
    )

    assert result.persistence[4, 45] < 0.5
    assert result.persistence[0, 45] > result.persistence[4, 45]


def test_persistence_is_a_moving_average():
    strengths = np.array(
        [
            [1.0],
            [1.0],
            [0.0],
            [0.0],
            [0.0],
        ]
    )

    result = _calculate_persistence(
        relative_strengths=strengths,
        frame_step_seconds=0.1,
        window_seconds=0.3,
    )

    # A three-frame centred average:
    # frame 0: (1 + 1 + 1) / 3
    # frame 1: (1 + 1 + 0) / 3
    # frame 2: (1 + 0 + 0) / 3
    # frame 3: (0 + 0 + 0) / 3
    # frame 4: (0 + 0 + 0) / 3
    np.testing.assert_allclose(
        result[:, 0],
        [
            1.0,
            2.0 / 3.0,
            1.0 / 3.0,
            0.0,
            0.0,
        ],
    )


def test_persistence_window_must_be_positive():
    evidence = make_nnls_evidence()

    with pytest.raises(ValueError):
        build_nnls_temporal_evidence(
            evidence,
            persistence_window_seconds=0,
        )


def test_persistence_window_must_be_finite():
    evidence = make_nnls_evidence()

    with pytest.raises(ValueError):
        build_nnls_temporal_evidence(
            evidence,
            persistence_window_seconds=np.inf,
        )


def test_temporal_analysis_requires_multiple_frames():
    evidence = make_nnls_evidence(frame_count=1)

    with pytest.raises(ValueError):
        build_nnls_temporal_evidence(evidence)


def test_rejects_incorrect_pitch_bin_count():
    evidence = make_nnls_evidence()

    invalid = NNLSEvidence(
        activations=np.zeros((5, 12)),
        times=evidence.times,
        sample_rate=evidence.sample_rate,
        frame_step_seconds=evidence.frame_step_seconds,
    )

    with pytest.raises(ValueError):
        build_nnls_temporal_evidence(invalid)


def test_rejects_negative_activations():
    evidence = make_nnls_evidence()

    evidence.activations[0, 0] = -1.0

    with pytest.raises(ValueError):
        build_nnls_temporal_evidence(evidence)


def test_rejects_non_finite_activations():
    evidence = make_nnls_evidence()

    evidence.activations[0, 0] = np.nan

    with pytest.raises(ValueError):
        build_nnls_temporal_evidence(evidence)


def test_rejects_non_increasing_times():
    evidence = make_nnls_evidence()

    invalid = NNLSEvidence(
        activations=evidence.activations,
        times=np.array([0.0, 0.1, 0.2, 0.2, 0.4]),
        sample_rate=evidence.sample_rate,
        frame_step_seconds=evidence.frame_step_seconds,
    )

    with pytest.raises(ValueError):
        build_nnls_temporal_evidence(invalid)


def test_rejects_mismatched_frame_interval():
    evidence = make_nnls_evidence()

    invalid = NNLSEvidence(
        activations=evidence.activations,
        times=evidence.times,
        sample_rate=evidence.sample_rate,
        frame_step_seconds=0.2,
    )

    with pytest.raises(ValueError):
        build_nnls_temporal_evidence(invalid)