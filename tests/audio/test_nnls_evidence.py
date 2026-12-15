import numpy as np
import pytest

from jazz_recogniser.audio.nnls_evidence import (
    PITCH_BINS,
    NNLSEvidence,
    _extract_matrix_output,
    _validate_nnls_evidence,
)


class FakeRealTime:
    """Small stand-in for Vamp's RealTime object."""

    def __init__(self, seconds):
        self.seconds = seconds

    def to_float(self):
        return self.seconds


def make_nnls_evidence(frame_count=5):
    times = np.arange(frame_count, dtype=np.float64) * 0.1

    activations = np.zeros(
        (frame_count, PITCH_BINS),
        dtype=np.float64,
    )

    return NNLSEvidence(
        activations=activations,
        times=times,
        sample_rate=22050,
        frame_step_seconds=0.1,
    )


def test_nnls_evidence_has_expected_dimensions():
    evidence = make_nnls_evidence()

    _validate_nnls_evidence(evidence)

    assert evidence.activations.shape == (5, 84)
    assert evidence.times.shape == (5,)


def test_nnls_evidence_accepts_nonzero_activations():
    evidence = make_nnls_evidence()

    evidence.activations[0, 45] = 1.5
    evidence.activations[1, 46] = 2.0

    _validate_nnls_evidence(evidence)

    assert evidence.activations[0, 45] == 1.5
    assert evidence.activations[1, 46] == 2.0


def test_nnls_evidence_rejects_incorrect_pitch_bin_count():
    evidence = make_nnls_evidence()

    invalid = NNLSEvidence(
        activations=np.zeros((5, 12)),
        times=evidence.times,
        sample_rate=evidence.sample_rate,
        frame_step_seconds=evidence.frame_step_seconds,
    )

    with pytest.raises(ValueError):
        _validate_nnls_evidence(invalid)


def test_nnls_evidence_rejects_empty_activations():
    evidence = NNLSEvidence(
        activations=np.zeros((0, PITCH_BINS)),
        times=np.array([], dtype=np.float64),
        sample_rate=22050,
        frame_step_seconds=0.1,
    )

    with pytest.raises(ValueError):
        _validate_nnls_evidence(evidence)


def test_nnls_evidence_rejects_negative_activations():
    evidence = make_nnls_evidence()
    evidence.activations[0, 0] = -1.0

    with pytest.raises(ValueError):
        _validate_nnls_evidence(evidence)


def test_nnls_evidence_rejects_non_finite_activations():
    evidence = make_nnls_evidence()
    evidence.activations[0, 0] = np.nan

    with pytest.raises(ValueError):
        _validate_nnls_evidence(evidence)


def test_nnls_evidence_rejects_mismatched_timestamp_count():
    evidence = make_nnls_evidence()

    invalid = NNLSEvidence(
        activations=evidence.activations,
        times=np.array([0.0, 0.1]),
        sample_rate=evidence.sample_rate,
        frame_step_seconds=evidence.frame_step_seconds,
    )

    with pytest.raises(ValueError):
        _validate_nnls_evidence(invalid)


def test_nnls_evidence_rejects_non_increasing_times():
    evidence = make_nnls_evidence()

    invalid = NNLSEvidence(
        activations=evidence.activations,
        times=np.array([0.0, 0.1, 0.2, 0.2, 0.4]),
        sample_rate=evidence.sample_rate,
        frame_step_seconds=evidence.frame_step_seconds,
    )

    with pytest.raises(ValueError):
        _validate_nnls_evidence(invalid)


def test_nnls_evidence_rejects_invalid_frame_interval():
    evidence = make_nnls_evidence()

    invalid = NNLSEvidence(
        activations=evidence.activations,
        times=evidence.times,
        sample_rate=evidence.sample_rate,
        frame_step_seconds=0.0,
    )

    with pytest.raises(ValueError):
        _validate_nnls_evidence(invalid)


def test_nnls_evidence_rejects_invalid_sample_rate():
    evidence = make_nnls_evidence()

    invalid = NNLSEvidence(
        activations=evidence.activations,
        times=evidence.times,
        sample_rate=0,
        frame_step_seconds=evidence.frame_step_seconds,
    )

    with pytest.raises(ValueError):
        _validate_nnls_evidence(invalid)


def test_extract_matrix_output_reads_nested_vamp_result():
    matrix = np.ones((10, PITCH_BINS), dtype=np.float32)

    collected = {
        "semitonespectrum": {
            "matrix": (
                FakeRealTime(0.092879819),
                matrix,
            )
        }
    }

    step, activations = _extract_matrix_output(collected)

    assert step == pytest.approx(0.092879819)
    assert activations.shape == (10, PITCH_BINS)

    np.testing.assert_array_equal(
        activations,
        matrix,
    )


def test_extract_matrix_output_reads_direct_vamp_result():
    matrix = np.ones((10, PITCH_BINS), dtype=np.float32)

    collected = {
        "matrix": (
            FakeRealTime(0.1),
            matrix,
        )
    }

    step, activations = _extract_matrix_output(collected)

    assert step == pytest.approx(0.1)
    assert activations.shape == (10, PITCH_BINS)


def test_extract_matrix_output_accepts_transposed_matrix():
    matrix = np.ones((PITCH_BINS, 10), dtype=np.float32)

    collected = {
        "matrix": (
            FakeRealTime(0.1),
            matrix,
        )
    }

    step, activations = _extract_matrix_output(collected)

    assert step == pytest.approx(0.1)
    assert activations.shape == (10, PITCH_BINS)


def test_extract_matrix_output_rejects_wrong_pitch_bin_count():
    matrix = np.ones((10, 12), dtype=np.float32)

    collected = {
        "matrix": (
            FakeRealTime(0.1),
            matrix,
        )
    }

    with pytest.raises(ValueError):
        _extract_matrix_output(collected)


def test_extract_matrix_output_rejects_missing_matrix():
    with pytest.raises(ValueError):
        _extract_matrix_output({})


def test_extract_matrix_output_rejects_invalid_frame_interval():
    matrix = np.ones((10, PITCH_BINS), dtype=np.float32)

    collected = {
        "matrix": (
            FakeRealTime(0.0),
            matrix,
        )
    }

    with pytest.raises(ValueError):
        _extract_matrix_output(collected)