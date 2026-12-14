
import numpy as np
import pytest

from jazz_recogniser.audio.features import (
    build_pitch_relationships,
    normalise_chroma,
    transpose_chroma,
    transpose_relationships,
)


def test_normalise_chroma_normalises_each_frame():
    chroma = np.array([
        [1.0, 2.0],
        [1.0, 2.0],
    ] + [[0.0, 0.0]] * 10)

    result = normalise_chroma(chroma)

    np.testing.assert_allclose(
        result.sum(axis=0),
        [1.0, 1.0],
    )


def test_silent_frames_remain_zero():
    chroma = np.zeros((12, 5))

    result = normalise_chroma(chroma)

    assert np.all(result == 0)


def test_pitch_relationships_are_pairwise_products():
    chroma = np.zeros((12, 1))
    chroma[0, 0] = 1.0
    chroma[4, 0] = 1.0

    result = build_pitch_relationships(chroma)

    expected = np.zeros((12, 12))

    expected[0, 0] = 0.25
    expected[0, 4] = 0.25
    expected[4, 0] = 0.25
    expected[4, 4] = 0.25

    np.testing.assert_allclose(
        result[:, :, 0],
        expected,
    )


@pytest.mark.parametrize("shift", range(12))
def test_transposition_shifts_chroma(shift):
    chroma = np.random.default_rng(42).random((12, 20))

    original = transpose_chroma(chroma, shift)
    expected = np.roll(chroma, shift, axis=0)

    np.testing.assert_array_equal(original, expected)


@pytest.mark.parametrize("shift", range(12))
def test_relationships_shift_both_pitch_axes(shift):
    chroma = np.random.default_rng(42).random((12, 20))

    relationships = build_pitch_relationships(chroma)

    transposed = transpose_relationships(
        relationships,
        shift,
    )

    expected = np.roll(
        relationships,
        shift=(shift, shift),
        axis=(0, 1),
    )

    np.testing.assert_array_equal(transposed, expected)


def test_invalid_chroma_shape_is_rejected():
    with pytest.raises(ValueError):
        normalise_chroma(np.zeros((10, 20)))


def test_invalid_transposition_is_rejected():
    with pytest.raises(ValueError):
        transpose_chroma(np.zeros((12, 10)), 1.5)
