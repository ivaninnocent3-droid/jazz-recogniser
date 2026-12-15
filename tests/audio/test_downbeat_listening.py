
import numpy as np
import pytest

from jazz_recogniser.audio.downbeat_listening import (
    build_click_track,
    render_phase_audio,
)


def test_click_track_has_correct_length():
    beat_times = np.arange(8, dtype=float) * 0.5

    result = build_click_track(
        beat_times=beat_times,
        sample_rate=22050,
        duration_samples=22050 * 5,
        first_beat_in_bar=1,
    )

    assert result.shape == (22050 * 5,)
    assert np.any(result != 0)


@pytest.mark.parametrize(
    ("phase", "expected_accent_indices"),
    [
        (1, [0, 4, 8]),
        (2, [3, 7, 11]),
        (3, [2, 6, 10]),
        (4, [1, 5, 9]),
    ],
)
def test_accent_positions_follow_bar_phase(
    phase,
    expected_accent_indices,
):
    beat_times = np.arange(12, dtype=float) * 0.5
    sample_rate = 8000

    result = build_click_track(
        beat_times=beat_times,
        sample_rate=sample_rate,
        duration_samples=sample_rate * 7,
        first_beat_in_bar=phase,
    )

    click_peaks = []

    for beat_time in beat_times:
        start = int(round(beat_time * sample_rate))
        end = start + int(0.035 * sample_rate)

        click_peaks.append(
            float(np.max(np.abs(result[start:end])))
        )

    accent_peak = click_peaks[expected_accent_indices[0]]
    normal_indices = [
        index
        for index in range(len(beat_times))
        if index not in expected_accent_indices
    ]

    normal_peak = click_peaks[normal_indices[0]]

    assert accent_peak > normal_peak


def test_all_four_phases_produce_different_click_tracks():
    beat_times = np.arange(16, dtype=float) * 0.5

    tracks = [
        build_click_track(
            beat_times=beat_times,
            sample_rate=8000,
            duration_samples=8000 * 9,
            first_beat_in_bar=phase,
        )
        for phase in range(1, 5)
    ]

    for first in range(4):
        for second in range(first + 1, 4):
            assert not np.array_equal(
                tracks[first],
                tracks[second],
            )


def test_render_preserves_audio_shape():
    sample_rate = 22050
    audio = np.zeros((sample_rate * 4, 2), dtype=np.float32)
    beat_times = np.arange(8, dtype=float) * 0.5

    result = render_phase_audio(
        audio=audio,
        beat_times=beat_times,
        sample_rate=sample_rate,
        first_beat_in_bar=1,
    )

    assert result.shape == audio.shape
    assert result.dtype == np.float32


def test_render_does_not_modify_original_audio():
    sample_rate = 8000
    audio = np.full(
        (sample_rate * 4, 2),
        0.1,
        dtype=np.float32,
    )
    original = audio.copy()

    render_phase_audio(
        audio=audio,
        beat_times=np.arange(8, dtype=float) * 0.5,
        sample_rate=sample_rate,
        first_beat_in_bar=2,
    )

    np.testing.assert_array_equal(audio, original)


def test_render_prevents_clipping():
    sample_rate = 8000
    audio = np.full(
        (sample_rate * 4, 2),
        0.95,
        dtype=np.float32,
    )

    result = render_phase_audio(
        audio=audio,
        beat_times=np.arange(8, dtype=float) * 0.5,
        sample_rate=sample_rate,
        first_beat_in_bar=1,
    )

    assert np.max(np.abs(result)) <= 0.999


@pytest.mark.parametrize("phase", [0, 5, -1])
def test_invalid_phase_is_rejected(phase):
    with pytest.raises(ValueError):
        build_click_track(
            beat_times=np.arange(8, dtype=float) * 0.5,
            sample_rate=8000,
            duration_samples=8000 * 5,
            first_beat_in_bar=phase,
        )


def test_non_finite_beat_times_are_rejected():
    with pytest.raises(ValueError):
        build_click_track(
            beat_times=np.array([0.0, 0.5, np.nan]),
            sample_rate=8000,
            duration_samples=8000 * 5,
            first_beat_in_bar=1,
        )

