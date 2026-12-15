import numpy as np
import pytest

from jazz_recogniser.audio.form_discovery import (
    bar_boundaries,
    bar_profiles,
    centre_and_normalise,
    lag_profile,
    self_similarity,
    window_profiles,
)


def test_bar_boundaries_group_beats_and_drop_partial_bars():
    beats = np.arange(10.0)  # beats at 0..9 s

    assert bar_boundaries(beats, 4) == [(0.0, 4.0), (4.0, 8.0)]
    assert bar_boundaries(beats, 4, phase=1) == [(1.0, 5.0), (5.0, 9.0)]


def test_bar_boundaries_validate_arguments():
    with pytest.raises(ValueError):
        bar_boundaries(np.arange(8.0), 0)
    with pytest.raises(ValueError):
        bar_boundaries(np.arange(8.0), 4, phase=4)


def test_bar_profiles_average_frames_within_each_bar():
    times = np.arange(0.0, 8.0, 0.5)  # 16 frames
    chroma = np.zeros((12, 16))
    chroma[0, :8] = 1.0  # first bar: C
    chroma[7, 8:] = 1.0  # second bar: G

    profiles = bar_profiles(chroma, times, beat_times=np.arange(9.0), beats_per_bar=4)

    assert profiles.shape == (2, 12)
    assert profiles[0, 0] == 1.0 and profiles[0, 7] == 0.0
    assert profiles[1, 7] == 1.0 and profiles[1, 0] == 0.0


def test_bar_profiles_reject_bad_shapes():
    with pytest.raises(ValueError):
        bar_profiles(np.zeros((11, 4)), np.arange(4.0), np.arange(5.0))
    with pytest.raises(ValueError):
        bar_profiles(np.zeros((12, 4)), np.arange(3.0), np.arange(5.0))


def test_window_profiles_average_fixed_windows_and_drop_remainder():
    times = np.arange(0.0, 2.6, 0.25)  # 11 frames, 0.25 s apart
    chroma = np.zeros((12, 11))
    chroma[0, :2] = 1.0   # first 0.5 s window: C
    chroma[7, 2:4] = 1.0  # second window: G

    profiles = window_profiles(chroma, times, window_seconds=0.5)

    assert profiles.shape == (5, 12)  # 11 frames -> 5 windows of 2
    assert profiles[0, 0] == 1.0
    assert profiles[1, 7] == 1.0


def test_window_profiles_validate_arguments():
    with pytest.raises(ValueError):
        window_profiles(np.zeros((12, 4)), np.arange(4.0), window_seconds=0)
    with pytest.raises(ValueError):
        window_profiles(np.zeros((11, 4)), np.arange(4.0))


def test_window_lags_find_repetition_without_beats():
    # A 10-window "chorus" repeated three times, analysed in windows.
    rng = np.random.default_rng(1)
    chorus = rng.random((12, 10))
    chroma = np.tile(chorus, 3) + 0.3 * rng.random((12, 30))
    times = np.arange(30) * 0.5

    profiles = window_profiles(chroma, times, window_seconds=0.5)
    scores = lag_profile(self_similarity(centre_and_normalise(profiles)), min_lag=3)
    best = max(scores, key=lambda s: s.score)

    assert best.lag % 10 == 0


def test_centre_and_normalise_removes_shared_key_colour():
    shared = np.full(12, 0.5)
    profiles = np.array([shared + np.eye(12)[0], shared + np.eye(12)[7]])

    result = centre_and_normalise(profiles)

    assert np.allclose(np.linalg.norm(result, axis=1), 1.0)
    assert np.allclose(result[0], -result[1])  # only the difference remains


def test_centre_and_normalise_keeps_constant_rows_at_zero():
    result = centre_and_normalise(np.ones((3, 12)))

    assert np.allclose(result, 0.0)


def chorus_recording(chorus_bars, choruses, noise, seed=0):
    """Bar profiles for a chorus repeated with improvisation-like noise."""

    rng = np.random.default_rng(seed)
    chorus = rng.random((chorus_bars, 12))
    bars = np.tile(chorus, (choruses, 1))

    return bars + noise * rng.random(bars.shape)


@pytest.mark.parametrize("chorus_bars", [12, 16, 32])
def test_lag_profile_peaks_at_chorus_length_and_its_multiples(chorus_bars):
    # Bars two choruses apart repeat too, so multiples of the chorus
    # length score as high as the chorus length itself. Picking the
    # chorus length therefore needs more than taking the highest peak.
    profiles = chorus_recording(chorus_bars, choruses=3, noise=0.5)
    similarity = self_similarity(centre_and_normalise(profiles))

    scores = lag_profile(similarity, min_lag=4)
    repeats = [s.score for s in scores if s.lag % chorus_bars == 0]
    others = [s.score for s in scores if s.lag % chorus_bars != 0]

    assert any(s.lag == chorus_bars for s in scores)
    assert min(repeats) > 0.5
    assert max(others) < 0.3
    assert min(repeats) > max(others) + 0.3


def test_lag_profile_skips_lags_with_too_few_pairs():
    similarity = np.eye(20)

    scores = lag_profile(similarity, min_lag=1, min_pairs=8)

    assert [s.lag for s in scores] == list(range(1, 13))
    assert scores[-1].pairs == 8


def test_less_than_one_chorus_shows_no_repetition_at_chorus_length():
    profiles = chorus_recording(32, choruses=1, noise=0.5)[:20]
    similarity = self_similarity(centre_and_normalise(profiles))

    scores = lag_profile(similarity, min_lag=4)

    assert all(s.lag < 32 for s in scores)
    assert max(s.score for s in scores) < 0.5
