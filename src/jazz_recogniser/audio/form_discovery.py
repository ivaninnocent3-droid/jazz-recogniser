"""Building blocks for discovering a recording's form (chorus length).

A jazz performance repeats the tune's chorus: head, solo choruses, head.
Bars a whole chorus apart share their chord changes, so their pitch-class
profiles are similar. Averaging the similarity of bar i and bar i + L over
all i gives a lag profile that should peak at the chorus length L.

Steps:
1. bar_profiles: mean chroma per bar of the beat grid.
2. centre_and_normalise: subtract the recording's mean profile (the whole
   tune shares one key, which otherwise makes every bar look alike), then
   scale each bar to unit length.
3. self_similarity: cosine similarity between every pair of bars.
4. lag_profile: mean similarity along each diagonal (lag in bars).

Choosing the chorus length from the lag profile is left to the caller
while the decision rule is being worked out experimentally
(experiments/analyse_form_discovery.py).
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LagScore:
    lag: int
    score: float
    pairs: int


def bar_boundaries(
    beat_times: np.ndarray,
    beats_per_bar: int = 4,
    phase: int = 0,
) -> list[tuple[float, float]]:
    """(start, end) times of each complete bar.

    phase is the index of the first beat taken as a downbeat. Beats
    before it, and a trailing incomplete bar, are ignored.
    """

    if beats_per_bar <= 0:
        raise ValueError("beats_per_bar must be positive")

    if not 0 <= phase < beats_per_bar:
        raise ValueError("phase must be in [0, beats_per_bar)")

    beat_times = np.asarray(beat_times, dtype=float)
    downbeats = beat_times[phase::beats_per_bar]

    return [
        (float(start), float(end))
        for start, end in zip(downbeats[:-1], downbeats[1:])
    ]


def bar_profiles(
    chroma: np.ndarray,
    times: np.ndarray,
    beat_times: np.ndarray,
    beats_per_bar: int = 4,
    phase: int = 0,
) -> np.ndarray:
    """Mean chroma of each bar, shape (bars, 12).

    chroma has shape (12, frames) with frame times in times. A bar with
    no frames gets a zero profile.
    """

    chroma = np.asarray(chroma, dtype=float)
    times = np.asarray(times, dtype=float)

    if chroma.ndim != 2 or chroma.shape[0] != 12:
        raise ValueError("chroma must have shape (12, frames)")

    if chroma.shape[1] != times.shape[0]:
        raise ValueError("chroma and times must have the same frame count")

    profiles = []

    for start, end in bar_boundaries(beat_times, beats_per_bar, phase):
        mask = (times >= start) & (times < end)

        if mask.any():
            profiles.append(chroma[:, mask].mean(axis=1))
        else:
            profiles.append(np.zeros(12))

    return np.asarray(profiles).reshape(-1, 12)


def window_profiles(
    chroma: np.ndarray,
    times: np.ndarray,
    window_seconds: float = 0.5,
) -> np.ndarray:
    """Mean chroma over fixed-length windows, shape (windows, 12).

    A tempo-free alternative to bar_profiles: lags are then measured in
    windows (lag * window_seconds seconds) and don't depend on beat
    tracking. A trailing partial window is dropped.
    """

    chroma = np.asarray(chroma, dtype=float)
    times = np.asarray(times, dtype=float)

    if chroma.ndim != 2 or chroma.shape[0] != 12:
        raise ValueError("chroma must have shape (12, frames)")

    if chroma.shape[1] != times.shape[0]:
        raise ValueError("chroma and times must have the same frame count")

    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")

    if len(times) < 2:
        return np.zeros((0, 12))

    frames_per_window = max(1, int(round(window_seconds / (times[1] - times[0]))))
    windows = chroma.shape[1] // frames_per_window

    trimmed = chroma[:, : windows * frames_per_window]

    return trimmed.reshape(12, windows, frames_per_window).mean(axis=2).T


def centre_and_normalise(profiles: np.ndarray) -> np.ndarray:
    """Subtract the mean profile, then scale rows to unit length.

    Rows that end up (near) zero stay zero rather than being divided by
    zero.
    """

    profiles = np.asarray(profiles, dtype=float)

    if len(profiles) == 0:
        return profiles.reshape(0, 12)

    centred = profiles - profiles.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centred, axis=1, keepdims=True)

    return np.divide(
        centred,
        norms,
        out=np.zeros_like(centred),
        where=norms > 1e-12,
    )


def self_similarity(vectors: np.ndarray) -> np.ndarray:
    """Cosine similarity between rows of unit-length vectors."""

    vectors = np.asarray(vectors, dtype=float)

    return vectors @ vectors.T


def lag_profile(
    similarity: np.ndarray,
    min_lag: int = 1,
    min_pairs: int = 8,
) -> list[LagScore]:
    """Mean similarity at each lag with at least min_pairs bar pairs.

    A lag L has (bars - L) pairs, so lags close to the recording length
    rest on few pairs and are left out. With fewer than one chorus of
    audio the true chorus length is therefore absent: the profile can
    only show repetition that the recording actually contains.
    """

    similarity = np.asarray(similarity, dtype=float)
    bars = similarity.shape[0]

    scores = []

    for lag in range(max(1, min_lag), bars - min_pairs + 1):
        diagonal = np.diagonal(similarity, offset=lag)
        scores.append(LagScore(lag, float(diagonal.mean()), len(diagonal)))

    return scores
