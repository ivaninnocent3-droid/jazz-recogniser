import json
from pathlib import Path

import numpy as np
import pytest

from jazz_recogniser.matching.key_regions import (
    KEY_NAMES,
    chart_summary,
    chart_timeline,
    correlations,
    key_histogram,
    key_histogram_similarity,
    key_templates,
    profile_similarity,
    rank_by,
    rotate_keys,
    window_means,
)


FIXTURES = Path(__file__).parent / "fixtures" / "imported_tunes"

C_MAJOR_SCALE = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1], dtype=float)


def load_fixture(name):
    with (FIXTURES / f"{name}.json").open(encoding="utf-8") as file:
        return json.load(file)


def tune(measures, tune_id="t"):
    return {"tune_id": tune_id, "title": tune_id, "key": "C",
            "time_signature": [4, 4], "expanded_measures": measures}


def best_key(profile):
    return KEY_NAMES[int(np.argmax(correlations(profile, key_templates())[0]))]


def test_key_templates_estimate_obvious_keys():
    assert best_key(C_MAJOR_SCALE) == "C major"
    assert best_key(np.roll(C_MAJOR_SCALE, 3)) == "Eb major"
    a_minor_triad = np.zeros(12)
    a_minor_triad[[9, 0, 4]] = 1
    assert best_key(a_minor_triad) == "A minor"


def test_correlations_treat_flat_profiles_as_uninformative():
    assert np.allclose(correlations(np.ones(12), key_templates()), 0.0)


def test_window_means_slides_and_handles_short_timelines():
    timeline = np.zeros((12, 10))
    timeline[0, :5] = 1

    windows = window_means(timeline, window=4, hop=2)
    assert windows.shape == (4, 12)
    assert windows[0, 0] == 1.0 and windows[-1, 0] == 0.0

    assert window_means(timeline, window=50, hop=2).shape == (1, 12)
    assert window_means(np.zeros((12, 0)), 4, 2).shape == (0, 12)


def test_key_histogram_is_a_distribution_and_finds_the_key():
    histogram = key_histogram(np.array([C_MAJOR_SCALE] * 3))

    assert histogram.sum() == pytest.approx(1.0)
    assert KEY_NAMES[int(np.argmax(histogram))] == "C major"


def test_rotate_keys_keeps_modes_apart():
    histogram = np.zeros(24)
    histogram[0] = 1.0   # C major
    histogram[21] = 0.5  # A minor

    rotated = rotate_keys(histogram, 2)

    assert rotated[2] == 1.0   # D major
    assert rotated[23] == 0.5  # B minor


def test_similarities_are_transposition_independent():
    profile = np.array([3, 0, 2, 0, 2, 1, 0, 3, 0, 1, 0, 1], dtype=float)

    assert profile_similarity(profile, np.roll(profile, 5)) == pytest.approx(1.0)

    histogram = key_histogram(np.array([C_MAJOR_SCALE, np.roll(C_MAJOR_SCALE, 9)]))
    transposed = rotate_keys(histogram, 7)

    assert key_histogram_similarity(histogram, transposed) == pytest.approx(1.0)


def test_key_histogram_similarity_separates_different_key_journeys():
    major = key_histogram(np.array([C_MAJOR_SCALE] * 4))
    minor_profile = np.zeros(12)
    minor_profile[[0, 2, 3, 5, 7, 8, 11]] = 1  # C harmonic minor
    minor = key_histogram(np.array([minor_profile] * 4))

    assert key_histogram_similarity(major, major) > key_histogram_similarity(major, minor)


def test_chart_timeline_renders_chord_tones_over_their_durations():
    timeline = chart_timeline(tune([["C^7"], ["D-7", "G7"]]), steps_per_beat=2)

    assert timeline.shape == (12, 16)  # 2 bars x 4 beats x 2 steps
    assert set(np.flatnonzero(timeline[:, 0])) == {0, 4, 7, 11}   # Cmaj7
    assert set(np.flatnonzero(timeline[:, 8])) == {2, 5, 9, 0}    # Dm7
    assert set(np.flatnonzero(timeline[:, 12])) == {7, 11, 2, 5}  # G7


def test_chart_summary_of_autumn_leaves_centres_on_g_minor_and_b_flat():
    summary = chart_summary(load_fixture("autumn_leaves"))
    top_two = {KEY_NAMES[i] for i in np.argsort(summary.histogram)[-2:]}

    assert top_two == {"G minor", "Bb major"}


def test_rank_by_skips_unrenderable_tunes():
    from jazz_recogniser.matching.key_regions import audio_summary

    times = np.arange(400) * 0.05
    chroma = np.tile(C_MAJOR_SCALE[:, np.newaxis], (1, 400))
    audio = audio_summary(chroma, times)

    ranking = rank_by(
        audio,
        [tune([["C^7"]], "c_major"), tune([[]], "empty")],
        lambda a, c: profile_similarity(a.profile, c.profile),
    )

    assert [tune_id for tune_id, _ in ranking] == ["c_major"]
