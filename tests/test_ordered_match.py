import json
from pathlib import Path

import numpy as np
import pytest

from jazz_recogniser.matching.form_consistency import chorus_beats
from jazz_recogniser.matching.key_regions import chart_timeline
from jazz_recogniser.matching.ordered_match import (
    alignment_scores,
    best_alignment,
    fold,
    match_tune,
    prepare,
    step_profiles,
)


FIXTURES = Path(__file__).parent / "fixtures" / "imported_tunes"
FRAME = 0.05


def load_fixture(name):
    with (FIXTURES / f"{name}.json").open(encoding="utf-8") as file:
        return json.load(file)


def synthetic_recording(tune, bpm, choruses, transpose, start_step, noise, seed=0):
    """Chroma frames of a tune's chord tones played at bpm: transposed,
    starting start_step half-beats into the form, with noise."""

    timeline = np.roll(chart_timeline(tune), transpose, axis=0)
    steps = timeline.shape[1]
    step_seconds = 60.0 / (bpm * 2)
    frames = int(choruses * steps * step_seconds / FRAME)
    times = np.arange(frames) * FRAME
    positions = (np.floor(times / step_seconds).astype(int) + start_step) % steps
    rng = np.random.default_rng(seed)

    return timeline[:, positions] + noise * rng.random((12, frames)), times


def test_step_profiles_average_frames_per_half_beat():
    times = np.arange(20) * FRAME           # 1 s of frames
    chroma = np.zeros((12, 20))
    chroma[0, :5] = 1.0                      # first 0.25 s: C

    steps = step_profiles(chroma, times, bpm=120)  # half beat = 0.25 s

    assert steps.shape == (12, 4)
    assert steps[0, 0] == 1.0 and steps[0, 1] == 0.0


def test_fold_averages_steps_a_chorus_apart_and_counts_coverage():
    steps = np.zeros((12, 7))
    steps[0, [0, 3, 6]] = [1.0, 3.0, 5.0]

    folded, counts = fold(steps, period=3)

    assert folded[0, 0] == 3.0
    assert counts.tolist() == [3, 2, 2]

    _, partial = fold(steps[:, :2], period=5)
    assert partial.tolist() == [1, 1, 0, 0, 0]


def test_prepare_centres_normalises_and_zeroes_uncovered_steps():
    matrix = np.ones((12, 3))
    matrix[0, 0] = 2.0
    covered = np.array([True, True, False])

    prepared = prepare(matrix, covered)

    assert np.linalg.norm(prepared[:, 0]) == pytest.approx(1.0)
    assert np.allclose(prepared[:, 2], 0.0)


def test_alignment_scores_find_transposition_and_offset():
    rng = np.random.default_rng(1)
    chart = prepare(rng.random((12, 32)))
    # Audio 3 semitones up, starting at chart step 5.
    audio = np.roll(np.roll(chart, 3, axis=0), -5, axis=1)

    scores = alignment_scores(audio, chart)

    assert np.unravel_index(np.argmax(scores), scores.shape) == (3, 5)
    assert scores[3, 5] == pytest.approx(32.0)  # 32 unit steps matched


def test_best_alignment_prefers_the_right_chart():
    autumn = prepare(chart_timeline(load_fixture("autumn_leaves")))
    chroma, times = synthetic_recording(
        load_fixture("autumn_leaves"), bpm=120, choruses=2,
        transpose=5, start_step=40, noise=0.5,
    )
    folded, counts = fold(step_profiles(chroma, times, 120), autumn.shape[1])

    z, cosine, r, o = best_alignment(folded, counts, autumn)

    assert (r, o) == (5, 40)
    assert z > 5
    assert cosine > 0.5


@pytest.mark.parametrize(
    ("detected_bpm", "choruses"),
    [
        (120.0, 2.5),   # tempo right, several choruses
        (160.0, 2.5),   # beat tracker 4/3 too fast: recovered by the ratios
        (120.0, 0.6),   # less than one chorus
    ],
)
def test_match_tune_ranks_the_true_tune_first(detected_bpm, choruses):
    autumn, bossa = load_fixture("autumn_leaves"), load_fixture("blue_bossa")
    chroma, times = synthetic_recording(
        autumn, bpm=120, choruses=choruses, transpose=2, start_step=17, noise=0.8,
    )

    def score(tune):
        chart = prepare(chart_timeline(tune))
        return match_tune(chroma, times, detected_bpm, chart, chorus_beats(tune))

    right, wrong = score(autumn), score(bossa)

    assert right.score > wrong.score
    assert right.bpm == pytest.approx(120.0)
    assert right.transposition == 2


def test_partial_recording_reports_its_coverage():
    autumn = load_fixture("autumn_leaves")
    chroma, times = synthetic_recording(
        autumn, bpm=120, choruses=0.5, transpose=0, start_step=0, noise=0.5,
    )
    chart = prepare(chart_timeline(autumn))

    result = match_tune(chroma, times, 120.0, chart, chorus_beats(autumn))

    assert result.coverage == pytest.approx(0.5, abs=0.02)


def test_long_partly_covered_charts_do_not_beat_the_true_tune():
    # Guard for the current score. The earlier z-score rule failed on real
    # recordings (long, partly covered charts won; self-repeating forms were
    # penalised), but this synthetic case doesn't reproduce that failure:
    # uniform noise is mostly removed by centring, so real-audio correlations
    # (~0.1) aren't reached. See ordered_match's docstring for the evidence.
    autumn = load_fixture("autumn_leaves")
    chroma, times = synthetic_recording(
        autumn, bpm=120, choruses=1.5, transpose=4, start_step=9, noise=0.8,
    )

    def score(chart, beats):
        return match_tune(chroma, times, 120.0, prepare(chart), beats)

    true = score(chart_timeline(autumn), chorus_beats(autumn))

    rng = np.random.default_rng(3)
    for seed in range(5):
        steps = 2048  # a 256-bar "chart" of random chord tones
        block = rng.random((12, steps // 16)) > 0.6
        random_chart = np.repeat(block, 16, axis=1).astype(float)
        distractor = score(random_chart, steps / 2)

        assert distractor.coverage < 0.5
        assert true.score > distractor.score


def test_score_is_penalised_cosine_times_root_steps():
    autumn = load_fixture("autumn_leaves")
    chroma, times = synthetic_recording(
        autumn, bpm=120, choruses=1, transpose=0, start_step=0, noise=0.3,
    )

    result = match_tune(
        chroma, times, 120.0, prepare(chart_timeline(autumn)), chorus_beats(autumn)
    )

    assert result.score == pytest.approx(
        result.best_mean_cosine * np.sqrt(result.steps_compared)
    )  # ratio 1: no penalty
