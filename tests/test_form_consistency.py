import numpy as np
import pytest

from jazz_recogniser.matching.form_consistency import (
    RepetitionCurve,
    chorus_beats,
    form_score,
    rank_by_form,
    repetition_curve,
    tempo_candidates,
)


def curve_with_peaks(peaks, max_period=150.0, background=0.0, height=0.6):
    """Synthetic R(T) every 0.5 s with narrow peaks at the given periods."""

    periods = np.arange(5.0, max_period + 0.25, 0.5)
    scores = np.full(periods.shape, background)
    for peak in peaks:
        scores[np.abs(periods - peak) <= 0.5] = height
    return RepetitionCurve(periods, scores)


def tune(tune_id, bars, time_signature=(4, 4)):
    return {
        "tune_id": tune_id,
        "time_signature": list(time_signature),
        "expanded_measures": [["C"]] * bars,
    }


@pytest.mark.parametrize(
    ("bars", "time_signature", "expected"),
    [(32, (4, 4), 128), (24, (3, 4), 72), (16, (2, 2), 64), (0, (4, 4), None)],
)
def test_chorus_beats(bars, time_signature, expected):
    assert chorus_beats(tune("t", bars, time_signature)) == expected


def test_tempo_candidates_apply_ratios_within_plausible_range():
    candidates = dict(tempo_candidates(120.0))

    assert candidates[120.0] == 0.0
    assert candidates[240.0] == candidates[60.0] == 0.03
    assert candidates[90.0] == 0.06

    fast = dict(tempo_candidates(200.0))
    assert 400.0 not in fast  # above MAX_BPM


def test_strength_near_uses_tolerance_and_reports_untestable_periods():
    curve = curve_with_peaks([60.0], max_period=100.0)

    # The peak (60.5 s at the nearest edge) is within 6% but costs its distance.
    assert curve.strength_near(62.0, tolerance=0.06) == pytest.approx(0.6 - 1.5 / 62)
    assert curve.strength_near(60.0) == pytest.approx(0.6)
    assert curve.strength_near(30.0) == 0.0
    assert curve.strength_near(200.0) is None
    assert curve.max_period == 100.0


def test_peak_near_reports_where_the_peak_is():
    curve = curve_with_peaks([80.0])

    period, value = curve.peak_near(78.0)

    assert period == pytest.approx(80.0, abs=0.5)
    assert value == pytest.approx(curve.strength_near(78.0))
    assert curve.peak_near(500.0) is None


def test_right_tempo_finds_the_chorus_period():
    # 32 bars of 4/4 = 128 beats at 128 BPM -> repeats every 60 s.
    curve = curve_with_peaks([60.0, 120.0])

    result = form_score(curve, 128, tempo_candidates(128.0))

    assert result.bpm == 128.0
    assert result.period == 60.0
    assert result.score == pytest.approx(0.6)


def test_tempo_misread_by_four_thirds_is_recovered_with_penalty():
    # Played at 96 BPM -> 80 s period, but the beat tracker reads 128.
    curve = curve_with_peaks([80.0])

    result = form_score(curve, 128, tempo_candidates(128.0))

    assert result.bpm == pytest.approx(96.0)
    assert result.score == pytest.approx(0.6 - 0.06)


def test_shorter_form_is_penalised_when_its_own_period_is_absent():
    # A 32-bar recording at 128 BPM: repeats at 60 and 120 s, not at 30.
    curve = curve_with_peaks([60.0, 120.0])
    tempos = tempo_candidates(128.0)

    thirty_two = form_score(curve, 128, tempos).score
    sixteen = form_score(curve, 64, tempos).score

    assert thirty_two > sixteen


def test_neighbouring_chorus_length_scores_below_the_exact_one():
    # 16 bars at 143.6 BPM repeat every ~26.7 s; a 17-bar tune predicts
    # 28.4 s, within the 6% window, but must not tie with the exact length.
    curve = curve_with_peaks([26.7])
    tempos = [(143.6, 0.0)]

    sixteen = form_score(curve, 64, tempos).score
    seventeen = form_score(curve, 68, tempos).score

    assert sixteen > seventeen + 0.03


def test_untestable_period_gives_no_score():
    curve = curve_with_peaks([], max_period=20.0)

    result = form_score(curve, 128, tempo_candidates(128.0))

    assert result.score is None


def test_rank_by_form_orders_tunes_and_gives_untestable_tunes_the_background():
    curve = curve_with_peaks([60.0, 120.0], max_period=130.0, background=0.05)
    tunes = [
        tune("twelve_bar", 12),
        tune("thirty_two_bar", 32),
        tune("no_chords", 0),
        tune("very_long", 400),  # period beyond the curve at every tempo
    ]

    ranking = rank_by_form(curve, 128.0, tunes)
    scores = dict(ranking)

    assert ranking[0][0] == "thirty_two_bar"
    assert scores["no_chords"] == scores["very_long"] == pytest.approx(curve.background)


def test_tunes_with_equal_chorus_length_tie():
    curve = curve_with_peaks([60.0])
    ranking = dict(rank_by_form(curve, 128.0, [tune("a", 32), tune("b", 32)]))

    assert ranking["a"] == ranking["b"]


def test_repetition_curve_from_chroma_peaks_at_the_repeat():
    rng = np.random.default_rng(0)
    frame = 0.05
    chorus = rng.random((12, 400))  # 20 s of "music"
    chroma = np.tile(chorus, 3) + 0.2 * rng.random((12, 1200))
    times = np.arange(1200) * frame

    curve = repetition_curve(chroma, times)
    best_period = curve.periods[np.argmax(curve.scores)]

    assert best_period == pytest.approx(20.0, abs=0.5) or best_period == pytest.approx(40.0, abs=0.5)
    assert curve.max_period == pytest.approx(60.0 - 8.0, abs=0.5)
