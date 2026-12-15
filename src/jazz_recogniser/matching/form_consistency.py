"""Rank tunes by how well their chorus length explains a recording's repetition.

A recording repeats every chorus, so its repetition curve R(T) (mean
self-similarity of the music T seconds apart, measured without beat
tracking) peaks at the chorus period. A tune with a chorus of N beats,
played at tempo t, predicts a period of N * 60 / t seconds.

The tempo comes from the recording, not the tune: each performance has
its own. Beat tracking is often wrong by simple ratios (2, 1/2, 3/2, 2/3,
4/3, 3/4), so each tune is tried at the detected tempo times each ratio,
with a small penalty for the less likely ratios. At each tempo the tune
scores R at its predicted period: the strongest repetition within
+-TOLERANCE of it, less DISTANCE_PENALTY per unit of relative distance
(so a peak 6% away costs 0.06). Its score is the best over tempos.

Two earlier choices were dropped after diagnosis on blue_bossa_1:
averaging R over the period's multiples (far multiples rest on few bar
pairs and are weak, which penalised tunes with short, correctly predicted
periods), and taking the window maximum without a distance penalty
(which gave e.g. 16- and 17-bar tunes identical scores).

Only the ratio of chorus length to tempo is observable: 32 bars at 96 BPM
repeats as often as 24 bars at 72 BPM. The ratio penalties break some of
these ties, not all.

A tune whose period the recording is too short to test gets the curve's
background level: no evidence either way, rather than a low score. With
less than one chorus of audio, most tunes therefore tie.

This is a shortlist filter. Tunes with the same chorus length get the
same score, so it cannot identify a tune on its own; measure it with
top-50/top-100 recall. The penalty values are educated guesses, not tuned.

As an evaluation-harness method:

    python -m jazz_recogniser.evaluation.harness \
        --method jazz_recogniser.matching.form_consistency:rank_tunes
"""

from dataclasses import dataclass
from math import ceil
from pathlib import Path

import numpy as np

from jazz_recogniser.audio.form_discovery import (
    centre_and_normalise,
    lag_profile,
    self_similarity,
    window_profiles,
)


# Tempo ratio (true / detected) -> score penalty.
RATIO_PENALTIES = {
    1.0: 0.0,
    2.0: 0.03,
    0.5: 0.03,
    1.5: 0.06,
    2 / 3: 0.06,
    4 / 3: 0.06,
    0.75: 0.06,
}

MIN_BPM = 50.0
MAX_BPM = 350.0
TOLERANCE = 0.06
DISTANCE_PENALTY = 1.0

WINDOW_SECONDS = 0.5
MIN_PERIOD_SECONDS = 5.0
MIN_OVERLAP_SECONDS = 8.0


@dataclass(frozen=True)
class RepetitionCurve:
    """Repetition strength by period (seconds, ascending)."""

    periods: np.ndarray
    scores: np.ndarray

    @property
    def max_period(self) -> float:
        return float(self.periods[-1]) if len(self.periods) else 0.0

    @property
    def background(self) -> float:
        return float(np.mean(self.scores)) if len(self.scores) else 0.0

    def peak_near(
        self,
        period: float,
        tolerance: float = TOLERANCE,
        distance_penalty: float = DISTANCE_PENALTY,
    ) -> tuple[float, float] | None:
        """(period, value) of the best repetition within +-tolerance of
        period, the value less a penalty for relative distance from it;
        None if the recording can't test that period."""

        low = period * (1 - tolerance)
        high = period * (1 + tolerance)
        mask = (self.periods >= low) & (self.periods <= high)

        if not mask.any():
            return None

        candidates = self.periods[mask]
        values = self.scores[mask] - distance_penalty * np.abs(candidates - period) / period
        best = int(np.argmax(values))

        return float(candidates[best]), float(values[best])

    def strength_near(
        self,
        period: float,
        tolerance: float = TOLERANCE,
        distance_penalty: float = DISTANCE_PENALTY,
    ) -> float | None:
        """Value part of peak_near."""

        peak = self.peak_near(period, tolerance, distance_penalty)

        return None if peak is None else peak[1]


@dataclass(frozen=True)
class FormScore:
    score: float | None
    bpm: float | None = None
    period: float | None = None


def repetition_curve(
    chroma: np.ndarray,
    times: np.ndarray,
    window_seconds: float = WINDOW_SECONDS,
    min_period_seconds: float = MIN_PERIOD_SECONDS,
    min_overlap_seconds: float = MIN_OVERLAP_SECONDS,
) -> RepetitionCurve:
    """R(T) from frame-level chroma, without beat tracking.

    Periods need at least min_overlap_seconds of audio compared, so the
    longest testable period is the duration minus that overlap.
    """

    profiles = window_profiles(chroma, times, window_seconds)
    scores = lag_profile(
        self_similarity(centre_and_normalise(profiles)),
        min_lag=ceil(min_period_seconds / window_seconds),
        min_pairs=ceil(min_overlap_seconds / window_seconds),
    )

    return RepetitionCurve(
        periods=np.array([s.lag * window_seconds for s in scores]),
        scores=np.array([s.score for s in scores]),
    )


def chorus_beats(tune: dict) -> float | None:
    """Quarter-note beats in one chorus of a database tune."""

    bars = len(tune.get("expanded_measures") or ())

    if bars == 0:
        return None

    beats_per_bar, beat_unit = tune.get("time_signature") or (4, 4)

    return bars * beats_per_bar * 4 / beat_unit


def tempo_candidates(
    detected_bpm: float,
    penalties: dict[float, float] = RATIO_PENALTIES,
    min_bpm: float = MIN_BPM,
    max_bpm: float = MAX_BPM,
) -> list[tuple[float, float]]:
    """(bpm, penalty) for each plausible true tempo."""

    return [
        (detected_bpm * ratio, penalty)
        for ratio, penalty in penalties.items()
        if min_bpm <= detected_bpm * ratio <= max_bpm
    ]


def form_score(
    curve: RepetitionCurve,
    beats: float,
    tempos: list[tuple[float, float]],
    tolerance: float = TOLERANCE,
) -> FormScore:
    """Best evidence over tempos for a chorus of `beats` beats."""

    best = FormScore(score=None)

    for bpm, penalty in tempos:
        period = beats * 60 / bpm
        value = curve.strength_near(period, tolerance)

        if value is None:
            continue

        score = value - penalty

        if best.score is None or score > best.score:
            best = FormScore(score, bpm, period)

    return best


def rank_by_form(
    curve: RepetitionCurve,
    detected_bpm: float,
    tunes: list[dict],
) -> list[tuple[str, float]]:
    """(tune_id, score) best first; untestable tunes score the background."""

    tempos = tempo_candidates(detected_bpm)
    neutral = curve.background
    ranked = []

    for tune in tunes:
        beats = chorus_beats(tune)
        result = form_score(curve, beats, tempos) if beats else FormScore(None)
        ranked.append((tune["tune_id"], neutral if result.score is None else result.score))

    return sorted(ranked, key=lambda item: item[1], reverse=True)


def rank_tunes(audio_path: Path, tunes: list[dict]) -> list[tuple[str, float]]:
    """Evaluation-harness method: rank tunes for one recording."""

    from jazz_recogniser.audio.features import extract_audio_features
    from jazz_recogniser.audio.tempo import analyse_tempo

    features = extract_audio_features(audio_path)
    tempo = analyse_tempo(audio_path)
    curve = repetition_curve(features.chroma, features.times)

    return rank_by_form(curve, tempo.estimated_bpm, tunes)
