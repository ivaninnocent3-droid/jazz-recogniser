"""Compare a recording with each chart in order, at the tune's own tempo.

What separates two tunes with the same chorus length is the order of their
harmony: where in the form the chords and keys change. For each candidate
tune and each plausible tempo:

1. Tempo: the detected tempo times a beat-tracking error ratio (as in
   form_consistency). If the recording is long enough, the tempo is refined
   to the nearest peak of the recording's repetition curve, since folding
   at a slightly wrong tempo smears the choruses.
2. Fold: the audio is cut into half-beat steps at that tempo, and steps a
   chorus apart are averaged into one "mean chorus", which cancels much of
   the improvisation. With less than a chorus, only part of the loop is
   covered.
3. Remove the static key colour on both sides (subtract each side's mean
   pitch profile), then scale every step to unit length, so the comparison
   follows how the harmony changes rather than which key it is in.
4. Circular correlation of the folded audio with the chart's chord-tone
   timeline over all 12 transpositions and all starting offsets (the form
   is a loop and a recording can start anywhere in it), via FFT.
5. Score: (best mean cosine - tempo-ratio penalty) x sqrt(steps compared),
   i.e. how significant the best alignment is against noise. It rewards
   evidence from more audio (a correlation over few steps is noisy).

   A first version scored how far the best alignment stood out from the
   tune's other alignments (z-score). That systematically penalised tunes
   that repeat material within their form (most AABA standards have many
   good offsets, which raises the baseline) and favoured long charts the
   recording only partly covers (noisy correlations give extreme values).
   On the 7 labelled recordings it gave a mean rank percentile of 34.6%
   versus 2.5% for this score. The choice was made on that diagnosis plus
   these same recordings, so treat the result as somewhat optimistic.

The tune's score is the best over its tempos. Constants are untuned first
choices.

As an evaluation-harness method:

    python -m jazz_recogniser.evaluation.harness \
        --method jazz_recogniser.matching.ordered_match:rank_tunes
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jazz_recogniser.matching.form_consistency import (
    RepetitionCurve,
    chorus_beats,
    repetition_curve,
    tempo_candidates,
)
from jazz_recogniser.matching.key_regions import STEPS_PER_BEAT, chart_timeline


@dataclass(frozen=True)
class Alignment:
    score: float           # (best mean cosine - ratio penalty) x sqrt(steps)
    best_mean_cosine: float
    z: float               # how far the best stands out (diagnostic only)
    steps_compared: int
    bpm: float
    transposition: int     # semitones the audio sits above the chart
    offset: int            # chart step aligned with the recording's start
    coverage: float        # share of the chorus the recording covers


def step_profiles(
    chroma: np.ndarray,
    times: np.ndarray,
    bpm: float,
    steps_per_beat: int = STEPS_PER_BEAT,
) -> np.ndarray:
    """(12, steps): mean chroma in consecutive steps of 1/steps_per_beat
    beat at bpm, starting at time 0. Empty steps are zero."""

    chroma = np.asarray(chroma, dtype=float)
    step_seconds = 60.0 / (bpm * steps_per_beat)
    index = np.floor(np.asarray(times) / step_seconds).astype(int)
    steps = int(index.max()) + 1 if len(index) else 0

    sums = np.zeros((12, steps))
    for pitch in range(12):
        sums[pitch] = np.bincount(index, weights=chroma[pitch], minlength=steps)
    counts = np.bincount(index, minlength=steps)

    return np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)


def fold(steps: np.ndarray, period: int) -> tuple[np.ndarray, np.ndarray]:
    """Average steps that are `period` apart: ((12, period), counts)."""

    total = steps.shape[1]
    positions = np.arange(total) % period

    sums = np.zeros((12, period))
    for pitch in range(12):
        sums[pitch] = np.bincount(positions, weights=steps[pitch], minlength=period)
    counts = np.bincount(positions, minlength=period)[:period]

    folded = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)

    return folded, counts


def prepare(matrix: np.ndarray, covered: np.ndarray | None = None) -> np.ndarray:
    """Subtract the mean profile over covered steps, unit-normalise each
    step; uncovered (or flat) steps become zero."""

    matrix = np.asarray(matrix, dtype=float)

    if covered is None:
        covered = np.ones(matrix.shape[1], dtype=bool)

    if not covered.any():
        return np.zeros_like(matrix)

    centred = matrix - matrix[:, covered].mean(axis=1, keepdims=True)
    centred[:, ~covered] = 0.0

    norms = np.linalg.norm(centred, axis=0, keepdims=True)

    return np.divide(centred, norms, out=np.zeros_like(centred), where=norms > 1e-12)


def alignment_scores(audio: np.ndarray, chart: np.ndarray) -> np.ndarray:
    """(12, steps) summed cosine for each transposition r and offset o:

        sum over positions and pitches of
            audio[p, pos] * chart[(p - r) % 12, (pos + o) % steps]

    i.e. the audio sits r semitones above the chart and its position 0
    lines up with chart step o. Both inputs must have the same length.
    """

    audio_spectrum = np.conj(np.fft.rfft(audio, axis=1))
    chart_spectrum = np.fft.rfft(chart, axis=1)

    rotations = np.array([np.roll(chart_spectrum, r, axis=0) for r in range(12)])
    product = (audio_spectrum[np.newaxis] * rotations).sum(axis=1)

    return np.fft.irfft(product, n=audio.shape[1], axis=1)


def best_alignment(
    folded: np.ndarray,
    counts: np.ndarray,
    chart: np.ndarray,
) -> tuple[float, float, int, int]:
    """(z, best mean cosine, transposition, offset) for one tempo.

    z (how far the best stands out from all alignments) is kept for
    diagnostics; scoring uses the mean cosine.
    """

    covered = counts > 0
    audio = prepare(folded, covered)
    scores = alignment_scores(audio, chart) / max(1, covered.sum())

    spread = scores.std()
    r, o = np.unravel_index(int(np.argmax(scores)), scores.shape)
    best = float(scores[r, o])
    z = (best - float(scores.mean())) / spread if spread > 1e-12 else 0.0

    return z, best, int(r), int(o)


def match_tune(
    chroma: np.ndarray,
    times: np.ndarray,
    detected_bpm: float,
    chart: np.ndarray,
    beats: float,
    curve: RepetitionCurve | None = None,
    step_cache: dict | None = None,
) -> Alignment | None:
    """Best alignment of a recording with one chart over plausible tempos.

    chart is a (12, steps) chord-tone timeline already passed through
    prepare(). step_cache (keyed by rounded bpm) avoids recomputing step
    profiles across tunes.
    """

    period = chart.shape[1]
    best = None

    for bpm, penalty in tempo_candidates(detected_bpm):
        if curve is not None:
            peak = curve.peak_near(beats * 60 / bpm)
            if peak is not None:
                bpm = beats * 60 / peak[0]

        key = round(bpm, 2)
        if step_cache is not None and key in step_cache:
            steps = step_cache[key]
        else:
            steps = step_profiles(chroma, times, bpm)
            if step_cache is not None:
                step_cache[key] = steps

        folded, counts = fold(steps, period)
        z, cosine, r, o = best_alignment(folded, counts, chart)
        compared = int((counts > 0).sum())
        score = (cosine - penalty) * np.sqrt(compared)

        if best is None or score > best.score:
            best = Alignment(
                score, cosine, z, compared, bpm, r, o, float((counts > 0).mean())
            )

    return best


_CHART_CACHE: dict[str, tuple[np.ndarray, float] | None] = {}


def cached_chart(tune: dict) -> tuple[np.ndarray, float] | None:
    """(prepared chart timeline, chorus beats); None if unusable."""

    tune_id = tune["tune_id"]

    if tune_id not in _CHART_CACHE:
        try:
            timeline = chart_timeline(tune)
            beats = chorus_beats(tune)
            _CHART_CACHE[tune_id] = (
                (prepare(timeline), beats) if timeline.shape[1] and beats else None
            )
        except ValueError:
            _CHART_CACHE[tune_id] = None

    return _CHART_CACHE[tune_id]


def rank_tunes(audio_path: Path, tunes: list[dict]) -> list[tuple[str, float]]:
    """Evaluation-harness method: rank tunes by ordered alignment."""

    from jazz_recogniser.audio.features import extract_audio_features
    from jazz_recogniser.audio.tempo import analyse_tempo

    features = extract_audio_features(audio_path)
    tempo = analyse_tempo(audio_path)
    curve = repetition_curve(features.chroma, features.times)
    step_cache: dict = {}

    ranked = []

    for tune in tunes:
        chart = cached_chart(tune)

        if chart is None:
            continue

        alignment = match_tune(
            features.chroma, features.times, tempo.estimated_bpm,
            chart[0], chart[1], curve, step_cache,
        )

        if alignment is not None:
            ranked.append((tune["tune_id"], alignment.score))

    return sorted(ranked, key=lambda item: item[1], reverse=True)
