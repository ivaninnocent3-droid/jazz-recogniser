"""Compare recordings and charts by their pitch content and key regions.

Charts are analysed symbolically elsewhere (harmony/tonal_analysis.py),
but a recording has no chord symbols. So both sides go through the same
estimator instead: a chart is rendered into a pitch-class timeline from
its chord tones, a recording gives a chroma timeline, and the same key
analysis runs on each.

Two levels of comparison, both transposition-independent (every
comparison takes the best of the 12 transpositions):

- Global pitch profile: the overall pitch-class distribution.
- Key-region histogram: windows of a few bars are matched against 24 key
  templates (12 major, 12 minor; Krumhansl-Kessler profiles), and the
  share of time spent in each key is compared. This ignores order, so it
  works whatever point in the form a recording starts at and however many
  choruses it holds.

Window sizes, the template sharpness and the profiles themselves are
untuned first choices.

As evaluation-harness methods:

    python -m jazz_recogniser.evaluation.harness \
        --method jazz_recogniser.matching.key_regions:rank_by_pitch_profile
    python -m jazz_recogniser.evaluation.harness \
        --method jazz_recogniser.matching.key_regions:rank_by_key_regions
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jazz_recogniser.database.legacy_chart import to_legacy_chart
from jazz_recogniser.harmony.chord import chord_to_pitch_classes, parse_chord_symbol


# Krumhansl-Kessler key profiles, tonic first.
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

KEY_NAMES = (
    [f"{n} major" for n in "C Db D Eb E F Gb G Ab A Bb B".split()]
    + [f"{n} minor" for n in "C C# D Eb E F F# G G# A Bb B".split()]
)

STEPS_PER_BEAT = 2          # chart timeline resolution (half beats)
CHART_WINDOW_BEATS = 16     # ~4 bars of 4/4
CHART_HOP_BEATS = 4
AUDIO_WINDOW_SECONDS = 8.0  # ~4 bars at a medium tempo
AUDIO_HOP_SECONDS = 2.0
SHARPNESS = 20.0            # softmax over key correlations


def key_templates() -> np.ndarray:
    """(24, 12): rows 0-11 major keys on C..B, rows 12-23 minor keys."""

    major = [np.roll(MAJOR_PROFILE, tonic) for tonic in range(12)]
    minor = [np.roll(MINOR_PROFILE, tonic) for tonic in range(12)]

    return np.array(major + minor)


def correlations(profiles: np.ndarray, templates: np.ndarray) -> np.ndarray:
    """Pearson correlation of each profile row with each template row.

    Flat (constant) profiles correlate 0 with everything.
    """

    profiles = np.atleast_2d(np.asarray(profiles, dtype=float))

    def standardise(rows):
        centred = rows - rows.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(centred, axis=1, keepdims=True)
        return np.divide(centred, norms, out=np.zeros_like(centred), where=norms > 1e-12)

    return standardise(profiles) @ standardise(templates).T


def window_means(timeline: np.ndarray, window: int, hop: int) -> np.ndarray:
    """Mean of each window of a (12, steps) timeline, shape (windows, 12).

    A timeline shorter than one window gives a single window over all of
    it.
    """

    timeline = np.asarray(timeline, dtype=float)
    steps = timeline.shape[1]

    if steps == 0:
        return np.zeros((0, 12))

    if steps <= window:
        return timeline.mean(axis=1)[np.newaxis, :]

    starts = range(0, steps - window + 1, hop)

    return np.array([timeline[:, s:s + window].mean(axis=1) for s in starts])


def key_histogram(window_profiles: np.ndarray, sharpness: float = SHARPNESS) -> np.ndarray:
    """Share of time in each of the 24 keys (soft assignment), sums to 1."""

    if len(window_profiles) == 0:
        return np.full(24, 1 / 24)

    scores = sharpness * correlations(window_profiles, key_templates())
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)

    return weights.mean(axis=0)


def rotate_keys(histogram: np.ndarray, semitones: int) -> np.ndarray:
    """Transpose a 24-key histogram: majors and minors each move up."""

    histogram = np.asarray(histogram)

    return np.concatenate([
        np.roll(histogram[:12], semitones),
        np.roll(histogram[12:], semitones),
    ])


def profile_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Best Pearson correlation of two pitch profiles over transpositions."""

    rotations = np.array([np.roll(b, r) for r in range(12)])

    return float(correlations(np.asarray(a)[np.newaxis, :], rotations).max())


def key_histogram_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Best histogram overlap (sum of minimums, 0-1) over transpositions."""

    return float(max(np.minimum(a, rotate_keys(b, r)).sum() for r in range(12)))


@dataclass(frozen=True)
class TonalSummary:
    profile: np.ndarray    # (12,) overall pitch-class distribution
    histogram: np.ndarray  # (24,) share of time per key


def chart_timeline(tune: dict, steps_per_beat: int = STEPS_PER_BEAT) -> np.ndarray:
    """(12, steps) chord-tone timeline of one chorus of a database tune."""

    chart = to_legacy_chart(tune)
    columns = []

    for bar in chart["sections"][0]["bars"]:
        for event in bar["chords"]:
            vector = np.zeros(12)
            vector[list(chord_to_pitch_classes(parse_chord_symbol(event["symbol"])))] = 1.0
            steps = int(round(event["duration"] * steps_per_beat))
            columns.extend([vector] * steps)

    return np.array(columns).T.reshape(12, -1)


def summarise_timeline(timeline: np.ndarray, window: int, hop: int) -> TonalSummary:
    profile = timeline.mean(axis=1) if timeline.shape[1] else np.zeros(12)

    return TonalSummary(profile, key_histogram(window_means(timeline, window, hop)))


def chart_summary(tune: dict) -> TonalSummary:
    return summarise_timeline(
        chart_timeline(tune),
        CHART_WINDOW_BEATS * STEPS_PER_BEAT,
        CHART_HOP_BEATS * STEPS_PER_BEAT,
    )


def audio_summary(chroma: np.ndarray, times: np.ndarray) -> TonalSummary:
    frame = float(times[1] - times[0]) if len(times) > 1 else 1.0

    return summarise_timeline(
        np.asarray(chroma, dtype=float),
        max(1, int(round(AUDIO_WINDOW_SECONDS / frame))),
        max(1, int(round(AUDIO_HOP_SECONDS / frame))),
    )


_CHART_CACHE: dict[str, TonalSummary | None] = {}


def cached_chart_summary(tune: dict) -> TonalSummary | None:
    """Chart summaries are reused across recordings; None if unusable."""

    tune_id = tune["tune_id"]

    if tune_id not in _CHART_CACHE:
        try:
            _CHART_CACHE[tune_id] = chart_summary(tune)
        except ValueError:
            _CHART_CACHE[tune_id] = None

    return _CHART_CACHE[tune_id]


def rank_by(audio: TonalSummary, tunes: list[dict], similarity) -> list[tuple[str, float]]:
    """(tune_id, score) best first; tunes that can't be rendered are left out."""

    ranked = []

    for tune in tunes:
        summary = cached_chart_summary(tune)

        if summary is not None:
            ranked.append((tune["tune_id"], similarity(audio, summary)))

    return sorted(ranked, key=lambda item: item[1], reverse=True)


def _audio_summary_for(audio_path: Path) -> TonalSummary:
    from jazz_recogniser.audio.features import extract_audio_features

    features = extract_audio_features(audio_path)

    return audio_summary(features.chroma, features.times)


def rank_by_pitch_profile(audio_path: Path, tunes: list[dict]) -> list[tuple[str, float]]:
    """Evaluation-harness method: global pitch-profile similarity."""

    return rank_by(
        _audio_summary_for(audio_path),
        tunes,
        lambda audio, chart: profile_similarity(audio.profile, chart.profile),
    )


def rank_by_key_regions(audio_path: Path, tunes: list[dict]) -> list[tuple[str, float]]:
    """Evaluation-harness method: key-region histogram similarity."""

    return rank_by(
        _audio_summary_for(audio_path),
        tunes,
        lambda audio, chart: key_histogram_similarity(audio.histogram, chart.histogram),
    )
