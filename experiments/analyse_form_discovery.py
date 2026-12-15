"""Experiment: can bar-level self-similarity find a recording's chorus length?

For each labelled recording, compares the lag profile (see
jazz_recogniser.audio.form_discovery) with the chorus length of its chart.
Prints a summary, saves one plot per recording to experiments/plots/ and
the numbers to reports/form_discovery.json.

Run from the repo root:  python experiments/analyse_form_discovery.py
"""

import argparse
import json
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from jazz_recogniser.audio.features import extract_audio_features  # noqa: E402
from jazz_recogniser.audio.form_discovery import (  # noqa: E402
    bar_profiles,
    centre_and_normalise,
    lag_profile,
    self_similarity,
    window_profiles,
)
from jazz_recogniser.audio.tempo import analyse_tempo  # noqa: E402
from jazz_recogniser.evaluation.labels import load_labels  # noqa: E402


LABELS = Path("data/evaluation/recordings.json")
DATABASE = Path("data/jazz_database/jazz_full_1460")
PLOTS = Path("experiments/plots")
REPORT = Path("reports/form_discovery.json")

BEATS_PER_BAR = 4
MIN_LAG = 4
MIN_PAIRS = 8
TOP = 5

# Tempo-free analysis.
WINDOW_SECONDS = 0.5
MIN_PERIOD_SECONDS = 10
MIN_PAIRS_SECONDS = 8


def chart_bars(tune_id: str) -> int:
    with (DATABASE / f"{tune_id}.json").open(encoding="utf-8") as file:
        return len(json.load(file)["expanded_measures"])


def lag_rank(scores, lag):
    ordered = sorted(scores, key=lambda s: s.score, reverse=True)
    for rank, item in enumerate(ordered, start=1):
        if item.lag == lag:
            return rank, item.score
    return None, None


def plot(recording_id, similarity, scores, chorus, path):
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 5))

    left.imshow(similarity, cmap="magma", origin="lower", vmin=-0.2, vmax=1)
    left.set_title(f"{recording_id}: bar self-similarity")
    left.set_xlabel("bar")
    left.set_ylabel("bar")

    if scores:
        right.plot([s.lag for s in scores], [s.score for s in scores], marker=".")
    for multiple in (0.5, 1, 2):
        lag = chorus * multiple
        right.axvline(lag, color="red" if multiple == 1 else "orange", linestyle="--",
                      label=f"chart {'chorus' if multiple == 1 else f'{multiple}x chorus'} ({lag:g})")
    right.set_title("Mean similarity by lag")
    right.set_xlabel("lag (bars)")
    right.legend()

    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def analyse(recording):
    features = extract_audio_features(recording.audio_path)
    tempo = analyse_tempo(recording.audio_path)

    profiles = bar_profiles(
        features.chroma, features.times, tempo.beat_times, BEATS_PER_BAR
    )
    similarity = self_similarity(centre_and_normalise(profiles))
    scores = lag_profile(similarity, min_lag=MIN_LAG, min_pairs=MIN_PAIRS)

    chorus = chart_bars(recording.tune_id)
    values = [s.score for s in scores]
    mean = statistics.fmean(values) if values else 0.0
    spread = statistics.pstdev(values) if len(values) > 1 else 0.0

    def z(score):
        return (score - mean) / spread if spread else 0.0

    top = sorted(scores, key=lambda s: s.score, reverse=True)[:TOP]

    result = {
        "recording_id": recording.recording_id,
        "tune_id": recording.tune_id,
        "duration_seconds": round(tempo.duration_seconds, 1),
        "bpm": round(tempo.estimated_bpm, 1),
        "alternative_bpm": [round(b, 1) for b in tempo.alternative_tempos_bpm],
        "bars": len(profiles),
        "chart_bars": chorus,
        "choruses_in_audio": round(len(profiles) / chorus, 2),
        "max_lag_tested": scores[-1].lag if scores else None,
        "top_lags": [
            {"lag": s.lag, "score": round(s.score, 3), "z": round(z(s.score), 2), "pairs": s.pairs}
            for s in top
        ],
    }

    for name, lag in (("chorus", chorus), ("double", chorus * 2), ("half", chorus // 2)):
        rank, score = lag_rank(scores, lag)
        result[f"{name}_lag"] = {
            "lag": lag,
            "rank": rank,
            "score": round(score, 3) if score is not None else None,
            "z": round(z(score), 2) if score is not None else None,
        }

    # Tempo-free view: repetition measured in seconds, no beat tracking.
    windows = window_profiles(features.chroma, features.times, WINDOW_SECONDS)
    window_scores = lag_profile(
        self_similarity(centre_and_normalise(windows)),
        min_lag=int(MIN_PERIOD_SECONDS / WINDOW_SECONDS),
        min_pairs=int(MIN_PAIRS_SECONDS / WINDOW_SECONDS),
    )
    periods = sorted(window_scores, key=lambda s: s.score, reverse=True)[:TOP]

    result["top_periods"] = [
        {
            "seconds": round(s.lag * WINDOW_SECONDS, 1),
            "score": round(s.score, 3),
            "bpm_if_chart_chorus": round(
                chorus * BEATS_PER_BAR * 60 / (s.lag * WINDOW_SECONDS), 1
            ),
        }
        for s in periods
    ]

    PLOTS.mkdir(parents=True, exist_ok=True)
    plot(recording.recording_id, similarity, scores, chorus,
         PLOTS / f"form_{recording.recording_id}.png")

    return result


def describe(result):
    def lag_text(entry):
        if entry["rank"] is None:
            return "  n/a  "
        return f"#{entry['rank']:<2} {entry['score']:+.2f} (z {entry['z']:+.1f})"

    top = ", ".join(f"{t['lag']}:{t['score']:+.2f}" for t in result["top_lags"][:3])
    period = result["top_periods"][0] if result["top_periods"] else None
    tempo_free = (
        f"repeats every {period['seconds']}s (score {period['score']:+.2f}) "
        f"-> {period['bpm_if_chart_chorus']} bpm if {result['chart_bars']}-bar chorus"
        if period else "no period testable"
    )

    return (
        f"{result['recording_id']:<17} {result['duration_seconds']:>5}s "
        f"{result['bpm']:>6} bpm {result['bars']:>4} bars "
        f"{result['choruses_in_audio']:>5} ch | "
        f"chorus {result['chorus_lag']['lag']:>2}: {lag_text(result['chorus_lag'])} | "
        f"double: {lag_text(result['double_lag'])} | "
        f"top {top}\n{'':17} tempo-free: {tempo_free}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--recordings", help="Comma-separated recording_ids")
    args = parser.parse_args()

    recordings = load_labels(LABELS, project_root=Path.cwd())

    if args.recordings:
        wanted = set(args.recordings.split(","))
        recordings = [r for r in recordings if r.recording_id in wanted]

    results = []

    for recording in recordings:
        result = analyse(recording)
        results.append(result)
        print(describe(result), flush=True)

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\nPlots: {PLOTS}/form_<recording>.png   Report: {REPORT}")


if __name__ == "__main__":
    main()
