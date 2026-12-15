
from pathlib import Path

import numpy as np

from jazz_recogniser.audio.nnls_temporal import (
    extract_nnls_temporal_evidence,
)


AUDIO_FILE = Path("data/audio/autumn_leaves_3.wav")

PITCH_NAMES = [
    f"{['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'][i % 12]}{i // 12 + 1}"
    for i in range(84)
]

LAGS_SECONDS = [0.1, 0.25, 0.5, 1.0, 2.0]


def calculate_autocorrelation(values, lag_frames):
    """Calculate Pearson correlation between a signal and its lagged version."""
    if lag_frames >= len(values):
        return np.nan

    first = values[:-lag_frames]
    second = values[lag_frames:]

    if np.std(first) == 0 or np.std(second) == 0:
        return np.nan

    return np.corrcoef(first, second)[0, 1]


def main():
    _, evidence = extract_nnls_temporal_evidence(AUDIO_FILE)

    activity = evidence.relative_strengths
    frame_step = evidence.frame_step_seconds

    print(f"Frames: {len(activity)}")
    print(f"Frame interval: {frame_step:.4f}s")

    results = {}

    for lag_seconds in LAGS_SECONDS:
        lag_frames = round(lag_seconds / frame_step)

        correlations = []

        for pitch_index in range(84):
            correlation = calculate_autocorrelation(
                activity[:, pitch_index],
                lag_frames,
            )

            if np.isfinite(correlation):
                correlations.append(correlation)

        results[lag_seconds] = np.array(correlations)

    print("\n=== AUTOCORRELATION ACROSS ALL PITCHES ===")

    print(
        f"{'Lag':>8} {'Mean':>9} {'Median':>9} "
        f"{'25th %':>9} {'75th %':>9}"
    )

    for lag, correlations in results.items():
        print(
            f"{lag:7.2f}s "
            f"{np.mean(correlations):9.3f} "
            f"{np.median(correlations):9.3f} "
            f"{np.percentile(correlations, 25):9.3f} "
            f"{np.percentile(correlations, 75):9.3f}"
        )

    print("\n=== INDIVIDUAL PITCH AUTOCORRELATION ===")

    for lag_seconds in LAGS_SECONDS:
        lag_frames = round(lag_seconds / frame_step)

        pitch_results = []

        for pitch_index in range(84):
            correlation = calculate_autocorrelation(
                activity[:, pitch_index],
                lag_frames,
            )

            if np.isfinite(correlation):
                pitch_results.append(
                    (correlation, PITCH_NAMES[pitch_index])
                )

        pitch_results.sort(reverse=True)

        print(f"\nLag: {lag_seconds:.2f}s ({lag_frames} frames)")
        print("Highest correlations:")

        for correlation, pitch in pitch_results[:8]:
            print(f"  {pitch:4} {correlation:+.3f}")

        print("Lowest correlations:")

        for correlation, pitch in pitch_results[-8:]:
            print(f"  {pitch:4} {correlation:+.3f}")


if __name__ == "__main__":
    main()
