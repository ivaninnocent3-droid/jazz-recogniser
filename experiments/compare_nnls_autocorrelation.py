
from pathlib import Path

import numpy as np

from jazz_recogniser.audio.nnls_temporal import (
    extract_nnls_temporal_evidence,
)


AUDIO_FILE = Path("data/audio/autumn_leaves_3.wav")

LAGS_SECONDS = [0.1, 0.25, 0.5, 1.0, 2.0]


def autocorrelation(values, lag):
    first = values[:-lag]
    second = values[lag:]

    if np.std(first) == 0 or np.std(second) == 0:
        return np.nan

    return np.corrcoef(first, second)[0, 1]


def summarise(data, lag):
    correlations = []

    for pitch_index in range(data.shape[1]):
        value = autocorrelation(data[:, pitch_index], lag)

        if np.isfinite(value):
            correlations.append(value)

    correlations = np.array(correlations)

    return (
        np.mean(correlations),
        np.median(correlations),
        np.percentile(correlations, 25),
        np.percentile(correlations, 75),
    )


def main():
    _, evidence = extract_nnls_temporal_evidence(AUDIO_FILE)

    representations = {
        "Raw activations": evidence.activations,
        "Relative strengths": evidence.relative_strengths,
        "Persistence": evidence.persistence,
    }

    frame_step = evidence.frame_step_seconds

    print(f"Frame interval: {frame_step:.4f}s")

    print("\n=== AUTOCORRELATION COMPARISON ===")

    print(
        f"{'Representation':<23}"
        f"{'Lag':>9}"
        f"{'Actual':>10}"
        f"{'Mean':>9}"
        f"{'Median':>9}"
        f"{'25th':>9}"
        f"{'75th':>9}"
    )

    for name, data in representations.items():
        for requested_lag in LAGS_SECONDS:
            lag_frames = round(requested_lag / frame_step)
            actual_lag = lag_frames * frame_step

            mean, median, p25, p75 = summarise(
                data,
                lag_frames,
            )

            print(
                f"{name:<23}"
                f"{requested_lag:8.2f}s"
                f"{actual_lag:9.3f}s"
                f"{mean:9.3f}"
                f"{median:9.3f}"
                f"{p25:9.3f}"
                f"{p75:9.3f}"
            )


if __name__ == "__main__":
    main()
