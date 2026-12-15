
from pathlib import Path

import numpy as np

from jazz_recogniser.audio.nnls_temporal import (
    extract_nnls_temporal_evidence,
)


AUDIO_FILE = Path("data/audio/autumn_leaves_3.wav")

THRESHOLDS = [0.02, 0.05]

HISTORY_FRAMES = 3
FUTURE_FRAMES = 3

STRENGTH_BAND_WIDTH = 0.01
MIN_BAND_SAMPLES = 30


def continuation_analysis(evidence, threshold):
    strengths = evidence.relative_strengths
    frame_step = evidence.frame_step_seconds

    history_seconds = HISTORY_FRAMES * frame_step
    future_seconds = FUTURE_FRAMES * frame_step

    print(f"\nActivity threshold: {threshold * 100:.0f}%")
    print(f"Historical window: {history_seconds:.3f}s")
    print(f"Prediction horizon: {future_seconds:.3f}s")

    # At frame t:
    # Current strength = strength[t]
    # Past persistence = mean(strength[t-3:t])
    # Future outcome = strength[t+3] >= threshold

    current = strengths[
        HISTORY_FRAMES:-FUTURE_FRAMES
    ]

    future = strengths[
        HISTORY_FRAMES + FUTURE_FRAMES:
    ]

    past_persistence = np.stack(
        [
            strengths[
                HISTORY_FRAMES - HISTORY_FRAMES + offset:
                -FUTURE_FRAMES - HISTORY_FRAMES + offset
            ]
            for offset in range(HISTORY_FRAMES)
        ],
        axis=0,
    ).mean(axis=0)

    # Keep only pitch observations currently above threshold.
    active = current >= threshold

    current = current[active]
    future = future[active]
    past_persistence = past_persistence[active]

    continued = future >= threshold

    print(f"\nCurrently active observations: {len(current)}")
    print(
        f"Overall continuation rate: "
        f"{np.mean(continued) * 100:.2f}%"
    )

    # Divide observations into current-strength bands.
    lower = (
        np.floor(np.min(current) / STRENGTH_BAND_WIDTH)
        * STRENGTH_BAND_WIDTH
    )

    upper = (
        np.ceil(np.max(current) / STRENGTH_BAND_WIDTH)
        * STRENGTH_BAND_WIDTH
        + STRENGTH_BAND_WIDTH
    )

    edges = np.arange(
        lower,
        upper + STRENGTH_BAND_WIDTH / 2,
        STRENGTH_BAND_WIDTH,
    )

    print("\nContinuation by current strength and past persistence:")
    print(
        f"{'Strength':<13}"
        f"{'Samples':>9}"
        f"{'Low pers.':>12}"
        f"{'High pers.':>12}"
        f"{'Difference':>13}"
    )

    differences = []

    for band_start, band_end in zip(edges[:-1], edges[1:]):
        in_band = (
            (current >= band_start)
            & (current < band_end)
        )

        if np.sum(in_band) < MIN_BAND_SAMPLES:
            continue

        band_persistence = past_persistence[in_band]
        band_continued = continued[in_band]

        # Compare the bottom and top persistence quartiles.
        q25 = np.quantile(band_persistence, 0.25)
        q75 = np.quantile(band_persistence, 0.75)

        low = band_persistence <= q25
        high = band_persistence >= q75

        if np.sum(low) < 5 or np.sum(high) < 5:
            continue

        low_rate = np.mean(band_continued[low])
        high_rate = np.mean(band_continued[high])

        difference = high_rate - low_rate
        differences.append(difference)

        print(
            f"{band_start * 100:4.0f}–{band_end * 100:4.0f}%"
            f"{np.sum(in_band):9d}"
            f"{low_rate * 100:11.2f}%"
            f"{high_rate * 100:11.2f}%"
            f"{difference * 100:+12.2f}pp"
        )

    if differences:
        print(
            "\nMean high-minus-low persistence difference: "
            f"{np.mean(differences) * 100:+.2f} percentage points"
        )

    # Overall comparison using persistence quartiles.
    q25 = np.quantile(past_persistence, 0.25)
    q75 = np.quantile(past_persistence, 0.75)

    low = past_persistence <= q25
    high = past_persistence >= q75

    low_rate = np.mean(continued[low])
    high_rate = np.mean(continued[high])

    print("\nOverall persistence comparison:")
    print(
        f"Low persistence:  {np.sum(low):5d} observations, "
        f"{low_rate * 100:.2f}% continued"
    )
    print(
        f"High persistence: {np.sum(high):5d} observations, "
        f"{high_rate * 100:.2f}% continued"
    )
    print(
        f"Difference: {(high_rate - low_rate) * 100:+.2f} "
        "percentage points"
    )


def main():
    _, evidence = extract_nnls_temporal_evidence(AUDIO_FILE)

    print(f"Frames: {len(evidence.times)}")
    print(f"Frame interval: {evidence.frame_step_seconds:.4f}s")

    for threshold in THRESHOLDS:
        print("\n" + "=" * 75)
        continuation_analysis(evidence, threshold)


if __name__ == "__main__":
    main()
