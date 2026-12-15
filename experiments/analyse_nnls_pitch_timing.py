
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


def main():
    _, evidence = extract_nnls_temporal_evidence(AUDIO_FILE)

    activity = evidence.relative_strengths
    times = evidence.times

    print("\n=== TOP PITCHES EVERY 0.5 SECONDS ===")

    interval = 0.5

    for start in np.arange(0, times[-1], interval):
        end = start + interval
        mask = (times >= start) & (times < end)

        if not np.any(mask):
            continue

        averages = np.mean(activity[mask], axis=0)
        strongest = np.argsort(averages)[::-1][:5]

        notes = ", ".join(
            f"{PITCH_NAMES[i]} {averages[i] * 100:.1f}%"
            for i in strongest
        )

        print(f"{start:5.1f}s: {notes}")

    print("\n=== PITCH ACTIVITY OCCUPANCY ===")
    print("Percentage of frames where each pitch exceeds each threshold.")

    for threshold in (0.01, 0.02, 0.05):
        occupancy = np.mean(activity >= threshold, axis=0)

        strongest = np.argsort(occupancy)[::-1][:12]

        print(f"\nThreshold: {threshold * 100:.0f}%")

        for i in strongest:
            print(
                f"{PITCH_NAMES[i]:4} "
                f"{occupancy[i] * 100:5.1f}% of frames"
            )

    print("\n=== MOST FREQUENTLY DOMINANT PITCHES ===")

    dominant = np.argmax(activity, axis=1)
    counts = np.bincount(dominant, minlength=84)
    strongest = np.argsort(counts)[::-1][:15]

    for i in strongest:
        print(
            f"{PITCH_NAMES[i]:4} "
            f"{counts[i] / len(dominant) * 100:5.1f}% of frames"
        )


if __name__ == "__main__":
    main()
