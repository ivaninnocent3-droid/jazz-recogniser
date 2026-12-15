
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

    print("\n=== OVERALL PITCH ACTIVITY ===")

    average = np.mean(activity, axis=0)
    strongest = np.argsort(average)[::-1][:15]

    for index in strongest:
        print(f"{PITCH_NAMES[index]:4} {average[index] * 100:6.2f}%")

    print("\n=== ACTIVITY OVER TIME ===")

    interval_seconds = 5

    for start in np.arange(0, times[-1], interval_seconds):
        end = start + interval_seconds
        mask = (times >= start) & (times < end)

        if not np.any(mask):
            continue

        interval_activity = np.mean(activity[mask], axis=0)
        strongest = np.argsort(interval_activity)[::-1][:8]

        notes = ", ".join(
            f"{PITCH_NAMES[i]} ({interval_activity[i] * 100:.1f}%)"
            for i in strongest
        )

        print(f"\n{start:5.1f}s–{min(end, times[-1]):5.1f}s")
        print(notes)

    print("\n=== OCTAVE DISTRIBUTION ===")

    for octave in range(7):
        start = octave * 12
        end = start + 12

        octave_activity = np.sum(activity[:, start:end], axis=1)
        print(
            f"Octave {octave + 1}: "
            f"{np.mean(octave_activity) * 100:.2f}%"
        )


if __name__ == "__main__":
    main()
