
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


def get_runs(mask):
    """Return lengths of consecutive True regions."""
    changes = np.diff(np.concatenate(([False], mask, [False])).astype(int))
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]
    return ends - starts


def main():
    _, evidence = extract_nnls_temporal_evidence(AUDIO_FILE)

    activity = evidence.relative_strengths
    frame_step = evidence.frame_step_seconds

    pitches_to_inspect = [
        "D#7", "G#7", "E1", "F#4", "F4",
        "A#3", "D#4", "G#3", "F3", "C#5",
    ]

    print("\n=== CONTINUOUS PITCH ACTIVITY DURATIONS ===")
    print("Thresholds are relative activation percentages.")

    for pitch_name in pitches_to_inspect:
        pitch_index = PITCH_NAMES.index(pitch_name)
        values = activity[:, pitch_index]

        print(f"\n{pitch_name}")

        for threshold in (0.02, 0.05):
            runs = get_runs(values >= threshold)
            durations = runs * frame_step

            if len(durations) == 0:
                print(f"  {threshold * 100:.0f}%: no active runs")
                continue

            print(
                f"  {threshold * 100:.0f}%: "
                f"{len(runs)} runs, "
                f"median {np.median(durations):.2f}s, "
                f"mean {np.mean(durations):.2f}s, "
                f"longest {np.max(durations):.2f}s"
            )

    print("\n=== LONGEST CONTINUOUS RUNS AT 5% ===")

    results = []

    for pitch_index, pitch_name in enumerate(PITCH_NAMES):
        runs = get_runs(activity[:, pitch_index] >= 0.05)

        if len(runs):
            results.append(
                (np.max(runs) * frame_step, pitch_name)
            )

    for duration, pitch_name in sorted(results, reverse=True)[:15]:
        print(f"{pitch_name:4} {duration:.2f}s")


if __name__ == "__main__":
    main()
