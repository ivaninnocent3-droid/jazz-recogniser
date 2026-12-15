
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

    print("\n=== SAME-PITCH-CLASS OCTAVE CORRELATIONS ===")

    results = []

    for pitch_class in range(12):
        for octave_a in range(7):
            for octave_b in range(octave_a + 1, 7):
                a = octave_a * 12 + pitch_class
                b = octave_b * 12 + pitch_class

                correlation = np.corrcoef(
                    activity[:, a],
                    activity[:, b],
                )[0, 1]

                if np.isfinite(correlation):
                    results.append(
                        (correlation, PITCH_NAMES[a], PITCH_NAMES[b])
                    )

    for correlation, a, b in sorted(
        results, key=lambda item: item[0], reverse=True
    )[:20]:
        print(f"{a:4} vs {b:4}: {correlation:+.3f}")

    print("\n=== CORRELATIONS FOR SELECTED PITCHES ===")

    selected = ["D#7", "F#4", "G#7", "E1", "A#3"]

    for pitch in selected:
        index = PITCH_NAMES.index(pitch)
        correlations = []

        for other_index, other in enumerate(PITCH_NAMES):
            if other_index == index:
                continue

            correlation = np.corrcoef(
                activity[:, index],
                activity[:, other_index],
            )[0, 1]

            if np.isfinite(correlation):
                correlations.append((correlation, other))

        correlations.sort(reverse=True)

        print(f"\n{pitch}")

        for correlation, other in correlations[:8]:
            print(f"  {other:4} {correlation:+.3f}")


if __name__ == "__main__":
    main()
