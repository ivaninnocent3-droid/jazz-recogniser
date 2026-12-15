
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from jazz_recogniser.audio.nnls_temporal import (
    extract_nnls_temporal_evidence,
)


AUDIO_FILE = Path("data/audio/autumn_leaves_3.wav")
OUTPUT_FILE = Path("experiments/reports/nnls_pitch_heatmap.png")


def main():
    _, evidence = extract_nnls_temporal_evidence(AUDIO_FILE)

    activations = evidence.relative_strengths

    # Convert the 84 pitch bins into readable note labels.
    note_names = [
        f"{['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'][i % 12]}{i // 12 + 1}"
        for i in range(84)
    ]

    fig, ax = plt.subplots(figsize=(18, 10))

    image = ax.imshow(
        activations.T,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        extent=[
            evidence.times[0],
            evidence.times[-1],
            0,
            84,
        ],
    )

    ax.set_yticks(np.arange(84) + 0.5)
    ax.set_yticklabels(note_names, fontsize=7)

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Pitch")
    ax.set_title("NNLS Pitch Activity Across All Octaves")

    fig.colorbar(image, ax=ax, label="Relative NNLS activation")

    fig.tight_layout()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FILE, dpi=200)

    print(f"Saved heatmap to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
