
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from jazz_recogniser.audio.features import extract_audio_features


RECORDINGS = {
    "Recording 1": "data/audio/autumn_leaves_1.wav",
    "Recording 2": "data/audio/autumn_leaves_2.wav",
    "Recording 3": "data/audio/autumn_leaves_3.wav",
}

CSV_PATH = "reports/octave_relationships.csv"

PITCH_CLASSES = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B",
]


def pitch_name(bin_index):
    octave = 1 + bin_index // 12
    return f"{PITCH_CLASSES[bin_index % 12]}{octave}"


def load_active_pairs(recording_name):
    """
    Select three pairs where both pitches have appreciable
    activity, without selecting on correlation.
    """

    with open(CSV_PATH, newline="", encoding="utf-8") as file:
        rows = [
            row for row in csv.DictReader(file)
            if row["recording"] == recording_name
            and row["segment"] == "ALL"
        ]

    lower_activity = np.array([
        float(row["lower_p95_magnitude"])
        for row in rows
    ])

    octave_activity = np.array([
        float(row["octave_p95_magnitude"])
        for row in rows
    ])

    lower_ranks = (
        np.argsort(np.argsort(lower_activity))
        / max(len(rows) - 1, 1)
    )

    octave_ranks = (
        np.argsort(np.argsort(octave_activity))
        / max(len(rows) - 1, 1)
    )

    # Both pitches must be reasonably active.
    # We deliberately do not use correlation to select pairs.
    scores = np.minimum(lower_ranks, octave_ranks)

    selected_indices = np.argsort(scores)[::-1]

    selected = []

    for index in selected_indices:
        row = rows[index]

        lower_bin = int(row["lower_bin"])

        # Avoid selecting multiple pairs sharing the same pitch class
        # in nearby octaves.
        if any(
            existing_bin % 12 == lower_bin % 12
            for existing_bin in selected
        ):
            continue

        selected.append(lower_bin)

        if len(selected) == 3:
            break

    return selected


def smooth(values, window=5):
    kernel = np.ones(window) / window
    padding = window // 2

    padded = np.pad(values, (padding, padding), mode="edge")

    return np.convolve(padded, kernel, mode="valid")


def analyse_recording(recording_name, audio_path):
    print(f"\nAnalysing {recording_name}")

    if not Path(audio_path).exists():
        raise FileNotFoundError(audio_path)

    features = extract_audio_features(audio_path)

    # Reconstruct original CQT magnitudes.
    magnitude = np.expm1(
        np.clip(features.cqt, 0.0, 50.0)
    )

    times = features.times

    # --------------------------------------------------
    # 1. Full CQT heatmap
    # --------------------------------------------------

    fig, ax = plt.subplots(figsize=(16, 8))

    image = ax.imshow(
        features.cqt,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=[
            times[0],
            times[-1],
            0,
            84,
        ],
    )

    ax.set_title(
        f"{recording_name}: Full CQT activity"
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Pitch")

    tick_positions = np.arange(0, 84, 3)

    ax.set_yticks(tick_positions)
    ax.set_yticklabels([
        pitch_name(index)
        for index in tick_positions
    ])

    fig.colorbar(
        image,
        ax=ax,
        label="Log-compressed CQT magnitude",
    )

    plt.tight_layout()

    heatmap_path = (
        "reports/"
        f"{recording_name.replace(' ', '_').lower()}_full_cqt.png"
    )

    plt.savefig(heatmap_path, dpi=150)
    plt.close(fig)

    # --------------------------------------------------
    # 2. Select active pitch/octave pairs
    # --------------------------------------------------

    selected_pairs = load_active_pairs(recording_name)

    print("Selected pitch pairs:")

    for lower_bin in selected_pairs:
        print(
            f"  {pitch_name(lower_bin)} -> "
            f"{pitch_name(lower_bin + 12)}"
        )

    # --------------------------------------------------
    # 3. Compare individual pitch activity
    # --------------------------------------------------

    fig, axes = plt.subplots(
        len(selected_pairs),
        2,
        figsize=(16, 10),
        sharex=True,
    )

    for row_index, lower_bin in enumerate(selected_pairs):
        octave_bin = lower_bin + 12

        lower = smooth(magnitude[lower_bin])
        octave = smooth(magnitude[octave_bin])

        lower_name = pitch_name(lower_bin)
        octave_name = pitch_name(octave_bin)

        lower_p95 = np.percentile(lower, 95)
        octave_p95 = np.percentile(octave, 95)

        # Left: actual magnitudes on the same scale.
        ax = axes[row_index, 0]

        ax.plot(
            times,
            lower,
            label=lower_name,
            linewidth=1.2,
        )

        ax.plot(
            times,
            octave,
            label=octave_name,
            linewidth=1.2,
        )

        ax.set_title(
            f"{lower_name} and {octave_name}: actual magnitude"
        )

        ax.set_ylabel("CQT magnitude")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Right: scale each pitch by its own 95th percentile.
        # This makes their timing patterns easier to compare.
        ax = axes[row_index, 1]

        lower_scaled = lower / max(lower_p95, 1e-10)
        octave_scaled = octave / max(octave_p95, 1e-10)

        ax.plot(
            times,
            lower_scaled,
            label=lower_name,
            linewidth=1.2,
        )

        ax.plot(
            times,
            octave_scaled,
            label=octave_name,
            linewidth=1.2,
        )

        ax.set_title(
            f"{lower_name} and {octave_name}: individually scaled"
        )

        ax.set_ylabel("Relative magnitude")
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[-1, 0].set_xlabel("Time (seconds)")
    axes[-1, 1].set_xlabel("Time (seconds)")

    fig.suptitle(
        f"{recording_name}: Individual pitch activity",
        fontsize=15,
    )

    plt.tight_layout()

    comparison_path = (
        "reports/"
        f"{recording_name.replace(' ', '_').lower()}_pitch_pairs.png"
    )

    plt.savefig(comparison_path, dpi=150)
    plt.close(fig)

    print(f"Saved {heatmap_path}")
    print(f"Saved {comparison_path}")


def main():
    for recording_name, audio_path in RECORDINGS.items():
        analyse_recording(recording_name, audio_path)

    print("\nAll diagnostics complete.")


if __name__ == "__main__":
    main()
