
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from jazz_recogniser.audio.pitch_evidence import (
    extract_frequency_evidence,
)


AUDIO_PATH = Path("data/audio/autumn_leaves_3.wav")
START_SECONDS = 1.2
END_SECONDS = 2.2


def main():
    evidence = extract_frequency_evidence(AUDIO_PATH)

    magnitudes = evidence.magnitudes
    frequencies = evidence.frequencies
    times = evidence.times

    # Select the section we want to inspect.
    frame_mask = (
        (times >= START_SECONDS)
        & (times <= END_SECONDS)
    )

    section_times = times[frame_mask]
    section_magnitudes = magnitudes[:, frame_mask]

    if section_magnitudes.shape[1] < 2:
        raise ValueError("Not enough frames in selected section")

    # Compare each frame with its immediately preceding frame.
    raw_changes = np.diff(section_magnitudes, axis=1)

    # Also compare relative frequency strengths, so that overall
    # volume changes have less influence.
    frame_totals = section_magnitudes.sum(axis=0, keepdims=True)

    relative_strengths = np.divide(
        section_magnitudes,
        frame_totals,
        out=np.zeros_like(section_magnitudes),
        where=frame_totals > 0,
    )

    relative_changes = np.diff(relative_strengths, axis=1)

    # Difference timestamps represent the later frame in each pair.
    change_times = section_times[1:]

    # Convert frequency bins to semitone positions for the y-axis.
    semitone_positions = (
        np.arange(len(frequencies)) / 3
    )

    # Plot raw magnitude changes.
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(15, 10),
        sharex=True,
    )

    raw_limit = np.max(np.abs(raw_changes))
    relative_limit = np.max(np.abs(relative_changes))

    raw_plot = axes[0].pcolormesh(
        change_times,
        semitone_positions,
        raw_changes,
        shading="auto",
        cmap="RdBu_r",
        vmin=-raw_limit,
        vmax=raw_limit,
    )

    axes[0].set_title("Change in raw frequency magnitude")
    axes[0].set_ylabel("Frequency bin (semitone positions)")
    fig.colorbar(raw_plot, ax=axes[0], label="Magnitude change")

    relative_plot = axes[1].pcolormesh(
        change_times,
        semitone_positions,
        relative_changes,
        shading="auto",
        cmap="RdBu_r",
        vmin=-relative_limit,
        vmax=relative_limit,
    )

    axes[1].set_title("Change in relative frequency strength")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Frequency bin (semitone positions)")
    fig.colorbar(
        relative_plot,
        ax=axes[1],
        label="Relative strength change",
    )

    plt.tight_layout()

    output_path = Path(
        "experiments/plots/frequency_changes.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(output_path, dpi=180)
    print(f"Saved plot to: {output_path}")

    # Print the largest increases and decreases at a few times.
    print("\nLARGEST FREQUENCY CHANGES")

    for target_time in np.arange(1.25, 2.21, 0.10):
        frame_index = np.argmin(
            np.abs(change_times - target_time)
        )

        changes = relative_changes[:, frame_index]

        largest_increases = np.argsort(changes)[-4:][::-1]
        largest_decreases = np.argsort(changes)[:4]

        print(f"\n{change_times[frame_index]:.3f}s")

        print("  Increasing:")
        for index in largest_increases:
            print(
                f"    {frequencies[index]:8.2f} Hz"
                f"  change={changes[index]:+.5f}"
            )

        print("  Decreasing:")
        for index in largest_decreases:
            print(
                f"    {frequencies[index]:8.2f} Hz"
                f"  change={changes[index]:+.5f}"
            )

    plt.show()


if __name__ == "__main__":
    main()
