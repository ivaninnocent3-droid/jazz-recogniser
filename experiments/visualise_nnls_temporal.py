
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from jazz_recogniser.audio.nnls_temporal import (
    extract_nnls_temporal_evidence,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_AUDIO_FILE = (
    PROJECT_ROOT
    / "data"
    / "audio"
    / "autumn_leaves_3.wav"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "experiments"
    / "plots"
    / "nnls_temporal_evidence.png"
)

# Display all 84 pitches, starting at C1 and ending at B7.
PITCH_COUNT = 84

# Use a percentile-based colour scale so a small number of
# unusually strong values do not dominate the visualisation.
COLOUR_PERCENTILE = 99.5


def get_pitch_labels() -> list[str]:
    """Generate note names for the 84 NNLS pitch bins."""

    note_names = [
        "C",
        "C#",
        "D",
        "D#",
        "E",
        "F",
        "F#",
        "G",
        "G#",
        "A",
        "A#",
        "B",
    ]

    return [
        f"{note_names[index % 12]}{index // 12 + 1}"
        for index in range(PITCH_COUNT)
    ]


def get_colour_maximum(data: np.ndarray) -> float:
    """
    Calculate a useful upper colour limit from the data.

    The 99.5th percentile prevents a few extreme values from
    making the rest of the plot difficult to see.
    """

    positive_values = data[data > 0]

    if positive_values.size == 0:
        return 1.0

    maximum = float(
        np.percentile(
            positive_values,
            COLOUR_PERCENTILE,
        )
    )

    return max(maximum, 1e-12)


def prepare_plot_data(
    data: np.ndarray,
    frame_mask: np.ndarray,
) -> np.ndarray:
    """Restrict a frames-by-pitches array to the displayed time."""

    return data[frame_mask, :].T


def plot_temporal_measurement(
    axis,
    data: np.ndarray,
    times: np.ndarray,
    title: str,
    colourbar_label: str,
    frame_step_seconds: float,
):
    """Plot one pitch measurement as a time-versus-pitch heatmap."""

    colour_maximum = get_colour_maximum(data)

    extent = [
        times[0] - frame_step_seconds / 2,
        times[-1] + frame_step_seconds / 2,
        -0.5,
        PITCH_COUNT - 0.5,
    ]

    image = axis.imshow(
        data,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=extent,
        vmin=0,
        vmax=colour_maximum,
    )

    axis.set_title(title)
    axis.set_ylabel("Pitch")
    axis.set_xlabel("Time (seconds)")

    # Label the beginning of each octave.
    octave_ticks = np.arange(0, PITCH_COUNT, 12)

    octave_labels = [
        f"C{octave + 1}"
        for octave in range(7)
    ]

    axis.set_yticks(octave_ticks)
    axis.set_yticklabels(octave_labels)

    axis.set_ylim(-0.5, PITCH_COUNT - 0.5)

    axis.grid(
        axis="x",
        alpha=0.2,
    )

    colourbar = axis.figure.colorbar(
        image,
        ax=axis,
        pad=0.02,
    )

    colourbar.set_label(colourbar_label)

    return image


def visualise_nnls_temporal(
    audio_file: Path,
    output_file: Path,
    display_seconds: float | None = None,
) -> None:
    """Extract and visualise NNLS temporal pitch evidence."""

    print(f"Analysing: {audio_file}")

    if not audio_file.exists():
        raise FileNotFoundError(
            f"Audio file not found: {audio_file}"
        )

    # Extract the original NNLS activations and all temporal
    # measurements.
    raw, temporal = extract_nnls_temporal_evidence(
        audio_path=str(audio_file),
        persistence_window_seconds=0.25,
    )

    times = temporal.times

    print("\nEXTRACTION RESULTS")
    print("=" * 55)

    print(f"Frames: {len(times)}")
    print(f"Pitch bins: {raw.activations.shape[1]}")
    print(f"Sample rate: {raw.sample_rate}")
    print(
        f"Frame interval: "
        f"{raw.frame_step_seconds:.6f} seconds"
    )
    print(
        f"Recording duration: "
        f"{times[-1]:.2f} seconds"
    )

    # Restrict the plot to the requested duration, if supplied.
    if display_seconds is None:
        frame_mask = np.ones(
            len(times),
            dtype=bool,
        )
    else:
        if display_seconds <= 0:
            raise ValueError(
                "Display duration must be positive"
            )

        frame_mask = times <= display_seconds

    if not np.any(frame_mask):
        raise ValueError(
            "No frames fall within the requested display duration"
        )

    displayed_times = times[frame_mask]

    # Convert each frames-by-pitches array into the
    # pitches-by-frames orientation required by imshow.
    relative_strengths = prepare_plot_data(
        temporal.relative_strengths,
        frame_mask,
    )

    persistence = prepare_plot_data(
        temporal.persistence,
        frame_mask,
    )

    attacks = prepare_plot_data(
        temporal.attacks,
        frame_mask,
    )

    decays = prepare_plot_data(
        temporal.decays,
        frame_mask,
    )

    # Create the four-panel figure.
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(18, 12),
        sharex=True,
        sharey=True,
    )

    fig.suptitle(
        "NNLS Pitch Activity and Temporal Evidence",
        fontsize=16,
    )

    # Top left: relative pitch strengths.
    plot_temporal_measurement(
        axis=axes[0, 0],
        data=relative_strengths,
        times=displayed_times,
        title="Relative pitch strengths",
        colourbar_label="Share of total frame activation",
        frame_step_seconds=temporal.frame_step_seconds,
    )

    # Top right: persistence.
    plot_temporal_measurement(
        axis=axes[0, 1],
        data=persistence,
        times=displayed_times,
        title="Pitch persistence",
        colourbar_label="Moving-average relative strength",
        frame_step_seconds=temporal.frame_step_seconds,
    )

    # Bottom left: attacks.
    plot_temporal_measurement(
        axis=axes[1, 0],
        data=attacks,
        times=displayed_times,
        title="Pitch activity increases (attacks)",
        colourbar_label="Increase in relative strength per second",
        frame_step_seconds=temporal.frame_step_seconds,
    )

    # Bottom right: decays.
    plot_temporal_measurement(
        axis=axes[1, 1],
        data=decays,
        times=displayed_times,
        title="Pitch activity decreases (decays)",
        colourbar_label="Decrease in relative strength per second",
        frame_step_seconds=temporal.frame_step_seconds,
    )

    # Improve spacing and readability.
    for axis in axes.flat:
        axis.set_xlim(
            displayed_times[0]
            - temporal.frame_step_seconds / 2,
            displayed_times[-1]
            + temporal.frame_step_seconds / 2,
        )

    plt.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_file,
        dpi=180,
        bbox_inches="tight",
    )

    print(f"\nSaved plot to: {output_file}")

    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Visualise NNLS pitch strengths, persistence, "
            "attacks and decays."
        )
    )

    parser.add_argument(
        "audio",
        nargs="?",
        type=Path,
        default=DEFAULT_AUDIO_FILE,
        help="Audio file to analyse.",
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help=(
            "Optional number of seconds to display. "
            "Defaults to the entire recording."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_FILE,
        help="Path for the saved plot.",
    )

    args = parser.parse_args()

    visualise_nnls_temporal(
        audio_file=args.audio,
        output_file=args.output,
        display_seconds=args.duration,
    )


if __name__ == "__main__":
    main()
