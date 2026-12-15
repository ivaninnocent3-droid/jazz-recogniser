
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

PITCH_CLASSES = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B",
]

SEGMENT_SECONDS = 6.0
MIN_FRAMES = 30


def pitch_name(bin_index):
    octave = 1 + bin_index // 12
    pitch_class = PITCH_CLASSES[bin_index % 12]
    return f"{pitch_class}{octave}"


def correlation(a, b):
    if np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return np.nan

    return float(np.corrcoef(a, b)[0, 1])


def percentile_rank(values):
    """Return relative ranks between 0 and 1."""
    if len(values) <= 1:
        return np.zeros_like(values, dtype=float)

    order = np.argsort(np.argsort(values))

    return order / (len(values) - 1)



def analyse_segment(log_magnitude, raw_magnitude, start, end):
    """
    Analyse every pitch and its octave within one time segment.

    Correlations are calculated both before and after removing
    the frame-wide median activity.
    """

    results = []

    frame_baseline = np.median(
        log_magnitude,
        axis=0,
        keepdims=True,
    )

    adjusted = log_magnitude - frame_baseline

    for lower_bin in range(72):
        octave_bin = lower_bin + 12

        lower = adjusted[lower_bin]
        octave = adjusted[octave_bin]

        lower_rank = percentile_rank(lower)
        octave_rank = percentile_rank(octave)

        lower_neighbour = adjusted[lower_bin + 11]

        # The upper neighbouring semitone is unavailable
        # for B6 because the CQT ends at B7.
        if lower_bin + 13 < 84:
            upper_neighbour = adjusted[lower_bin + 13]
            upper_neighbour_corr = correlation(
                lower,
                upper_neighbour,
            )
        else:
            upper_neighbour_corr = np.nan

        lower_neighbour_corr = correlation(
            lower,
            lower_neighbour,
        )

        exact_octave_corr = correlation(
            lower,
            octave,
        )

        neighbour_correlations = [
            value
            for value in [
                lower_neighbour_corr,
                upper_neighbour_corr,
            ]
            if np.isfinite(value)
        ]

        best_neighbour_corr = (
            max(neighbour_correlations)
            if neighbour_correlations
            else np.nan
        )

        coactive = (
            (lower_rank >= 0.75)
            & (octave_rank >= 0.75)
        )

        octave_only = (
            (octave_rank >= 0.75)
            & (lower_rank <= 0.25)
        )

        lower_only = (
            (lower_rank >= 0.75)
            & (octave_rank <= 0.25)
        )

        results.append({
            "pitch": pitch_name(lower_bin),
            "lower_bin": lower_bin,
            "octave_pitch": pitch_name(octave_bin),

            "raw_correlation": correlation(
                log_magnitude[lower_bin],
                log_magnitude[octave_bin],
            ),

            "adjusted_correlation": exact_octave_corr,

            "lower_neighbour_correlation": lower_neighbour_corr,
            "upper_neighbour_correlation": upper_neighbour_corr,

            "octave_minus_best_neighbour": (
                exact_octave_corr - best_neighbour_corr
                if np.isfinite(exact_octave_corr)
                and np.isfinite(best_neighbour_corr)
                else np.nan
            ),

            "coactive_percent": 100 * np.mean(coactive),
            "octave_only_percent": 100 * np.mean(octave_only),
            "lower_only_percent": 100 * np.mean(lower_only),

            "lower_p95_magnitude": np.percentile(
                raw_magnitude[lower_bin], 95
            ),

            "octave_p95_magnitude": np.percentile(
                raw_magnitude[octave_bin], 95
            ),
        })

    return results


def main():
    all_results = []

    recording_summaries = {}

    for recording_name, audio_path in RECORDINGS.items():
        print(f"\nAnalysing {recording_name}: {audio_path}")

        if not Path(audio_path).exists():
            raise FileNotFoundError(audio_path)

        features = extract_audio_features(audio_path)

        # Restore original CQT magnitudes.
        magnitude = np.expm1(
            np.clip(features.cqt, 0.0, 50.0)
        )

        # The stored CQT starts at C1:
        # bins 0-11 = C1-B1
        # bins 12-23 = C2-B2
        # ...
        # bins 72-83 = C7-B7

        log_magnitude = np.log1p(magnitude)

        duration = float(features.times[-1])

        segments = [("ALL", 0.0, duration)]

        start = 0.0

        while start < duration:
            end = min(start + SEGMENT_SECONDS, duration)

            segments.append((
                f"{start:.0f}-{end:.0f}s",
                start,
                end,
            ))

            start += SEGMENT_SECONDS

        recording_results = []

        for segment_name, start, end in segments:
            mask = (
                (features.times >= start)
                & (features.times < end)
            )

            if np.count_nonzero(mask) < MIN_FRAMES:
                continue

            segment_log = log_magnitude[:, mask]
            segment_raw = magnitude[:, mask]

            rows = analyse_segment(
                segment_log,
                segment_raw,
                start,
                end,
            )

            for row in rows:
                row["recording"] = recording_name
                row["segment"] = segment_name

                all_results.append(row)

            if segment_name == "ALL":
                recording_results = rows

        adjusted_values = np.array([
            row["adjusted_correlation"]
            for row in recording_results
        ])

        neighbour_values = np.array([
            np.nanmean([
                row["lower_neighbour_correlation"],
                row["upper_neighbour_correlation"],
            ])
            for row in recording_results
        ])

        specificity_values = np.array([
            row["octave_minus_best_neighbour"]
            for row in recording_results
        ])

        recording_summaries[recording_name] = {
            "octave": np.nanmedian(adjusted_values),
            "neighbours": np.nanmedian(neighbour_values),
            "specificity": np.nanmedian(specificity_values),
        }

        print(f"Duration: {duration:.1f}s")
        print(
            "Median adjusted octave correlation: "
            f"{np.nanmedian(adjusted_values):.3f}"
        )
        print(
            "Median neighbouring-semitone correlation: "
            f"{np.nanmedian(neighbour_values):.3f}"
        )
        print(
            "Median octave specificity: "
            f"{np.nanmedian(specificity_values):.3f}"
        )

        # Show the ten strongest octave relationships.
        strongest = sorted(
            recording_results,
            key=lambda row: (
                row["adjusted_correlation"]
                if np.isfinite(row["adjusted_correlation"])
                else -np.inf
            ),
            reverse=True,
        )

        print("\nStrongest octave relationships:")

        for row in strongest[:10]:
            print(
                f"  {row['pitch']:4s} -> "
                f"{row['octave_pitch']:4s} | "
                f"corr={row['adjusted_correlation']:.3f} | "
                f"octave-only={row['octave_only_percent']:.1f}% | "
                f"lower-only={row['lower_only_percent']:.1f}%"
            )

    # Save all measurements.
    csv_path = "reports/octave_relationships.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(all_results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(all_results)

    print(f"\nSaved detailed results to {csv_path}")

    # Build whole-recording comparison matrices.
    recordings = list(RECORDINGS.keys())

    correlations = np.full((72, len(recordings)), np.nan)
    specificity = np.full((72, len(recordings)), np.nan)

    for column, recording_name in enumerate(recordings):
        rows = [
            row for row in all_results
            if row["recording"] == recording_name
            and row["segment"] == "ALL"
        ]

        for row in rows:
            index = row["lower_bin"]

            correlations[index, column] = (
                row["adjusted_correlation"]
            )

            specificity[index, column] = (
                row["octave_minus_best_neighbour"]
            )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(15, 12),
    )

    images = [
        (correlations, "Adjusted octave correlation"),
        (specificity, "Octave specificity vs neighbours"),
    ]

    for ax, (values, title) in zip(axes, images):
        im = ax.imshow(
            values,
            aspect="auto",
            origin="lower",
            interpolation="nearest",
            vmin=-1,
            vmax=1,
        )

        ax.set_title(title)
        ax.set_xlabel("Recording")
        ax.set_ylabel("Lower pitch")

        ax.set_xticks(range(len(recordings)))
        ax.set_xticklabels(recordings)

        ax.set_yticks(range(72))
        ax.set_yticklabels([
            pitch_name(index)
            for index in range(72)
        ])

        fig.colorbar(im, ax=ax)

    fig.suptitle(
        "Octave relationships across all 84 CQT bins",
        fontsize=15,
    )

    plt.tight_layout()

    plot_path = "reports/octave_relationships.png"
    plt.savefig(plot_path, dpi=150)
    plt.show()

    print(f"Saved plot to {plot_path}")

    print("\nOVERALL COMPARISON")

    for name, summary in recording_summaries.items():
        print(
            f"{name:15s} | "
            f"octave={summary['octave']:.3f} | "
            f"neighbours={summary['neighbours']:.3f} | "
            f"specificity={summary['specificity']:.3f}"
        )


if __name__ == "__main__":
    main()
