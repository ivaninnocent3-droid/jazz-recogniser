
from pathlib import Path
import argparse

import librosa
import numpy as np

from jazz_recogniser.audio.nnls_temporal import (
    extract_nnls_temporal_evidence,
)


DEFAULT_AUDIO_FILE = "data/audio/autumn_leaves_3.wav"
DEFAULT_OUTPUT_FILE = "experiments/reports/nnls_temporal_report.txt"


def pitch_name(pitch_index: int) -> str:
    """Convert an NNLS bin index into a pitch name.

    Bin 0 corresponds to C1, bin 1 to C#1, and so on.
    """
    return librosa.midi_to_note(24 + pitch_index)


def describe_pitch_activity(
    values: np.ndarray,
    count: int,
    multiplier: float = 100.0,
) -> str:
    """Return the strongest pitch values as readable text."""
    indices = np.argsort(values)[::-1][:count]

    entries = []

    for index in indices:
        value = values[index] * multiplier

        if value <= 0:
            continue

        entries.append(
            f"{pitch_name(int(index))} ({value:.2f})"
        )

    return ", ".join(entries) if entries else "None"


def analyse_interval(
    evidence,
    start: float,
    end: float,
    top_count: int,
) -> str:
    """Create a text summary for one time interval."""

    times = evidence.times

    mask = (times >= start) & (times < end)

    # Include the final frame if this is the last interval.
    if end >= times[-1]:
        mask |= times == times[-1]

    if not np.any(mask):
        return ""

    activations = evidence.activations[mask]
    relative = evidence.relative_strengths[mask]
    persistence = evidence.persistence[mask]
    attacks = evidence.attacks[mask]
    decays = evidence.decays[mask]

    # Average pitch prominence across the interval.
    mean_relative = np.mean(relative, axis=0)

    # Average persistence across the interval.
    mean_persistence = np.mean(persistence, axis=0)

    # Total raw NNLS activation gives context about how
    # much pitch activity was present overall.
    mean_total_activation = np.mean(
        np.sum(activations, axis=1)
    )

    # Average positive and negative changes.
    mean_attacks = np.mean(attacks, axis=0)
    mean_decays = np.mean(decays, axis=0)

    strongest_pitches = np.argsort(mean_relative)[::-1][
        :top_count
    ]

    lines = [
        f"{start:05.1f}s - {end:05.1f}s",
        f"  Total NNLS activation: {mean_total_activation:.3f}",
        "  Strongest pitches (relative strength %, persistence %):",
    ]

    for index in strongest_pitches:
        relative_percent = mean_relative[index] * 100
        persistence_percent = mean_persistence[index] * 100

        if relative_percent <= 0:
            continue

        lines.append(
            f"    {pitch_name(int(index)):4s} "
            f"{relative_percent:6.2f}% "
            f"(persistence {persistence_percent:6.2f}%)"
        )

    # Show the largest increases and decreases in relative
    # pitch strength. These are not necessarily note onsets
    # or offsets.
    lines.append(
        "  Strongest increases (percentage points per second):"
    )
    lines.append(
        "    " + describe_pitch_activity(
            mean_attacks,
            count=3,
        )
    )

    lines.append(
        "  Strongest decreases (percentage points per second):"
    )
    lines.append(
        "    " + describe_pitch_activity(
            mean_decays,
            count=3,
        )
    )

    return "\n".join(lines)


def generate_report(
    audio_file: str,
    interval_seconds: float,
    top_count: int,
) -> str:

    print(f"Extracting NNLS evidence from: {audio_file}")

    _, evidence = extract_nnls_temporal_evidence(audio_file)

    duration = float(evidence.times[-1])

    report_lines = [
        "NNLS TEMPORAL EVIDENCE REPORT",
        "=" * 60,
        f"Audio file: {audio_file}",
        f"Duration: {duration:.2f} seconds",
        f"Frames: {len(evidence.times)}",
        f"Frame interval: {evidence.frame_step_seconds:.4f} seconds",
        f"Pitch bins: {evidence.activations.shape[1]}",
        f"Reporting interval: {interval_seconds:.2f} seconds",
        "",
        "INTERPRETATION",
        "-" * 60,
        "Relative strength: pitch's share of the frame's total",
        "NNLS activation, averaged over the interval.",
        "",
        "Persistence: average smoothed relative strength.",
        "",
        "Increases/decreases: average positive/negative rate of",
        "change in relative strength, shown in percentage points",
        "per second. These do not directly identify note onsets",
        "or offsets.",
        "",
        "Total NNLS activation: average sum of raw pitch-bin",
        "activations. This provides context for quieter sections.",
        "",
        "=" * 60,
        "",
    ]

    start = 0.0

    while start < duration:
        end = min(start + interval_seconds, duration)

        section = analyse_interval(
            evidence,
            start,
            end,
            top_count,
        )

        if section:
            report_lines.append(section)
            report_lines.append("")

        start = end

    return "\n".join(report_lines)


def main():
    parser = argparse.ArgumentParser(
        description="Generate a text report of NNLS temporal pitch evidence."
    )

    parser.add_argument(
        "--audio",
        default=DEFAULT_AUDIO_FILE,
        help="Path to the audio file.",
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Length of each reporting interval in seconds.",
    )

    parser.add_argument(
        "--top",
        type=int,
        default=5,
        help="Number of strongest pitches to show per interval.",
    )

    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_FILE,
        help="Where to save the text report.",
    )

    args = parser.parse_args()

    if args.interval <= 0:
        parser.error("--interval must be greater than zero.")

    if args.top <= 0:
        parser.error("--top must be greater than zero.")

    if not Path(args.audio).exists():
        parser.error(f"Audio file not found: {args.audio}")

    report = generate_report(
        audio_file=args.audio,
        interval_seconds=args.interval,
        top_count=args.top,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")

    print()
    print(f"Report saved to: {output_path}")
    print()
    print(report)


if __name__ == "__main__":
    main()
