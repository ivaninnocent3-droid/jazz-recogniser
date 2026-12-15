
from pathlib import Path

import numpy as np

from jazz_recogniser.audio.features import extract_audio_features
from jazz_recogniser.audio.tempo import analyse_tempo
from jazz_recogniser.audio.beat_sampling import sample_harmonic_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RECORDINGS = [
    "autumn_leaves_1.wav",
    "autumn_leaves_2.wav",
    "autumn_leaves_3.wav",
]

TOP_COUNTS = (1, 2, 3, 4, 5, 6, 8, 12)
TARGET_PROPORTIONS = (0.50, 0.70, 0.80, 0.90)

def analyse_recording(audio_path: Path) -> list[dict]:
    print(f"\nProcessing {audio_path.name}...")

    features = extract_audio_features(audio_path)
    tempo = analyse_tempo(audio_path)

    samples = sample_harmonic_features(
        features,
        tempo.beat_times,
    )

    results = []

    for sample in samples:
        magnitudes = sample.cqt

        total = float(magnitudes.sum())

        if total <= 0:
            continue

        sorted_magnitudes = np.sort(magnitudes)[::-1]

        proportions = {}

        for count in TOP_COUNTS:
            captured = float(sorted_magnitudes[:count].sum())
            proportions[count] = captured / total

        required_counts = {}

        cumulative_proportions = np.cumsum(sorted_magnitudes) / total

        for target in TARGET_PROPORTIONS:
            required_counts[target] = int(
                np.searchsorted(cumulative_proportions, target) + 1
            )

        results.append({
            "time": sample.time_seconds,
            "subdivision": sample.subdivision,
            "beat": sample.beat_index,
            "proportions": proportions,
            "required_counts": required_counts,
        })

    return results


def print_summary(recording_name: str, results: list[dict]) -> None:
    print(f"\n{'=' * 75}")
    print(recording_name)
    print(f"{'=' * 75}")

    print(f"Number of samples: {len(results)}")
    print()

    print(
        f"{'Top N':>6}"
        f"{'Mean %':>12}"
        f"{'Median %':>12}"
        f"{'10th %':>12}"
        f"{'90th %':>12}"
    )

    for count in TOP_COUNTS:
        values = np.array([
            result["proportions"][count] * 100
            for result in results
        ])

        print(
            f"{count:>6}"
            f"{np.mean(values):>12.2f}"
            f"{np.median(values):>12.2f}"
            f"{np.percentile(values, 10):>12.2f}"
            f"{np.percentile(values, 90):>12.2f}"
        )

def print_required_counts(
    recording_name: str,
    results: list[dict],
) -> None:
    print(f"\nRequired pitch counts: {recording_name}")

    print(
        f"{'Target':>10}"
        f"{'Mean':>10}"
        f"{'Median':>10}"
        f"{'10th %':>10}"
        f"{'90th %':>10}"
    )

    for target in TARGET_PROPORTIONS:
        values = np.array([
            result["required_counts"][target]
            for result in results
        ])

        print(
            f"{target * 100:>9.0f}%"
            f"{np.mean(values):>10.2f}"
            f"{np.median(values):>10.1f}"
            f"{np.percentile(values, 10):>10.1f}"
            f"{np.percentile(values, 90):>10.1f}"
        )


def print_examples(results: list[dict]) -> None:
    print("\nExample samples:")
    print(
        f"{'Time':>7}"
        f"{'Type':>12}"
        + "".join(f"{n:>9}" for n in TOP_COUNTS)
    )

    # Print up to 20 evenly distributed samples.
    indices = np.linspace(
        0,
        len(results) - 1,
        min(20, len(results)),
        dtype=int,
    )

    for index in indices:
        result = results[index]

        print(
            f"{result['time']:>7.2f}"
            f"{result['subdivision']:>12}"
            + "".join(
                f"{result['proportions'][n] * 100:>8.1f}%"
                for n in TOP_COUNTS
            )
        )


def main() -> None:
    for filename in RECORDINGS:
        audio_path = PROJECT_ROOT / "data" / "audio" / filename

        if not audio_path.exists():
            print(f"Missing recording: {audio_path}")
            continue

        results = analyse_recording(audio_path)

        print_summary(filename, results)
        print_required_counts(filename, results)
        print_examples(results)


if __name__ == "__main__":
    main()
