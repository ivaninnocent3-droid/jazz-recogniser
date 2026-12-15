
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

PITCH_NAMES = (
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B",
)


def cqt_bin_to_pitch(bin_index: int) -> str:
    octave = bin_index // 12 + 1
    pitch = PITCH_NAMES[bin_index % 12]
    return f"{pitch}{octave}"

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

        ranked_indices = np.argsort(magnitudes)[::-1]
        sorted_magnitudes = magnitudes[ranked_indices]

        total_shares = magnitudes / total

        top_indices = np.argsort(magnitudes)[::-1][:12]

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
            "ranked_indices": ranked_indices,
            "magnitudes": magnitudes,
            "total_magnitude": total,
            "pitch_shares": total_shares,
            "top_indices": top_indices,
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


def print_temporal_stability(results: list[dict]) -> None:
    print("\nTemporal pitch stability (top 12 reference)")

    number_of_samples = len(results)

    if number_of_samples == 0:
        return

    pitch_names = [
        f"{note}{octave}"
        for octave in range(1, 8)
        for note in (
            "C", "C#", "D", "D#", "E", "F",
            "F#", "G", "G#", "A", "A#", "B",
        )
    ]

    top12_presence = np.zeros((84, number_of_samples), dtype=bool)
    shares = np.zeros((84, number_of_samples))

    for sample_index, result in enumerate(results):
        top12_presence[
            result["top_indices"],
            sample_index,
        ] = True

        shares[:, sample_index] = result["pitch_shares"]

    occurrence_counts = top12_presence.sum(axis=1)
    occurrence_percentages = (
        occurrence_counts / number_of_samples * 100
    )

    overall_shares = shares.mean(axis=1) * 100

    mean_share_when_present = np.zeros(84)

    for pitch_index in range(84):
        present = top12_presence[pitch_index]

        if np.any(present):
            mean_share_when_present[pitch_index] = (
                shares[pitch_index, present].mean() * 100
            )

    longest_runs = np.zeros(84, dtype=int)

    for pitch_index in range(84):
        current_run = 0

        for present in top12_presence[pitch_index]:
            if present:
                current_run += 1
                longest_runs[pitch_index] = max(
                    longest_runs[pitch_index],
                    current_run,
                )
            else:
                current_run = 0

    ranked_indices = np.argsort(
        occurrence_counts
    )[::-1][:20]

    print(
        f"{'Pitch':>7}"
        f"{'Top-12 %':>12}"
        f"{'Longest run':>14}"
        f"{'Mean share when present':>25}"
        f"{'Overall share':>16}"
    )

    for index in ranked_indices:
        print(
            f"{pitch_names[index]:>7}"
            f"{occurrence_percentages[index]:>12.1f}"
            f"{longest_runs[index]:>14}"
            f"{mean_share_when_present[index]:>24.2f}%"
            f"{overall_shares[index]:>15.2f}%"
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


def print_ranked_pitches(
    recording_name: str,
    results: list[dict],
) -> None:
    print(f"\nRanked pitches: {recording_name}")

    # Select five evenly distributed samples.
    indices = np.linspace(
        0,
        len(results) - 1,
        min(5, len(results)),
        dtype=int,
    )

    for sample_index in indices:
        result = results[sample_index]

        print(
            f"\nTime: {result['time']:.2f}s "
            f"({result['subdivision']})"
        )

        print(
            f"{'Rank':>5}"
            f"{'Pitch':>8}"
            f"{'Magnitude':>14}"
            f"{'Share':>10}"
            f"{'Cumulative':>13}"
        )

        cumulative = 0.0

        for rank, bin_index in enumerate(
            result["ranked_indices"][:20],
            start=1,
        ):
            magnitude = float(result["magnitudes"][bin_index])
            share = magnitude / result["total_magnitude"]
            cumulative += share

            print(
                f"{rank:>5}"
                f"{cqt_bin_to_pitch(int(bin_index)):>8}"
                f"{magnitude:>14.4f}"
                f"{share * 100:>9.2f}%"
                f"{cumulative * 100:>11.2f}%"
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
        print_temporal_stability(results)
        print_ranked_pitches(filename, results)


if __name__ == "__main__":
    main()
