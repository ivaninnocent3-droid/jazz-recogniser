
import argparse
import json
from pathlib import Path

import numpy as np

from jazz_recogniser.audio.features import extract_audio_features
from jazz_recogniser.audio.tempo import analyse_tempo
from jazz_recogniser.audio.beat_sampling import sample_harmonic_features
from jazz_recogniser.harmony.chord import (
    parse_chord_symbol,
    chord_to_pitch_classes,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TUNE_DIRECTORY = PROJECT_ROOT / "data" / "tunes"

PITCH_NAMES = (
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B",
)


def load_audio_profiles(audio_path: Path) -> dict:
    """Extract time-ordered pitch-class profiles from a recording."""

    print(f"\nAnalysing audio: {audio_path.name}")

    features = extract_audio_features(audio_path)
    tempo = analyse_tempo(audio_path)

    samples = sample_harmonic_features(
        features,
        tempo.beat_times,
    )

    profiles = []
    times = []
    magnitudes = []

    for sample in samples:
        # Retain the relative pitch-class distribution.
        pitch_class_magnitudes = (
            sample.cqt.reshape(7, 12).sum(axis=0)
        )

        total = float(pitch_class_magnitudes.sum())

        if total <= 0:
            continue

        profile = pitch_class_magnitudes / total

        profiles.append(profile)
        times.append(sample.time_seconds)
        magnitudes.append(total)

    if not profiles:
        raise ValueError("No usable harmonic samples were extracted.")

    return {
        "profiles": np.asarray(profiles, dtype=np.float64),
        "times": np.asarray(times, dtype=np.float64),
        "magnitudes": np.asarray(magnitudes, dtype=np.float64),
        "tempo": tempo,
    }


def load_chart_templates(chart: dict) -> tuple[np.ndarray, list[dict]]:
    """
    Convert a chord chart into a half-beat sequence of pitch-class
    templates.

    Each chord is represented for its notated duration. The result
    is a sequence of twelve-dimensional chord-tone profiles.
    """

    templates = []
    metadata = []

    for section in chart["sections"]:
        for bar in section["bars"]:
            for event in bar["chords"]:
                chord = parse_chord_symbol(event["symbol"])

                pitch_classes = chord_to_pitch_classes(chord)

                template = np.zeros(12, dtype=np.float64)
                template[list(pitch_classes)] = 1.0

                # Audio samples occur every half-beat.
                number_of_samples = max(
                    1,
                    round(float(event["duration"]) * 2),
                )

                for _ in range(number_of_samples):
                    templates.append(template.copy())

                    metadata.append({
                        "section": section["section_id"],
                        "bar": bar["bar_number"],
                        "beat": event["beat"],
                        "symbol": event["symbol"],
                    })

    if not templates:
        raise ValueError(
            f"Chart {chart.get('chart_id')} contains no chord events."
        )

    return np.asarray(templates), metadata


def transpose_profiles(
    profiles: np.ndarray,
    semitones: int,
) -> np.ndarray:
    """Transpose pitch-class profiles."""

    return np.roll(profiles, semitones, axis=1)


def cosine_distance(
    audio_profile: np.ndarray,
    chord_profile: np.ndarray,
) -> float:
    """Calculate cosine distance between two pitch-class profiles."""

    denominator = (
        np.linalg.norm(audio_profile)
        * np.linalg.norm(chord_profile)
    )

    if denominator <= 0:
        return 1.0

    similarity = float(
        np.dot(audio_profile, chord_profile) / denominator
    )

    return 1.0 - np.clip(similarity, 0.0, 1.0)


def subsequence_dtw(
    audio_profiles: np.ndarray,
    chart_profiles: np.ndarray,
    step_penalty: float = 0.05,
) -> dict:
    """
    Align the complete audio sequence against any contiguous
    subsequence of a chart.

    The chart may start before the recording begins and continue
    after it ends.

    Dynamic time warping allows the performance to use different
    chord durations and timing from the reference chart.
    """

    audio_count = len(audio_profiles)
    chart_count = len(chart_profiles)

    if audio_count == 0 or chart_count == 0:
        raise ValueError("Cannot align empty sequences.")

    # Local distances: audio samples x chart samples.
    local_costs = np.empty(
        (audio_count, chart_count),
        dtype=np.float64,
    )

    for audio_index in range(audio_count):
        for chart_index in range(chart_count):
            local_costs[audio_index, chart_index] = cosine_distance(
                audio_profiles[audio_index],
                chart_profiles[chart_index],
            )

    # Dynamic programming matrix.
    # Free starting position anywhere in the chart.
    costs = np.full(
        (audio_count + 1, chart_count + 1),
        np.inf,
        dtype=np.float64,
    )

    costs[0, :] = 0.0

    # Store predecessor direction:
    # 0 = diagonal, 1 = audio advances, 2 = chart advances.
    predecessors = np.full(
        (audio_count + 1, chart_count + 1),
        -1,
        dtype=np.int8,
    )

    for audio_index in range(1, audio_count + 1):
        for chart_index in range(1, chart_count + 1):

            previous = (
                costs[audio_index - 1, chart_index - 1],
                costs[audio_index - 1, chart_index] + step_penalty,
                costs[audio_index, chart_index - 1] + step_penalty,
            )

            direction = int(np.argmin(previous))

            costs[audio_index, chart_index] = (
                local_costs[audio_index - 1, chart_index - 1]
                + previous[direction]
            )

            predecessors[audio_index, chart_index] = direction

    # The complete audio must be aligned, but the chart can end
    # anywhere after the alignment.
    final_chart_index = int(
        np.argmin(costs[audio_count, 1:])
    ) + 1

    final_cost = float(
        costs[audio_count, final_chart_index]
    )

    # Reconstruct the alignment.
    audio_index = audio_count
    chart_index = final_chart_index

    alignment = []

    while audio_index > 0 and chart_index > 0:
        direction = predecessors[audio_index, chart_index]

        alignment.append({
            "audio_index": audio_index - 1,
            "chart_index": chart_index - 1,
            "local_cost": float(
                local_costs[audio_index - 1, chart_index - 1]
            ),
        })

        if direction == 0:
            audio_index -= 1
            chart_index -= 1

        elif direction == 1:
            audio_index -= 1

        elif direction == 2:
            chart_index -= 1

        else:
            break

    alignment.reverse()

    start_chart_index = (
        alignment[0]["chart_index"]
        if alignment else None
    )

    # Average local cost gives a more interpretable score.
    mean_distance = (
        float(np.mean([
            step["local_cost"]
            for step in alignment
        ]))
        if alignment else 1.0
    )

    return {
        "mean_distance": mean_distance,
        "similarity": 1.0 - mean_distance,
        "total_cost": final_cost,
        "alignment": alignment,
        "start_chart_index": start_chart_index,
        "end_chart_index": final_chart_index - 1,
    }


def load_tune_charts() -> list[dict]:
    """Load all valid tune charts in the database."""

    charts = []

    for file_path in sorted(TUNE_DIRECTORY.glob("*.json")):
        with file_path.open("r", encoding="utf-8") as file:
            tune = json.load(file)

        for chart in tune.get("charts", []):
            charts.append({
                "tune_id": tune["tune_id"],
                "title": tune["title"],
                "composer": tune.get("composer", "Unknown"),
                "chart": chart,
                "source_file": file_path.name,
            })

    return charts


def identify_tune(audio_path: Path) -> list[dict]:
    """Compare a recording against every tune and transposition."""

    audio = load_audio_profiles(audio_path)

    audio_profiles = audio["profiles"]
    results = []

    print(
        f"Estimated tempo: {audio['tempo'].estimated_bpm:.1f} BPM"
    )
    print(
        f"Audio samples: {len(audio_profiles)}"
    )
    print(
        f"Audio duration covered: "
        f"{audio['times'][0]:.2f}s–{audio['times'][-1]:.2f}s"
    )

    charts = load_tune_charts()

    if not charts:
        raise ValueError(
            f"No tune charts found in {TUNE_DIRECTORY}"
        )

    for candidate in charts:
        chart = candidate["chart"]

        print(
            f"\nComparing against "
            f"{candidate['title']} ({chart['chart_id']})..."
        )

        base_templates, metadata = load_chart_templates(chart)

        for transposition in range(12):
            transposed_templates = transpose_profiles(
                base_templates,
                transposition,
            )

            alignment_result = subsequence_dtw(
                audio_profiles,
                transposed_templates,
            )

            results.append({
                "title": candidate["title"],
                "composer": candidate["composer"],
                "tune_id": candidate["tune_id"],
                "chart_id": chart["chart_id"],
                "reference_key": chart["key"],
                "transposition": transposition,
                "transposed_key": PITCH_NAMES[
                    (
                        parse_chord_symbol(
                            chart["sections"][0]["bars"][0]["chords"][0]["symbol"]
                        ).root_pitch_class
                        + transposition
                    ) % 12
                ],
                "similarity": alignment_result["similarity"],
                "mean_distance": alignment_result["mean_distance"],
                "alignment": alignment_result["alignment"],
                "metadata": metadata,
                "audio_times": audio["times"],
            })

    results.sort(
        key=lambda result: result["mean_distance"]
    )

    return results


def print_results(results: list[dict], number: int = 10) -> None:
    """Print the strongest candidate matches."""

    print("\n" + "=" * 90)
    print("TUNE IDENTIFICATION RESULTS")
    print("=" * 90)

    print(
        f"{'Rank':<6}"
        f"{'Tune':<27}"
        f"{'Reference key':<17}"
        f"{'Transposition':<16}"
        f"{'Similarity':>12}"
    )

    for rank, result in enumerate(results[:number], start=1):
        print(
            f"{rank:<6}"
            f"{result['title']:<27}"
            f"{result['reference_key']:<17}"
            f"{result['transposition']:<16}"
            f"{result['similarity'] * 100:>10.2f}%"
        )

    if not results:
        return

    best = results[0]

    print("\nBest candidate:")
    print(f"  Tune: {best['title']}")
    print(f"  Composer: {best['composer']}")
    print(f"  Reference chart: {best['chart_id']}")
    print(f"  Reference key: {best['reference_key']}")
    print(f"  Transposition: {best['transposition']} semitones")
    print(f"  Estimated tonic: {best['transposed_key']}")
    print(f"  Similarity: {best['similarity'] * 100:.2f}%")

    alignment = best["alignment"]
    metadata = best["metadata"]
    audio_times = best["audio_times"]

    if alignment:
        first = alignment[0]
        last = alignment[-1]

        print(
            f"  Matched chart region: "
            f"bar {metadata[first['chart_index']]['bar']} to "
            f"bar {metadata[last['chart_index']]['bar']}"
        )

        print(
            f"  Audio region: "
            f"{audio_times[first['audio_index']]:.2f}s to "
            f"{audio_times[last['audio_index']]:.2f}s"
        )

    print("\nAligned chord examples:")

    # Print approximately 20 representative alignment points.
    indices = np.linspace(
        0,
        len(alignment) - 1,
        min(20, len(alignment)),
        dtype=int,
    ) if alignment else []

    for index in indices:
        step = alignment[int(index)]
        chart_event = metadata[step["chart_index"]]

        print(
            f"  {audio_times[step['audio_index']]:7.2f}s"
            f"  ->  bar {chart_event['bar']:>2}"
            f"  {chart_event['symbol']:<10}"
            f"  distance {step['local_cost']:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Identify a jazz tune using harmonic sequence matching."
    )

    parser.add_argument(
        "audio",
        nargs="?",
        type=Path,
        default=PROJECT_ROOT / "data" / "audio" / "autumn_leaves_1.wav",
        help="Path to the recording to identify.",
    )

    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Number of candidate results to print.",
    )

    args = parser.parse_args()

    if not args.audio.exists():
        raise SystemExit(f"Audio file not found: {args.audio}")

    results = identify_tune(args.audio)
    print_results(results, args.top)


if __name__ == "__main__":
    main()
