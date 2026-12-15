
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from jazz_recogniser.audio.features import extract_audio_features
from jazz_recogniser.audio.tempo import analyse_tempo
from jazz_recogniser.audio.beat_sampling import sample_harmonic_features
from jazz_recogniser.harmony.chord import (
    parse_chord_symbol,
    chord_to_pitch_classes,
)
from jazz_recogniser.harmony.pitch import (
    note_to_pitch_class,
    pitch_class_to_note,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TUNE_DIRECTORY = PROJECT_ROOT / "data" / "tunes"

# The audio sampler produces a sample at every beat and half-beat.
SAMPLES_PER_BEAT = 2

# Permitted DTW transitions:
# (1, 1): normal progression
# (1, 2): chart advances twice as quickly as the audio
# (2, 1): audio advances twice as quickly as the chart
#
# These transitions allow moderate timing variation without
# permitting arbitrarily long stretches on one chord.
DTW_TRANSITIONS = (
    (1, 1),
    (1, 2),
    (2, 1),
)

WARP_PENALTY = 0.04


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
        # Keep all octave-specific CQT evidence in the original
        # features, but use pitch classes for tune matching.
        pitch_class_magnitudes = (
            sample.cqt.reshape(7, 12).sum(axis=0)
        )

        total = float(pitch_class_magnitudes.sum())

        if total <= 0:
            continue

        profiles.append(pitch_class_magnitudes / total)
        times.append(sample.time_seconds)
        magnitudes.append(total)

    if not profiles:
        raise ValueError("No usable harmonic samples were extracted.")

    profiles = np.asarray(profiles, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    magnitudes = np.asarray(magnitudes, dtype=np.float64)

    # Quiet windows should contribute less to the alignment.
    # The square root reduces their influence without allowing
    # loud windows to dominate the score completely.
    reference_level = float(np.percentile(magnitudes, 90))

    if reference_level <= 0:
        raise ValueError("Audio contains no usable harmonic activity.")

    activity_weights = np.sqrt(
        np.clip(magnitudes / reference_level, 0.0, 1.0)
    )

    # Do not let quiet samples disappear entirely.
    activity_weights = np.maximum(activity_weights, 0.20)

    return {
        "profiles": profiles,
        "times": times,
        "magnitudes": magnitudes,
        "activity_weights": activity_weights,
        "tempo": tempo,
    }


def load_chart_templates(chart: dict) -> tuple[np.ndarray, list[dict]]:
    """
    Convert a chart into a half-beat sequence of chord templates.

    Chord events are placed at their actual notated beat positions
    within each bar. This also supports bars containing multiple
    chords, such as two chords lasting two beats each.
    """

    templates = []
    metadata = []

    time_signature = chart.get("time_signature", [4, 4])

    if (
        not isinstance(time_signature, list)
        or len(time_signature) != 2
        or time_signature[0] <= 0
        or time_signature[1] <= 0
    ):
        raise ValueError(
            f"Invalid time signature in chart {chart.get('chart_id')}"
        )

    numerator, denominator = time_signature

    # This experiment currently assumes quarter-note beats.
    if denominator != 4:
        raise ValueError(
            "Only charts with a quarter-note denominator are supported."
        )

    slots_per_bar = numerator * SAMPLES_PER_BEAT

    for section in chart["sections"]:
        for bar in section["bars"]:

            bar_templates = [None] * slots_per_bar
            bar_metadata = [None] * slots_per_bar

            for event in bar["chords"]:
                chord = parse_chord_symbol(event["symbol"])

                pitch_classes = chord_to_pitch_classes(chord)

                template = np.zeros(12, dtype=np.float64)
                template[list(pitch_classes)] = 1.0

                start_slot = round(
                    (float(event["beat"]) - 1.0)
                    * SAMPLES_PER_BEAT
                )

                duration_slots = round(
                    float(event["duration"])
                    * SAMPLES_PER_BEAT
                )

                end_slot = start_slot + duration_slots

                if (
                    start_slot < 0
                    or duration_slots <= 0
                    or end_slot > slots_per_bar
                ):
                    raise ValueError(
                        f"Invalid chord timing in bar "
                        f"{bar['bar_number']}: {event}"
                    )

                for slot in range(start_slot, end_slot):
                    if bar_templates[slot] is not None:
                        raise ValueError(
                            f"Overlapping chord events in "
                            f"bar {bar['bar_number']}."
                        )

                    bar_templates[slot] = template.copy()

                    bar_metadata[slot] = {
                        "section": section["section_id"],
                        "bar": bar["bar_number"],
                        "beat": 1 + slot / SAMPLES_PER_BEAT,
                        "symbol": event["symbol"],
                    }

            if any(item is None for item in bar_templates):
                raise ValueError(
                    f"Uncovered time in bar {bar['bar_number']}."
                )

            templates.extend(bar_templates)
            metadata.extend(bar_metadata)

    if not templates:
        raise ValueError(
            f"Chart {chart.get('chart_id')} contains no chord events."
        )

    return np.asarray(templates), metadata


def get_transposed_key(reference_key: str, semitones: int) -> str:
    """Transpose the actual chart tonic, preserving major/minor mode."""

    match = re.fullmatch(
        r"\s*([A-Ga-g][#b]?)\s+(major|minor)\s*",
        reference_key,
        flags=re.IGNORECASE,
    )

    if not match:
        raise ValueError(
            f"Unsupported chart key format: {reference_key}"
        )

    tonic, mode = match.groups()

    tonic_pitch_class = note_to_pitch_class(tonic)

    transposed_pitch_class = (
        tonic_pitch_class + semitones
    ) % 12

    return (
        f"{pitch_class_to_note(transposed_pitch_class)} "
        f"{mode.lower()}"
    )


def build_local_costs(
    audio_profiles: np.ndarray,
    chart_profiles: np.ndarray,
    activity_weights: np.ndarray,
) -> np.ndarray:
    """
    Calculate weighted cosine distances between every audio
    sample and every chart position.
    """

    audio_norms = np.linalg.norm(
        audio_profiles,
        axis=1,
        keepdims=True,
    )

    chart_norms = np.linalg.norm(
        chart_profiles,
        axis=1,
        keepdims=True,
    )

    denominators = audio_norms @ chart_norms.T

    similarities = np.divide(
        audio_profiles @ chart_profiles.T,
        denominators,
        out=np.zeros(
            (len(audio_profiles), len(chart_profiles)),
            dtype=np.float64,
        ),
        where=denominators > 0,
    )

    distances = 1.0 - np.clip(similarities, 0.0, 1.0)

    # Apply confidence weights to the audio samples.
    return distances * activity_weights[:, np.newaxis]


def constrained_dtw(
    local_costs: np.ndarray,
    activity_weights: np.ndarray,
    start_chart_positions: int,
) -> dict:
    """
    Align the complete audio against any contiguous section of
    a repeated chart.

    The audio must be consumed completely, but the chart alignment
    can start and finish at any position.

    Every transition evaluates all newly consumed audio and chart
    positions. Each audio sample contributes to the final score
    exactly once.
    """

    audio_count, chart_count = local_costs.shape

    if audio_count == 0 or chart_count == 0:
        raise ValueError("Cannot align empty sequences.")

    if not 0 < start_chart_positions <= chart_count:
        raise ValueError("Invalid number of possible chart start positions.")

    costs = np.full(
        (audio_count + 1, chart_count + 1),
        np.inf,
        dtype=np.float64,
    )

    predecessors = np.full(
        (audio_count + 1, chart_count + 1),
        -1,
        dtype=np.int8,
    )

    # The chart can start at any position within its first cycle.
    # Each column represents a boundary before a chart position.
    costs[0, :start_chart_positions + 1] = 0.0

    for audio_index in range(1, audio_count + 1):
        for chart_index in range(1, chart_count + 1):

            best_cost = np.inf
            best_direction = -1

            for direction, (audio_step, chart_step) in enumerate(
                DTW_TRANSITIONS
            ):
                previous_audio = audio_index - audio_step
                previous_chart = chart_index - chart_step

                if previous_audio < 0 or previous_chart < 0:
                    continue

                previous_cost = costs[
                    previous_audio,
                    previous_chart,
                ]

                if not np.isfinite(previous_cost):
                    continue

                consumed_audio = range(
                    audio_index - audio_step,
                    audio_index,
                )

                consumed_chart = range(
                    chart_index - chart_step,
                    chart_index,
                )

                # Evaluate every newly consumed audio/chart pairing.
                # Each audio sample is averaged across the chart
                # positions consumed by this transition.
                edge_cost = 0.0
                edge_weight = 0.0

                for audio_position in consumed_audio:
                    sample_weight = activity_weights[audio_position]

                    sample_cost = np.mean(
                        local_costs[
                            audio_position,
                            list(consumed_chart),
                        ]
                    )

                    edge_cost += sample_weight * sample_cost
                    edge_weight += sample_weight

                # Penalise non-diagonal transitions slightly.
                # This discourages unnecessary warping.
                transition_penalty = (
                    WARP_PENALTY * edge_weight
                    if direction != 0
                    else 0.0
                )

                candidate_cost = (
                    previous_cost
                    + edge_cost
                    + transition_penalty
                )

                if candidate_cost < best_cost:
                    best_cost = candidate_cost
                    best_direction = direction

            costs[audio_index, chart_index] = best_cost
            predecessors[audio_index, chart_index] = best_direction

    # The recording must be completely consumed, but the chart
    # alignment is allowed to finish at any position.
    final_row = costs[audio_count, 1:]

    if not np.isfinite(final_row).any():
        raise ValueError("No valid partial chart alignment found.")

    end_chart_boundary = int(np.argmin(final_row)) + 1
    final_cost = float(costs[audio_count, end_chart_boundary])

    # Reconstruct the alignment.
    audio_index = audio_count
    chart_index = end_chart_boundary

    alignment = []

    while audio_index > 0:
        direction = int(
            predecessors[audio_index, chart_index]
        )

        if direction < 0:
            raise RuntimeError("DTW path reconstruction failed.")

        audio_step, chart_step = DTW_TRANSITIONS[direction]

        consumed_audio = range(
            audio_index - audio_step,
            audio_index,
        )

        consumed_chart = list(range(
            chart_index - chart_step,
            chart_index,
        ))

        for audio_position in consumed_audio:
            local_distance = float(np.mean(
                local_costs[
                    audio_position,
                    consumed_chart,
                ]
            ))

            alignment.append({
                "audio_index": audio_position,
                "chart_indices": consumed_chart.copy(),
                "local_cost": local_distance,
            })

        audio_index -= audio_step
        chart_index -= chart_step

    alignment.reverse()

    if not alignment:
        raise RuntimeError("Reconstructed alignment is empty.")

    total_weight = float(activity_weights.sum())

    weighted_local_distance = sum(
        step["local_cost"]
        * activity_weights[step["audio_index"]]
        for step in alignment
    )

    mean_local_distance = (
        weighted_local_distance / total_weight
    )

    # The difference between the final DTW cost and the local
    # distance cost represents the accumulated warping penalty.
    warp_penalty = final_cost - weighted_local_distance

    mean_distance = final_cost / total_weight

    return {
        "mean_distance": float(mean_distance),
        "mean_local_distance": float(mean_local_distance),
        "similarity": float(1.0 - mean_distance),
        "total_cost": final_cost,
        "warp_penalty": float(warp_penalty),
        "alignment": alignment,
        "chart_start_index": alignment[0]["chart_indices"][0],
        "chart_end_index": alignment[-1]["chart_indices"][-1],
    }

def choose_chart_repetitions(
    audio_count: int,
    chart_count: int,
) -> int:
    """
    Choose enough chart copies to allow the complete recording
    to align, including at the maximum permitted chart progression.

    The alignment itself decides how much of the chart is used.
    """

    return max(
        2,
        math.ceil((2 * audio_count) / chart_count) + 1,
    )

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


def identify_tune(
    audio_path: Path,
    charts: list[dict] | None = None,
) -> list[dict]:
    """Compare a recording against every tune and transposition.

    charts defaults to every chart in data/tunes/ (see load_tune_charts
    for the entry format).
    """

    audio = load_audio_profiles(audio_path)

    audio_profiles = audio["profiles"]
    activity_weights = audio["activity_weights"]

    results = []

    print(
        f"Estimated tempo: {audio['tempo'].estimated_bpm:.1f} BPM"
    )
    print(f"Audio samples: {len(audio_profiles)}")
    print(
        f"Audio duration covered: "
        f"{audio['times'][0]:.2f}s–{audio['times'][-1]:.2f}s"
    )

    if charts is None:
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

        base_templates, base_metadata = load_chart_templates(chart)

        chart_repetitions = choose_chart_repetitions(
            len(audio_profiles),
            len(base_templates),
        )

        repeated_metadata = (
            base_metadata * chart_repetitions
        )

        print(
            f"  Searching across {chart_repetitions} "
            f"copies of the chart."
        )

        for transposition in range(12):
            transposed_templates = np.roll(
                base_templates,
                transposition,
                axis=1,
            )

            repeated_templates = np.tile(
                transposed_templates,
                (chart_repetitions, 1),
            )

            local_costs = build_local_costs(
                audio_profiles,
                repeated_templates,
                activity_weights,
            )

            alignment_result = constrained_dtw(
                local_costs,
                activity_weights,
                start_chart_positions=len(base_templates),
            )

            results.append({
                "title": candidate["title"],
                "composer": candidate["composer"],
                "tune_id": candidate["tune_id"],
                "chart_id": chart["chart_id"],
                "reference_key": chart["key"],
                "transposition": transposition,
                "transposed_key": get_transposed_key(
                    chart["key"],
                    transposition,
                ),
                "chart_repetitions": chart_repetitions,
                "similarity": alignment_result["similarity"],
                "mean_distance": alignment_result["mean_distance"],
                "mean_local_distance": (
                    alignment_result["mean_local_distance"]
                ),
                "warp_penalty": alignment_result["warp_penalty"],
                "alignment": alignment_result["alignment"],
                "chart_start_index": (
                    alignment_result["chart_start_index"]
                ),
                "chart_end_index": (
                    alignment_result["chart_end_index"]
                ),
                "metadata": repeated_metadata,
                "audio_times": audio["times"],
            })

    results.sort(
        key=lambda result: result["mean_distance"]
    )

    return results


def print_results(
    results: list[dict],
    number: int = 10,
) -> None:
    """Print the strongest candidate matches."""

    print("\n" + "=" * 105)
    print("TUNE IDENTIFICATION RESULTS")
    print("=" * 105)

    print(
        f"{'Rank':<6}"
        f"{'Tune':<27}"
        f"{'Reference key':<17}"
        f"{'Transpose':<12}"
        f"{'Distance':>11}"
    )

    for rank, result in enumerate(results[:number], start=1):
        print(
            f"{rank:<6}"
            f"{result['title']:<27}"
            f"{result['reference_key']:<17}"
            f"{result['transposition']:<12}"
            f"{result['mean_distance']:>11.4f}"
        )

    if not results:
        print("\nNo candidate matches were found.")
        return

    best = results[0]

    print("\nBest candidate:")
    print(f"  Tune: {best['title']}")
    print(f"  Composer: {best['composer']}")
    print(f"  Reference chart: {best['chart_id']}")
    print(f"  Reference key: {best['reference_key']}")
    print(f"  Transposition: {best['transposition']} semitones")
    print(f"  Estimated key: {best['transposed_key']}")
    print(
        f"  Chart copies searched: "
        f"{best['chart_repetitions']}"
    )
    print(f"  Mean distance: {best['mean_distance']:.4f}")

    print(
        "  Similarity score: "
        f"{best['similarity'] * 100:.2f}% "
        "(comparison score, not probability)"
    )

    alignment = best["alignment"]
    metadata = best["metadata"]
    audio_times = best["audio_times"]

    if alignment:
        first_chart_index = best["chart_start_index"]
        last_chart_index = best["chart_end_index"]

        first_event = metadata[first_chart_index]
        last_event = metadata[last_chart_index]

        print(
            f"  Matched chart region: "
            f"bar {first_event['bar']} beat "
            f"{first_event['beat']:.1f} to "
            f"bar {last_event['bar']} beat "
            f"{last_event['beat']:.1f}"
        )

        print(
            f"  Audio region: "
            f"{audio_times[alignment[0]['audio_index']]:.2f}s to "
            f"{audio_times[alignment[-1]['audio_index']]:.2f}s"
        )

    print("\nAligned chord examples:")

    indices = np.linspace(
        0,
        len(alignment) - 1,
        min(20, len(alignment)),
        dtype=int,
    ) if alignment else []

    for index in indices:
        step = alignment[int(index)]

        chart_events = [
            metadata[position]
            for position in step["chart_indices"]
        ]

        first_event = chart_events[0]

        symbols = list(dict.fromkeys(
            event["symbol"]
            for event in chart_events
        ))

        chord_description = " / ".join(symbols)

        print(
            f"  {audio_times[step['audio_index']]:7.2f}s"
            f"  ->  bar {first_event['bar']:>2}"
            f"  beat {first_event['beat']:>4.1f}"
            f"  {chord_description:<15}"
            f"  distance {step['local_cost']:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Identify a jazz tune using repeated, "
            "constrained harmonic sequence matching."
        )
    )

    parser.add_argument(
        "audio",
        nargs="?",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "audio"
            / "autumn_leaves_1.wav"
        ),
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

    if args.top <= 0:
        raise SystemExit("--top must be greater than zero.")

    results = identify_tune(args.audio)
    print_results(results, args.top)


if __name__ == "__main__":
    main()
