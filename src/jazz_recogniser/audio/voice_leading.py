
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from jazz_recogniser.audio.features import (
    AudioFeatures,
    CQT_OCTAVES,
    PITCH_CLASSES,
    extract_audio_features,
)


# The existing CQT starts at C1 and contains seven octaves.
# Therefore, bin 0 is MIDI note 24 (C1).
FIRST_MIDI_NOTE = 24
TOTAL_PITCH_BINS = CQT_OCTAVES * PITCH_CLASSES

PITCH_NAMES = (
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B",
)


def midi_note_name(midi_note: int) -> str:
    """Convert a MIDI note number into a conventional sharp-based name."""

    octave = midi_note // 12 - 1
    pitch_name = PITCH_NAMES[midi_note % 12]

    return f"{pitch_name}{octave}"


def _validate_features(features: AudioFeatures) -> None:
    """Validate the feature arrays needed for this analysis."""

    if features.cqt.ndim != 2:
        raise ValueError("CQT must be a two-dimensional array")

    if features.cqt.shape[0] != TOTAL_PITCH_BINS:
        raise ValueError(
            f"CQT must have shape ({TOTAL_PITCH_BINS}, frames)"
        )

    if features.times.ndim != 1:
        raise ValueError("Feature times must be one-dimensional")

    if len(features.times) != features.cqt.shape[1]:
        raise ValueError(
            "Feature times and CQT must have the same frame count"
        )

    if len(features.times) == 0:
        raise ValueError("Audio features contain no frames")

    if not np.all(np.isfinite(features.cqt)):
        raise ValueError("CQT contains non-finite values")

    if not np.all(np.isfinite(features.times)):
        raise ValueError("Feature times contain non-finite values")

    if np.any(features.cqt < 0):
        raise ValueError("Log CQT values cannot be negative")

    if np.any(np.diff(features.times) <= 0):
        raise ValueError("Feature times must be strictly increasing")

    if features.sample_rate <= 0 or features.hop_length <= 0:
        raise ValueError("Sample rate and hop length must be positive")


def _build_window_ranges(
    frame_count: int,
    frame_step_seconds: float,
    window_seconds: float,
    hop_seconds: float,
) -> list[tuple[int, int]]:
    """
    Create overlapping analysis windows covering the recording.

    The final window is explicitly included, even if the hop size
    would otherwise leave a short section of audio uncovered.
    """

    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")

    if hop_seconds <= 0:
        raise ValueError("hop_seconds must be positive")

    if frame_count < 1:
        raise ValueError("Audio features contain no frames")

    window_frames = max(
        1,
        round(window_seconds / frame_step_seconds),
    )

    hop_frames = max(
        1,
        round(hop_seconds / frame_step_seconds),
    )

    if frame_count <= window_frames:
        return [(0, frame_count)]

    last_start = frame_count - window_frames

    starts = list(
        range(
            0,
            last_start + 1,
            hop_frames,
        )
    )

    if starts[-1] != last_start:
        starts.append(last_start)

    return [
        (start, min(start + window_frames, frame_count))
        for start in starts
    ]


def _normalise_frames(magnitudes: np.ndarray) -> np.ndarray:
    """
    Normalise pitch activity independently in every frame.

    This reduces the effect of changes in overall recording
    loudness while retaining the relative strengths of pitches.
    """

    totals = magnitudes.sum(axis=0, keepdims=True)

    return np.divide(
        magnitudes,
        totals,
        out=np.zeros_like(magnitudes, dtype=np.float64),
        where=totals > 0,
    )


def _build_window_evidence(
    magnitudes: np.ndarray,
    normalised_frames: np.ndarray,
    start: int,
    end: int,
    times: np.ndarray,
    frame_step_seconds: float,
    top_n_notes: int,
) -> dict:
    """Extract pitch activity and persistence for one time window."""

    window_magnitudes = magnitudes[:, start:end]
    window_frames = normalised_frames[:, start:end]

    mean_magnitudes = window_magnitudes.mean(axis=1)

    # Average normalised activity gives every frame equal influence.
    pitch_profile = window_frames.mean(axis=1)

    total = float(pitch_profile.sum())

    if total > 0:
        pitch_profile = pitch_profile / total

    # Persistence measures how consistently a pitch appears.
    # A pitch present throughout the window has a value near 1.
    # A pitch appearing strongly in only a few frames has a lower value.
    maximum_activity = window_frames.max(axis=1)

    persistence = np.divide(
        pitch_profile,
        maximum_activity,
        out=np.zeros_like(pitch_profile),
        where=maximum_activity > 0,
    )

    persistence = np.clip(persistence, 0.0, 1.0)

    # Fold octave-specific evidence into pitch classes.
    pitch_class_profile = pitch_profile.reshape(
        CQT_OCTAVES,
        PITCH_CLASSES,
    ).sum(axis=0)

    # Keep the complete 84-bin representation, but also provide
    # a smaller human-readable list of the strongest pitches.
    strongest_indices = np.argsort(pitch_profile)[::-1][:top_n_notes]

    top_notes = []

    for index in strongest_indices:
        activity = float(pitch_profile[index])

        if activity <= 0:
            continue

        midi_note = FIRST_MIDI_NOTE + int(index)

        top_notes.append({
            "midi_note": midi_note,
            "note": midi_note_name(midi_note),
            "activity": activity,
            "persistence": float(persistence[index]),
            "peak_activity": float(maximum_activity[index]),
        })

    start_time = float(times[start])
    end_time = float(times[end - 1] + frame_step_seconds)

    return {
        "start_seconds": start_time,
        "end_seconds": end_time,
        "centre_seconds": (start_time + end_time) / 2.0,
        "frame_count": end - start,
        "activity": float(mean_magnitudes.mean()),

        # Full octave-specific pitch evidence.
        "note_profile": pitch_profile.tolist(),

        # Octave-independent pitch-class evidence.
        "pitch_class_profile": pitch_class_profile.tolist(),

        # Human-readable strongest pitches.
        "top_notes": top_notes,
    }


def _match_pitch_activity(
    previous_profile: np.ndarray,
    current_profile: np.ndarray,
    movement_temperature: float,
) -> dict:
    """
    Find plausible pitch correspondences between two time windows.

    This uses an optimal one-to-one assignment between the 84
    pitch bins in the two windows.

    A correspondence receives a higher score when:
    - The pitch has substantial activity in both windows.
    - The movement between the pitches is small.

    The algorithm does not claim that these are definitive
    musical voices. They are candidate pitch movements.

    Unmatched activity is retained separately as appearing
    or disappearing pitch evidence.
    """

    if movement_temperature <= 0:
        raise ValueError("movement_temperature must be positive")

    if previous_profile.shape != (TOTAL_PITCH_BINS,):
        raise ValueError("Previous pitch profile has an invalid shape")

    if current_profile.shape != (TOTAL_PITCH_BINS,):
        raise ValueError("Current pitch profile has an invalid shape")

    # Distance in semitones between every possible pair.
    pitch_indices = np.arange(TOTAL_PITCH_BINS)

    distances = np.abs(
        pitch_indices[:, np.newaxis]
        - pitch_indices[np.newaxis, :]
    )

    # A movement is more plausible when it is small.
    movement_similarity = np.exp(
        -distances / movement_temperature
    )

    # A match cannot explain more activity than either pitch has.
    shared_activity = np.minimum(
        previous_profile[:, np.newaxis],
        current_profile[np.newaxis, :],
    )

    # Find the globally best one-to-one assignment.
    assignment_scores = shared_activity * movement_similarity

    source_indices, target_indices = linear_sum_assignment(
        assignment_scores,
        maximize=True,
    )

    source_used = np.zeros(TOTAL_PITCH_BINS, dtype=np.float64)
    target_used = np.zeros(TOTAL_PITCH_BINS, dtype=np.float64)

    movements = []

    for source_index, target_index in zip(
        source_indices,
        target_indices,
    ):
        mass = float(
            min(
                previous_profile[source_index],
                current_profile[target_index],
            )
        )

        if mass <= 0:
            continue

        source_used[source_index] += mass
        target_used[target_index] += mass

        interval = int(target_index - source_index)

        source_midi = FIRST_MIDI_NOTE + int(source_index)
        target_midi = FIRST_MIDI_NOTE + int(target_index)

        movements.append({
            "from_midi": source_midi,
            "from_note": midi_note_name(source_midi),
            "to_midi": target_midi,
            "to_note": midi_note_name(target_midi),
            "interval_semitones": interval,
            "activity": mass,
        })

    # Activity that could not be matched is kept as a separate
    # appearance/disappearance signal.
    released_activity = np.maximum(
        previous_profile - source_used,
        0.0,
    )

    new_activity = np.maximum(
        current_profile - target_used,
        0.0,
    )

    movements.sort(
        key=lambda item: item["activity"],
        reverse=True,
    )

    stationary_mass = sum(
        movement["activity"]
        for movement in movements
        if movement["interval_semitones"] == 0
    )

    moving_mass = sum(
        movement["activity"]
        for movement in movements
        if movement["interval_semitones"] != 0
    )

    matched_mass = stationary_mass + moving_mass

    weighted_movement = sum(
        movement["activity"]
        * abs(movement["interval_semitones"])
        for movement in movements
    )

    mean_movement = (
        weighted_movement / matched_mass
        if matched_mass > 0
        else 0.0
    )

    # Total variation distance: 0 means identical distributions;
    # larger values mean more of the pitch activity has changed.
    profile_change = 0.5 * float(
        np.abs(previous_profile - current_profile).sum()
    )

    return {
        "profile_change": profile_change,
        "matched_activity": float(matched_mass),
        "stationary_activity": float(stationary_mass),
        "moving_activity": float(moving_mass),
        "new_activity": float(new_activity.sum()),
        "released_activity": float(released_activity.sum()),
        "mean_movement_semitones": float(mean_movement),
        "movements": movements,
        "new_notes": _top_unmatched_notes(
            new_activity,
            limit=8,
        ),
        "released_notes": _top_unmatched_notes(
            released_activity,
            limit=8,
        ),
    }


def _top_unmatched_notes(
    activity: np.ndarray,
    limit: int,
) -> list[dict]:
    """Return the strongest newly appearing or disappearing pitches."""

    indices = np.argsort(activity)[::-1][:limit]

    results = []

    for index in indices:
        amount = float(activity[index])

        if amount <= 0:
            continue

        midi_note = FIRST_MIDI_NOTE + int(index)

        results.append({
            "midi_note": midi_note,
            "note": midi_note_name(midi_note),
            "activity": amount,
        })

    return results


def analyse_voice_leading_features(
    features: AudioFeatures,
    window_seconds: float = 0.75,
    hop_seconds: float = 0.25,
    top_n_notes: int = 12,
    movement_temperature: float = 3.0,
) -> dict:
    """
    Analyse pitch continuity and possible voice leading.

    No chord labels or tune charts are used.

    The output contains:
    - Pitch activity across all 84 CQT bins.
    - Pitch persistence within each window.
    - Pitch-class activity.
    - Candidate pitch movements between windows.
    - Newly appearing and disappearing pitch activity.
    - Overall pitch-distribution changes.

    The scores describe evidence, not probabilities.
    """

    _validate_features(features)

    if not isinstance(top_n_notes, int) or isinstance(top_n_notes, bool):
        raise ValueError("top_n_notes must be an integer")

    if top_n_notes < 1 or top_n_notes > TOTAL_PITCH_BINS:
        raise ValueError(
            f"top_n_notes must be between 1 and {TOTAL_PITCH_BINS}"
        )

    if movement_temperature <= 0:
        raise ValueError("movement_temperature must be positive")

    times = features.times

    if len(times) > 1:
        frame_step_seconds = float(np.median(np.diff(times)))
    else:
        frame_step_seconds = (
            features.hop_length / features.sample_rate
        )

    if frame_step_seconds <= 0:
        raise ValueError("Invalid feature frame spacing")

    # The existing CQT stores log1p(magnitude).
    # Restore magnitudes before calculating relative pitch activity.
    magnitudes = np.expm1(
        np.clip(features.cqt, 0.0, 50.0)
    )

    normalised_frames = _normalise_frames(magnitudes)

    ranges = _build_window_ranges(
        frame_count=features.cqt.shape[1],
        frame_step_seconds=frame_step_seconds,
        window_seconds=window_seconds,
        hop_seconds=hop_seconds,
    )

    windows = [
        _build_window_evidence(
            magnitudes=magnitudes,
            normalised_frames=normalised_frames,
            start=start,
            end=end,
            times=times,
            frame_step_seconds=frame_step_seconds,
            top_n_notes=top_n_notes,
        )
        for start, end in ranges
    ]

    transitions = []

    for index in range(len(windows) - 1):
        previous = windows[index]
        current = windows[index + 1]

        previous_profile = np.asarray(
            previous["note_profile"],
            dtype=np.float64,
        )

        current_profile = np.asarray(
            current["note_profile"],
            dtype=np.float64,
        )

        pitch_class_change = 0.5 * float(
            np.abs(
                np.asarray(previous["pitch_class_profile"])
                - np.asarray(current["pitch_class_profile"])
            ).sum()
        )

        transition = _match_pitch_activity(
            previous_profile=previous_profile,
            current_profile=current_profile,
            movement_temperature=movement_temperature,
        )

        transition.update({
            "from_seconds": previous["centre_seconds"],
            "to_seconds": current["centre_seconds"],
            "pitch_class_change": pitch_class_change,
        })

        transitions.append(transition)

    duration_seconds = float(
        times[-1] + frame_step_seconds
    )

    return {
        "analysis_version": 1,
        "analysis_type": "pitch_continuity_and_voice_leading",
        "sample_rate": features.sample_rate,
        "duration_seconds": duration_seconds,
        "cqt_bins": TOTAL_PITCH_BINS,
        "first_midi_note": FIRST_MIDI_NOTE,
        "window_seconds": window_seconds,
        "hop_seconds": hop_seconds,
        "movement_temperature": movement_temperature,
        "window_count": len(windows),
        "transition_count": len(transitions),
        "score_note": (
            "Activity values are relative pitch evidence. "
            "Pitch movements are optimal-assignment hypotheses, "
            "not definitive separated musical voices. "
            "No values are calibrated probabilities."
        ),
        "windows": windows,
        "transitions": transitions,
    }


def analyse_voice_leading_file(
    audio_path: str | Path,
    window_seconds: float = 0.75,
    hop_seconds: float = 0.25,
    top_n_notes: int = 12,
    movement_temperature: float = 3.0,
) -> dict:
    """Extract audio features and analyse pitch continuity."""

    audio_path = Path(audio_path)

    if not audio_path.is_file():
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

    features = extract_audio_features(audio_path)

    report = analyse_voice_leading_features(
        features=features,
        window_seconds=window_seconds,
        hop_seconds=hop_seconds,
        top_n_notes=top_n_notes,
        movement_temperature=movement_temperature,
    )

    report["audio_file"] = str(audio_path)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Analyse pitch continuity and possible voice leading "
            "in a jazz recording."
        )
    )

    parser.add_argument(
        "audio",
        help="Path to the audio recording",
    )

    parser.add_argument(
        "--window-seconds",
        type=float,
        default=0.75,
        help="Length of each analysis window (default: 0.75)",
    )

    parser.add_argument(
        "--hop-seconds",
        type=float,
        default=0.25,
        help="Time between analysis windows (default: 0.25)",
    )

    parser.add_argument(
        "--top-n-notes",
        type=int,
        default=12,
        help="Number of strongest pitches to display per window",
    )

    parser.add_argument(
        "--movement-temperature",
        type=float,
        default=3.0,
        help=(
            "How strongly the matching algorithm favours "
            "small pitch movements (default: 3.0 semitones)"
        ),
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Optional JSON output path",
    )

    args = parser.parse_args()

    print(f"Analysing: {args.audio}")

    report = analyse_voice_leading_file(
        audio_path=args.audio,
        window_seconds=args.window_seconds,
        hop_seconds=args.hop_seconds,
        top_n_notes=args.top_n_notes,
        movement_temperature=args.movement_temperature,
    )

    print("\nAnalysis complete.")
    print(f"Duration: {report['duration_seconds']:.2f} seconds")
    print(f"Analysis windows: {report['window_count']}")
    print(f"Pitch transitions: {report['transition_count']}")

    print("\nPitch movement evidence:")

    display_step = max(
        1,
        round(1.0 / args.hop_seconds),
    )

    for transition in report["transitions"][::display_step]:
        timestamp = transition["to_seconds"]

        movements = [
            movement
            for movement in transition["movements"]
            if movement["interval_semitones"] != 0
        ][:4]

        movement_text = ", ".join(
            (
                f"{movement['from_note']}→{movement['to_note']}"
                f" ({movement['activity']:.2f})"
            )
            for movement in movements
        )

        if not movement_text:
            movement_text = "No substantial moving pitches"

        print(
            f"{timestamp:7.2f}s | "
            f"change={transition['profile_change']:.3f} | "
            f"stationary={transition['stationary_activity']:.3f} | "
            f"moving={transition['moving_activity']:.3f} | "
            f"{movement_text}"
        )

    if args.output:
        output_path = Path(args.output)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        print(f"\nFull report saved to: {output_path}")


if __name__ == "__main__":
    main()
