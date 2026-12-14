
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jazz_recogniser.audio.features import (
    AudioFeatures,
    extract_audio_features,
)
from jazz_recogniser.harmony.chord import (
    chord_to_pitch_classes,
    parse_chord_symbol,
)
from jazz_recogniser.harmony.pitch import SHARP_NOTES


# A deliberately broad initial vocabulary. We can expand it later
# when real recordings reveal which chord types are being confused.
CHORD_SUFFIXES = (
    "",
    "m",
    "dim",
    "aug",
    "sus2",
    "sus4",
    "add9",
    "6",
    "m6",
    "7",
    "maj7",
    "m7",
    "m7b5",
    "dim7",
    "mmaj7",
    "9",
    "m9",
    "maj9",
    "11",
    "m11",
    "13",
    "m13",
    "7b9",
    "7#9",
    "7#11",
    "7b13",
    "maj7#11",
)


@dataclass(frozen=True)
class ChordTemplate:
    """A chord represented by its expected pitch classes."""

    symbol: str
    root_pitch_class: int
    quality: str
    pitch_classes: tuple[int, ...]
    extensions: tuple[int, ...]
    alterations: tuple[str, ...]


def build_chord_templates() -> tuple[ChordTemplate, ...]:
    """
    Generate candidate chord templates for all twelve roots.

    Templates are derived from the project's existing chord parser
    and chord interval definitions, rather than duplicating them here.
    """

    templates = []

    for root in SHARP_NOTES:
        for suffix in CHORD_SUFFIXES:
            symbol = f"{root}{suffix}"

            try:
                chord = parse_chord_symbol(symbol)
                pitch_classes = chord_to_pitch_classes(chord)
            except (ValueError, KeyError):
                # A template is only included if the existing parser
                # and interval definitions both support it.
                continue

            templates.append(
                ChordTemplate(
                    symbol=symbol,
                    root_pitch_class=chord.root_pitch_class,
                    quality=chord.quality,
                    pitch_classes=tuple(sorted(set(pitch_classes))),
                    extensions=tuple(chord.extensions),
                    alterations=tuple(chord.alterations),
                )
            )

    return tuple(templates)


def rank_chords_for_chroma(
    chroma: np.ndarray,
    templates: tuple[ChordTemplate, ...] | None = None,
    top_n: int = 5,
) -> list[dict]:
    """
    Rank chord templates against one twelve-bin chroma vector.

    The score considers:
    - Average activity on expected chord tones.
    - Average activity outside the expected chord tones.
    - Additional evidence for the proposed root.

    Scores are ranking scores, NOT calibrated probabilities.
    """

    if not isinstance(chroma, np.ndarray):
        raise ValueError("Chroma must be a NumPy array")

    if chroma.shape != (12,):
        raise ValueError("Chroma must have shape (12,)")

    if not np.all(np.isfinite(chroma)):
        raise ValueError("Chroma must contain finite values")

    if np.any(chroma < 0):
        raise ValueError("Chroma cannot contain negative values")

    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
        raise ValueError("top_n must be a positive integer")

    total = float(chroma.sum())

    if total <= 1e-12:
        return []

    probabilities = chroma / total

    if templates is None:
        templates = build_chord_templates()

    results = []

    for template in templates:
        chord_tones = np.asarray(
            template.pitch_classes,
            dtype=int,
        )

        non_chord_tones = np.asarray(
            [
                pitch
                for pitch in range(12)
                if pitch not in template.pitch_classes
            ],
            dtype=int,
        )

        if len(chord_tones) == 0 or len(non_chord_tones) == 0:
            continue

        chord_activity = float(
            probabilities[chord_tones].mean()
        )

        non_chord_activity = float(
            probabilities[non_chord_tones].mean()
        )

        root_activity = float(
            probabilities[template.root_pitch_class]
        )

        # A chord should explain its own notes better than the
        # notes outside it. The root receives a smaller extra weight.
        harmonic_fit = chord_activity - non_chord_activity
        root_contrast = root_activity - float(probabilities.mean())

        score = (
            0.80 * harmonic_fit
            + 0.20 * root_contrast
        )

        results.append({
            "symbol": template.symbol,
            "root_pitch_class": template.root_pitch_class,
            "quality": template.quality,
            "pitch_classes": list(template.pitch_classes),
            "extensions": list(template.extensions),
            "alterations": list(template.alterations),
            "score": float(score),
            "harmonic_fit": float(harmonic_fit),
            "root_contrast": float(root_contrast),
        })

    results.sort(
        key=lambda result: (
            result["score"],
            result["symbol"],
        ),
        reverse=True,
    )

    return results[:top_n]


def _get_window_ranges(
    frame_count: int,
    frame_step_seconds: float,
    window_seconds: float,
    hop_seconds: float,
) -> list[tuple[int, int]]:
    """Return overlapping (start, end) frame ranges."""

    if frame_count < 1:
        raise ValueError("Audio features contain no frames")

    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")

    if hop_seconds <= 0:
        raise ValueError("hop_seconds must be positive")

    window_frames = max(
        1,
        round(window_seconds / frame_step_seconds),
    )

    hop_frames = max(
        1,
        round(hop_seconds / frame_step_seconds),
    )

    # Short recordings still receive one analysis window.
    if frame_count <= window_frames:
        return [(0, frame_count)]

    return [
        (start, min(start + window_frames, frame_count))
        for start in range(
            0,
            frame_count - window_frames + 1,
            hop_frames,
        )
    ]


def analyse_audio_features(
    features: AudioFeatures,
    window_seconds: float = 1.5,
    hop_seconds: float = 0.5,
    top_n: int = 5,
    activity_threshold: float = 1e-7,
) -> dict:
    """
    Produce ranked chord evidence throughout an audio recording.

    Each result describes a short overlapping time window.
    """

    chroma = features.chroma
    cqt = features.cqt
    times = features.times

    if chroma.ndim != 2 or chroma.shape[0] != 12:
        raise ValueError("Features must contain chroma with shape (12, frames)")

    if cqt.ndim != 2:
        raise ValueError("CQT must be a two-dimensional array")

    if chroma.shape[1] != cqt.shape[1]:
        raise ValueError("CQT and chroma must have the same frame count")

    if times.ndim != 1 or len(times) != chroma.shape[1]:
        raise ValueError("Time array does not match the feature frame count")

    if len(times) < 1:
        raise ValueError("Audio features contain no time frames")

    if len(times) > 1:
        frame_step_seconds = float(np.median(np.diff(times)))
    else:
        frame_step_seconds = (
            features.hop_length / features.sample_rate
        )

    if frame_step_seconds <= 0:
        raise ValueError("Invalid feature frame spacing")

    templates = build_chord_templates()

    ranges = _get_window_ranges(
        frame_count=chroma.shape[1],
        frame_step_seconds=frame_step_seconds,
        window_seconds=window_seconds,
        hop_seconds=hop_seconds,
    )

    windows = []

    for start, end in ranges:
        window_chroma = chroma[:, start:end].mean(axis=1)

        # features.cqt stores log1p(abs(CQT)).
        # Convert back to magnitude for a simple activity measure.
        window_magnitude = np.expm1(
            np.clip(cqt[:, start:end], 0.0, 50.0)
        )

        activity = float(window_magnitude.mean())

        candidates = (
            rank_chords_for_chroma(
                chroma=window_chroma,
                templates=templates,
                top_n=top_n,
            )
            if activity > activity_threshold
            else []
        )

        margin = (
            candidates[0]["score"] - candidates[1]["score"]
            if len(candidates) >= 2
            else None
        )

        start_time = float(times[start])
        end_time = float(times[end - 1] + frame_step_seconds)

        windows.append({
            "start_seconds": start_time,
            "end_seconds": end_time,
            "centre_seconds": (start_time + end_time) / 2,
            "activity": activity,
            "active": activity > activity_threshold,
            "best_score_margin": (
                float(margin)
                if margin is not None
                else None
            ),
            "candidates": candidates,
        })

    duration_seconds = float(times[-1] + frame_step_seconds)

    return {
        "analysis_version": 1,
        "sample_rate": features.sample_rate,
        "duration_seconds": duration_seconds,
        "window_seconds": window_seconds,
        "hop_seconds": hop_seconds,
        "template_count": len(templates),
        "window_count": len(windows),
        "score_note": (
            "Scores are heuristic ranking scores, not probabilities. "
            "The top candidate is not necessarily the correct chord."
        ),
        "windows": windows,
    }


def analyse_audio_file(
    audio_path: str | Path,
    window_seconds: float = 1.5,
    hop_seconds: float = 0.5,
    top_n: int = 5,
) -> dict:
    """Extract audio features and analyse their chord evidence."""

    audio_path = Path(audio_path)

    if not audio_path.is_file():
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

    features = extract_audio_features(audio_path)

    result = analyse_audio_features(
        features=features,
        window_seconds=window_seconds,
        hop_seconds=hop_seconds,
        top_n=top_n,
    )

    result["audio_file"] = str(audio_path)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyse ranked chord evidence in a jazz recording."
    )

    parser.add_argument(
        "audio",
        help="Path to the audio recording",
    )

    parser.add_argument(
        "--window-seconds",
        type=float,
        default=1.5,
        help="Length of each analysis window (default: 1.5)",
    )

    parser.add_argument(
        "--hop-seconds",
        type=float,
        default=0.5,
        help="Time between analysis windows (default: 0.5)",
    )

    parser.add_argument(
        "--top-n",
        type=int,
        default=5,
        help="Number of chord candidates per window (default: 5)",
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Optional JSON output path",
    )

    args = parser.parse_args()

    print(f"Analysing: {args.audio}")

    report = analyse_audio_file(
        audio_path=args.audio,
        window_seconds=args.window_seconds,
        hop_seconds=args.hop_seconds,
        top_n=args.top_n,
    )

    print("\nAnalysis complete.")
    print(f"Duration: {report['duration_seconds']:.2f} seconds")
    print(f"Chord templates: {report['template_count']}")
    print(f"Analysis windows: {report['window_count']}")

    print("\nRanked chord candidates:")

    # Print approximately one result every two seconds.
    display_step = max(
        1,
        round(2.0 / args.hop_seconds),
    )

    for window in report["windows"][::display_step]:
        timestamp = window["centre_seconds"]

        if not window["candidates"]:
            print(f"{timestamp:7.2f}s | No reliable pitch activity")
            continue

        candidates = ", ".join(
            f"{candidate['symbol']} ({candidate['score']:.3f})"
            for candidate in window["candidates"][:3]
        )

        print(f"{timestamp:7.2f}s | {candidates}")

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
