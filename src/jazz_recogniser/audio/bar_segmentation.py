
import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from jazz_recogniser.audio.tempo import (
    TempoAnalysis,
    analyse_tempo,
)


@dataclass(frozen=True)
class BeatSegment:
    beat_index: int
    bar_number: int
    beat_in_bar: int
    start_seconds: float
    end_seconds: float
    onset_strength: float


@dataclass(frozen=True)
class BarSegment:
    bar_number: int
    start_seconds: float
    end_seconds: float
    beats: tuple[BeatSegment, ...]
    complete: bool


@dataclass(frozen=True)
class BarSegmentation:
    beats_per_bar: int
    first_beat_in_bar: int
    bars: tuple[BarSegment, ...]
    beats: tuple[BeatSegment, ...]


@dataclass(frozen=True)
class AudioBarAnalysis:
    tempo: TempoAnalysis
    segmentation: BarSegmentation


def segment_bars(
    beat_times: np.ndarray,
    beat_strengths: np.ndarray | None = None,
    beats_per_bar: int = 4,
    first_beat_in_bar: int = 1,
) -> BarSegmentation:
    """
    Group detected beats into bars.

    By default, the first detected beat is treated as beat 1.

    first_beat_in_bar can be set to 1, 2, 3 or 4 to test
    alternative bar phases.

    Incomplete opening and ending bars are retained.
    """

    beat_times = np.asarray(beat_times, dtype=np.float64)

    if beat_times.ndim != 1:
        raise ValueError("Beat times must be a one-dimensional array")

    if beat_times.size == 0:
        raise ValueError("No beats were detected")

    if not np.all(np.isfinite(beat_times)):
        raise ValueError("Beat times must be finite")

    if np.any(beat_times < 0):
        raise ValueError("Beat times cannot be negative")

    if beat_times.size > 1 and np.any(np.diff(beat_times) <= 0):
        raise ValueError("Beat times must be strictly increasing")

    if (
        not isinstance(beats_per_bar, int)
        or isinstance(beats_per_bar, bool)
        or beats_per_bar <= 0
    ):
        raise ValueError("Beats per bar must be a positive integer")

    if (
        not isinstance(first_beat_in_bar, int)
        or isinstance(first_beat_in_bar, bool)
        or not 1 <= first_beat_in_bar <= beats_per_bar
    ):
        raise ValueError(
            "First beat in bar must be between 1 and beats_per_bar"
        )

    if beat_strengths is None:
        beat_strengths = np.zeros(
            len(beat_times),
            dtype=np.float64,
        )
    else:
        beat_strengths = np.asarray(
            beat_strengths,
            dtype=np.float64,
        )

        if beat_strengths.shape != beat_times.shape:
            raise ValueError(
                "Beat strengths must have the same shape as beat times"
            )

        if not np.all(np.isfinite(beat_strengths)):
            raise ValueError("Beat strengths must be finite")

    if len(beat_times) > 1:
        typical_interval = float(np.median(np.diff(beat_times)))
    else:
        # A single beat does not provide enough information to
        # estimate its interval. Use a neutral one-second duration.
        typical_interval = 1.0

    beat_segments = []

    for index, start in enumerate(beat_times):
        if index + 1 < len(beat_times):
            end = float(beat_times[index + 1])
        else:
            end = float(start + typical_interval)

        zero_based_beat = (first_beat_in_bar - 1) + index

        bar_number = zero_based_beat // beats_per_bar + 1
        beat_in_bar = zero_based_beat % beats_per_bar + 1

        beat_segments.append(
            BeatSegment(
                beat_index=index + 1,
                bar_number=bar_number,
                beat_in_bar=beat_in_bar,
                start_seconds=float(start),
                end_seconds=end,
                onset_strength=float(beat_strengths[index]),
            )
        )

    grouped_beats: dict[int, list[BeatSegment]] = {}

    for beat in beat_segments:
        grouped_beats.setdefault(
            beat.bar_number,
            [],
        ).append(beat)

    bars = []

    for bar_number, beats in grouped_beats.items():
        bars.append(
            BarSegment(
                bar_number=bar_number,
                start_seconds=beats[0].start_seconds,
                end_seconds=beats[-1].end_seconds,
                beats=tuple(beats),
                complete=(
                    len(beats) == beats_per_bar
                    and beats[0].beat_in_bar == 1
                    and beats[-1].beat_in_bar == beats_per_bar
                ),
            )
        )

    return BarSegmentation(
        beats_per_bar=beats_per_bar,
        first_beat_in_bar=first_beat_in_bar,
        bars=tuple(bars),
        beats=tuple(beat_segments),
    )


def analyse_audio_bars(
    audio_path: str | Path,
    beats_per_bar: int = 4,
    first_beat_in_bar: int = 1,
    start_bpm: float = 120.0,
) -> AudioBarAnalysis:
    """
    Run tempo estimation and divide the recording into bars.
    """

    tempo = analyse_tempo(
        audio_path,
        start_bpm=start_bpm,
    )

    segmentation = segment_bars(
        beat_times=tempo.beat_times,
        beat_strengths=tempo.beat_strengths,
        beats_per_bar=beats_per_bar,
        first_beat_in_bar=first_beat_in_bar,
    )

    return AudioBarAnalysis(
        tempo=tempo,
        segmentation=segmentation,
    )


def analysis_to_dict(
    analysis: AudioBarAnalysis,
) -> dict:
    """
    Convert the analysis into JSON-compatible data.
    """

    tempo = analysis.tempo
    segmentation = analysis.segmentation

    return {
        "duration_seconds": tempo.duration_seconds,
        "estimated_bpm": tempo.estimated_bpm,
        "alternative_tempos_bpm": list(
            tempo.alternative_tempos_bpm
        ),
        "tempo_stability": tempo.tempo_stability,
        "beat_interval_cv": tempo.beat_interval_cv,
        "beats_per_bar": segmentation.beats_per_bar,
        "first_beat_in_bar": segmentation.first_beat_in_bar,
        "bar_alignment": "relative_to_first_detected_beat",
        "total_beats": len(segmentation.beats),
        "total_bars": len(segmentation.bars),
        "beats": [
            asdict(beat)
            for beat in segmentation.beats
        ],
        "bars": [
            {
                "bar_number": bar.bar_number,
                "start_seconds": bar.start_seconds,
                "end_seconds": bar.end_seconds,
                "complete": bar.complete,
                "beats": [
                    asdict(beat)
                    for beat in bar.beats
                ],
            }
            for bar in segmentation.bars
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Estimate tempo and segment audio into bars."
    )

    parser.add_argument(
        "audio",
        type=Path,
        help="Path to the audio recording",
    )

    parser.add_argument(
        "--beats-per-bar",
        type=int,
        default=4,
        help="Number of beats per bar (default: 4)",
    )

    parser.add_argument(
        "--first-beat-in-bar",
        type=int,
        default=1,
        choices=(1, 2, 3, 4),
        help=(
            "Which beat of the bar the first detected beat represents "
            "(default: 1)"
        ),
    )

    parser.add_argument(
        "--start-bpm",
        type=float,
        default=120.0,
        help="Initial BPM assumption for beat tracking",
    )

    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON output path",
    )

    args = parser.parse_args()

    print(f"Analysing: {args.audio}")

    analysis = analyse_audio_bars(
        audio_path=args.audio,
        beats_per_bar=args.beats_per_bar,
        first_beat_in_bar=args.first_beat_in_bar,
        start_bpm=args.start_bpm,
    )

    report = analysis_to_dict(analysis)

    print()
    print(f"Duration: {report['duration_seconds']:.2f} seconds")
    print(f"Estimated tempo: {report['estimated_bpm']:.2f} BPM")
    print(
        "Alternative tempos:",
        ", ".join(
            f"{bpm:.2f}"
            for bpm in report["alternative_tempos_bpm"]
        ),
    )

    if report["tempo_stability"] is not None:
        print(
            "Tempo stability (heuristic): "
            f"{report['tempo_stability']:.3f}"
        )

    print(f"Detected beats: {report['total_beats']}")
    print(f"Detected bars: {report['total_bars']}")
    print()

    print("First 12 bars:")

    for bar in report["bars"][:12]:
        beat_times = ", ".join(
            f"{beat['start_seconds']:.2f}s"
            for beat in bar["beats"]
        )

        status = "complete" if bar["complete"] else "partial"

        print(
            f"Bar {bar['bar_number']:>3} "
            f"({status}): {beat_times}"
        )

    if args.output:
        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with args.output.open("w", encoding="utf-8") as file:
            json.dump(
                report,
                file,
                indent=2,
            )

        print()
        print(f"Full report saved to: {args.output}")


if __name__ == "__main__":
    main()
