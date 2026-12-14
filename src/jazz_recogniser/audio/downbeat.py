
import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from jazz_recogniser.audio.bar_segmentation import segment_bars
from jazz_recogniser.audio.features import extract_audio_features
from jazz_recogniser.audio.tempo import analyse_tempo, TempoAnalysis
from jazz_recogniser.audio.features import AudioFeatures


@dataclass(frozen=True)
class DownbeatPhase:
    first_beat_in_bar: int
    score: float
    onset_score: float
    bass_score: float
    harmonic_score: float
    beats_evaluated: int


@dataclass(frozen=True)
class DownbeatAnalysis:
    tempo: TempoAnalysis
    phases: tuple[DownbeatPhase, ...]
    best_phase: int
    score_margin: float
    confidence_label: str
    ambiguous: bool
    segmentations: tuple


def _validate_features(features: AudioFeatures) -> None:
    if features.cqt.ndim != 2 or features.cqt.shape[0] < 36:
        raise ValueError("CQT must have shape (at least 36 bins, frames)")

    if features.chroma.ndim != 2 or features.chroma.shape[0] != 12:
        raise ValueError("Chroma must have shape (12, frames)")

    frame_count = features.cqt.shape[1]

    if frame_count == 0:
        raise ValueError("Audio features contain no frames")

    if features.chroma.shape[1] != frame_count:
        raise ValueError("CQT and chroma must have the same frame count")

    if features.times.shape != (frame_count,):
        raise ValueError("Feature times must match the number of frames")

    for name, values in (
        ("CQT", features.cqt),
        ("chroma", features.chroma),
        ("feature times", features.times),
    ):
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must contain finite values")

    if np.any(features.cqt < 0) or np.any(features.chroma < 0):
        raise ValueError("CQT and chroma values cannot be negative")

    if np.any(np.diff(features.times) <= 0):
        raise ValueError("Feature times must be strictly increasing")


def _standardise_phase_scores(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)

    if values.shape != (4,):
        raise ValueError("Exactly four phase values are required")

    standard_deviation = float(np.std(values))

    if standard_deviation < 1e-10:
        return np.zeros(4, dtype=np.float64)

    return (values - np.mean(values)) / standard_deviation


def _frame_range(
    times: np.ndarray,
    start_seconds: float,
    end_seconds: float,
) -> tuple[int, int]:
    start = int(np.searchsorted(times, start_seconds, side="left"))
    end = int(np.searchsorted(times, end_seconds, side="left"))

    start = min(max(start, 0), len(times))
    end = min(max(end, start), len(times))

    return start, end


def _beat_evidence(
    beat_times: np.ndarray,
    features: AudioFeatures,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate bass energy and harmonic novelty around each beat.

    Bass energy uses the first 36 CQT bins, covering C1 to just
    below C4 because the existing extractor starts at C1.

    Harmonic novelty compares the pitch-class distribution around
    each beat with the distribution during the preceding beat.
    """

    times = features.times
    cqt = features.cqt
    chroma = features.chroma

    beat_count = len(beat_times)

    bass_values = np.zeros(beat_count, dtype=np.float64)
    harmonic_values = np.zeros(beat_count, dtype=np.float64)

    low_register = np.expm1(
        np.clip(cqt[:36], 0.0, 50.0)
    )

    for index, beat_time in enumerate(beat_times):
        if index + 1 < beat_count:
            interval = float(beat_times[index + 1] - beat_time)
        elif index > 0:
            interval = float(beat_time - beat_times[index - 1])
        else:
            interval = 0.5

        if interval <= 0:
            continue

        # Measure early-beat bass activity.
        start, end = _frame_range(
            times,
            float(beat_time),
            float(beat_time + 0.35 * interval),
        )

        if end <= start:
            nearest = int(np.argmin(np.abs(times - beat_time)))
            start, end = nearest, nearest + 1

        bass_window = low_register[:, start:end]

        if bass_window.size:
            bass_values[index] = np.log1p(
                float(np.mean(bass_window))
            )

        # Compare the pitch-class distribution around this beat
        # with the preceding beat.
        if index == 0:
            continue

        previous_start, previous_end = _frame_range(
            times,
            float(beat_times[index - 1]),
            float(beat_time),
        )

        previous_window = chroma[:, previous_start:previous_end]
        current_window = chroma[:, start:end]

        if not previous_window.size or not current_window.size:
            continue

        previous_chroma = np.mean(previous_window, axis=1)
        current_chroma = np.mean(current_window, axis=1)

        previous_norm = float(np.linalg.norm(previous_chroma))
        current_norm = float(np.linalg.norm(current_chroma))

        if previous_norm < 1e-10 or current_norm < 1e-10:
            continue

        similarity = float(
            np.dot(previous_chroma, current_chroma)
            / (previous_norm * current_norm)
        )

        harmonic_values[index] = 1.0 - np.clip(
            similarity,
            -1.0,
            1.0,
        )

    return bass_values, harmonic_values


def estimate_downbeat_phase(
    beat_times: np.ndarray,
    beat_strengths: np.ndarray,
    features: AudioFeatures,
    beats_per_bar: int = 4,
) -> tuple[DownbeatPhase, ...]:
    """
    Rank the four possible 4/4 bar alignments.

    first_beat_in_bar=1 means the first detected beat is beat 1.
    first_beat_in_bar=2 means the first detected beat is beat 2.
    And so on.

    Scores are relative heuristic scores, not probabilities.
    """

    beat_times = np.asarray(beat_times, dtype=np.float64)
    beat_strengths = np.asarray(beat_strengths, dtype=np.float64)

    if beat_times.ndim != 1 or beat_times.size < 8:
        raise ValueError("At least eight detected beats are required")

    if not np.all(np.isfinite(beat_times)):
        raise ValueError("Beat times must be finite")

    if np.any(beat_times < 0):
        raise ValueError("Beat times cannot be negative")

    if np.any(np.diff(beat_times) <= 0):
        raise ValueError("Beat times must be strictly increasing")

    if beat_strengths.shape != beat_times.shape:
        raise ValueError("Beat strengths must match beat times")

    if not np.all(np.isfinite(beat_strengths)):
        raise ValueError("Beat strengths must be finite")

    if (
        not isinstance(beats_per_bar, int)
        or isinstance(beats_per_bar, bool)
        or beats_per_bar != 4
    ):
        raise ValueError("Downbeat estimation currently supports 4/4 only")

    _validate_features(features)

    bass_values, harmonic_values = _beat_evidence(
        beat_times,
        features,
    )

    phase_onset = []
    phase_bass = []
    phase_harmonic = []
    phase_counts = []

    beat_indices = np.arange(len(beat_times))

    for first_beat_in_bar in range(1, 5):
        # Select the detected beats that would be beat 1 under
        # this particular alignment.
        downbeat_mask = (
            (first_beat_in_bar - 1 + beat_indices) % 4 == 0
        )

        selected_indices = beat_indices[downbeat_mask]

        phase_onset.append(
            float(np.mean(beat_strengths[selected_indices]))
        )
        phase_bass.append(
            float(np.mean(bass_values[selected_indices]))
        )
        phase_harmonic.append(
            float(np.mean(harmonic_values[selected_indices]))
        )
        phase_counts.append(len(selected_indices))

    onset_z = _standardise_phase_scores(
        np.asarray(phase_onset)
    )
    bass_z = _standardise_phase_scores(
        np.asarray(phase_bass)
    )
    harmonic_z = _standardise_phase_scores(
        np.asarray(phase_harmonic)
    )

    # Initial heuristic weights. These should be evaluated against
    # real recordings before being treated as final.
    combined = (
        0.35 * onset_z
        + 0.35 * bass_z
        + 0.30 * harmonic_z
    )

    results = []

    for index in range(4):
        results.append(
            DownbeatPhase(
                first_beat_in_bar=index + 1,
                score=float(combined[index]),
                onset_score=float(onset_z[index]),
                bass_score=float(bass_z[index]),
                harmonic_score=float(harmonic_z[index]),
                beats_evaluated=int(phase_counts[index]),
            )
        )

    return tuple(
        sorted(
            results,
            key=lambda result: result.score,
            reverse=True,
        )
    )


def _confidence_from_margin(margin: float) -> str:
    if margin < 0.25:
        return "low"

    if margin < 0.75:
        return "moderate"

    return "strong"


def analyse_audio_downbeats(
    audio_path: str | Path,
    beats_per_bar: int = 4,
    start_bpm: float = 120.0,
) -> DownbeatAnalysis:
    tempo = analyse_tempo(
        audio_path,
        start_bpm=start_bpm,
    )

    features = extract_audio_features(
        audio_path,
        sample_rate=tempo.sample_rate,
        hop_length=tempo.hop_length,
    )

    phases = estimate_downbeat_phase(
        beat_times=tempo.beat_times,
        beat_strengths=tempo.beat_strengths,
        features=features,
        beats_per_bar=beats_per_bar,
    )

    best_phase = phases[0].first_beat_in_bar
    margin = float(phases[0].score - phases[1].score)

    confidence_label = _confidence_from_margin(margin)

    segmentations = tuple(
        segment_bars(
            beat_times=tempo.beat_times,
            beat_strengths=tempo.beat_strengths,
            beats_per_bar=beats_per_bar,
            first_beat_in_bar=phase,
        )
        for phase in range(1, beats_per_bar + 1)
    )

    return DownbeatAnalysis(
        tempo=tempo,
        phases=phases,
        best_phase=best_phase,
        score_margin=margin,
        confidence_label=confidence_label,
        ambiguous=(confidence_label == "low"),
        segmentations=segmentations,
    )


def analysis_to_dict(analysis: DownbeatAnalysis) -> dict:
    tempo = analysis.tempo

    return {
        "duration_seconds": tempo.duration_seconds,
        "estimated_bpm": tempo.estimated_bpm,
        "alternative_tempos_bpm": list(
            tempo.alternative_tempos_bpm
        ),
        "tempo_stability": tempo.tempo_stability,
        "beat_interval_cv": tempo.beat_interval_cv,
        "beats_per_bar": 4,
        "best_first_beat_in_bar": analysis.best_phase,
        "phase_score_margin": analysis.score_margin,
        "phase_confidence_label": analysis.confidence_label,
        "phase_is_ambiguous": analysis.ambiguous,
        "phase_candidates": [
            asdict(phase)
            for phase in analysis.phases
        ],
        "segmentations": [
            {
                "first_beat_in_bar": phase,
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
            for phase, segmentation in enumerate(
                analysis.segmentations,
                start=1,
            )
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Estimate tempo and possible downbeat positions."
    )

    parser.add_argument("audio", type=Path)

    parser.add_argument(
        "--beats-per-bar",
        type=int,
        default=4,
        choices=(4,),
    )

    parser.add_argument(
        "--start-bpm",
        type=float,
        default=120.0,
    )

    parser.add_argument(
        "--output",
        type=Path,
    )

    args = parser.parse_args()

    print(f"Analysing: {args.audio}")

    analysis = analyse_audio_downbeats(
        audio_path=args.audio,
        beats_per_bar=args.beats_per_bar,
        start_bpm=args.start_bpm,
    )

    report = analysis_to_dict(analysis)

    print()
    print(f"Duration: {report['duration_seconds']:.2f} seconds")
    print(f"Estimated tempo: {report['estimated_bpm']:.2f} BPM")
    print(f"Detected beats: {len(analysis.tempo.beat_times)}")
    print()
    print("Possible bar alignments:")

    for rank, phase in enumerate(analysis.phases, start=1):
        print(
            f"{rank}. First detected beat = beat "
            f"{phase.first_beat_in_bar}: "
            f"score={phase.score:+.3f} "
            f"(onset={phase.onset_score:+.3f}, "
            f"bass={phase.bass_score:+.3f}, "
            f"harmony={phase.harmonic_score:+.3f})"
        )

    print()
    print(f"Best candidate: phase {analysis.best_phase}")
    print(f"Score margin: {analysis.score_margin:.3f}")
    print(f"Confidence label: {analysis.confidence_label}")

    if analysis.ambiguous:
        print(
            "WARNING: The evidence does not clearly distinguish "
            "the possible bar alignments."
        )

    best_segmentation = analysis.segmentations[
        analysis.best_phase - 1
    ]

    print()
    print("First 12 bars using the best candidate:")

    for bar in best_segmentation.bars[:12]:
        beat_times = ", ".join(
            f"{beat.start_seconds:.2f}s"
            for beat in bar.beats
        )

        status = "complete" if bar.complete else "partial"

        print(
            f"Bar {bar.bar_number:>3} "
            f"({status}): {beat_times}"
        )

    if args.output:
        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with args.output.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=2)

        print()
        print(f"Full report saved to: {args.output}")


if __name__ == "__main__":
    main()
