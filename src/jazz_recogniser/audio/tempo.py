
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np


DEFAULT_SAMPLE_RATE = 22050
DEFAULT_HOP_LENGTH = 512
DEFAULT_START_BPM = 120.0


@dataclass(frozen=True)
class TempoAnalysis:
    sample_rate: int
    hop_length: int
    duration_seconds: float
    estimated_bpm: float
    alternative_tempos_bpm: tuple[float, ...]
    beat_times: np.ndarray
    beat_strengths: np.ndarray
    beat_interval_cv: float | None
    tempo_stability: float | None


def _tempo_alternatives(bpm: float) -> tuple[float, ...]:
    """
    Return plausible half-time and double-time interpretations.

    These are alternatives, not independently detected tempos.
    """

    candidates = (bpm, bpm / 2.0, bpm * 2.0)

    valid = []

    for candidate in candidates:
        if 40.0 <= candidate <= 240.0:
            rounded = round(candidate, 2)

            if rounded not in valid:
                valid.append(rounded)

    return tuple(valid)


def _calculate_interval_statistics(
    beat_times: np.ndarray,
) -> tuple[float | None, float | None]:
    """
    Calculate beat-interval variation.

    The coefficient of variation is standard deviation divided
    by mean beat interval.

    tempo_stability is a heuristic derived from that variation.
    It is not a probability that the beat tracking is correct.
    """

    if len(beat_times) < 3:
        return None, None

    intervals = np.diff(beat_times)

    if np.any(intervals <= 0):
        raise ValueError("Beat times must be strictly increasing")

    mean_interval = float(np.mean(intervals))

    if mean_interval <= 0:
        return None, None

    interval_cv = float(np.std(intervals) / mean_interval)

    stability = float(np.exp(-2.0 * interval_cv))

    return interval_cv, stability


def analyse_tempo(
    audio_path: str | Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    hop_length: int = DEFAULT_HOP_LENGTH,
    start_bpm: float = DEFAULT_START_BPM,
    tightness: float = 100.0,
) -> TempoAnalysis:
    """
    Estimate tempo and detect beat positions in an audio recording.

    Audio is converted to mono by librosa.

    The estimated BPM is librosa's selected interpretation.
    Half-time and double-time alternatives are also returned
    because jazz recordings can make tempo interpretation ambiguous.
    """

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive")

    if hop_length <= 0:
        raise ValueError("Hop length must be positive")

    if not np.isfinite(start_bpm) or start_bpm <= 0:
        raise ValueError("Starting BPM must be positive and finite")

    if not np.isfinite(tightness) or tightness <= 0:
        raise ValueError("Tightness must be positive and finite")

    audio, actual_sample_rate = librosa.load(
        str(audio_path),
        sr=sample_rate,
        mono=True,
    )

    if audio.size == 0:
        raise ValueError("Audio file is empty")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains non-finite values")

    onset_envelope = librosa.onset.onset_strength(
        y=audio,
        sr=actual_sample_rate,
        hop_length=hop_length,
    )

    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_envelope,
        sr=actual_sample_rate,
        hop_length=hop_length,
        start_bpm=start_bpm,
        tightness=tightness,
        trim=True,
        units="frames",
    )

    tempo_values = np.asarray(tempo, dtype=np.float64).reshape(-1)

    if tempo_values.size == 0:
        raise ValueError("Librosa could not estimate a tempo")

    estimated_bpm = float(tempo_values[0])

    if not np.isfinite(estimated_bpm) or estimated_bpm <= 0:
        raise ValueError("Librosa returned an invalid tempo estimate")

    beat_frames = np.asarray(beat_frames, dtype=np.int64)

    beat_times = librosa.frames_to_time(
        beat_frames,
        sr=actual_sample_rate,
        hop_length=hop_length,
    )

    if beat_times.size > 1 and np.any(np.diff(beat_times) <= 0):
        raise ValueError("Beat tracker returned invalid beat positions")

    if beat_frames.size:
        valid_frames = np.clip(
            beat_frames,
            0,
            len(onset_envelope) - 1,
        )

        beat_strengths = onset_envelope[valid_frames].astype(
            np.float64
        )
    else:
        beat_strengths = np.array([], dtype=np.float64)

    interval_cv, stability = _calculate_interval_statistics(
        beat_times
    )

    return TempoAnalysis(
        sample_rate=actual_sample_rate,
        hop_length=hop_length,
        duration_seconds=float(len(audio) / actual_sample_rate),
        estimated_bpm=estimated_bpm,
        alternative_tempos_bpm=_tempo_alternatives(estimated_bpm),
        beat_times=beat_times,
        beat_strengths=beat_strengths,
        beat_interval_cv=interval_cv,
        tempo_stability=stability,
    )
