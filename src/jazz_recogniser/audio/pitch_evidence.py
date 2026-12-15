from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np


# Frequency representation:
# Seven octaves, with three frequency bins per semitone.
PITCH_CLASSES = 12
OCTAVES = 7
BINS_PER_SEMITONE = 3
BINS_PER_OCTAVE = PITCH_CLASSES * BINS_PER_SEMITONE
FREQUENCY_BINS = OCTAVES * BINS_PER_OCTAVE

# Pitch representation:
# C1 through C8 inclusive gives 85 semitone positions.
PITCH_BINS = OCTAVES * PITCH_CLASSES + 1

DEFAULT_SAMPLE_RATE = 22050
DEFAULT_HOP_LENGTH = 512
DEFAULT_FMIN = "C1"


@dataclass(frozen=True)
class FrequencyEvidence:
    """
    Original fine-resolution frequency evidence.

    magnitudes:
        Shape (frequency_bins, frames).
        Raw, non-logarithmic CQT magnitudes.

    frequencies:
        Centre frequency in Hz for each CQT bin.

    times:
        Time in seconds for each frame.
    """

    magnitudes: np.ndarray
    frequencies: np.ndarray
    times: np.ndarray


@dataclass(frozen=True)
class PitchEvidence:
    """
    Softly aggregated evidence for equal-tempered pitches.

    strengths:
        Shape (pitch_bins, frames).
        Frequency energy distributed across neighbouring
        semitone positions.

    mean_frequency_offsets_cents:
        Shape (pitch_bins, frames).
        Magnitude-weighted mean frequency offset, in cents,
        relative to each pitch's equal-tempered centre.

    times:
        Time in seconds for each frame.
    """

    strengths: np.ndarray
    mean_frequency_offsets_cents: np.ndarray
    times: np.ndarray


@dataclass(frozen=True)
class TemporalEvidence:
    """
    Measurements describing how pitch evidence changes over time.

    magnitudes:
        Original pitch strengths.

    relative_strengths:
        Pitch strengths normalised across pitches independently
        in each frame.

    attacks:
        Positive rate of change in relative pitch strength.

    decays:
        Negative rate of change in relative pitch strength,
        represented as a positive quantity.

    persistence:
        Moving average of relative pitch strength over a
        configurable time window.

    times:
        Time in seconds for each frame.
    """

    magnitudes: np.ndarray
    relative_strengths: np.ndarray
    attacks: np.ndarray
    decays: np.ndarray
    persistence: np.ndarray
    times: np.ndarray


def _validate_time_axis(times: np.ndarray) -> None:
    if times.ndim != 1:
        raise ValueError("Times must be a one-dimensional array")

    if len(times) == 0:
        raise ValueError("Times cannot be empty")

    if not np.all(np.isfinite(times)):
        raise ValueError("Times must contain finite values")

    if np.any(np.diff(times) <= 0):
        raise ValueError("Times must be strictly increasing")


def _validate_frequency_evidence(
    evidence: FrequencyEvidence,
) -> None:
    magnitudes = evidence.magnitudes
    frequencies = evidence.frequencies
    times = evidence.times

    if magnitudes.ndim != 2:
        raise ValueError(
            "Frequency magnitudes must have shape (bins, frames)"
        )

    if magnitudes.shape[0] != FREQUENCY_BINS:
        raise ValueError(
            f"Expected {FREQUENCY_BINS} frequency bins"
        )

    if frequencies.shape != (FREQUENCY_BINS,):
        raise ValueError(
            f"Expected {FREQUENCY_BINS} frequency values"
        )

    if magnitudes.shape[1] != len(times):
        raise ValueError(
            "Magnitude frame count does not match timestamps"
        )

    if not np.all(np.isfinite(magnitudes)):
        raise ValueError("Magnitudes must be finite")

    if np.any(magnitudes < 0):
        raise ValueError("Magnitudes cannot be negative")

    if not np.all(np.isfinite(frequencies)):
        raise ValueError("Frequencies must be finite")

    if np.any(frequencies <= 0):
        raise ValueError("Frequencies must be positive")

    _validate_time_axis(times)


def _validate_pitch_evidence(
    evidence: PitchEvidence,
) -> None:
    strengths = evidence.strengths
    offsets = evidence.mean_frequency_offsets_cents

    if strengths.ndim != 2:
        raise ValueError(
            "Pitch strengths must have shape (pitches, frames)"
        )

    if strengths.shape[0] != PITCH_BINS:
        raise ValueError(
            f"Expected {PITCH_BINS} pitch bins"
        )

    if offsets.shape != strengths.shape:
        raise ValueError(
            "Frequency offsets must have the same shape as strengths"
        )

    if strengths.shape[1] != len(evidence.times):
        raise ValueError(
            "Pitch frame count does not match timestamps"
        )

    if not np.all(np.isfinite(strengths)):
        raise ValueError("Pitch strengths must be finite")

    if np.any(strengths < 0):
        raise ValueError("Pitch strengths cannot be negative")

    if not np.all(np.isfinite(offsets)):
        raise ValueError("Frequency offsets must be finite")

    _validate_time_axis(evidence.times)


def extract_frequency_evidence(
    audio_path: str | Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    hop_length: int = DEFAULT_HOP_LENGTH,
) -> FrequencyEvidence:
    """
    Extract a fine-resolution CQT from an audio recording.

    The returned magnitudes are raw magnitudes, not log-compressed.

    No pitch-class folding, octave removal, harmonic suppression,
    or instrument separation is performed.
    """

    if (
        not isinstance(sample_rate, int)
        or isinstance(sample_rate, bool)
        or sample_rate <= 0
    ):
        raise ValueError("Sample rate must be a positive integer")

    if (
        not isinstance(hop_length, int)
        or isinstance(hop_length, bool)
        or hop_length <= 0
    ):
        raise ValueError("Hop length must be a positive integer")

    audio, actual_sample_rate = librosa.load(
        str(audio_path),
        sr=sample_rate,
        mono=True,
    )

    if audio.size == 0:
        raise ValueError("Audio file is empty")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains non-finite values")

    fmin = librosa.note_to_hz(DEFAULT_FMIN)

    magnitudes = np.abs(
        librosa.cqt(
            y=audio,
            sr=actual_sample_rate,
            hop_length=hop_length,
            fmin=fmin,
            n_bins=FREQUENCY_BINS,
            bins_per_octave=BINS_PER_OCTAVE,
        )
    )

    frequencies = librosa.cqt_frequencies(
        n_bins=FREQUENCY_BINS,
        fmin=fmin,
        bins_per_octave=BINS_PER_OCTAVE,
    )

    times = librosa.frames_to_time(
        np.arange(magnitudes.shape[1]),
        sr=actual_sample_rate,
        hop_length=hop_length,
    )

    result = FrequencyEvidence(
        magnitudes=magnitudes,
        frequencies=frequencies,
        times=times,
    )

    _validate_frequency_evidence(result)

    return result


def build_pitch_evidence(
    frequency_evidence: FrequencyEvidence,
) -> PitchEvidence:
    """
    Convert fine-resolution frequency evidence into soft
    semitone-level pitch evidence.

    Each CQT bin is distributed between its two neighbouring
    equal-tempered semitone positions.

    For example, a frequency bin one-third of the way from
    A4 to A#4 contributes:

        2/3 of its magnitude to A4
        1/3 of its magnitude to A#4

    This avoids making a hard nearest-note decision.

    The original frequency evidence remains unchanged.
    """

    _validate_frequency_evidence(frequency_evidence)

    magnitudes = frequency_evidence.magnitudes

    pitch_strengths = np.zeros(
        (PITCH_BINS, magnitudes.shape[1]),
        dtype=np.float64,
    )

    offset_numerators = np.zeros_like(pitch_strengths)

    # Each fine CQT bin is one-third of a semitone apart.
    pitch_positions = (
        np.arange(FREQUENCY_BINS, dtype=np.float64)
        / BINS_PER_SEMITONE
    )

    lower_pitches = np.floor(pitch_positions).astype(int)
    upper_pitches = lower_pitches + 1

    upper_weights = pitch_positions - lower_pitches
    lower_weights = 1.0 - upper_weights

    for frequency_bin in range(FREQUENCY_BINS):
        lower = lower_pitches[frequency_bin]
        upper = upper_pitches[frequency_bin]

        lower_weight = lower_weights[frequency_bin]
        upper_weight = upper_weights[frequency_bin]

        bin_magnitudes = magnitudes[frequency_bin]

        # Distribute energy to the lower semitone.
        lower_contribution = bin_magnitudes * lower_weight

        pitch_strengths[lower] += lower_contribution

        offset_numerators[lower] += (
            lower_contribution
            * upper_weights[frequency_bin]
            * 100.0
        )

        # Distribute energy to the upper semitone.
        upper_contribution = bin_magnitudes * upper_weight

        pitch_strengths[upper] += upper_contribution

        offset_numerators[upper] += (
            upper_contribution
            * (upper_weights[frequency_bin] - 1.0)
            * 100.0
        )

    # Calculate the average frequency offset of the evidence
    # contributing to each pitch.
    mean_offsets = np.divide(
        offset_numerators,
        pitch_strengths,
        out=np.zeros_like(offset_numerators),
        where=pitch_strengths > 0,
    )

    result = PitchEvidence(
        strengths=pitch_strengths,
        mean_frequency_offsets_cents=mean_offsets,
        times=frequency_evidence.times.copy(),
    )

    _validate_pitch_evidence(result)

    return result


def _normalise_pitch_strengths(
    strengths: np.ndarray,
) -> np.ndarray:
    """
    Normalise pitch strengths independently in each frame.

    Silent frames remain zero.
    """

    totals = strengths.sum(axis=0, keepdims=True)

    return np.divide(
        strengths,
        totals,
        out=np.zeros_like(strengths),
        where=totals > 0,
    )


def _calculate_persistence(
    relative_strengths: np.ndarray,
    frame_step_seconds: float,
    window_seconds: float,
) -> np.ndarray:
    """
    Calculate a moving average of relative pitch strength.

    The window is expressed in seconds, then converted into
    an odd number of frames.

    Edge values are extended rather than padded with zeros,
    avoiding artificial drops at the start and end.
    """

    if (
        not np.isfinite(window_seconds)
        or window_seconds <= 0
    ):
        raise ValueError(
            "Persistence window must be a positive number of seconds"
        )

    window_frames = max(
        1,
        int(round(window_seconds / frame_step_seconds)),
    )

    # Use an odd-sized window so it has a central frame.
    if window_frames % 2 == 0:
        window_frames += 1

    half_window = window_frames // 2

    kernel = np.full(
        window_frames,
        1.0 / window_frames,
        dtype=np.float64,
    )

    persistence = np.empty_like(relative_strengths)

    for pitch_index in range(relative_strengths.shape[0]):
        values = relative_strengths[pitch_index]

        padded = np.pad(
            values,
            (half_window, half_window),
            mode="edge",
        )

        persistence[pitch_index] = np.convolve(
            padded,
            kernel,
            mode="valid",
        )

    return persistence


def build_temporal_evidence(
    pitch_evidence: PitchEvidence,
    persistence_window_seconds: float = 0.25,
) -> TemporalEvidence:
    """
    Calculate temporal measurements from pitch evidence.

    Attacks and decays are based on changes in relative pitch
    strength per second.

    Persistence is a moving average of relative pitch strength.
    It is not a binary note-present/not-present decision.
    """

    _validate_pitch_evidence(pitch_evidence)

    times = pitch_evidence.times
    strengths = pitch_evidence.strengths

    if len(times) < 2:
        raise ValueError(
            "At least two frames are needed for temporal analysis"
        )

    frame_intervals = np.diff(times)

    if not np.all(np.isfinite(frame_intervals)):
        raise ValueError("Frame intervals must be finite")

    if np.any(frame_intervals <= 0):
        raise ValueError("Frame intervals must be positive")

    frame_step_seconds = float(np.median(frame_intervals))

    relative_strengths = _normalise_pitch_strengths(
        strengths
    )

    # Calculate changes between consecutive frames.
    changes_per_second = (
        np.diff(relative_strengths, axis=1)
        / frame_intervals[np.newaxis, :]
    )

    # The first frame has no preceding frame for comparison.
    attacks = np.zeros_like(relative_strengths)
    decays = np.zeros_like(relative_strengths)

    attacks[:, 1:] = np.maximum(
        changes_per_second,
        0.0,
    )

    decays[:, 1:] = np.maximum(
        -changes_per_second,
        0.0,
    )

    persistence = _calculate_persistence(
        relative_strengths=relative_strengths,
        frame_step_seconds=frame_step_seconds,
        window_seconds=persistence_window_seconds,
    )

    return TemporalEvidence(
        magnitudes=strengths.copy(),
        relative_strengths=relative_strengths,
        attacks=attacks,
        decays=decays,
        persistence=persistence,
        times=times.copy(),
    )


def extract_pitch_evidence(
    audio_path: str | Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    hop_length: int = DEFAULT_HOP_LENGTH,
    persistence_window_seconds: float = 0.25,
) -> tuple[
    FrequencyEvidence,
    PitchEvidence,
    TemporalEvidence,
]:
    """
    Run all three Stage A extraction layers.

    Returns:
        frequency_evidence
        pitch_evidence
        temporal_evidence
    """

    frequency_evidence = extract_frequency_evidence(
        audio_path=audio_path,
        sample_rate=sample_rate,
        hop_length=hop_length,
    )

    pitch_evidence = build_pitch_evidence(
        frequency_evidence
    )

    temporal_evidence = build_temporal_evidence(
        pitch_evidence,
        persistence_window_seconds=persistence_window_seconds,
    )

    return (
        frequency_evidence,
        pitch_evidence,
        temporal_evidence,
    )