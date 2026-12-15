from dataclasses import dataclass

import numpy as np

from jazz_recogniser.audio.nnls_evidence import (
    NNLSEvidence,
    PITCH_BINS,
)


@dataclass(frozen=True)
class NNLSTemporalEvidence:
    """
    Temporal measurements derived from NNLS pitch activations.

    activations:
        Original NNLS activation strengths.
        Shape (frames, 84).

    relative_strengths:
        Activations normalised across all 84 pitches independently
        in each frame.
        Silent frames remain zero.

    pitch_changes_per_second:
        Signed rate of change in relative pitch strength.
        Positive values indicate increasing activity.
        Negative values indicate decreasing activity.

    attacks:
        Positive changes in relative pitch strength per second.

    decays:
        Negative changes in relative pitch strength per second,
        represented as positive values.

    persistence:
        Moving average of relative pitch strength over a
        configurable time window.

    times:
        Time in seconds for each frame.

    sample_rate:
        Sample rate used to analyse the audio.

    frame_step_seconds:
        Time interval between consecutive NNLS frames.

    All pitch arrays have shape (frames, 84).
    """

    activations: np.ndarray
    relative_strengths: np.ndarray
    pitch_changes_per_second: np.ndarray
    attacks: np.ndarray
    decays: np.ndarray
    persistence: np.ndarray
    times: np.ndarray
    sample_rate: int
    frame_step_seconds: float


def _validate_temporal_input(
    evidence: NNLSEvidence,
) -> None:
    """Validate the NNLS evidence before temporal analysis."""

    if not isinstance(evidence, NNLSEvidence):
        raise ValueError(
            "Input must be an NNLSEvidence object"
        )

    activations = evidence.activations
    times = evidence.times

    if not isinstance(activations, np.ndarray):
        raise ValueError("Activations must be a NumPy array")

    if activations.ndim != 2:
        raise ValueError(
            "Activations must have shape (frames, pitch_bins)"
        )

    if activations.shape[0] == 0:
        raise ValueError("Activations cannot be empty")

    if activations.shape[1] != PITCH_BINS:
        raise ValueError(
            f"Expected {PITCH_BINS} pitch bins, "
            f"received {activations.shape[1]}"
        )

    if not np.all(np.isfinite(activations)):
        raise ValueError("Activations must contain finite values")

    if np.any(activations < 0):
        raise ValueError("Activations cannot contain negative values")

    if not isinstance(times, np.ndarray):
        raise ValueError("Times must be a NumPy array")

    if times.ndim != 1:
        raise ValueError("Times must be one-dimensional")

    if len(times) != activations.shape[0]:
        raise ValueError(
            "Activation frame count does not match timestamp count"
        )

    if len(times) == 0:
        raise ValueError("Times cannot be empty")

    if not np.all(np.isfinite(times)):
        raise ValueError("Times must contain finite values")

    if len(times) > 1 and np.any(np.diff(times) <= 0):
        raise ValueError("Times must be strictly increasing")

    if (
        not isinstance(evidence.sample_rate, int)
        or isinstance(evidence.sample_rate, bool)
        or evidence.sample_rate <= 0
    ):
        raise ValueError("Sample rate must be a positive integer")

    if (
        not np.isfinite(evidence.frame_step_seconds)
        or evidence.frame_step_seconds <= 0
    ):
        raise ValueError("Frame interval must be positive")

    if len(times) > 1:
        actual_intervals = np.diff(times)

        if not np.allclose(
            actual_intervals,
            evidence.frame_step_seconds,
            rtol=1e-5,
            atol=1e-7,
        ):
            raise ValueError(
                "Timestamp intervals do not match the stated "
                "frame interval"
            )


def _normalise_activations(
    activations: np.ndarray,
) -> np.ndarray:
    """
    Normalise pitch activations independently in each frame.

    Each active frame sums to one across all 84 pitches.

    This gives relative pitch prominence, not probabilities
    that individual notes are being played.
    """

    totals = activations.sum(
        axis=1,
        keepdims=True,
    )

    return np.divide(
        activations,
        totals,
        out=np.zeros_like(activations, dtype=np.float64),
        where=totals > 0,
    )


def _calculate_pitch_changes(
    relative_strengths: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    """
    Calculate the signed rate of change for every pitch.

    The change between frames is divided by the actual time
    interval between those frames.

    The first frame has no preceding frame, so its changes
    are set to zero.

    No attempt is made to associate one falling pitch with
    one rising pitch.
    """

    changes = np.zeros_like(
        relative_strengths,
        dtype=np.float64,
    )

    if len(times) < 2:
        return changes

    frame_intervals = np.diff(times)

    changes_between_frames = (
        np.diff(relative_strengths, axis=0)
        / frame_intervals[:, np.newaxis]
    )

    changes[1:] = changes_between_frames

    return changes


def _calculate_attacks(
    pitch_changes_per_second: np.ndarray,
) -> np.ndarray:
    """
    Keep only positive pitch-strength changes.

    An attack here means increasing relative activity.
    It does not necessarily mean a newly struck note.
    """

    return np.maximum(
        pitch_changes_per_second,
        0.0,
    )


def _calculate_decays(
    pitch_changes_per_second: np.ndarray,
) -> np.ndarray:
    """
    Keep only negative pitch-strength changes.

    Decays are returned as positive values for convenience.
    """

    return np.maximum(
        -pitch_changes_per_second,
        0.0,
    )


def _calculate_persistence(
    relative_strengths: np.ndarray,
    frame_step_seconds: float,
    window_seconds: float,
) -> np.ndarray:
    """
    Calculate a centred moving average of relative pitch strength.

    The requested window is converted into the nearest odd
    number of frames.

    An odd number of frames gives the window a central frame.

    At the beginning and end of the recording, edge values
    are extended rather than padded with zeros.

    Persistence is a continuous measurement, not a binary
    note-present/not-present decision.
    """

    if (
        not np.isfinite(window_seconds)
        or window_seconds <= 0
    ):
        raise ValueError(
            "Persistence window must be a positive number of seconds"
        )

    if (
        not np.isfinite(frame_step_seconds)
        or frame_step_seconds <= 0
    ):
        raise ValueError("Frame interval must be positive")

    window_frames = max(
        1,
        int(round(window_seconds / frame_step_seconds)),
    )

    if window_frames % 2 == 0:
        window_frames += 1

    half_window = window_frames // 2

    kernel = np.full(
        window_frames,
        1.0 / window_frames,
        dtype=np.float64,
    )

    persistence = np.empty_like(
        relative_strengths,
        dtype=np.float64,
    )

    for pitch_index in range(relative_strengths.shape[1]):
        values = relative_strengths[:, pitch_index]

        padded = np.pad(
            values,
            (half_window, half_window),
            mode="edge",
        )

        persistence[:, pitch_index] = np.convolve(
            padded,
            kernel,
            mode="valid",
        )

    return persistence


def build_nnls_temporal_evidence(
    evidence: NNLSEvidence,
    persistence_window_seconds: float = 0.25,
) -> NNLSTemporalEvidence:
    """
    Build temporal measurements from NNLS pitch activations.

    The returned object contains:

        - Original NNLS activations
        - Relative pitch strengths
        - Signed pitch changes per second
        - Positive pitch-strength changes (attacks)
        - Negative pitch-strength changes (decays)
        - Moving-average persistence

    All arrays retain the 84 individual pitch bins.

    No octave folding, chord labelling, instrument separation,
    or voice tracking is performed.
    """

    _validate_temporal_input(evidence)

    if len(evidence.times) < 2:
        raise ValueError(
            "At least two frames are required for temporal analysis"
        )

    relative_strengths = _normalise_activations(
        evidence.activations
    )

    pitch_changes_per_second = _calculate_pitch_changes(
        relative_strengths=relative_strengths,
        times=evidence.times,
    )

    attacks = _calculate_attacks(
        pitch_changes_per_second
    )

    decays = _calculate_decays(
        pitch_changes_per_second
    )

    persistence = _calculate_persistence(
        relative_strengths=relative_strengths,
        frame_step_seconds=evidence.frame_step_seconds,
        window_seconds=persistence_window_seconds,
    )

    return NNLSTemporalEvidence(
        activations=evidence.activations.copy(),
        relative_strengths=relative_strengths,
        pitch_changes_per_second=pitch_changes_per_second,
        attacks=attacks,
        decays=decays,
        persistence=persistence,
        times=evidence.times.copy(),
        sample_rate=evidence.sample_rate,
        frame_step_seconds=evidence.frame_step_seconds,
    )


def extract_nnls_temporal_evidence(
    audio_path: str,
    sample_rate: int = 22050,
    persistence_window_seconds: float = 0.25,
) -> tuple[NNLSEvidence, NNLSTemporalEvidence]:
    """
    Convenience function to extract NNLS and temporal evidence
    directly from an audio file.

    Returns:
        nnls_evidence
        temporal_evidence
    """

    from jazz_recogniser.audio.nnls_evidence import (
        extract_nnls_evidence,
    )

    nnls_evidence = extract_nnls_evidence(
        audio_path=audio_path,
        sample_rate=sample_rate,
    )

    temporal_evidence = build_nnls_temporal_evidence(
        nnls_evidence,
        persistence_window_seconds=persistence_window_seconds,
    )

    return nnls_evidence, temporal_evidence