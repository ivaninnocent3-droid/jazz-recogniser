from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np


# The NNLS semitone-spectrum output contains seven octaves,
# starting at C1: C1 through B7.
PITCH_CLASSES = 12
OCTAVES = 7
PITCH_BINS = PITCH_CLASSES * OCTAVES

DEFAULT_SAMPLE_RATE = 22050

VAMP_PLUGIN = "nnls-chroma:nnls-chroma"
VAMP_OUTPUT = "semitonespectrum"


@dataclass(frozen=True)
class NNLSEvidence:
    """
    Semitone-level pitch activation evidence from NNLS Chroma.

    activations:
        Shape (frames, 84).
        Raw NNLS activation strengths for C1 through B7.
        These are not probabilities.

    times:
        Shape (frames,).
        Time in seconds associated with each activation frame.

    sample_rate:
        Sample rate used when analysing the audio.

    frame_step_seconds:
        Time interval between consecutive NNLS frames.
    """

    activations: np.ndarray
    times: np.ndarray
    sample_rate: int
    frame_step_seconds: float


def _validate_sample_rate(sample_rate: int) -> None:
    if (
        not isinstance(sample_rate, int)
        or isinstance(sample_rate, bool)
        or sample_rate <= 0
    ):
        raise ValueError("Sample rate must be a positive integer")


def _validate_nnls_evidence(evidence: NNLSEvidence) -> None:
    activations = evidence.activations
    times = evidence.times

    if not isinstance(activations, np.ndarray):
        raise ValueError("Activations must be a NumPy array")

    if activations.ndim != 2:
        raise ValueError(
            "Activations must have shape (frames, pitch_bins)"
        )

    if activations.shape[1] != PITCH_BINS:
        raise ValueError(
            f"Expected {PITCH_BINS} pitch bins, "
            f"received {activations.shape[1]}"
        )

    if activations.shape[0] == 0:
        raise ValueError("Activations cannot contain zero frames")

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

    if not np.all(np.isfinite(times)):
        raise ValueError("Times must contain finite values")

    if np.any(np.diff(times) <= 0):
        raise ValueError("Times must be strictly increasing")

    if (
        not np.isfinite(evidence.frame_step_seconds)
        or evidence.frame_step_seconds <= 0
    ):
        raise ValueError("Frame interval must be positive")

    _validate_sample_rate(evidence.sample_rate)


def _step_to_seconds(step: object) -> float:
    """
    Convert a Vamp frame interval into seconds.

    Vamp's Python bindings return a RealTime object, which
    provides to_float(). A numeric value is also accepted
    to make this helper easier to test.
    """

    if hasattr(step, "to_float"):
        seconds = float(step.to_float())
    else:
        seconds = float(step)

    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("Vamp returned an invalid frame interval")

    return seconds


def _extract_matrix_output(
    collected: dict,
) -> tuple[float, np.ndarray]:
    """
    Extract the matrix and frame interval from vamp.collect().

    Depending on the Vamp binding's result structure, the
    selected output may be nested under its output identifier.
    This handles both the nested and direct forms.
    """

    if not isinstance(collected, dict):
        raise ValueError("Vamp returned an unexpected result")

    candidates = []

    if VAMP_OUTPUT in collected:
        candidates.append(collected[VAMP_OUTPUT])

    candidates.append(collected)

    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue

        if "matrix" not in candidate:
            continue

        matrix_result = candidate["matrix"]

        if (
            not isinstance(matrix_result, (tuple, list))
            or len(matrix_result) != 2
        ):
            raise ValueError(
                "Vamp returned a malformed matrix result"
            )

        step, matrix = matrix_result

        step_seconds = _step_to_seconds(step)

        activations = np.asarray(
            matrix,
            dtype=np.float64,
        )

        if activations.ndim != 2:
            raise ValueError(
                "Vamp semitone spectrum must be two-dimensional"
            )

        # The expected orientation is frames x pitch bins.
        # Accept the transposed orientation too, if returned.
        if (
            activations.shape[1] != PITCH_BINS
            and activations.shape[0] == PITCH_BINS
        ):
            activations = activations.T

        if activations.shape[1] != PITCH_BINS:
            raise ValueError(
                f"Expected {PITCH_BINS} pitch bins from Vamp, "
                f"received matrix shape {activations.shape}"
            )

        return step_seconds, activations

    raise ValueError(
        f"Vamp did not return the '{VAMP_OUTPUT}' matrix output"
    )


def extract_nnls_evidence(
    audio_path: str | Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> NNLSEvidence:
    """
    Extract NNLS semitone-spectrum evidence from an audio file.

    Audio is converted to mono and resampled to the requested
    sample rate before being passed to Vamp.

    The output retains all 84 pitch bins from C1 through B7.
    No octave folding, pitch-class normalisation, instrument
    separation, or chord labelling is performed.

    The returned activations are raw NNLS strengths, not
    calibrated probabilities.
    """

    _validate_sample_rate(sample_rate)

    audio, actual_sample_rate = librosa.load(
        str(audio_path),
        sr=sample_rate,
        mono=True,
    )

    if audio.size == 0:
        raise ValueError("Audio file is empty")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains non-finite values")

    # Import here so Vamp remains an optional dependency.
    try:
        import vamp
    except ImportError as error:
        raise ImportError(
            "The 'vamp' Python package is required for NNLS "
            "extraction. Install it in this Python environment "
            "before calling extract_nnls_evidence()."
        ) from error

    audio = np.ascontiguousarray(
        audio,
        dtype=np.float32,
    )

    collected = vamp.collect(
        audio,
        actual_sample_rate,
        VAMP_PLUGIN,
        output=VAMP_OUTPUT,
    )

    frame_step_seconds, activations = _extract_matrix_output(
        collected
    )

    # Vamp supplies the frame interval rather than a timestamp
    # for every frame. The first output frame is treated as t=0.
    times = (
        np.arange(activations.shape[0], dtype=np.float64)
        * frame_step_seconds
    )

    evidence = NNLSEvidence(
        activations=activations,
        times=times,
        sample_rate=actual_sample_rate,
        frame_step_seconds=frame_step_seconds,
    )

    _validate_nnls_evidence(evidence)

    return evidence