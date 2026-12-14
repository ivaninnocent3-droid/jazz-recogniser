
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np


PITCH_CLASSES = 12
BINS_PER_OCTAVE = 12
CQT_OCTAVES = 7
CQT_BINS = PITCH_CLASSES * CQT_OCTAVES

DEFAULT_SAMPLE_RATE = 22050
DEFAULT_HOP_LENGTH = 512
DEFAULT_FMIN = "C1"


@dataclass(frozen=True)
class AudioFeatures:
    sample_rate: int
    hop_length: int
    cqt: np.ndarray
    chroma: np.ndarray
    pitch_relationships: np.ndarray
    times: np.ndarray


def _validate_chroma(chroma: np.ndarray) -> None:
    if not isinstance(chroma, np.ndarray):
        raise ValueError("Chroma must be a NumPy array")

    if chroma.ndim != 2 or chroma.shape[0] != PITCH_CLASSES:
        raise ValueError("Chroma must have shape (12, frames)")

    if not np.all(np.isfinite(chroma)):
        raise ValueError("Chroma must contain finite values")

    if np.any(chroma < 0):
        raise ValueError("Chroma cannot contain negative values")


def normalise_chroma(chroma: np.ndarray) -> np.ndarray:
    """Normalise pitch-class activity independently in each frame."""

    _validate_chroma(chroma)

    totals = chroma.sum(axis=0, keepdims=True)

    return np.divide(
        chroma,
        totals,
        out=np.zeros_like(chroma, dtype=np.float64),
        where=totals > 0,
    )


def build_pitch_relationships(
    chroma: np.ndarray,
) -> np.ndarray:
    """
    Build a pairwise pitch-class activity matrix for every frame.

    Entry [i, j, t] measures the joint activity of pitch classes
    i and j at time t.

    Both pitch axes shift when the recording is transposed.
    """

    _validate_chroma(chroma)

    normalised = normalise_chroma(chroma)

    return np.einsum(
        "it,jt->ijt",
        normalised,
        normalised,
    )


def transpose_chroma(
    chroma: np.ndarray,
    semitones: int,
) -> np.ndarray:
    """Transpose chroma by shifting its pitch-class axis."""

    _validate_chroma(chroma)

    if not isinstance(semitones, int) or isinstance(semitones, bool):
        raise ValueError("Semitones must be an integer")

    return np.roll(chroma, semitones, axis=0)


def transpose_relationships(
    relationships: np.ndarray,
    semitones: int,
) -> np.ndarray:
    """Transpose both pitch-class axes of a relationship matrix."""

    if not isinstance(semitones, int) or isinstance(semitones, bool):
        raise ValueError("Semitones must be an integer")

    if relationships.ndim != 3:
        raise ValueError(
            "Relationships must have shape (12, 12, frames)"
        )

    if relationships.shape[0:2] != (12, 12):
        raise ValueError("Relationship matrix must have 12 pitch classes")

    return np.roll(
        relationships,
        shift=(semitones, semitones),
        axis=(0, 1),
    )


def extract_audio_features(
    audio_path: str | Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    hop_length: int = DEFAULT_HOP_LENGTH,
) -> AudioFeatures:
    """
    Extract CQT, chroma and pairwise pitch relationships.

    Audio is converted to mono and resampled to the requested rate.
    """

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive")

    if hop_length <= 0:
        raise ValueError("Hop length must be positive")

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

    cqt = np.abs(
        librosa.cqt(
            y=audio,
            sr=actual_sample_rate,
            hop_length=hop_length,
            fmin=fmin,
            n_bins=CQT_BINS,
            bins_per_octave=BINS_PER_OCTAVE,
        )
    )

    # Compress the dynamic range while retaining octave information.
    cqt_log = np.log1p(cqt)

    # Fold the seven octaves into twelve pitch classes.
    chroma_raw = cqt.reshape(
        CQT_OCTAVES,
        PITCH_CLASSES,
        -1,
    ).sum(axis=0)

    chroma = normalise_chroma(chroma_raw)

    relationships = build_pitch_relationships(chroma)

    times = librosa.frames_to_time(
        np.arange(cqt.shape[1]),
        sr=actual_sample_rate,
        hop_length=hop_length,
    )

    return AudioFeatures(
        sample_rate=actual_sample_rate,
        hop_length=hop_length,
        cqt=cqt_log,
        chroma=chroma,
        pitch_relationships=relationships,
        times=times,
    )
