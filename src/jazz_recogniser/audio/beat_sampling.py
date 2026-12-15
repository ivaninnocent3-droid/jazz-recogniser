
from dataclasses import dataclass

import numpy as np

from jazz_recogniser.audio.features import (
    AudioFeatures,
    CQT_OCTAVES,
    PITCH_CLASSES,
    normalise_chroma,
    build_pitch_relationships,
)


@dataclass(frozen=True)
class HarmonicSample:
    """Accumulated harmonic evidence over a short time window."""

    time_seconds: float
    start_seconds: float
    end_seconds: float
    beat_index: int
    subdivision: str

    # Mean CQT magnitude, retaining octave information.
    cqt: np.ndarray

    # Maximum CQT magnitude observed in the sample window.
    cqt_max: np.ndarray

    # Mean CQT magnitude after normalising each frame by
    # its total magnitude across all 84 bins.
    cqt_normalised_mean: np.ndarray

    # Mean / maximum magnitude for each bin.
    # Indicates how consistently the pitch is present.
    cqt_persistence: np.ndarray

    # Normalised activity across the twelve pitch classes.
    chroma: np.ndarray

    # Pairwise pitch-class activity.
    pitch_relationships: np.ndarray

    # Overall mean CQT magnitude.
    activity: float

    # Number of feature frames contributing to this sample.
    frame_count: int


def _validate_beat_times(beat_times: np.ndarray) -> None:
    if beat_times.ndim != 1 or len(beat_times) == 0:
        raise ValueError("Beat times must be a non-empty 1D array")

    if not np.all(np.isfinite(beat_times)):
        raise ValueError("Beat times must be finite")

    if np.any(beat_times < 0):
        raise ValueError("Beat times cannot be negative")

    if len(beat_times) > 1 and np.any(np.diff(beat_times) <= 0):
        raise ValueError("Beat times must be strictly increasing")


def _build_sample_centres(
    beat_times: np.ndarray,
) -> list[tuple[float, int, str]]:
    """
    Generate one sample at each beat and one halfway
    between every pair of consecutive beats.
    """

    centres = []

    for index, beat_time in enumerate(beat_times):
        centres.append((
            float(beat_time),
            index + 1,
            "beat",
        ))

        if index + 1 < len(beat_times):
            midpoint = (
                beat_time + beat_times[index + 1]
            ) / 2.0

            centres.append((
                float(midpoint),
                index + 1,
                "half_beat",
            ))

    return centres


def _build_window_boundaries(
    centres: list[tuple[float, int, str]],
    frame_step_seconds: float,
    first_frame_time: float,
    last_frame_time: float,
) -> list[tuple[float, float]]:
    """
    Divide the timeline into windows centred on each sample.

    Boundaries fall halfway between neighbouring sample centres.
    The first and last windows are extended by half a local
    sample interval and clipped to the available feature timeline.
    """

    centre_times = np.asarray(
        [item[0] for item in centres],
        dtype=np.float64,
    )

    if len(centre_times) == 1:
        half_width = frame_step_seconds / 2.0

        return [(
            max(first_frame_time, centre_times[0] - half_width),
            min(last_frame_time, centre_times[0] + half_width),
        )]

    boundaries = np.empty(len(centre_times) + 1)

    boundaries[1:-1] = (
        centre_times[:-1] + centre_times[1:]
    ) / 2.0

    boundaries[0] = (
        centre_times[0]
        - (centre_times[1] - centre_times[0]) / 2.0
    )

    boundaries[-1] = (
        centre_times[-1]
        + (centre_times[-1] - centre_times[-2]) / 2.0
    )

    boundaries[0] = max(boundaries[0], first_frame_time)
    boundaries[-1] = min(boundaries[-1], last_frame_time)

    return [
        (float(boundaries[i]), float(boundaries[i + 1]))
        for i in range(len(centre_times))
    ]


def sample_harmonic_features(
    features: AudioFeatures,
    beat_times: np.ndarray,
) -> tuple[HarmonicSample, ...]:
    """
    Accumulate harmonic information at every beat and half-beat.

    Each sample represents the mean frequency activity over
    its own short time window. It is not an instantaneous
    measurement.

    The original continuous AudioFeatures are left unchanged.
    """

    beat_times = np.asarray(beat_times, dtype=np.float64)

    _validate_beat_times(beat_times)

    cqt = features.cqt
    times = features.times

    if cqt.ndim != 2 or cqt.shape[0] != CQT_OCTAVES * PITCH_CLASSES:
        raise ValueError("CQT must have shape (84, frames)")

    if times.ndim != 1 or len(times) != cqt.shape[1]:
        raise ValueError("Feature times do not match CQT frames")

    if len(times) == 0:
        raise ValueError("Audio features contain no frames")

    if not np.all(np.isfinite(cqt)) or not np.all(np.isfinite(times)):
        raise ValueError("Audio features must contain finite values")

    if np.any(np.diff(times) <= 0):
        raise ValueError("Feature times must be strictly increasing")

    if np.any(cqt < 0):
        raise ValueError("Log CQT values cannot be negative")

    if len(times) > 1:
        frame_step = float(np.median(np.diff(times)))
    else:
        frame_step = features.hop_length / features.sample_rate

    if frame_step <= 0:
        raise ValueError("Invalid feature frame spacing")

    # Convert the compressed log-CQT back into magnitude.
    # This allows stronger frequency activity to contribute
    # proportionally more to the accumulated evidence.
    magnitudes = np.expm1(
        np.clip(cqt, 0.0, 50.0)
    )

    # Include half a frame on either side of the feature timeline.
    first_frame_time = float(times[0] - frame_step / 2.0)
    last_frame_time = float(times[-1] + frame_step / 2.0)

    centres = _build_sample_centres(beat_times)

    windows = _build_window_boundaries(
        centres=centres,
        frame_step_seconds=frame_step,
        first_frame_time=first_frame_time,
        last_frame_time=last_frame_time,
    )

    samples = []

    for centre, start_end in zip(centres, windows):
        centre_time, beat_index, subdivision = centre
        start_time, end_time = start_end

        frame_mask = (
            (times >= start_time)
            & (times < end_time)
        )

        frame_indices = np.flatnonzero(frame_mask)

        # Very short windows may contain no frame centres.
        # In that case, use the nearest available frame.
        if len(frame_indices) == 0:
            nearest = int(np.argmin(np.abs(times - centre_time)))
            frame_indices = np.array([nearest])

        window_magnitudes = magnitudes[:, frame_indices]

        # 1. Mean magnitude across the window.
        mean_cqt = window_magnitudes.mean(axis=1)

        # 2. Maximum magnitude observed in the window.
        max_cqt = window_magnitudes.max(axis=1)

        # 3. Normalise each frame before accumulating.
        # This reduces the influence of overall loudness changes.
        frame_totals = window_magnitudes.sum(
            axis=0,
            keepdims=True,
        )

        normalised_frames = np.divide(
            window_magnitudes,
            frame_totals,
            out=np.zeros_like(window_magnitudes),
            where=frame_totals > 0,
        )

        normalised_mean_cqt = normalised_frames.mean(axis=1)

        # 4. Persistence: mean magnitude relative to maximum.
        # A sustained pitch should have a higher value than
        # a pitch that appears strongly in only a few frames.
        persistence = np.divide(
            mean_cqt,
            max_cqt,
            out=np.zeros_like(mean_cqt),
            where=max_cqt > 0,
        )

        # Fold octave information into twelve pitch classes.
        raw_chroma = mean_cqt.reshape(
            CQT_OCTAVES,
            PITCH_CLASSES,
        ).sum(axis=0)

        chroma = normalise_chroma(
            raw_chroma.reshape(PITCH_CLASSES, 1)
        )[:, 0]

        relationships = build_pitch_relationships(
            chroma.reshape(PITCH_CLASSES, 1)
        )[:, :, 0]

        samples.append(
            HarmonicSample(
                time_seconds=centre_time,
                start_seconds=start_time,
                end_seconds=end_time,
                beat_index=beat_index,
                subdivision=subdivision,

                # Accumulation methods
                cqt=mean_cqt,
                cqt_max=max_cqt,
                cqt_normalised_mean=normalised_mean_cqt,
                cqt_persistence=persistence,

                # Existing derived features
                chroma=chroma,
                pitch_relationships=relationships,
                activity=float(mean_cqt.mean()),
                frame_count=len(frame_indices),
            )
        )

    return tuple(samples)
