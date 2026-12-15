
from pathlib import Path

import numpy as np

from jazz_recogniser.audio.nnls_temporal import (
    extract_nnls_temporal_evidence,
)


AUDIO_FILE = Path("data/audio/autumn_leaves_3.wav")

THRESHOLDS = [0.02, 0.05]
BOUNDARY_SECONDS = 0.125
STRENGTH_BAND_WIDTH = 0.01
MIN_BAND_EPISODES = 12


def find_episodes(values, threshold):
    active = values >= threshold

    changes = np.diff(
        np.concatenate(([False], active, [False])).astype(int)
    )

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    return list(zip(starts, ends))


def correlation(x, y):
    if len(x) < 2:
        return float("nan")

    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")

    return float(np.corrcoef(x, y)[0, 1])


def partial_correlation(x, y, control):
    """Correlation between x and y after linear adjustment for control."""
    slope_x, intercept_x = np.polyfit(
        control, x, 1
    )

    slope_y, intercept_y = np.polyfit(
        control, y, 1
    )

    residual_x = x - (slope_x * control + intercept_x)
    residual_y = y - (slope_y * control + intercept_y)

    return correlation(residual_x, residual_y)


def extract_episodes(evidence, threshold):
    episodes = []
    frame_step = evidence.frame_step_seconds

    boundary_frames = int(
        np.ceil(BOUNDARY_SECONDS / frame_step)
    )

    for pitch_index in range(evidence.relative_strengths.shape[1]):
        strengths = evidence.relative_strengths[:, pitch_index]
        persistence = evidence.persistence[:, pitch_index]

        for start, end in find_episodes(strengths, threshold):
            duration = (end - start) * frame_step

            episode = {
                "duration": duration,
                "strength": float(np.mean(strengths[start:end])),
                "persistence": float(np.mean(persistence[start:end])),
            }

            interior_start = start + boundary_frames
            interior_end = end - boundary_frames

            if interior_end > interior_start:
                episode["interior_strength"] = float(
                    np.mean(strengths[interior_start:interior_end])
                )

                episode["interior_persistence"] = float(
                    np.mean(persistence[interior_start:interior_end])
                )
            else:
                episode["interior_strength"] = None
                episode["interior_persistence"] = None

            episodes.append(episode)

    return episodes


def analyse_correlations(episodes, interior=False):
    if interior:
        selected = [
            e for e in episodes
            if e["interior_persistence"] is not None
        ]

        strength_key = "interior_strength"
        persistence_key = "interior_persistence"
    else:
        selected = episodes
        strength_key = "strength"
        persistence_key = "persistence"

    durations = np.array([e["duration"] for e in selected])
    strengths = np.array([e[strength_key] for e in selected])
    persistence = np.array([
        e[persistence_key] for e in selected
    ])

    return (
        len(selected),
        correlation(durations, persistence),
        partial_correlation(
            durations, persistence, strengths
        ),
    )


def analyse_strength_bands(episodes):
    selected = [
        e for e in episodes
        if e["interior_persistence"] is not None
    ]

    strengths = np.array([
        e["interior_strength"] for e in selected
    ])

    lower = (
        np.floor(np.min(strengths) / STRENGTH_BAND_WIDTH)
        * STRENGTH_BAND_WIDTH
    )

    upper = (
        np.ceil(np.max(strengths) / STRENGTH_BAND_WIDTH)
        * STRENGTH_BAND_WIDTH
        + STRENGTH_BAND_WIDTH
    )

    edges = np.arange(
        lower,
        upper + STRENGTH_BAND_WIDTH / 2,
        STRENGTH_BAND_WIDTH,
    )

    print("\nInterior strength-matched groups:")
    print(
        f"{'Strength':<13}"
        f"{'Count':>7}"
        f"{'Median dur.':>13}"
        f"{'Mean pers.':>12}"
        f"{'Dur/pers r':>12}"
    )

    for band_start, band_end in zip(edges[:-1], edges[1:]):
        band = [
            e for e in selected
            if band_start <= e["interior_strength"] < band_end
        ]

        if len(band) < MIN_BAND_EPISODES:
            continue

        durations = np.array([e["duration"] for e in band])
        persistence = np.array([
            e["interior_persistence"] for e in band
        ])

        print(
            f"{band_start * 100:4.0f}–{band_end * 100:4.0f}%"
            f"{len(band):7d}"
            f"{np.median(durations):12.3f}s"
            f"{np.mean(persistence) * 100:11.2f}%"
            f"{correlation(durations, persistence):12.3f}"
        )


def main():
    _, evidence = extract_nnls_temporal_evidence(AUDIO_FILE)

    frame_step = evidence.frame_step_seconds

    print(f"Frames: {len(evidence.times)}")
    print(f"Frame interval: {frame_step:.4f}s")

    boundary_frames = int(np.ceil(BOUNDARY_SECONDS / frame_step))
    actual_boundary = boundary_frames * frame_step

    print(
        f"Boundary removed: {boundary_frames} frames "
        f"({actual_boundary:.3f}s from each end)"
    )

    for threshold in THRESHOLDS:
        episodes = extract_episodes(evidence, threshold)

        print("\n" + "=" * 75)
        print(f"THRESHOLD: {threshold * 100:.0f}%")
        print(f"Total episodes: {len(episodes)}")
        print("=" * 75)

        whole = analyse_correlations(episodes)
        interior = analyse_correlations(episodes, interior=True)

        print("\nWhole episodes:")
        print(f"Included: {whole[0]}")
        print(f"Duration vs persistence: {whole[1]:+.3f}")
        print(f"Duration vs persistence, controlling for strength: {whole[2]:+.3f}")

        print("\nInterior only:")
        print(f"Included: {interior[0]}")
        print(f"Duration vs persistence: {interior[1]:+.3f}")
        print(f"Duration vs persistence, controlling for strength: {interior[2]:+.3f}")

        print("\nStrength-matched interior analysis:")
        analyse_strength_bands(episodes)


if __name__ == "__main__":
    main()
