
from pathlib import Path

import numpy as np

from jazz_recogniser.audio.nnls_temporal import (
    extract_nnls_temporal_evidence,
)


AUDIO_FILE = Path("data/audio/autumn_leaves_3.wav")
THRESHOLDS = [0.02, 0.05]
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


def extract_episodes(evidence, threshold):
    episodes = []
    frame_step = evidence.frame_step_seconds

    for pitch_index in range(evidence.relative_strengths.shape[1]):
        strengths = evidence.relative_strengths[:, pitch_index]
        persistence = evidence.persistence[:, pitch_index]

        for start, end in find_episodes(strengths, threshold):
            episode_strengths = strengths[start:end]
            episode_persistence = persistence[start:end]

            episodes.append({
                "pitch_index": pitch_index,
                "duration": (end - start) * frame_step,
                "strength": float(np.mean(episode_strengths)),
                "persistence": float(np.mean(episode_persistence)),
            })

    return episodes


def analyse_partial_correlation(episodes):
    durations = np.array([e["duration"] for e in episodes])
    strengths = np.array([e["strength"] for e in episodes])
    persistence = np.array([e["persistence"] for e in episodes])

    # Predict persistence from strength using a linear model.
    slope, intercept = np.polyfit(
        strengths,
        persistence,
        1,
    )

    predicted_persistence = slope * strengths + intercept
    residual_persistence = persistence - predicted_persistence

    result = correlation(durations, residual_persistence)

    print("\nOverall relationship after controlling for strength:")
    print(
        "Duration vs residual persistence: "
        f"{result:+.3f}"
    )


def analyse_strength_bands(episodes):
    strengths = np.array([e["strength"] for e in episodes])

    lower = np.floor(
        np.min(strengths) / STRENGTH_BAND_WIDTH
    ) * STRENGTH_BAND_WIDTH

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

    print("\nStrength-matched groups:")
    print(
        f"{'Strength':<13}"
        f"{'Count':>7}"
        f"{'Median dur.':>13}"
        f"{'Mean pers.':>12}"
        f"{'Dur/pers r':>12}"
    )

    for band_start, band_end in zip(edges[:-1], edges[1:]):
        selected = [
            e for e in episodes
            if band_start <= e["strength"] < band_end
        ]

        if len(selected) < MIN_BAND_EPISODES:
            continue

        durations = np.array([e["duration"] for e in selected])
        persistence = np.array([
            e["persistence"] for e in selected
        ])

        print(
            f"{band_start * 100:4.0f}–{band_end * 100:4.0f}%"
            f"{len(selected):7d}"
            f"{np.median(durations):12.3f}s"
            f"{np.mean(persistence) * 100:11.2f}%"
            f"{correlation(durations, persistence):12.3f}"
        )

        # Compare the shortest and longest duration quartiles.
        if len(selected) >= 20:
            q25 = np.quantile(durations, 0.25)
            q75 = np.quantile(durations, 0.75)

            short = [
                e for e in selected
                if e["duration"] <= q25
            ]

            long = [
                e for e in selected
                if e["duration"] >= q75
            ]

            if short and long:
                short_persistence = np.mean([
                    e["persistence"] for e in short
                ])

                long_persistence = np.mean([
                    e["persistence"] for e in long
                ])

                difference = (
                    long_persistence - short_persistence
                ) * 100

                print(
                    f"    Short vs long episodes: "
                    f"{short_persistence * 100:.2f}% vs "
                    f"{long_persistence * 100:.2f}% "
                    f"(difference {difference:+.2f} percentage points)"
                )


def main():
    _, evidence = extract_nnls_temporal_evidence(AUDIO_FILE)

    print(f"Frames: {len(evidence.times)}")
    print(f"Frame interval: {evidence.frame_step_seconds:.4f}s")

    for threshold in THRESHOLDS:
        episodes = extract_episodes(evidence, threshold)

        print("\n" + "=" * 75)
        print(f"THRESHOLD: {threshold * 100:.0f}%")
        print(f"Total episodes: {len(episodes)}")
        print("=" * 75)

        analyse_partial_correlation(episodes)
        analyse_strength_bands(episodes)


if __name__ == "__main__":
    main()

