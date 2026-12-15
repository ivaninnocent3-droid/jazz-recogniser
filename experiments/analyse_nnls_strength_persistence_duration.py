
from pathlib import Path

import numpy as np

from jazz_recogniser.audio.nnls_temporal import (
    extract_nnls_temporal_evidence,
)


AUDIO_FILE = Path("data/audio/autumn_leaves_3.wav")

THRESHOLDS = [0.02, 0.05]
MIN_DURATION_SECONDS = 0.0

DURATION_GROUPS = [
    ("Under 0.3s", 0.0, 0.3),
    ("0.3–0.6s", 0.3, 0.6),
    ("0.6–1.0s", 0.6, 1.0),
    ("Over 1.0s", 1.0, float("inf")),
]


def find_episodes(values, threshold):
    """Find continuous runs where values meet or exceed a threshold."""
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


def analyse_threshold(evidence, threshold):
    frame_step = evidence.frame_step_seconds

    episodes = []

    for pitch_index in range(evidence.relative_strengths.shape[1]):
        strengths = evidence.relative_strengths[:, pitch_index]
        persistence = evidence.persistence[:, pitch_index]

        runs = find_episodes(strengths, threshold)

        for start, end in runs:
            duration = (end - start) * frame_step

            if duration < MIN_DURATION_SECONDS:
                continue

            episode_strengths = strengths[start:end]
            episode_persistence = persistence[start:end]

            episodes.append({
                "pitch_index": pitch_index,
                "duration": duration,
                "mean_strength": float(np.mean(episode_strengths)),
                "max_strength": float(np.max(episode_strengths)),
                "mean_persistence": float(np.mean(episode_persistence)),
            })

    return episodes


def print_summary(episodes):
    durations = np.array([e["duration"] for e in episodes])
    strengths = np.array([e["mean_strength"] for e in episodes])
    persistence = np.array([e["mean_persistence"] for e in episodes])

    print(f"Total episodes: {len(episodes)}")

    print(
        f"Duration: median={np.median(durations):.3f}s, "
        f"mean={np.mean(durations):.3f}s"
    )

    print(
        f"Mean strength: {np.mean(strengths) * 100:.2f}%"
    )

    print(
        f"Mean persistence: {np.mean(persistence) * 100:.2f}%"
    )

    print("\nCorrelations across episodes:")
    print(
        f"Duration vs mean strength: "
        f"{correlation(durations, strengths):+.3f}"
    )
    print(
        f"Duration vs mean persistence: "
        f"{correlation(durations, persistence):+.3f}"
    )
    print(
        f"Mean strength vs persistence: "
        f"{correlation(strengths, persistence):+.3f}"
    )

    print("\nDuration groups:")

    for name, lower, upper in DURATION_GROUPS:
        selected = [
            e for e in episodes
            if lower <= e["duration"] < upper
        ]

        if not selected:
            print(f"{name:<15} No episodes")
            continue

        mean_strength = np.mean(
            [e["mean_strength"] for e in selected]
        )

        mean_persistence = np.mean(
            [e["mean_persistence"] for e in selected]
        )

        print(
            f"{name:<15} "
            f"Count={len(selected):4d}  "
            f"Strength={mean_strength * 100:5.2f}%  "
            f"Persistence={mean_persistence * 100:5.2f}%"
        )


def main():
    _, evidence = extract_nnls_temporal_evidence(AUDIO_FILE)

    print(f"Frames: {len(evidence.times)}")
    print(f"Frame interval: {evidence.frame_step_seconds:.4f}s")

    for threshold in THRESHOLDS:
        print("\n" + "=" * 65)
        print(f"THRESHOLD: {threshold * 100:.0f}%")
        print("=" * 65)

        episodes = analyse_threshold(evidence, threshold)
        print_summary(episodes)


if __name__ == "__main__":
    main()
