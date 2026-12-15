
import numpy as np

from jazz_recogniser.audio.features import extract_audio_features

AUDIO_FILE = "data/audio/autumn_leaves_3.wav"

WINDOW_SECONDS = 0.5
DISPLAY_SECONDS = 12.0
TOP_N = 10

features = extract_audio_features(AUDIO_FILE)

# Restore original CQT magnitudes.
cqt = np.expm1(features.cqt)
times = features.times

pitch_names = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B"
]


def note_name(index):
    return f"{pitch_names[index % 12]}{index // 12 + 1}"


# Divide the recording into 0.5-second windows.
window_index = np.floor(times / WINDOW_SECONDS).astype(int)
number_of_windows = int(DISPLAY_SECONDS / WINDOW_SECONDS)

profiles = []

for window in range(number_of_windows):
    mask = (window_index == window) & (times <= DISPLAY_SECONDS)

    if not np.any(mask):
        profiles.append(np.zeros(cqt.shape[0]))
        continue

    # Average original CQT magnitude within this window.
    profiles.append(cqt[:, mask].mean(axis=1))

profiles = np.array(profiles)

# Calculate each pitch's share of the total magnitude in each window.
totals = profiles.sum(axis=1, keepdims=True)

shares = np.divide(
    profiles,
    totals,
    out=np.zeros_like(profiles),
    where=totals > 0,
)

# Find the top 10 pitches in each window.
top_pitches = []

print("\nTOP PITCHES IN EACH WINDOW")
print("=" * 65)

for i, profile in enumerate(profiles):
    ranked = np.argsort(profile)[::-1][:TOP_N]
    top_pitches.append(set(ranked))

    print(f"\n{i * WINDOW_SECONDS:.1f}-{(i + 1) * WINDOW_SECONDS:.1f}s")

    for pitch in ranked:
        print(
            f"  {note_name(pitch):4s}"
            f"  {shares[i, pitch] * 100:5.2f}%"
        )


# Find consecutive periods where each pitch remains in the top 10.
print("\n\nPITCH PERSISTENCE EPISODES")
print("=" * 65)

episodes = []

for pitch in range(cqt.shape[0]):
    active = [pitch in pitches for pitches in top_pitches]

    start = None

    for i in range(len(active) + 1):
        is_active = i < len(active) and active[i]

        if is_active and start is None:
            start = i

        elif not is_active and start is not None:
            end = i

            # Store the episode.
            episodes.append({
                "pitch": pitch,
                "start": start,
                "end": end,
                "duration": (end - start) * WINDOW_SECONDS,
            })

            start = None


# Show episodes lasting at least one second.
episodes.sort(
    key=lambda episode: (
        episode["duration"],
        episode["pitch"]
    ),
    reverse=True,
)

for episode in episodes:
    if episode["duration"] < 1.0:
        continue

    pitch = episode["pitch"]
    start = episode["start"]
    end = episode["end"]

    first_share = shares[start, pitch] * 100
    last_share = shares[end - 1, pitch] * 100

    change = last_share - first_share

    if change > 0.5:
        trend = "rising"
    elif change < -0.5:
        trend = "falling"
    else:
        trend = "relatively stable"

    print(
        f"{note_name(pitch):4s}"
        f"  {start * WINDOW_SECONDS:5.1f}s"
        f" - {end * WINDOW_SECONDS:5.1f}s"
        f"  duration: {episode['duration']:.1f}s"
        f"  {trend}"
        f"  ({first_share:.2f}% -> {last_share:.2f}%)"
    )


print("\n\nSUMMARY")
print("=" * 65)

print(f"Windows analysed: {len(profiles)}")
print(f"Pitch bins: {cqt.shape[0]}")
print(f"Persistence episodes: {len(episodes)}")

long_episodes = [
    episode for episode in episodes
    if episode["duration"] >= 1.0
]

print(f"Episodes lasting at least 1 second: {len(long_episodes)}")
