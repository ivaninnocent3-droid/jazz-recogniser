
import numpy as np

from jazz_recogniser.audio.features import extract_audio_features

AUDIO_FILE = "data/audio/autumn_leaves_3.wav"
DISPLAY_SECONDS = 12.0
WINDOW_SECONDS = 0.1

features = extract_audio_features(AUDIO_FILE)

# Recover original CQT magnitudes.
cqt = np.expm1(features.cqt)
times = features.times

# CQT starts at C1, with 12 bins per octave.
def pitch_index(note, octave):
    pitch_names = [
        "C", "C#", "D", "D#", "E", "F",
        "F#", "G", "G#", "A", "A#", "B"
    ]
    return (octave - 1) * 12 + pitch_names.index(note)


selected_pitches = {
    "B5": pitch_index("B", 5),
    "A#5": pitch_index("A#", 5),
    "D#4": pitch_index("D#", 4),
    "G3": pitch_index("G", 3),
}

number_of_windows = int(DISPLAY_SECONDS / WINDOW_SECONDS)

# Store mean and maximum raw magnitude in each window.
mean_values = {
    name: [] for name in selected_pitches
}

max_values = {
    name: [] for name in selected_pitches
}

for window in range(number_of_windows):
    start = window * WINDOW_SECONDS
    end = start + WINDOW_SECONDS

    mask = (times >= start) & (times < end)

    for name, index in selected_pitches.items():
        values = cqt[index, mask]

        if len(values) == 0:
            mean_values[name].append(0.0)
            max_values[name].append(0.0)
        else:
            mean_values[name].append(np.mean(values))
            max_values[name].append(np.max(values))


# Find each pitch's maximum magnitude over the whole interval.
pitch_maxima = {
    name: max(max_values[name])
    for name in selected_pitches
}

print("\nPITCH MAGNITUDE TRAJECTORIES")
print("=" * 75)

print("Values are percentages of each pitch's own maximum.")
print("Mean = average magnitude; Peak = maximum magnitude in each 0.1s window.")
print()

header = f"{'Time':>5}"

for name in selected_pitches:
    header += f" | {name:>9} (mean/peak)"

print(header)
print("-" * 75)

for window in range(number_of_windows):
    time = window * WINDOW_SECONDS
    line = f"{time:4.1f}s"

    for name in selected_pitches:
        maximum = pitch_maxima[name]

        if maximum == 0:
            mean_percent = 0
            peak_percent = 0
        else:
            mean_percent = (
                mean_values[name][window] / maximum * 100
            )
            peak_percent = (
                max_values[name][window] / maximum * 100
            )

        line += (
            f" | {mean_percent:5.0f}%/"
            f"{peak_percent:3.0f}%"
        )

    print(line)


print("\n\nABSOLUTE MAGNITUDE RANGES")
print("=" * 75)

for name in selected_pitches:
    print(
        f"{name:4s}: maximum raw magnitude = "
        f"{pitch_maxima[name]:.4f}"
    )


print("\n\nINTERPRETATION GUIDE")
print("=" * 75)
print("Mean stays high: sustained energy across the window.")
print("Peak high, mean low: brief strong event or transient.")
print("Both gradually decrease: possible decay.")
print("Repeated rises and falls: possible repeated notes or changing activity.")
