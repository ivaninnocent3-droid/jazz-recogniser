
import numpy as np

from jazz_recogniser.audio.features import extract_audio_features

AUDIO_FILE = "data/audio/autumn_leaves_3.wav"

features = extract_audio_features(AUDIO_FILE)
cqt = np.expm1(features.cqt)

pitch_names = ["A5", "A#5", "B5"]
indices = [57, 58, 59]  # C1 = index 0

times = features.times

start_time = 1.0
end_time = 2.2

mask = (times >= start_time) & (times < end_time)

values = cqt[indices][:, mask]
selected_times = times[mask]

common_max = np.max(values)

print("Adjacent pitch activity")
print("=" * 55)
print("All values are percentages of the same maximum.")
print()

print(f"{'Time':>7} | {'A5':>8} | {'A#5':>8} | {'B5':>8}")
print("-" * 42)

for frame in range(len(selected_times)):
    percentages = values[:, frame] / common_max * 100

    print(
        f"{selected_times[frame]:6.3f}s | "
        f"{percentages[0]:7.1f}% | "
        f"{percentages[1]:7.1f}% | "
        f"{percentages[2]:7.1f}%"
    )
