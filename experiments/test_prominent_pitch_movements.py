
import numpy as np
from jazz_recogniser.audio.features import extract_audio_features

features = extract_audio_features("data/audio/autumn_leaves_3.wav")

cqt = np.expm1(features.cqt)
totals = cqt.sum(axis=0, keepdims=True)

shares = np.divide(
    cqt,
    totals,
    out=np.zeros_like(cqt, dtype=np.float64),
    where=totals > 0,
)

times = features.times
window_seconds = 0.5
window_index = np.floor(times / window_seconds).astype(int)

profiles = []

for window in range(window_index[-1] + 1):
    mask = window_index == window
    if np.any(mask):
        profiles.append(shares[:, mask].mean(axis=1))

profiles = np.array(profiles)

pitch_names = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B"
]

def note_name(index):
    return f"{pitch_names[index % 12]}{index // 12 + 1}"

for i in range(1, min(20, len(profiles))):
    previous = profiles[i - 1]
    current = profiles[i]

    previous_top = set(np.argsort(previous)[-10:])
    current_top = set(np.argsort(current)[-10:])

    candidates = []

    for source in previous_top:
        for target in current_top:
            distance = target - source

            if distance == 0 or abs(distance) > 7:
                continue

            decrease = previous[source] - current[source]
            increase = current[target] - previous[target]

            if decrease <= 0 or increase <= 0:
                continue

            score = min(decrease, increase)

            candidates.append((
                score, source, target,
                decrease, increase, distance
            ))

    candidates.sort(reverse=True)

    print(
        f"\n{(i-1)*0.5:.1f}-{i*0.5:.1f}s"
        f" -> {i*0.5:.1f}-{(i+1)*0.5:.1f}s"
    )

    if not candidates:
        print("  No prominent nearby pitch changes")
        continue

    for score, source, target, decrease, increase, distance in candidates[:5]:
        print(
            f"  {note_name(source)} -> {note_name(target)}"
            f" ({distance:+d} semitones)"
            f" | source: {previous[source]*100:.2f}%"
            f" -> {current[source]*100:.2f}%"
            f" | target: {previous[target]*100:.2f}%"
            f" -> {current[target]*100:.2f}%"
        )
