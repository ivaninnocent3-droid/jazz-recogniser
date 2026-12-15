
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np

from jazz_recogniser.audio.pitch_evidence import (
    extract_frequency_evidence,
)


AUDIO_FILE = "data/audio/autumn_leaves_3.wav"

START_SECONDS = 1.2
END_SECONDS = 2.2

SAMPLE_INTERVAL_SECONDS = 0.05
TOP_BINS = 8

OUTPUT_FILE = Path(
    "experiments/plots/frequency_section_detail.png"
)


def describe_frequency_bin(index, magnitude):
    semitone_index = index // 3
    subdivision = index % 3

    note = librosa.midi_to_note(24 + semitone_index)
    cents = subdivision * (100 / 3)

    return f"{note} +{cents:.0f}c ({magnitude:.4f})"


# Extract the original fine-resolution CQT.
evidence = extract_frequency_evidence(AUDIO_FILE)

times = evidence.times
magnitudes = evidence.magnitudes

# Select the section we're investigating.
mask = (
    (times >= START_SECONDS)
    & (times <= END_SECONDS)
)

section_times = times[mask]
section_magnitudes = magnitudes[:, mask]

if section_times.size == 0:
    raise ValueError("No frames found in selected time range")

# Normalise each frame independently for the plot.
totals = section_magnitudes.sum(axis=0, keepdims=True)

relative = np.divide(
    section_magnitudes,
    totals,
    out=np.zeros_like(section_magnitudes),
    where=totals > 0,
)

# Plot all 252 frequency bins.
fig, ax = plt.subplots(figsize=(15, 9))

image = ax.imshow(
    relative,
    origin="lower",
    aspect="auto",
    interpolation="nearest",
    extent=[
        section_times[0],
        section_times[-1],
        -0.5,
        relative.shape[0] - 0.5,
    ],
)

# Label each octave.
octave_positions = np.arange(0, 253, 36)

octave_labels = [
    librosa.midi_to_note(24 + 12 * i)
    for i in range(len(octave_positions))
]

ax.set_yticks(octave_positions)
ax.set_yticklabels(octave_labels)

ax.set_title(
    "Fine-resolution frequency activity "
    f"({START_SECONDS:.1f}–{END_SECONDS:.1f}s)"
)
ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Frequency region")

fig.colorbar(
    image,
    ax=ax,
    label="Share of total frame magnitude",
)

plt.tight_layout()

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True,
)

plt.savefig(OUTPUT_FILE, dpi=180)
print(f"Saved plot to: {OUTPUT_FILE}")

plt.show()


# Print the strongest individual frequency bins
# at regular intervals.
print("\nFREQUENCY BIN INSPECTION")
print("=" * 75)

sample_times = np.arange(
    START_SECONDS,
    END_SECONDS + 1e-9,
    SAMPLE_INTERVAL_SECONDS,
)

for sample_time in sample_times:
    frame_index = np.argmin(
        np.abs(times - sample_time)
    )

    frame = magnitudes[:, frame_index]

    total = frame.sum()

    if total <= 0:
        continue

    strongest_indices = np.argsort(frame)[-TOP_BINS:][::-1]

    print(f"\nTime: {times[frame_index]:.3f}s")

    for index in strongest_indices:
        share = frame[index] / total

        print(
            f"  Bin {index:3d}: "
            f"{describe_frequency_bin(index, frame[index])} "
            f"share={share:.2%}"
        )
