
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np

from jazz_recogniser.audio.pitch_evidence import (
    extract_frequency_evidence,
)


AUDIO_FILE = "data/audio/autumn_leaves_3.wav"
DISPLAY_SECONDS = 12.0

OUTPUT_FILE = Path(
    "experiments/plots/frequency_evidence_timeline.png"
)

# Extract the original 252-bin frequency representation.
evidence = extract_frequency_evidence(AUDIO_FILE)

times = evidence.times
magnitudes = evidence.magnitudes
frequencies = evidence.frequencies

# Restrict the display to the first 12 seconds.
time_mask = times <= DISPLAY_SECONDS

times = times[time_mask]
magnitudes = magnitudes[:, time_mask]

# Log magnitude makes weaker frequency components visible
# alongside much stronger ones.
log_magnitudes = np.log1p(magnitudes)

# Relative strength shows how energy is distributed across
# frequency bins within each frame.
frame_totals = magnitudes.sum(axis=0, keepdims=True)

relative_strengths = np.divide(
    magnitudes,
    frame_totals,
    out=np.zeros_like(magnitudes),
    where=frame_totals > 0,
)

# Convert frequency-bin positions into semitone labels.
# Every three frequency bins represent one semitone.
semitone_positions = np.arange(0, 253, 3)

note_labels = [
    librosa.midi_to_note(24 + i)
    for i in range(len(semitone_positions))
]

# Use data-derived colour limits to avoid a few extreme
# values dominating the visualisation.
magnitude_max = np.percentile(log_magnitudes, 99.5)
relative_max = np.percentile(relative_strengths, 99.5)

fig, axes = plt.subplots(
    2,
    1,
    figsize=(16, 11),
    sharex=True,
)

# Plot 1: Original frequency magnitudes.
image1 = axes[0].imshow(
    log_magnitudes,
    origin="lower",
    aspect="auto",
    interpolation="nearest",
    extent=[
        times[0],
        times[-1],
        -0.5,
        magnitudes.shape[0] - 0.5,
    ],
    vmin=0,
    vmax=magnitude_max,
)

axes[0].set_title("Frequency activity — log magnitude")
axes[0].set_ylabel("Pitch region")

fig.colorbar(
    image1,
    ax=axes[0],
    label="log(1 + magnitude)",
)

# Plot 2: Relative frequency strengths.
image2 = axes[1].imshow(
    relative_strengths,
    origin="lower",
    aspect="auto",
    interpolation="nearest",
    extent=[
        times[0],
        times[-1],
        -0.5,
        magnitudes.shape[0] - 0.5,
    ],
    vmin=0,
    vmax=relative_max,
)

axes[1].set_title("Frequency activity — relative strength")
axes[1].set_xlabel("Time (seconds)")
axes[1].set_ylabel("Pitch region")

fig.colorbar(
    image2,
    ax=axes[1],
    label="Share of frame magnitude",
)

# Label every octave on both plots.
octave_ticks = np.arange(0, 253, 36)

octave_labels = [
    librosa.midi_to_note(24 + i * 12)
    for i in range(len(octave_ticks))
]

for axis in axes:
    axis.set_yticks(octave_ticks)
    axis.set_yticklabels(octave_labels)
    axis.grid(axis="x", alpha=0.2)

fig.suptitle(
    "Fine-resolution CQT frequency evidence",
    fontsize=15,
)

plt.tight_layout()

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True,
)

plt.savefig(
    OUTPUT_FILE,
    dpi=160,
    bbox_inches="tight",
)

print(f"Saved visualisation to: {OUTPUT_FILE}")

plt.show()
