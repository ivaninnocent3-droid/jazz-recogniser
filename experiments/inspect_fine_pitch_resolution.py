
import numpy as np
import librosa

AUDIO_FILE = "data/audio/autumn_leaves_3.wav"

SAMPLE_RATE = 22050
HOP_LENGTH = 512
BINS_PER_OCTAVE = 36
OCTAVES = 7

y, sr = librosa.load(
    AUDIO_FILE,
    sr=SAMPLE_RATE,
    mono=True,
)

cqt = np.abs(
    librosa.cqt(
        y,
        sr=sr,
        hop_length=HOP_LENGTH,
        fmin=librosa.note_to_hz("C1"),
        n_bins=BINS_PER_OCTAVE * OCTAVES,
        bins_per_octave=BINS_PER_OCTAVE,
    )
)

times = librosa.frames_to_time(
    np.arange(cqt.shape[1]),
    sr=sr,
    hop_length=HOP_LENGTH,
)

# Focus on the interesting section.
mask = (times >= 1.2) & (times <= 2.2)

selected = cqt[:, mask]
selected_times = times[mask]

common_max = np.max(selected)

print("Fine-resolution pitch activity")
print("=" * 65)
print("Three bins per semitone; values share one common maximum.")
print()

for frame in range(0, len(selected_times), 2):
    column = selected[:, frame]

    # Find the five strongest frequency bins.
    strongest = np.argsort(column)[-5:][::-1]

    print(f"\n{selected_times[frame]:.3f}s")

    for index in strongest:
        midi = 24 + index / 3
        nearest_note = librosa.midi_to_note(round(midi))
        cents = (midi - round(midi)) * 100
        strength = column[index] / common_max * 100

        print(
            f"  {nearest_note:4s} "
            f"{cents:+6.1f} cents "
            f"{strength:6.1f}%"
        )
