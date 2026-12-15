
import numpy as np
import librosa

from jazz_recogniser.audio.features import extract_audio_features

AUDIO_FILE = "data/audio/autumn_leaves_3.wav"
DURATION = 12.0
WINDOW_SECONDS = 0.5

# Original representation: 12 bins per octave.
features = extract_audio_features(AUDIO_FILE)

original = np.expm1(features.cqt)
times = features.times
sample_rate = features.sample_rate
hop_length = features.hop_length

# Load the same audio for the higher-resolution CQT.
y, sr = librosa.load(
    AUDIO_FILE,
    sr=sample_rate,
    mono=True,
)

# Higher resolution: 36 bins per octave.
fine = np.abs(
    librosa.cqt(
        y,
        sr=sr,
        hop_length=hop_length,
        fmin=librosa.note_to_hz("C1"),
        n_bins=84 * 3,
        bins_per_octave=36,
    )
)

# Each group of three fine bins represents one semitone:
# -33.3 cents, exact semitone, +33.3 cents.
fine_groups = fine.reshape(84, 3, -1)

# Use the strongest of the three bins as the fine-resolution
# estimate for each semitone.
fine_semitones = np.max(fine_groups, axis=1)

number_of_windows = int(DURATION / WINDOW_SECONDS)

print("CQT RESOLUTION COMPARISON")
print("=" * 75)
print("Each window is 0.5 seconds.")
print("Fine-resolution semitone strength = strongest of its three bins.")
print()

print(
    f"{'Window':>11} | {'Similarity':>10} | "
    f"{'Top-8 overlap':>13} | {'Fine outer-bin share':>20}"
)
print("-" * 75)

similarities = []
overlaps = []
outer_shares = []

for window in range(number_of_windows):
    start = window * WINDOW_SECONDS
    end = start + WINDOW_SECONDS

    mask = (times >= start) & (times < end)

    if not np.any(mask):
        continue

    original_profile = np.mean(original[:, mask], axis=1)
    fine_profile = np.mean(fine_semitones[:, mask], axis=1)

    # Normalise each profile to compare pitch distributions.
    original_profile /= np.sum(original_profile) + 1e-12
    fine_profile /= np.sum(fine_profile) + 1e-12

    cosine = np.dot(
        original_profile,
        fine_profile,
    ) / (
        np.linalg.norm(original_profile)
        * np.linalg.norm(fine_profile)
        + 1e-12
    )

    original_top = set(np.argsort(original_profile)[-8:])
    fine_top = set(np.argsort(fine_profile)[-8:])

    overlap = len(original_top & fine_top)

    # Measure how much fine-resolution energy lies in the
    # two outer bins rather than the exact semitone centre.
    fine_window = np.mean(fine_groups[:, :, mask], axis=2)

    total_energy = np.sum(fine_window) + 1e-12
    outer_energy = np.sum(
        fine_window[:, 0] + fine_window[:, 2]
    )

    outer_share = outer_energy / total_energy

    similarities.append(cosine)
    overlaps.append(overlap)
    outer_shares.append(outer_share)

    print(
        f"{start:4.1f}-{end:4.1f}s | "
        f"{cosine:10.3f} | "
        f"{overlap:5d}/8        | "
        f"{outer_share * 100:18.1f}%"
    )


print("\nOVERALL RESULTS")
print("=" * 75)
print(
    f"Mean cosine similarity: "
    f"{np.mean(similarities):.3f}"
)
print(
    f"Mean top-eight overlap: "
    f"{np.mean(overlaps):.2f}/8"
)
print(
    f"Mean outer-bin energy: "
    f"{np.mean(outer_shares) * 100:.1f}%"
)

# Show which sub-bin is strongest for the most prominent
# pitches across the entire 12-second section.
print("\nFINE-RESOLUTION SUB-BIN WINNERS")
print("=" * 75)

mean_fine = np.mean(fine_groups[:, :, times < DURATION], axis=2)
mean_pitch_strength = np.max(mean_fine, axis=1)

top_pitches = np.argsort(mean_pitch_strength)[-15:][::-1]

for pitch_index in top_pitches:
    sub_bin = np.argmax(mean_fine[pitch_index])

    note_number = 24 + pitch_index
    note = librosa.midi_to_note(note_number)

    offsets = [-33.3, 0.0, 33.3]

    print(
        f"{note:4s}: strongest at "
        f"{offsets[sub_bin]:+5.1f} cents"
    )
