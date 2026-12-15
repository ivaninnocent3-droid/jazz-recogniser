from jazz_recogniser.audio.pitch_evidence import (
    extract_pitch_evidence,
)

AUDIO_FILE = "data/audio/autumn_leaves_3.wav"

frequency, pitch, temporal = extract_pitch_evidence(
    AUDIO_FILE,
    persistence_window_seconds=0.25,
)

print("FREQUENCY EVIDENCE")
print("Shape:", frequency.magnitudes.shape)
print("Frequency bins:", len(frequency.frequencies))
print("Frames:", len(frequency.times))

print("\nPITCH EVIDENCE")
print("Shape:", pitch.strengths.shape)

print("\nTEMPORAL EVIDENCE")
print("Shape:", temporal.relative_strengths.shape)

print("\nFIRST FRAME: STRONGEST PITCHES")

strongest = pitch.strengths[:, 0].argsort()[-10:][::-1]

for index in strongest:
    midi_note = 24 + index
    note_name = __import__("librosa").midi_to_note(midi_note)

    print(
        f"{note_name:5s} "
        f"strength={pitch.strengths[index, 0]:.5f} "
        f"offset={pitch.mean_frequency_offsets_cents[index, 0]:+.1f} cents"
    )