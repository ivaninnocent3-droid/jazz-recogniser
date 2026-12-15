import librosa
import numpy as np

from jazz_recogniser.audio.pitch_evidence import (
    extract_pitch_evidence,
)


AUDIO_FILE = "data/audio/autumn_leaves_3.wav"

STEP_SECONDS = 0.5
DURATION_SECONDS = 12.0
TOP_N = 6


_, pitch, temporal = extract_pitch_evidence(
    AUDIO_FILE,
)

print("PITCH TIMELINE")
print("=" * 75)

for target_time in np.arange(
    0.0,
    min(DURATION_SECONDS, pitch.times[-1]),
    STEP_SECONDS,
):
    frame = int(np.argmin(
        np.abs(pitch.times - target_time)
    ))

    strengths = pitch.strengths[:, frame]
    relative = temporal.relative_strengths[:, frame]

    strongest = np.argsort(strengths)[-TOP_N:][::-1]

    print(f"\n{pitch.times[frame]:6.2f}s")

    for index in strongest:
        midi_note = 24 + index
        note_name = librosa.midi_to_note(midi_note)

        print(
            f"  {note_name:5s}"
            f" strength={strengths[index]:.5f}"
            f" share={relative[index] * 100:5.2f}%"
            f" offset={pitch.mean_frequency_offsets_cents[index, frame]:+6.1f}c"
            f" persistence={temporal.persistence[index, frame]:.4f}"
        )