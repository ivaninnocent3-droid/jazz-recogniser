
import csv
from pathlib import Path

import numpy as np

from jazz_recogniser.audio.tempo import analyse_tempo
from jazz_recogniser.audio.beat_sampling import sample_harmonic_features
from jazz_recogniser.audio.features import extract_audio_features


RECORDINGS = {
    "Recording 1": "data/audio/autumn_leaves_1.wav",
    "Recording 2": "data/audio/autumn_leaves_2.wav",
    "Recording 3": "data/audio/autumn_leaves_3.wav",
}

PITCH_CLASSES = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B",
]

TOP_N = 10


def pitch_name(index):
    octave = 1 + index // 12
    pitch_class = PITCH_CLASSES[index % 12]
    return f"{pitch_class}{octave}"


def top_pitches(values, count=TOP_N):
    indices = np.argsort(values)[::-1][:count]

    return [
        (pitch_name(int(index)), float(values[index]))
        for index in indices
    ]


def analyse_recording(name, audio_path, csv_writer):
    print(f"\n{'=' * 75}")
    print(name)
    print(f"{'=' * 75}")

    if not Path(audio_path).exists():
        raise FileNotFoundError(audio_path)

    print("Extracting audio features...")
    features = extract_audio_features(audio_path)

    print("Analysing tempo...")
    tempo = analyse_tempo(audio_path)

    print(f"Estimated tempo: {tempo.estimated_bpm:.2f} BPM")

    samples = sample_harmonic_features(
        features,
        tempo.beat_times,
    )

    print(f"Generated {len(samples)} samples.")

    # Examine the first 20 seconds to keep the terminal output
    # manageable. All samples are still written to the CSV.
    for sample in samples:
        methods = {
            "mean": sample.cqt,
            "maximum": sample.cqt_max,
            "normalised_mean": sample.cqt_normalised_mean,
            "persistence": sample.cqt_persistence,
        }

        for method_name, values in methods.items():
            for rank, (pitch, strength) in enumerate(
                top_pitches(values), start=1
            ):
                csv_writer.writerow({
                    "recording": name,
                    "time_seconds": sample.time_seconds,
                    "subdivision": sample.subdivision,
                    "beat_index": sample.beat_index,
                    "method": method_name,
                    "rank": rank,
                    "pitch": pitch,
                    "strength": strength,
                    "frame_count": sample.frame_count,
                })

        if sample.time_seconds > 20:
            continue

        print(
            f"\n{sample.time_seconds:6.2f}s "
            f"({sample.subdivision}, beat {sample.beat_index})"
        )

        for method_name, values in methods.items():
            pitches = top_pitches(values)

            description = ", ".join(
                f"{pitch} ({strength:.3f})"
                for pitch, strength in pitches[:6]
            )

            print(f"  {method_name:16s}: {description}")


def main():
    output_path = "reports/accumulation_comparison.csv"

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        fieldnames = [
            "recording",
            "time_seconds",
            "subdivision",
            "beat_index",
            "method",
            "rank",
            "pitch",
            "strength",
            "frame_count",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for name, audio_path in RECORDINGS.items():
            analyse_recording(name, audio_path, writer)

    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()
