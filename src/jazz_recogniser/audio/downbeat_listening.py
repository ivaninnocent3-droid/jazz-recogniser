
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from jazz_recogniser.audio.tempo import analyse_tempo


def _validate_audio(
    audio: np.ndarray,
    sample_rate: int,
) -> None:
    if audio.ndim != 2:
        raise ValueError("Audio must have shape (samples, channels)")

    if audio.shape[0] == 0 or audio.shape[1] == 0:
        raise ValueError("Audio must not be empty")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio must contain only finite values")

    if (
        not isinstance(sample_rate, int)
        or isinstance(sample_rate, bool)
        or sample_rate <= 0
    ):
        raise ValueError("Sample rate must be a positive integer")


def build_click_track(
    beat_times: np.ndarray,
    sample_rate: int,
    duration_samples: int,
    first_beat_in_bar: int,
    click_level: float = 0.18,
    click_duration_ms: float = 35.0,
) -> np.ndarray:
    """
    Create a mono click track for one possible 4/4 bar alignment.

    Every detected beat receives a click.

    The proposed beat 1 receives a higher-pitched, stronger click.
    Other beats receive a quieter, lower-pitched click.

    first_beat_in_bar describes which beat of the bar the first
    detected beat represents.

    For example:
        first_beat_in_bar=1:
            Detected beats 1, 5, 9, ... are accented.

        first_beat_in_bar=2:
            Detected beats 4, 8, 12, ... are accented.

    The click track is returned separately from the original audio.
    """

    beat_times = np.asarray(beat_times, dtype=np.float64)

    if beat_times.ndim != 1:
        raise ValueError("Beat times must be one-dimensional")

    if beat_times.size == 0:
        raise ValueError("At least one beat is required")

    if not np.all(np.isfinite(beat_times)):
        raise ValueError("Beat times must be finite")

    if np.any(beat_times < 0):
        raise ValueError("Beat times cannot be negative")

    if np.any(np.diff(beat_times) <= 0):
        raise ValueError("Beat times must be strictly increasing")

    if (
        not isinstance(sample_rate, int)
        or isinstance(sample_rate, bool)
        or sample_rate <= 0
    ):
        raise ValueError("Sample rate must be a positive integer")

    if (
        not isinstance(duration_samples, int)
        or isinstance(duration_samples, bool)
        or duration_samples <= 0
    ):
        raise ValueError("Duration must be a positive number of samples")

    if (
        not isinstance(first_beat_in_bar, int)
        or isinstance(first_beat_in_bar, bool)
        or first_beat_in_bar not in (1, 2, 3, 4)
    ):
        raise ValueError("First beat in bar must be 1, 2, 3 or 4")

    if not np.isfinite(click_level) or not 0 < click_level <= 1:
        raise ValueError("Click level must be between 0 and 1")

    if (
        not np.isfinite(click_duration_ms)
        or not 5 <= click_duration_ms <= 200
    ):
        raise ValueError("Click duration must be between 5 and 200 ms")

    click_samples = max(
        1,
        int(round(sample_rate * click_duration_ms / 1000.0)),
    )

    click_times = np.arange(click_samples) / sample_rate

    # A short exponential decay makes the clicks percussive.
    envelope = np.exp(-5.0 * click_times / (click_duration_ms / 1000.0))

    # A short fade-in avoids a discontinuity at the beginning.
    fade_samples = max(1, int(round(sample_rate * 0.002)))
    envelope[:fade_samples] *= np.linspace(
        0.0,
        1.0,
        min(fade_samples, click_samples),
        endpoint=True,
    )

    normal_click = (
        np.sin(2.0 * np.pi * 1100.0 * click_times)
        * envelope
    )

    accent_click = (
        np.sin(2.0 * np.pi * 1650.0 * click_times)
        * envelope
    )

    click_track = np.zeros(duration_samples, dtype=np.float32)

    for index, beat_time in enumerate(beat_times):
        start = int(round(float(beat_time) * sample_rate))

        if start >= duration_samples:
            continue

        end = min(start + click_samples, duration_samples)
        click_length = end - start

        is_downbeat = (
            (first_beat_in_bar - 1 + index) % 4 == 0
        )

        if is_downbeat:
            click = accent_click[:click_length] * 2.0
        else:
            click = normal_click[:click_length]

        click_track[start:end] += (
            click[:click_length] * click_level
        ).astype(np.float32)

    return click_track


def render_phase_audio(
    audio: np.ndarray,
    beat_times: np.ndarray,
    sample_rate: int,
    first_beat_in_bar: int,
    click_level: float = 0.18,
    click_duration_ms: float = 35.0,
) -> np.ndarray:
    """
    Mix a candidate downbeat click track into the original audio.

    The original audio is not modified.

    If mixing causes clipping, the complete mixture is attenuated
    uniformly to keep the output within the normalised audio range.
    """

    audio = np.asarray(audio, dtype=np.float32)

    _validate_audio(audio, sample_rate)

    click_track = build_click_track(
        beat_times=beat_times,
        sample_rate=sample_rate,
        duration_samples=len(audio),
        first_beat_in_bar=first_beat_in_bar,
        click_level=click_level,
        click_duration_ms=click_duration_ms,
    )

    # Apply the same click to every channel.
    stereo_click = click_track[:, np.newaxis]

    mixed = audio + stereo_click

    peak = float(np.max(np.abs(mixed)))

    if peak > 0.999:
        mixed *= 0.999 / peak

    return mixed.astype(np.float32)


def generate_downbeat_listening_files(
    audio_path: str | Path,
    output_dir: str | Path,
    start_bpm: float = 120.0,
    click_level: float = 0.18,
    click_duration_ms: float = 35.0,
) -> list[Path]:
    """
    Generate four listening files, one for each possible 4/4 phase.

    The original recording is loaded without changing its sample rate.
    Beat detection uses the existing tempo-analysis module.

    The four output files have the same audio and beat positions.
    Only the position of the stronger beat-1 accent changes.
    """

    audio_path = Path(audio_path)
    output_dir = Path(output_dir)

    if not audio_path.is_file():
        raise FileNotFoundError(
            f"Audio file does not exist: {audio_path}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Detecting beats in: {audio_path}")

    tempo = analyse_tempo(
        audio_path,
        start_bpm=start_bpm,
    )

    if len(tempo.beat_times) == 0:
        raise ValueError("No beats were detected in the recording")

    audio, sample_rate = sf.read(
        str(audio_path),
        dtype="float32",
        always_2d=True,
    )

    _validate_audio(audio, sample_rate)

    print(f"Duration: {len(audio) / sample_rate:.2f} seconds")
    print(f"Estimated tempo: {tempo.estimated_bpm:.2f} BPM")
    print(f"Detected beats: {len(tempo.beat_times)}")
    print()

    output_paths = []
    manifest = {
        "source_audio": str(audio_path),
        "sample_rate": sample_rate,
        "duration_seconds": len(audio) / sample_rate,
        "estimated_bpm": tempo.estimated_bpm,
        "detected_beats": len(tempo.beat_times),
        "click_level": click_level,
        "click_duration_ms": click_duration_ms,
        "description": (
            "Each file accents a different possible beat 1. "
            "All files use the same detected beat positions."
        ),
        "candidates": [],
    }

    for phase in range(1, 5):
        output_audio = render_phase_audio(
            audio=audio,
            beat_times=tempo.beat_times,
            sample_rate=sample_rate,
            first_beat_in_bar=phase,
            click_level=click_level,
            click_duration_ms=click_duration_ms,
        )

        output_path = (
            output_dir
            / f"{audio_path.stem}_phase_{phase}.wav"
        )

        sf.write(
            str(output_path),
            output_audio,
            sample_rate,
            subtype="PCM_16",
        )

        # Find the detected beats that receive the stronger accent.
        accent_indices = [
            index
            for index in range(len(tempo.beat_times))
            if (phase - 1 + index) % 4 == 0
        ]

        accent_times = [
            float(tempo.beat_times[index])
            for index in accent_indices
        ]

        output_paths.append(output_path)

        manifest["candidates"].append(
            {
                "first_beat_in_bar": phase,
                "output_file": output_path.name,
                "accented_beat_times_seconds": accent_times,
            }
        )

        print(f"Phase {phase}: {output_path}")

    manifest_path = (
        output_dir
        / f"{audio_path.stem}_listening_manifest.json"
    )

    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    print()
    print(f"Manifest saved to: {manifest_path}")
    print("All four listening files generated.")

    return output_paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate four audio versions with different "
            "possible downbeat accents."
        )
    )

    parser.add_argument(
        "audio",
        type=Path,
        help="Path to the input audio recording",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/downbeat_listening"),
        help="Directory for the generated WAV files",
    )

    parser.add_argument(
        "--start-bpm",
        type=float,
        default=120.0,
        help="Initial BPM assumption for beat tracking",
    )

    parser.add_argument(
        "--click-level",
        type=float,
        default=0.18,
        help="Click volume relative to the original audio peak",
    )

    parser.add_argument(
        "--click-duration-ms",
        type=float,
        default=35.0,
        help="Duration of each click in milliseconds",
    )

    args = parser.parse_args()

    generate_downbeat_listening_files(
        audio_path=args.audio,
        output_dir=args.output_dir,
        start_bpm=args.start_bpm,
        click_level=args.click_level,
        click_duration_ms=args.click_duration_ms,
    )


if __name__ == "__main__":
    main()
