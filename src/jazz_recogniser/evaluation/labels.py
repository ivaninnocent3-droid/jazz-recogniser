"""Load the manifest of labelled recordings."""

from dataclasses import dataclass
import json
from pathlib import Path


SOURCES = {"phone_gig", "studio", "unknown"}


@dataclass(frozen=True)
class LabelledRecording:
    recording_id: str
    audio_path: Path
    tune_id: str
    source: str = "unknown"


def load_labels(
    manifest_path: str | Path,
    project_root: str | Path | None = None,
) -> list[LabelledRecording]:
    """Read and validate a labels manifest.

    The manifest's audio_directory is resolved against project_root
    (default: the manifest's grandparent, i.e. the repo root for
    data/evaluation/recordings.json).
    """

    manifest_path = Path(manifest_path)

    if project_root is None:
        project_root = manifest_path.resolve().parents[2]

    with manifest_path.open(encoding="utf-8") as file:
        manifest = json.load(file)

    audio_directory = Path(project_root) / manifest["audio_directory"]

    recordings = []
    seen = set()

    for entry in manifest["recordings"]:
        recording_id = entry["recording_id"]

        if recording_id in seen:
            raise ValueError(f"Duplicate recording_id: {recording_id}")

        seen.add(recording_id)

        source = entry.get("source", "unknown")

        if source not in SOURCES:
            raise ValueError(
                f"Unknown source {source!r} for {recording_id}; "
                f"expected one of {sorted(SOURCES)}"
            )

        recordings.append(
            LabelledRecording(
                recording_id=recording_id,
                audio_path=audio_directory / entry["file"],
                tune_id=entry["tune_id"],
                source=source,
            )
        )

    return recordings
