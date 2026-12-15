import json
from pathlib import Path

import pytest

from jazz_recogniser.evaluation.labels import load_labels


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = PROJECT_ROOT / "data" / "evaluation" / "recordings.json"


def write_manifest(path, recordings):
    path.write_text(
        json.dumps({"audio_directory": "audio", "recordings": recordings}),
        encoding="utf-8",
    )


def test_project_manifest_loads_and_matches_database_fixture_ids():
    recordings = load_labels(MANIFEST)

    assert len(recordings) == 7
    assert {r.tune_id for r in recordings} == {
        "april_in_paris",
        "autumn_leaves",
        "blue_bossa",
    }
    assert all(r.audio_path.parent == PROJECT_ROOT / "data" / "audio" for r in recordings)


def test_audio_paths_resolve_against_project_root(tmp_path):
    manifest = tmp_path / "labels.json"
    write_manifest(
        manifest,
        [{"recording_id": "r1", "file": "r1.wav", "tune_id": "t", "source": "phone_gig"}],
    )

    (recording,) = load_labels(manifest, project_root=tmp_path)

    assert recording.audio_path == tmp_path / "audio" / "r1.wav"
    assert recording.source == "phone_gig"


def test_source_defaults_to_unknown(tmp_path):
    manifest = tmp_path / "labels.json"
    write_manifest(manifest, [{"recording_id": "r1", "file": "r1.wav", "tune_id": "t"}])

    (recording,) = load_labels(manifest, project_root=tmp_path)

    assert recording.source == "unknown"


def test_rejects_unknown_source(tmp_path):
    manifest = tmp_path / "labels.json"
    write_manifest(
        manifest,
        [{"recording_id": "r1", "file": "r1.wav", "tune_id": "t", "source": "radio"}],
    )

    with pytest.raises(ValueError, match="Unknown source"):
        load_labels(manifest, project_root=tmp_path)


def test_rejects_duplicate_recording_ids(tmp_path):
    manifest = tmp_path / "labels.json"
    entry = {"recording_id": "r1", "file": "r1.wav", "tune_id": "t"}
    write_manifest(manifest, [entry, entry])

    with pytest.raises(ValueError, match="Duplicate"):
        load_labels(manifest, project_root=tmp_path)
