import copy
import json
from pathlib import Path

import pytest

from jazz_recogniser.evaluation.families import harmonic_family
from jazz_recogniser.evaluation.harness import (
    chance_method,
    load_method,
    load_raw_tunes,
    run_evaluation,
    select_candidates,
)
from jazz_recogniser.evaluation.labels import LabelledRecording
from jazz_recogniser.matching.tune_similarity import extract_tune_features


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "imported_tunes"


def load_fixture(name):
    with (FIXTURES / f"{name}.json").open(encoding="utf-8") as file:
        return json.load(file)


def recording(recording_id, tune_id):
    return LabelledRecording(recording_id, Path(f"{recording_id}.wav"), tune_id)


TUNES = [{"tune_id": tune_id} for tune_id in ("a", "b", "c", "d")]


def test_run_evaluation_scores_each_recording():
    def method(audio_path, tunes):
        # Ranks the tune named after the recording's first letter first.
        first = audio_path.name[0]
        rest = [t["tune_id"] for t in tunes if t["tune_id"] != first]
        return [(first, 1.0)] + [(tune_id, 0.0) for tune_id in rest]

    report = run_evaluation(
        method,
        [recording("a_take1", "a"), recording("b_take1", "c")],
        TUNES,
    )

    first, second = report["recordings"]
    assert first["rank"] == 1
    assert second["rank"] == 3
    assert second["predictions"][0] == {"tune_id": "b", "score": 1.0}
    assert report["summary"]["top1_accuracy"] == 0.5
    assert report["summary"]["candidates"] == 4


def test_run_evaluation_applies_families_and_dedupes_rankings():
    def method(audio_path, tunes):
        return [("b", 0.9), ("b", 0.8), ("a", 0.1)]

    report = run_evaluation(
        method,
        [recording("r", "a")],
        TUNES,
        families={"a": {"a", "b"}},
    )

    (result,) = report["recordings"]
    assert result["rank"] == 2
    assert result["family_rank"] == 1
    assert result["family"] == ["a", "b"]


def test_tunes_left_out_by_a_method_count_as_not_ranked():
    report = run_evaluation(lambda path, tunes: [("b", 1.0)], [recording("r", "a")], TUNES)

    assert report["recordings"][0]["rank"] is None
    assert report["summary"]["not_ranked"] == 1


def test_chance_method_is_reproducible_and_complete():
    method = chance_method(seed=3)

    first = method(Path("x.wav"), TUNES)
    again = method(Path("x.wav"), TUNES)

    assert first == again
    assert sorted(tune_id for tune_id, _ in first) == ["a", "b", "c", "d"]


def test_select_candidates_keeps_required_and_samples_reproducibly():
    all_ids = [f"t{i}" for i in range(50)]

    chosen = select_candidates(all_ids, {"t1", "t2"}, distractors=5, seed=0)

    assert {"t1", "t2"} <= set(chosen)
    assert len(chosen) == 7
    assert chosen == select_candidates(all_ids, {"t1", "t2"}, 5, seed=0)
    assert select_candidates(all_ids, {"t1"}, None, seed=0) == sorted(all_ids)


def test_select_candidates_rejects_unknown_labels():
    with pytest.raises(ValueError, match="not in database"):
        select_candidates(["a"], {"zzz"}, None, seed=0)


def test_load_method_from_file(tmp_path):
    module = tmp_path / "my_method.py"
    module.write_text(
        "def rank_tunes(audio_path, tunes):\n"
        "    return [(t['tune_id'], 1.0) for t in tunes]\n",
        encoding="utf-8",
    )

    name, method = load_method(f"{module}:rank_tunes")

    assert name == "my_method.rank_tunes"
    assert method(Path("x.wav"), TUNES)[0] == ("a", 1.0)


def test_load_method_from_importable_module():
    name, method = load_method("jazz_recogniser.evaluation.harness:chance_method")

    assert name == "harness.chance_method"
    assert callable(method)


def test_chance_method_gives_distinct_scores():
    scores = [score for _, score in chance_method()(Path("x.wav"), TUNES)]

    assert len(set(scores)) == len(scores)


def test_load_method_rejects_bad_spec():
    with pytest.raises(ValueError):
        load_method("not_a_method")


def test_load_raw_tunes_skips_import_report(tmp_path):
    (tmp_path / "x.json").write_text(json.dumps({"tune_id": "x"}), encoding="utf-8")
    (tmp_path / "import_report.json").write_text("{}", encoding="utf-8")

    assert list(load_raw_tunes(tmp_path)) == ["x"]


def test_load_raw_tunes_explains_missing_database(tmp_path):
    with pytest.raises(FileNotFoundError, match="rebuild_database"):
        load_raw_tunes(tmp_path / "missing")


def test_cli_keeps_all_labelled_tunes_as_candidates_when_filtering(tmp_path, monkeypatch):
    from jazz_recogniser.evaluation.harness import main

    monkeypatch.chdir(tmp_path)

    database = tmp_path / "db"
    database.mkdir()
    for tune_id in ("t1", "t2", "t3", "t4", "t5"):
        (database / f"{tune_id}.json").write_text(
            json.dumps({"tune_id": tune_id}), encoding="utf-8"
        )

    (tmp_path / "audio").mkdir()
    for name in ("r1", "r2"):
        (tmp_path / "audio" / f"{name}.wav").write_bytes(b"")

    labels = tmp_path / "labels.json"
    labels.write_text(
        json.dumps({
            "audio_directory": "audio",
            "recordings": [
                {"recording_id": "r1", "file": "r1.wav", "tune_id": "t1"},
                {"recording_id": "r2", "file": "r2.wav", "tune_id": "t2"},
            ],
        }),
        encoding="utf-8",
    )

    method = tmp_path / "fixed.py"
    method.write_text(
        "def rank_tunes(audio_path, tunes):\n"
        "    return sorted((t['tune_id'], 0.0) for t in tunes)\n",
        encoding="utf-8",
    )

    report = main([
        "--method", f"{method}:rank_tunes",
        "--labels", str(labels),
        "--database", str(database),
        "--recordings", "r2",
        "--distractors", "1",
        "--family-threshold", "0",
        "--output", str(tmp_path / "report.json"),
    ])

    assert report["summary"]["recordings"] == 1
    assert report["summary"]["candidates"] == 3  # t1, t2 + 1 distractor
    assert {"t1", "t2"} <= set(report["config"]["candidate_ids"])
    assert report["recordings"][0]["rank"] == 2
    assert (tmp_path / "report.json").exists()


def test_harmonic_family_groups_identical_changes_only():
    autumn = load_fixture("autumn_leaves")
    clone = copy.deepcopy(autumn)
    clone["tune_id"] = "autumn_clone"
    bossa = load_fixture("blue_bossa")

    features = [
        extract_tune_features(tune, fallback_id=tune["tune_id"])
        for tune in (autumn, clone, bossa)
    ]

    assert harmonic_family("autumn_leaves", features) == {
        "autumn_leaves",
        "autumn_clone",
    }
    assert harmonic_family("blue_bossa", features) == {"blue_bossa"}


def test_harmonic_family_rejects_unknown_tune():
    with pytest.raises(KeyError):
        harmonic_family("nope", [])
