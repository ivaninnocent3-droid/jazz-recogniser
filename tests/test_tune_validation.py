
import json
from pathlib import Path

from jazz_recogniser.database.validation import validate_tune


def test_autumn_leaves_is_valid():
    tune_path = (
        Path(__file__).parent.parent
        / "data"
        / "tunes"
        / "autumn_leaves.json"
    )

    with tune_path.open(encoding="utf-8") as file:
        tune = json.load(file)

    errors = validate_tune(tune)

    assert errors == [], "\n".join(errors)


def test_rejects_chord_extending_beyond_bar():
    tune = {
        "tune_id": "test",
        "title": "Test",
        "composer": "Unknown",
        "charts": [{
            "chart_id": "test_chart",
            "key": "C major",
            "time_signature": [4, 4],
            "sections": [{
                "section_id": "A",
                "bars": [{
                    "bar_number": 1,
                    "chords": [
                        {"beat": 1, "duration": 5, "symbol": "Cmaj7"}
                    ]
                }]
            }]
        }]
    }

    errors = validate_tune(tune)

    assert any("extends beyond the bar" in error for error in errors)


def test_rejects_overlapping_chords():
    tune = {
        "tune_id": "test",
        "title": "Test",
        "composer": "Unknown",
        "charts": [{
            "chart_id": "test_chart",
            "key": "C major",
            "time_signature": [4, 4],
            "sections": [{
                "section_id": "A",
                "bars": [{
                    "bar_number": 1,
                    "chords": [
                        {"beat": 1, "duration": 3, "symbol": "Cmaj7"},
                        {"beat": 3, "duration": 2, "symbol": "Dm7"}
                    ]
                }]
            }]
        }]
    }

    errors = validate_tune(tune)

    assert any("overlapping chord events" in error for error in errors)
