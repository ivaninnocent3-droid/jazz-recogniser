
import json
from pathlib import Path

from jazz_recogniser.harmony.chart_analysis import analyse_chart_harmony


def load_autumn_leaves():
    path = Path(__file__).parent.parent / "data" / "tunes" / "autumn_leaves.json"

    with path.open(encoding="utf-8") as file:
        tune = json.load(file)

    return tune["charts"][0]


def test_chart_analysis_preserves_chart_structure():
    chart = load_autumn_leaves()
    analysis = analyse_chart_harmony(chart)

    assert analysis["chart_id"] == chart["chart_id"]
    assert len(analysis["sections"]) == len(chart["sections"])

    for original, analysed in zip(chart["sections"], analysis["sections"]):
        assert original["section_id"] == analysed["section_id"]
        assert len(original["bars"]) == len(analysed["bars"])


def test_chart_analysis_parses_first_chord():
    chart = load_autumn_leaves()
    analysis = analyse_chart_harmony(chart)

    first_chord = analysis["sections"][0]["bars"][0]["chords"][0]

    assert first_chord["symbol"] == "Cm7"
    assert first_chord["root"] == "C"
    assert first_chord["quality"] == "minor7"
    assert first_chord["pitch_classes"] == (0, 3, 7, 10)


def test_chart_analysis_handles_altered_chord():
    chart = load_autumn_leaves()
    analysis = analyse_chart_harmony(chart)

    # D7b13 is in bar 6.
    chord = analysis["sections"][0]["bars"][5]["chords"][0]

    assert chord["symbol"] == "D7b13"
    assert chord["alterations"] == ("b13",)
    assert chord["pitch_classes"] == (2, 6, 9, 0, 10)


def test_chart_analysis_handles_multiple_chords_in_bar():
    chart = load_autumn_leaves()
    analysis = analyse_chart_harmony(chart)

    # Bar 27 contains Gm7 followed by Gb7.
    bar = analysis["sections"][3]["bars"][2]

    assert len(bar["chords"]) == 2
    assert bar["chords"][0]["symbol"] == "Gm7"
    assert bar["chords"][1]["symbol"] == "Gb7"


def test_chart_analysis_does_not_modify_original_chart():
    chart = load_autumn_leaves()

    original_copy = json.loads(json.dumps(chart))

    analyse_chart_harmony(chart)

    assert chart == original_copy
