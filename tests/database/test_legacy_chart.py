import json
from pathlib import Path

import pytest

from jazz_recogniser.database.legacy_chart import (
    convert_key,
    split_bar,
    to_legacy_chart,
)


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "imported_tunes"


def tune(measures, time_signature=(4, 4), key="C"):
    return {
        "tune_id": "test",
        "title": "Test",
        "key": key,
        "time_signature": list(time_signature),
        "expanded_measures": measures,
    }


def bar_chords(chart):
    return [
        [(c["beat"], c["duration"], c["symbol"]) for c in bar["chords"]]
        for bar in chart["sections"][0]["bars"]
    ]


@pytest.mark.parametrize(
    ("ireal_key", "expected"),
    [
        ("G-", "G minor"),
        ("Eb", "Eb major"),
        ("f#-", "F# minor"),
        ("", "C major"),
        (None, "C major"),
        ("?", "C major"),
    ],
)
def test_convert_key(ireal_key, expected):
    assert convert_key(ireal_key) == expected


@pytest.mark.parametrize(
    ("beats", "count", "expected"),
    [
        (4, 1, [4]),
        (4, 2, [2, 2]),
        (4, 3, [2, 1, 1]),
        (4, 4, [1, 1, 1, 1]),
        (4, 5, [2 / 2, 2 / 2, 2 / 2, 1 / 2, 1 / 2]),
        (3, 2, [2, 1]),
    ],
)
def test_split_bar(beats, count, expected):
    durations = split_bar(beats, count)

    assert durations == pytest.approx(expected)
    assert sum(durations) == beats


def test_split_bar_rejects_impossible_counts():
    with pytest.raises(ValueError):
        split_bar(4, 0)
    with pytest.raises(ValueError):
        split_bar(2, 5)


def test_chords_are_normalised_and_placed_on_beats():
    chart = to_legacy_chart(tune([["C-7", "F7"], ["Bb^7"]]))

    assert bar_chords(chart) == [
        [(1.0, 2.0, "Cm7"), (3.0, 2.0, "F7")],
        [(1.0, 4.0, "Bbmaj7")],
    ]


def test_empty_and_unparseable_bars_continue_previous_chord():
    chart = to_legacy_chart(tune([["G7"], [], ["C*-^*"], ["C^7"]]))

    assert [bar[0][2] for bar in bar_chords(chart)] == ["G7", "G7", "G7", "Cmaj7"]


def test_leading_empty_bars_are_dropped_and_bars_renumbered():
    chart = to_legacy_chart(tune([[], ["D-7"]]))

    bars = chart["sections"][0]["bars"]
    assert [bar["bar_number"] for bar in bars] == [1]
    assert bars[0]["chords"][0]["symbol"] == "Dm7"


def test_tune_without_chords_is_rejected():
    with pytest.raises(ValueError, match="no usable chords"):
        to_legacy_chart(tune([[], ["???"]]))


def test_metadata():
    chart = to_legacy_chart(tune([["C"]], time_signature=(3, 4), key="A-"))

    assert chart["chart_id"] == "test"
    assert chart["key"] == "A minor"
    assert chart["time_signature"] == [3, 4]


def test_fixture_tune_converts_bar_for_bar():
    with (FIXTURES / "autumn_leaves.json").open(encoding="utf-8") as file:
        autumn = json.load(file)

    chart = to_legacy_chart(autumn)
    bars = bar_chords(chart)

    assert len(bars) == len(autumn["expanded_measures"]) == 32
    assert chart["key"] == "G minor"
    assert bars[0] == [(1.0, 4.0, "Cm7")]
    assert bars[26] == [(1.0, 2.0, "Gm7"), (3.0, 2.0, "Gb7")]
