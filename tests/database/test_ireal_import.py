
import json

from jazz_recogniser.database.ireal_import import (
    extract_prefix_markers,
    inspect_chord_symbol,
    normalise_ireal_chord_symbol,
    parse_chart_string,
    save_imported_tune,
    ImportedTune,
)


# ---------------------------------------------------------------------
# Chord notation tests
# ---------------------------------------------------------------------

def test_normalise_minor_chord():
    assert normalise_ireal_chord_symbol("F-") == "Fm"


def test_normalise_minor_seventh():
    assert normalise_ireal_chord_symbol("Bb-7") == "Bbm7"


def test_normalise_major_seventh():
    assert normalise_ireal_chord_symbol("Ab^7") == "Abmaj7"


def test_normalise_half_diminished():
    assert normalise_ireal_chord_symbol("Gh7") == "Gm7b5"


def test_normalise_altered_dominant():
    assert (
        normalise_ireal_chord_symbol("C7#9b5")
        == "C7#9b5"
    )


def test_supported_chord_is_identified():
    chord = inspect_chord_symbol("F-")

    assert chord.symbol == "F-"
    assert chord.normalised_symbol == "Fm"
    assert chord.parse_status == "supported"


def test_unsupported_chord_is_retained():
    chord = inspect_chord_symbol("C7alt")

    assert chord.symbol == "C7alt"
    assert chord.normalised_symbol is None
    assert chord.parse_status == "unsupported"


# ---------------------------------------------------------------------
# Structural marker tests
# ---------------------------------------------------------------------

def test_unresolved_marker_is_removed_from_chord_text():
    content, markers = extract_prefix_markers("UAb^7")

    assert content == "Ab^7"
    assert markers == ["U"]


def test_multiple_prefix_markers():
    content, markers = extract_prefix_markers("SQAb^7")

    assert content == "Ab^7"
    assert markers == ["S", "Q"]


# ---------------------------------------------------------------------
# Chart parsing tests
# ---------------------------------------------------------------------

def test_simple_chart_has_correct_number_of_bars():
    chart = "*AT44F- |D-7 G7|C^7"

    sections, time_signature, events = parse_chart_string(chart)

    assert time_signature == [4, 4]
    assert len(sections) == 1
    assert len(sections[0].bars) == 3


def test_section_labels_are_preserved():
    chart = "*AF- |Bb- |*BC7 |F7"

    sections, _, _ = parse_chart_string(chart)

    assert [section.label for section in sections] == ["A", "B"]
    assert len(sections[0].bars) == 2
    assert len(sections[1].bars) == 2


def test_multiple_chords_in_one_bar():
    chart = "*AT44D-7 G7|C^7"

    sections, _, _ = parse_chart_string(chart)

    first_bar = sections[0].bars[0]

    assert [
        chord.symbol for chord in first_bar.chords
    ] == ["D-7", "G7"]


def test_unresolved_u_marker_is_recorded():
    chart = "*AT44F- |UAb^7"

    sections, _, events = parse_chart_string(chart)

    assert any(
        event.get("symbol") == "U"
        for event in events
    )

    final_bar = sections[0].bars[-1]

    assert final_bar.chords[0].symbol == "Ab^7"


def test_single_bar_repeat_is_retained():
    chart = "*AT44F- |x"

    sections, _, _ = parse_chart_string(chart)

    repeat_bar = sections[0].bars[-1]

    assert repeat_bar.repeat_symbol == "single_bar_repeat"


def test_two_bar_repeat_is_retained():
    chart = "*AT44F- |r"

    sections, _, _ = parse_chart_string(chart)

    repeat_bar = sections[0].bars[-1]

    assert repeat_bar.repeat_symbol == "two_bar_repeat"


# ---------------------------------------------------------------------
# JSON export tests
# ---------------------------------------------------------------------

def test_json_export(tmp_path):
    tune = ImportedTune(
        tune_id="test_tune",
        title="Test Tune",
        composer="Test Composer",
        style="Swing",
        key="C",
        time_signature=[4, 4],
        sections=[],
        original_chart="F- |Bb-",
        source_record="original source",
        structural_events=[],
        expanded_measures=[],
        warnings=[],
    )

    output_path = save_imported_tune(tune, tmp_path)

    assert output_path.exists()

    with output_path.open(encoding="utf-8") as file:
        saved = json.load(file)

    assert saved["title"] == "Test Tune"
    assert saved["composer"] == "Test Composer"
    assert saved["original_chart"] == "F- |Bb-"
