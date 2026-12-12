
import json

from jazz_recogniser.database.ireal_import import (
    extract_prefix_markers,
    inspect_chord_symbol,
    extract_chord_symbols,
    extract_expanded_measures,
    normalise_ireal_chord_symbol,
    parse_chart_string,
    save_imported_tune,
    ImportedTune,
)
from types import SimpleNamespace
from pyRealParser import Tune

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


def test_altered_dominant_is_supported_and_marked():

    chord = inspect_chord_symbol("C7alt")

    assert chord.symbol == "C7alt"
    assert chord.normalised_symbol == "C7alt"
    assert chord.parse_status == "supported"


def test_supported_chord_is_identified():
    chord = inspect_chord_symbol("F-")

    assert chord.symbol == "F-"
    assert chord.normalised_symbol == "Fm"
    assert chord.parse_status == "supported"


def test_altered_chord_is_supported():
    chord = inspect_chord_symbol("C7alt")

    assert chord.symbol == "C7alt"
    assert chord.normalised_symbol == "C7alt"
    assert chord.parse_status == "supported"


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


def test_expanded_two_bar_repeat_repeats_previous_two_measures():

    measures = [
        "C^7",
        "D-7",
        "r",
        "G7",
    ]

    expanded_by_parser = Tune._fill_single_double_repeats(
        measures.copy()
    )

    tune = SimpleNamespace(
        measures_as_strings=expanded_by_parser
    )

    expanded = extract_expanded_measures(tune)

    assert expanded == [
        ["C^7"],
        ["D-7"],
        ["C^7"],
        ["D-7"],
    ]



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

def test_normalise_minor_major_seventh():
    assert normalise_ireal_chord_symbol("Db-^7") == "Dbmmaj7"


def test_normalise_diminished_seventh():
    assert normalise_ireal_chord_symbol("Bo7") == "Bdim7"


def test_normalise_minor_eleventh():
    assert normalise_ireal_chord_symbol("D-11") == "Dm11"


def test_normalise_slash_chord():
    assert normalise_ireal_chord_symbol("B-7/A") == "Bm7/A"


def test_chart_tokeniser_ignores_annotations():

    symbols, annotations = extract_chord_symbols(
        "G7 <Miles, Davis version> D.C. al Fine> C. al"
    )

    assert symbols == ["G7"]
    assert annotations == ["Miles, Davis version"]


def test_parenthesised_alternative_is_not_primary_chord():

    symbols, _ = extract_chord_symbols("G7(, Db7)")

    assert symbols == ["G7"]


def test_repeated_section_labels_are_preserved():

    chart = "*A[T44G-7|x]*A[G-7|x]*B[A-|x]*A[G-7|x]"

    sections, time_signature, _ = parse_chart_string(chart)

    assert time_signature == [4, 4]

    assert [section.label for section in sections] == [
        "A", "A", "B", "A"
    ]

    assert [section.section_id for section in sections] == [
        "A-1", "A-2", "B-1", "A-3"
    ]


def test_slash_chord_is_extracted_as_one_symbol():

    sections, _, _ = parse_chart_string("*AT44B-7/A|C^7")

    assert sections[0].bars[0].chords[0].symbol == "B-7/A"

# ---------------------------------------------------------------------
# Expanded measure chord separation tests
# ---------------------------------------------------------------------

def test_expanded_measure_splits_concatenated_chords():

    tune = SimpleNamespace(
        measures_as_strings=[
            "D-7G7",
        ]
    )

    expanded = extract_expanded_measures(tune)

    assert expanded == [
        ["D-7", "G7"]
    ]


def test_expanded_measure_splits_sharp_root_chords():

    tune = SimpleNamespace(
        measures_as_strings=[
            "C#-7F#7",
        ]
    )

    expanded = extract_expanded_measures(tune)

    assert expanded == [
        ["C#-7", "F#7"]
    ]


def test_expanded_measure_splits_half_diminished_and_dominant():

    tune = SimpleNamespace(
        measures_as_strings=[
            "Gh7C7b9",
        ]
    )

    expanded = extract_expanded_measures(tune)

    assert expanded == [
        ["Gh7", "C7b9"]
    ]


def test_expanded_measure_preserves_slash_chord():

    tune = SimpleNamespace(
        measures_as_strings=[
            "B-7/A",
        ]
    )

    expanded = extract_expanded_measures(tune)

    assert expanded == [
        ["B-7/A"]
    ]


def test_expanded_measure_preserves_already_separated_chords():

    tune = SimpleNamespace(
        measures_as_strings=[
            "D-7 G7",
            "C^7",
        ]
    )

    expanded = extract_expanded_measures(tune)

    assert expanded == [
        ["D-7", "G7"],
        ["C^7"],
    ]


def test_expanded_measure_retains_unsupported_symbol():

    tune = SimpleNamespace(
        measures_as_strings=[
            "C7xyz",
        ]
    )

    expanded = extract_expanded_measures(tune)

    assert expanded == [
        ["C7xyz"]
    ]