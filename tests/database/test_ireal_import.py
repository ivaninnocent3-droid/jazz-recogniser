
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
from jazz_recogniser.harmony.chord import parse_chord_symbol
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

def test_expanded_first_and_second_endings():

    chart = "{C^7 | D-7 | N1 G7} | N2 C7"

    measures = Tune._get_measures(chart)

    tune = SimpleNamespace(
        measures_as_strings=measures
    )

    expanded = extract_expanded_measures(tune)

    assert expanded == [
        ["C^7"],
        ["D-7"],
        ["G7"],
        ["C^7"],
        ["D-7"],
        ["C7"],
    ]

def test_expanded_first_second_and_third_endings():

    chart = "{C^7 | D-7 | N1 G7} | N2 C7 | N3 F7"

    measures = Tune._get_measures(chart)

    tune = SimpleNamespace(measures_as_strings=measures)

    expanded = extract_expanded_measures(tune)

    assert expanded == [
        ["C^7"], ["D-7"], ["G7"],
        ["C^7"], ["D-7"], ["C7"],
        ["C^7"], ["D-7"], ["F7"],
    ]


def test_n0_no_text_ending_is_preserved_in_expansion():

    chart = "{C^7 | D-7 | N0 G7} | N1 C7"

    measures = Tune._get_measures(chart)

    tune = SimpleNamespace(measures_as_strings=measures)

    expanded = extract_expanded_measures(tune)

    assert expanded == [
        ["C^7"], ["D-7"], ["G7"],
        ["C^7"], ["D-7"], ["C7"],
    ]


import pytest


@pytest.mark.parametrize(
    "original, expected",
    [
        ("D9sus", "D7sus49"),
        ("E13sus", "E7sus413"),
        ("G7b9sus", "G7sus4b9"),
        ("Bb7b13sus", "Bb7sus4b13"),
        ("C-b6", "Cmb6"),
        ("Db-b6", "Dbmb6"),
        ("G-b6", "Gmb6"),
    ],
)
def test_normalise_previously_unsupported_chords(original, expected):

    assert normalise_ireal_chord_symbol(original) == expected

    inspected = inspect_chord_symbol(original)

    assert inspected.parse_status == "supported"


def test_word_for_is_not_recognised_as_a_chord():

    symbols, _ = extract_chord_symbols("for C7")

    assert symbols == ["C7"]


def test_u_marker_is_recorded_as_chart_end():

    chart = "*AT44F- |UAb^7"

    sections, _, events = parse_chart_string(chart)

    u_events = [
        event
        for event in events
        if event.get("symbol") == "U"
    ]

    assert len(u_events) == 1
    assert u_events[0]["type"] == "chart_end"

    assert sections[0].bars[-1].chords[0].symbol == "Ab^7"


# ---------------------------------------------------------------------
# Additional iReal notation regression tests
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "symbol, expected",
    [
        ("Gsus", "Gsus4"),
        ("Csus", "Csus4"),
        ("Bbsus", "Bbsus4"),
        ("Dsus", "Dsus4"),
        ("Asus", "Asus4"),
        ("Bbsus/F", "Bbsus4/F"),
        ("F#7susadd3", "F#7sus4add3"),
        ("B7susadd3", "B7sus4add3"),
        ("F-^9", "Fmmaj9"),
    ],
)
def test_normalise_new_ireal_chord_symbols(symbol, expected):

    assert normalise_ireal_chord_symbol(symbol) == expected

    inspected = inspect_chord_symbol(symbol)

    assert inspected.parse_status == "supported"


def test_bare_sus_has_suspended_fourth_pitch_classes():

    chord = parse_chord_symbol(
        normalise_ireal_chord_symbol("Gsus")
    )

    from jazz_recogniser.harmony.chord import chord_to_pitch_classes

    assert chord.quality == "sus4"
    assert chord_to_pitch_classes(chord) == (7, 0, 2)


def test_sus_add3_preserves_both_third_and_fourth():

    chord = parse_chord_symbol(
        normalise_ireal_chord_symbol("B7susadd3")
    )

    from jazz_recogniser.harmony.chord import chord_to_pitch_classes

    assert chord.quality == "dominant7sus4add3"

    assert chord_to_pitch_classes(chord) == (
        11, 3, 4, 6, 9
    )


def test_lowercase_f_is_recognised_as_prefix_marker():

    content, markers = extract_prefix_markers("fUG^7")

    assert content == "G^7"
    assert markers == ["f", "U"]


def test_lowercase_f_is_not_parsed_as_an_f_chord():

    symbols, annotations = extract_chord_symbols("f")

    assert symbols == []
    assert annotations == ["dynamic marking: forte"]


def test_uppercase_f_remains_a_valid_chord():

    inspected = inspect_chord_symbol("F")

    assert inspected.parse_status == "supported"
    assert inspected.normalised_symbol == "F"


def test_f_prefix_does_not_discard_following_chord():

    sections, _, events = parse_chart_string(
        "*AT44fAb7b5|D-7 f"
    )

    assert sections[0].bars[0].chords[0].symbol == "Ab7b5"

    assert [
        chord.symbol for chord in sections[0].bars[1].chords
    ] == ["D-7"]

    assert any(
        event["type"] == "dynamic_marking"
        for event in events
    )


@pytest.mark.parametrize(
    "prefix, chord",
    [
        ("s", "G7"),
        ("l", "D9"),
        ("p", "C7"),
        ("pp", "G#o7"),
        ("ps", "C7"),
    ],
)
def test_lowercase_prefix_markers_preserve_following_chord(
    prefix, chord
):
    content, markers = extract_prefix_markers(prefix + chord)

    assert content == chord
    assert markers == list(prefix)

    sections, _, _ = parse_chart_string(
        f"*AT44{prefix}{chord}"
    )

    assert len(sections[0].bars[0].chords) == 1
    assert sections[0].bars[0].chords[0].symbol == chord


def test_expanded_measure_preserves_altered_dominant_chords():
    tune = SimpleNamespace(
        chord_string="D7alt|G7alt|C7"
    )

    expanded = extract_expanded_measures(tune)

    assert expanded == [
        ["D7alt"],
        ["G7alt"],
        ["C7"],
    ]


def test_expanded_measure_preserves_altered_chords_with_repeats():
    tune = SimpleNamespace(
        chord_string="D7alt|G7alt|x"
    )

    expanded = extract_expanded_measures(tune)

    assert expanded == [
        ["D7alt"],
        ["G7alt"],
        ["G7alt"],
    ]
