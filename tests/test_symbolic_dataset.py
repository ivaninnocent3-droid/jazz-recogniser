
import json

from jazz_recogniser.audio.symbolic_dataset import (
    build_tune_examples,
    generate_symbolic_dataset,
)


def make_tune():
    return {
        "tune_id": "test_tune",
        "title": "Test Tune",
        "composer": "Test Composer",
        "style": "Medium Swing",
        "key": "C",
        "time_signature": [4, 4],
        "sections": [
            {
                "section_id": "A-1",
                "label": "A",
                "bars": [
                    {
                        "bar_number": 1,
                        "chords": [
                            {
                                "symbol": "Cmaj7",
                                "normalised_symbol": "Cmaj7",
                                "parse_status": "supported",
                            }
                        ],
                        "repeat_symbol": None,
                    },
                    {
                        "bar_number": 2,
                        "chords": [
                            {
                                "symbol": "Dm7",
                                "normalised_symbol": "Dm7",
                                "parse_status": "supported",
                            }
                        ],
                        "repeat_symbol": None,
                    },
                    {
                        "bar_number": 3,
                        "chords": [
                            {
                                "symbol": "G7",
                                "normalised_symbol": "G7",
                                "parse_status": "supported",
                            }
                        ],
                        "repeat_symbol": None,
                    },
                    {
                        "bar_number": 4,
                        "chords": [
                            {
                                "symbol": "Cmaj7",
                                "normalised_symbol": "Cmaj7",
                                "parse_status": "supported",
                            }
                        ],
                        "repeat_symbol": None,
                    },
                ],
            }
        ],
    }


def test_builds_twelve_transpositions():
    examples = build_tune_examples(make_tune())

    assert len(examples) == 12

    assert [
        example["transposition_semitones"]
        for example in examples
    ] == list(range(12))


def test_transposition_preserves_relative_chord_roots():
    examples = build_tune_examples(make_tune())

    original = examples[0]
    transposed = examples[7]

    original_roots = [
        chord["root_interval"]
        for bar in original["bars"]
        for chord in bar["chords"]
    ]

    transposed_roots = [
        chord["root_interval"]
        for bar in transposed["bars"]
        for chord in bar["chords"]
    ]

    assert original_roots == [0, 2, 7, 0]
    assert transposed_roots == original_roots


def test_transposition_changes_absolute_pitch_classes():
    examples = build_tune_examples(make_tune())

    original = examples[0]["bars"][0]["chords"][0]
    transposed = examples[5]["bars"][0]["chords"][0]

    assert original["root_pitch_class"] == 0
    assert transposed["root_pitch_class"] == 5

    assert original["root_interval"] == transposed["root_interval"]


def test_transposition_preserves_relative_pitch_classes():
    examples = build_tune_examples(make_tune())

    original = examples[0]
    transposed = examples[9]

    for original_bar, transposed_bar in zip(
        original["bars"],
        transposed["bars"],
    ):
        for original_chord, transposed_chord in zip(
            original_bar["chords"],
            transposed_bar["chords"],
        ):
            assert (
                original_chord["relative_pitch_classes"]
                == transposed_chord["relative_pitch_classes"]
            )


def test_transposition_preserves_chord_qualities():
    examples = build_tune_examples(make_tune())

    for example in examples:
        qualities = [
            chord["quality"]
            for bar in example["bars"]
            for chord in bar["chords"]
        ]

        assert qualities == [
            "major7",
            "minor7",
            "dominant7",
            "major7",
        ]


def test_transposition_preserves_bar_and_section_structure():
    examples = build_tune_examples(make_tune())

    original = examples[0]
    transposed = examples[4]

    assert original["sections"] == transposed["sections"]

    for original_bar, transposed_bar in zip(
        original["bars"],
        transposed["bars"],
    ):
        assert original_bar["bar_number"] == transposed_bar["bar_number"]
        assert original_bar["section_id"] == transposed_bar["section_id"]
        assert original_bar["section_label"] == transposed_bar["section_label"]
        assert original_bar["section_position"] == transposed_bar["section_position"]


def test_no_invented_beat_timing():
    examples = build_tune_examples(make_tune())

    for example in examples:
        for bar in example["bars"]:
            for chord in bar["chords"]:
                assert "beat" not in chord
                assert "duration" not in chord

        assert (
            example["annotation_quality"]["timing_precision"]
            == "bar_order_only"
        )


def test_unsupported_chords_are_preserved():
    tune = make_tune()

    tune["sections"][0]["bars"][1]["chords"] = [
        {
            "symbol": "Cunknown",
            "normalised_symbol": None,
            "parse_status": "unsupported",
        }
    ]

    examples = build_tune_examples(tune)

    chord = examples[0]["bars"][1]["chords"][0]

    assert chord["symbol"] == "Cunknown"
    assert chord["parse_status"] == "unsupported"

    assert (
        examples[0]["annotation_quality"]["unsupported_chords"]
        == 1
    )


def test_expanded_measures_resolve_single_bar_repeats():
    tune = make_tune()

    tune["sections"][0]["bars"][1]["chords"] = []
    tune["sections"][0]["bars"][1]["repeat_symbol"] = "single_bar_repeat"

    tune["expanded_measures"] = [
        ["Cmaj7"],
        ["Cmaj7"],
        ["G7"],
        ["Cmaj7"],
    ]

    examples = build_tune_examples(tune)

    first = examples[0]["bars"][0]["chords"][0]
    repeated = examples[0]["bars"][1]["chords"][0]

    assert first["root_interval"] == repeated["root_interval"]
    assert first["quality"] == repeated["quality"]


def test_tonal_labels_are_transposition_independent():
    examples = build_tune_examples(make_tune())

    reference_events = examples[0]["tonal_analysis"]["events"]

    for example in examples[1:]:
        assert (
            example["tonal_analysis"]["events"]
            == reference_events
        )


def test_missing_key_uses_first_supported_chord_as_reference():
    tune = make_tune()
    tune["key"] = None

    examples = build_tune_examples(tune)

    assert (
        examples[0]["reference"]["type"]
        in {"first_supported_chord", "inferred"}
    )


def test_generates_jsonl_dataset(tmp_path):
    input_directory = tmp_path / "input"
    input_directory.mkdir()

    tune_path = input_directory / "test_tune.json"

    tune_path.write_text(
        json.dumps(make_tune()),
        encoding="utf-8",
    )

    output_path = tmp_path / "output" / "symbolic_dataset.jsonl"

    summary = generate_symbolic_dataset(
        input_directory=input_directory,
        output_path=output_path,
    )

    assert summary["source_files"] == 1
    assert summary["processed_tunes"] == 1
    assert summary["failed_tunes"] == 0
    assert summary["generated_examples"] == 12

    lines = output_path.read_text(
        encoding="utf-8"
    ).splitlines()

    assert len(lines) == 12

    examples = [
        json.loads(line)
        for line in lines
    ]

    assert len(examples) == 12
    assert examples[0]["tune_id"] == "test_tune"

    report_path = output_path.with_name(
        "symbolic_dataset_report.json"
    )

    assert report_path.exists()


def test_import_report_is_not_counted_as_a_tune(tmp_path):
    input_directory = tmp_path / "input"
    input_directory.mkdir()

    tune_path = input_directory / "test_tune.json"

    tune_path.write_text(
        json.dumps(make_tune()),
        encoding="utf-8",
    )

    import_report_path = input_directory / "import_report.json"

    import_report_path.write_text(
        json.dumps({
            "total_files": 1460,
            "successful_imports": 1460,
        }),
        encoding="utf-8",
    )

    output_path = (
        tmp_path / "output" / "symbolic_dataset.jsonl"
    )

    summary = generate_symbolic_dataset(
        input_directory=input_directory,
        output_path=output_path,
    )

    assert summary["source_files"] == 1
    assert summary["processed_tunes"] == 1
    assert summary["failed_tunes"] == 0
    assert summary["generated_examples"] == 12


def test_chord_statistics_are_counted_once_per_original_chart(
    tmp_path,
):
    input_directory = tmp_path / "input"
    input_directory.mkdir()

    tune = make_tune()

    tune["sections"][0]["bars"][1]["chords"] = [
        {
            "symbol": "Cunknown",
            "normalised_symbol": None,
            "parse_status": "unsupported",
        }
    ]

    tune_path = input_directory / "test_tune.json"

    tune_path.write_text(
        json.dumps(tune),
        encoding="utf-8",
    )

    output_path = (
        tmp_path / "output" / "symbolic_dataset.jsonl"
    )

    summary = generate_symbolic_dataset(
        input_directory=input_directory,
        output_path=output_path,
    )

    # Original chart: three supported chords and one unsupported.
    assert summary["supported_chords"] == 3
    assert summary["unsupported_chords"] == 1

    # Across twelve transpositions.
    assert summary["transposed_supported_chord_instances"] == 36
    assert summary["transposed_unsupported_chord_instances"] == 12

    assert summary["unsupported_chords_by_symbol"] == [
        {
            "symbol": "Cunknown",
            "count": 1,
        }
    ]

    assert summary["unsupported_chords_by_reason"] == [
        {
            "reason": "Unsupported by database importer",
            "count": 1,
        }
    ]

    # Check that the report file contains the same information.
    report_path = output_path.with_name(
        "symbolic_dataset_report.json"
    )

    report = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    assert report["unsupported_chords"] == 1
    assert report["transposed_unsupported_chord_instances"] == 12