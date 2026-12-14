
import json

import pytest


from jazz_recogniser.matching.tune_similarity import (
    _tonal_persistence_similarity,
    extract_tune_features,
    compare_tune_features,
    analyse_tune_database,
    _bar_similarity,
    _bar_progression_alignment,
    _cached_progression_alignment,
    _tonal_journey_similarity,
    _combined_tonal_journey_similarity,
    _tonal_persistence_coverage,
)



def make_tune(
    tune_id,
    title,
    chords,
    time_signature=(4, 4),
    style="Medium Swing",
    bpm=None,
):
    bars = []

    for index, symbol in enumerate(chords, start=1):
        bars.append({
            "bar_number": index,
            "chords": [{
                "symbol": symbol,
                "normalised_symbol": symbol,
                "parse_status": "supported",
            }],
            "repeat_symbol": None,
        })

    tune = {
        "tune_id": tune_id,
        "title": title,
        "composer": "Test Composer",
        "style": style,
        "key": "C",
        "time_signature": list(time_signature),
        "sections": [{
            "section_id": "A-1",
            "label": "A",
            "bars": bars,
        }],
    }

    if bpm is not None:
        tune["tempo_bpm"] = bpm

    return tune


def test_transposed_progressions_are_highly_similar():
    tune_a = make_tune(
        "tune_a",
        "Tune A",
        ["Cm7", "F7", "Bbmaj7", "Ebmaj7"],
    )

    tune_b = make_tune(
        "tune_b",
        "Tune B",
        ["Dm7", "G7", "Cmaj7", "Fmaj7"],
    )

    a = extract_tune_features(tune_a)
    b = extract_tune_features(tune_b)

    result = compare_tune_features(a, b)
    print("A tonal journey:", a["tonal_journey"])
    print("B tonal journey:", b["tonal_journey"])
    print("Similarity:", result)

    assert result["components"]["harmony"] == pytest.approx(1.0)
    assert result["overall"] == pytest.approx(1.0)


def test_different_time_signatures_reduce_similarity():
    tune_a = make_tune(
        "tune_a",
        "Tune A",
        ["Cm7", "F7", "Bbmaj7", "Ebmaj7"],
        time_signature=(4, 4),
    )

    tune_b = make_tune(
        "tune_b",
        "Tune B",
        ["Cm7", "F7", "Bbmaj7", "Ebmaj7"],
        time_signature=(3, 4),
    )

    result = compare_tune_features(
        extract_tune_features(tune_a),
        extract_tune_features(tune_b),
    )

    assert result["components"]["time_signature"] == 0.0
    assert result["overall"] < 1.0


def test_same_bpm_produces_perfect_tempo_similarity():
    tune_a = make_tune(
        "a", "A",
        ["Cm7", "F7"],
        bpm=120,
    )

    tune_b = make_tune(
        "b", "B",
        ["Dm7", "G7"],
        bpm=120,
    )

    result = compare_tune_features(
        extract_tune_features(tune_a),
        extract_tune_features(tune_b),
    )

    assert result["components"]["tempo"] == pytest.approx(1.0)
    assert result["tempo_basis"] == "numerical_bpm"


def test_similar_bpm_scores_higher_than_very_different_bpm():
    reference = extract_tune_features(
        make_tune("a", "A", ["Cm7", "F7"], bpm=120)
    )

    similar = extract_tune_features(
        make_tune("b", "B", ["Cm7", "F7"], bpm=125)
    )

    different = extract_tune_features(
        make_tune("c", "C", ["Cm7", "F7"], bpm=220)
    )

    similar_result = compare_tune_features(reference, similar)
    different_result = compare_tune_features(reference, different)

    assert (
        similar_result["components"]["tempo"]
        > different_result["components"]["tempo"]
    )


def test_style_descriptor_is_used_when_bpm_is_missing():
    tune_a = extract_tune_features(
        make_tune(
            "a", "A",
            ["Cm7", "F7"],
            style="Medium Up Swing",
        )
    )

    tune_b = extract_tune_features(
        make_tune(
            "b", "B",
            ["Dm7", "G7"],
            style="Medium Up Swing",
        )
    )

    result = compare_tune_features(tune_a, tune_b)

    assert result["components"]["tempo"] == 1.0
    assert result["tempo_basis"] == "style_descriptor"


def test_unknown_tempo_is_not_treated_as_a_mismatch():
    tune_a = extract_tune_features(
        make_tune(
            "a", "A",
            ["Cm7", "F7"],
            style="Latin",
        )
    )

    tune_b = extract_tune_features(
        make_tune(
            "b", "B",
            ["Dm7", "G7"],
            style="Bossa Nova",
        )
    )

    result = compare_tune_features(tune_a, tune_b)

    assert result["components"]["tempo"] is None
    assert result["tempo_basis"] is None


def test_feature_extraction_counts_bars_and_chords():
    tune = make_tune(
        "test",
        "Test Tune",
        ["Cm7", "F7", "Bbmaj7"],
    )

    features = extract_tune_features(tune)

    assert features["bar_count"] == 3
    assert len(features["progression"]) == 3
    assert features["sections"] == ("A",)


def test_database_analysis_writes_report(tmp_path):
    database = tmp_path / "database"
    database.mkdir()

    tunes = [
        make_tune(
            "tune_a",
            "Tune A",
            ["Cm7", "F7", "Bbmaj7", "Ebmaj7"],
        ),
        make_tune(
            "tune_b",
            "Tune B",
            ["Dm7", "G7", "Cmaj7", "Fmaj7"],
        ),
        make_tune(
            "tune_c",
            "Tune C",
            ["Cmaj7", "A7", "Dm7", "G7"],
            time_signature=(3, 4),
            style="Ballad",
        ),
    ]

    for tune in tunes:
        path = database / f"{tune['tune_id']}.json"
        path.write_text(
            json.dumps(tune),
            encoding="utf-8",
        )

    output = tmp_path / "report.json"

    report = analyse_tune_database(
        database,
        output_path=output,
        candidate_pool=2,
        threshold=0.5,
    )

    assert output.exists()
    assert report["summary"]["tunes_analysed"] == 3
    assert report["summary"]["candidate_pairs_scored"] == 3
    assert len(report["tunes"]) == 3
    assert "components" in report["pairs"][0]["similarity"]


def test_repeat_bar_is_expanded():
    tune = make_tune(
        "repeat",
        "Repeat Tune",
        ["Cm7", "F7"],
    )

    tune["sections"][0]["bars"].append({
        "bar_number": 3,
        "chords": [],
        "repeat_symbol": "single_bar_repeat",
    })

    features = extract_tune_features(tune)

    assert len(features["progression"]) == 3
    assert features["progression"][-1]["symbol"] == "F7"

    assert features["bar_progression"][-1]["bar_number"] == 3

    assert [
        chord["symbol"]
        for chord in features["bar_progression"][-1]["chords"]
    ] == ["F7"]


def test_bar_progression_preserves_empty_bars_and_chord_grouping():
    tune = make_tune(
        "bar_test",
        "Bar Test",
        ["Cm7", "F7", "Bbmaj7"],
    )

    bars = tune["sections"][0]["bars"]

    # Put two chords in the first bar.
    bars[0]["chords"].append({
        "symbol": "F7",
        "normalised_symbol": "F7",
        "parse_status": "supported",
    })

    # Make the second bar empty.
    bars[1]["chords"] = []

    features = extract_tune_features(tune)

    assert len(features["bar_progression"]) == 3

    assert [
        chord["symbol"]
        for chord in features["bar_progression"][0]["chords"]
    ] == ["Cm7", "F7"]

    assert features["bar_progression"][1]["chords"] == []

    assert [
        chord["symbol"]
        for chord in features["bar_progression"][2]["chords"]
    ] == ["Bbmaj7"]



def test_tune_without_chords_has_no_similarity_score():
    chordless = extract_tune_features(
        make_tune("training", "Training", [])
    )
    chorded = extract_tune_features(
        make_tune("tune_a", "Tune A", ["Cm7", "F7", "Bbmaj7"])
    )

    result = compare_tune_features(chordless, chorded)

    assert result["overall"] is None
    assert result["components"]["harmony"] is None
    assert result["components"]["chord_vocabulary"] is None


def test_database_analysis_excludes_chordless_tunes(tmp_path):
    database = tmp_path / "database"
    database.mkdir()

    tunes = [
        make_tune("tune_a", "Tune A", ["Cm7", "F7", "Bbmaj7"]),
        make_tune("tune_b", "Tune B", ["Dm7", "G7", "Cmaj7"]),
        make_tune("training", "Training", []),
    ]

    for tune in tunes:
        path = database / f"{tune['tune_id']}.json"
        path.write_text(json.dumps(tune), encoding="utf-8")

    report = analyse_tune_database(
        database,
        candidate_pool=2,
        threshold=0.5,
    )

    assert report["summary"]["candidate_pairs_scored"] == 1

    training = next(
        tune for tune in report["tunes"]
        if tune["tune_id"] == "training"
    )

    assert training["chord_count"] == 0
    assert training["nearest_neighbours"] == []


def test_bar_similarity_is_transposition_independent():
    tune_a = make_tune("bar_a", "Bar A", ["Cm7"])
    tune_b = make_tune("bar_b", "Bar B", ["Dm7"])

    tune_a["sections"][0]["bars"][0]["chords"].append({
        "symbol": "F7",
        "normalised_symbol": "F7",
        "parse_status": "supported",
    })

    tune_b["sections"][0]["bars"][0]["chords"].append({
        "symbol": "G7",
        "normalised_symbol": "G7",
        "parse_status": "supported",
    })

    features_a = extract_tune_features(tune_a)
    features_b = extract_tune_features(tune_b)

    assert _bar_similarity(
        features_a["bar_progression"][0],
        features_b["bar_progression"][0],
    ) == pytest.approx(1.0)


def test_empty_bars_are_compared_correctly():
    tune = make_tune(
        "empty_bar",
        "Empty Bar",
        ["Cm7", "F7"],
    )

    tune["sections"][0]["bars"][0]["chords"] = []

    features = extract_tune_features(tune)
    bars = features["bar_progression"]

    assert _bar_similarity(bars[0], bars[0]) == 1.0
    assert _bar_similarity(bars[0], bars[1]) == 0.0


def test_bar_alignment_penalises_inserted_bars():
    tune_a = make_tune(
        "alignment_a",
        "Alignment A",
        ["Cm7", "F7"],
    )

    tune_b = make_tune(
        "alignment_b",
        "Alignment B",
        ["Cm7", "Dbmaj7", "F7"],
    )

    features_a = extract_tune_features(tune_a)
    features_b = extract_tune_features(tune_b)

    score = _bar_progression_alignment(
        features_a["bar_progression"],
        features_b["bar_progression"],
    )

    assert score == pytest.approx(2 / 3)


def test_bar_harmony_detects_different_chord_distribution():
    tune_a = make_tune(
        "distribution_a",
        "Distribution A",
        ["Cm7", "Bbmaj7"],
    )

    # Put F7 into the first bar.
    tune_a["sections"][0]["bars"][0]["chords"].append({
        "symbol": "F7",
        "normalised_symbol": "F7",
        "parse_status": "supported",
    })

    tune_b = make_tune(
        "distribution_b",
        "Distribution B",
        ["Cm7", "F7", "Bbmaj7"],
    )

    features_a = extract_tune_features(tune_a)
    features_b = extract_tune_features(tune_b)

    result = compare_tune_features(
        features_a,
        features_b,
    )

    # The flattened chord sequences are identical.
    assert _cached_progression_alignment(
        features_a["progression"],
        features_b["progression"],
    ) == pytest.approx(1.0)

    # The chords are distributed differently between bars.
    assert result["components"]["harmony"] < 1.0

    assert (
        result["diagnostics"]["bar_harmony"]
        == result["components"]["harmony"]
    )


def test_position_sensitive_harmony_is_transposition_independent():
    tune_a = make_tune(
        "original",
        "Original",
        ["C7", "F7", "G7", "C7"],
    )

    tune_b = make_tune(
        "transposed",
        "Transposed",
        ["D7", "G7", "A7", "D7"],
    )

    features_a = extract_tune_features(tune_a)
    features_b = extract_tune_features(tune_b)

    result = compare_tune_features(
        features_a,
        features_b,
    )

    assert result["components"]["harmony"] == pytest.approx(1.0)


def test_position_sensitive_harmony_penalises_reordered_roots():
    tune_a = make_tune(
        "original",
        "Original",
        ["C7", "F7", "G7", "C7"],
    )

    tune_b = make_tune(
        "reordered",
        "Reordered",
        ["C7", "G7", "F7", "C7"],
    )

    features_a = extract_tune_features(tune_a)
    features_b = extract_tune_features(tune_b)

    result = compare_tune_features(
        features_a,
        features_b,
    )

    assert result["components"]["harmony"] == pytest.approx(0.5)


def test_position_sensitive_harmony_supports_multiple_chords_per_bar():
    tune_a = make_tune(
        "original",
        "Original",
        ["C7", "F7"],
    )

    tune_b = make_tune(
        "extra_chord",
        "Extra Chord",
        ["C7", "F7"],
    )

    tune_b["sections"][0]["bars"][0]["chords"].append({
        "symbol": "D7",
        "normalised_symbol": "D7",
        "parse_status": "supported",
    })

    features_a = extract_tune_features(tune_a)
    features_b = extract_tune_features(tune_b)

    result = compare_tune_features(
        features_a,
        features_b,
    )

    assert result["components"]["harmony"] == pytest.approx(0.75)


def test_position_sensitive_harmony_penalises_inserted_bars():
    tune_a = make_tune(
        "original",
        "Original",
        ["C7", "F7", "G7", "C7"],
    )

    tune_b = make_tune(
        "inserted",
        "Inserted",
        ["C7", "D7", "F7", "G7", "C7"],
    )

    features_a = extract_tune_features(tune_a)
    features_b = extract_tune_features(tune_b)

    result = compare_tune_features(
        features_a,
        features_b,
    )

    assert result["components"]["harmony"] == pytest.approx(0.8)


def test_twelve_bar_blues_compares_relative_roots_by_bar():
    blue_monk = [
        "Bb7", "Eb7", "Bb7", "Bb7",
        "Eb7", "Eb7", "Bb7", "Bb7",
        "F7", "F7", "Bb7", "Bb7",
    ]

    # Blue Monk transposed to C.
    transposed_blue_monk = [
        "C7", "F7", "C7", "C7",
        "F7", "F7", "C7", "C7",
        "G7", "G7", "C7", "C7",
    ]

    # C-Jam Blues has a different chord in bar 2.
    c_jam_blues = [
        "C7", "C7", "C7", "C7",
        "F7", "F7", "C7", "C7",
        "G7", "G7", "C7", "C7",
    ]

    # Blues Five Spot has a different chord in bar 6.
    blues_five_spot = [
        "Bb7", "Eb7", "Bb7", "Bb7",
        "Eb7", "Ab7", "Bb7", "Bb7",
        "F7", "F7", "Bb7", "Bb7",
    ]

    features_blue_monk = extract_tune_features(
        make_tune(
            "blue_monk",
            "Blue Monk",
            blue_monk,
        )
    )

    features_transposed = extract_tune_features(
        make_tune(
            "transposed",
            "Transposed Blue Monk",
            transposed_blue_monk,
        )
    )

    features_c_jam = extract_tune_features(
        make_tune(
            "c_jam",
            "C-Jam Blues",
            c_jam_blues,
        )
    )

    features_blues_five_spot = extract_tune_features(
        make_tune(
            "blues_five_spot",
            "Blues Five Spot",
            blues_five_spot,
        )
    )

    transposed_score = compare_tune_features(
        features_blue_monk,
        features_transposed,
    )["components"]["harmony"]

    c_jam_score = compare_tune_features(
        features_blue_monk,
        features_c_jam,
    )["components"]["harmony"]

    five_spot_score = compare_tune_features(
        features_blue_monk,
        features_blues_five_spot,
    )["components"]["harmony"]

    assert transposed_score == pytest.approx(1.0)

    assert c_jam_score == pytest.approx(0.9167)
    assert five_spot_score == pytest.approx(0.9167)


def test_bar_alignment_scores_are_always_bounded():
    tune_a = make_tune(
        "short",
        "Short",
        ["Cm7"],
    )

    tune_b = make_tune(
        "long",
        "Long",
        ["Cm7"] + ["F7"] * 31,
    )

    features_a = extract_tune_features(tune_a)
    features_b = extract_tune_features(tune_b)

    score = _bar_progression_alignment(
        features_a["bar_progression"],
        features_b["bar_progression"],
    )

    assert 0.0 <= score <= 1.0
    assert score == pytest.approx(1 / 32)


def test_bar_similarity_scores_are_always_bounded():
    tune_a = make_tune(
        "short_chords",
        "Short Chords",
        ["Cm7"],
    )

    tune_b = make_tune(
        "long_chords",
        "Long Chords",
        ["Cm7", "F7", "Bbmaj7", "Ebmaj7"],
    )

    features_a = extract_tune_features(tune_a)
    features_b = extract_tune_features(tune_b)

    score = _bar_similarity(
        features_a["bar_progression"][0],
        {
            "chords": (
                features_b["bar_progression"][0]["chords"]
                + features_b["bar_progression"][1]["chords"]
                + features_b["bar_progression"][2]["chords"]
                + features_b["bar_progression"][3]["chords"]
            )
        },
    )

    assert 0.0 <= score <= 1.0


def test_progression_alignment_scores_are_always_bounded():
    short = extract_tune_features(
        make_tune("short", "Short", ["Cm7"])
    )

    long = extract_tune_features(
        make_tune(
            "long",
            "Long",
            ["Cm7"] + ["F7"] * 31,
        )
    )

    score = _cached_progression_alignment(
        short["progression"],
        long["progression"],
    )

    assert 0.0 <= score <= 1.0
    assert score == pytest.approx(1 / 32)


def test_progression_alignment_is_transposition_independent():
    tune_a = extract_tune_features(
        make_tune(
            "original",
            "Original",
            ["Cm7", "F7", "Bbmaj7"],
        )
    )

    tune_b = extract_tune_features(
        make_tune(
            "transposed",
            "Transposed",
            ["Dm7", "G7", "Cmaj7"],
        )
    )

    score = _cached_progression_alignment(
        tune_a["progression"],
        tune_b["progression"],
    )

    assert score == pytest.approx(1.0)


def test_progression_alignment_penalises_inserted_chords():
    tune_a = extract_tune_features(
        make_tune(
            "original",
            "Original",
            ["Cm7", "F7"],
        )
    )

    tune_b = extract_tune_features(
        make_tune(
            "extra",
            "Extra",
            ["Cm7", "Dbmaj7", "F7"],
        )
    )

    score = _cached_progression_alignment(
        tune_a["progression"],
        tune_b["progression"],
    )

    assert score == pytest.approx(2 / 3)


def test_bar_progression_expands_two_bar_repeat_as_two_bars():
    from jazz_recogniser.matching.tune_similarity import (
        _extract_bar_progression,
    )

    sections = [{
        "section_id": "A-1",
        "label": "A",
        "bars": [
            {
                "bar_number": 1,
                "chords": [{"symbol": "C7"}],
            },
            {
                "bar_number": 2,
                "chords": [{"symbol": "D7"}],
            },
            {
                "bar_number": 3,
                "chords": [],
                "repeat_symbol": "two_bar_repeat",
            },
            {
                "bar_number": 4,
                "chords": [{"symbol": "G7"}],
            },
        ],
    }]

    result = _extract_bar_progression(sections)

    assert [
        [chord["symbol"] for chord in bar["chords"]]
        for bar in result
    ] == [
        ["C7"],
        ["D7"],
        ["C7"],
        ["D7"],
    ]


def test_bar_progression_two_bar_repeat_preserves_chord_grouping():
    from jazz_recogniser.matching.tune_similarity import (
        _extract_bar_progression,
    )

    sections = [{
        "section_id": "A-1",
        "label": "A",
        "bars": [
            {
                "bar_number": 1,
                "chords": [
                    {"symbol": "C7"},
                    {"symbol": "A7"},
                ],
            },
            {
                "bar_number": 2,
                "chords": [
                    {"symbol": "D7"},
                    {"symbol": "G7"},
                ],
            },
            {
                "bar_number": 3,
                "chords": [],
                "repeat_symbol": "two_bar_repeat",
            },
            {
                "bar_number": 4,
                "chords": [{"symbol": "F7"}],
            },
        ],
    }]

    result = _extract_bar_progression(sections)

    assert [
        [chord["symbol"] for chord in bar["chords"]]
        for bar in result
    ] == [
        ["C7", "A7"],
        ["D7", "G7"],
        ["C7", "A7"],
        ["D7", "G7"],
    ]


def test_bar_progression_two_bar_repeat_can_cross_section_boundary():
    from jazz_recogniser.matching.tune_similarity import (
        _extract_bar_progression,
    )

    sections = [
        {
            "section_id": "A-1",
            "label": "A",
            "bars": [
                {
                    "bar_number": 1,
                    "chords": [{"symbol": "C7"}],
                },
                {
                    "bar_number": 2,
                    "chords": [{"symbol": "D7"}],
                },
            ],
        },
        {
            "section_id": "B-1",
            "label": "B",
            "bars": [
                {
                    "bar_number": 3,
                    "chords": [],
                    "repeat_symbol": "two_bar_repeat",
                },
                {
                    "bar_number": 4,
                    "chords": [{"symbol": "G7"}],
                },
            ],
        },
    ]

    result = _extract_bar_progression(sections)

    assert [
        [chord["symbol"] for chord in bar["chords"]]
        for bar in result
    ] == [
        ["C7"],
        ["D7"],
        ["C7"],
        ["D7"],
    ]

    assert result[2]["section_id"] == "B-1"
    assert result[3]["section_id"] == "B-1"


def test_bar_progression_single_bar_repeat_still_works():
    from jazz_recogniser.matching.tune_similarity import (
        _extract_bar_progression,
    )

    sections = [{
        "section_id": "A-1",
        "label": "A",
        "bars": [
            {
                "bar_number": 1,
                "chords": [{"symbol": "C7"}],
            },
            {
                "bar_number": 2,
                "chords": [],
                "repeat_symbol": "single_bar_repeat",
            },
        ],
    }]

    result = _extract_bar_progression(sections)

    assert [
        [chord["symbol"] for chord in bar["chords"]]
        for bar in result
    ] == [
        ["C7"],
        ["C7"],
    ]


def test_bar_progression_two_bar_repeat_without_history_stays_empty():
    from jazz_recogniser.matching.tune_similarity import (
        _extract_bar_progression,
    )

    sections = [{
        "section_id": "A-1",
        "label": "A",
        "bars": [
            {
                "bar_number": 1,
                "chords": [],
                "repeat_symbol": "two_bar_repeat",
            },
            {
                "bar_number": 2,
                "chords": [{"symbol": "G7"}],
            },
        ],
    }]

    result = _extract_bar_progression(sections)

    assert [
        [chord["symbol"] for chord in bar["chords"]]
        for bar in result
    ] == [
        [],
        ["G7"],
    ]


def make_tonal_journey(episodes):
    return {
        "tonal_journey": {
            "status": "analysed",
            "episodes": episodes,
            "tonicisation_episodes": episodes,
        }
    }


def make_tonal_episode(
    relative_interval=7,
    target_mode="major",
    start_bar=5,
    end_bar=5,
    position=0.25,
    events=None,
):
    episode = {
        "relative_interval": relative_interval,
        "target_mode": target_mode,
        "start_bar": start_bar,
        "end_bar": end_bar,
        "positions": [position],
    }

    if events is not None:
        episode["events"] = events

    return episode

def test_identical_tonal_journeys_score_one():
    episode = make_tonal_episode(
        relative_interval=7,
        target_mode="major",
        start_bar=5,
        end_bar=8,
        position=0.25,
    )

    tune_a = make_tonal_journey([episode])
    tune_b = make_tonal_journey([episode.copy()])

    score = _tonal_journey_similarity(
        tune_a,
        tune_b,
        "episodes",
    )

    assert score == pytest.approx(1.0)


def test_more_target_tonic_support_increases_similarity():
    strongly_supported = make_tonal_episode(
        events=[
            {
                "evidence_score": 0.8,
                "target_tonic_bars": 4,
            }
        ]
    )

    weakly_supported = make_tonal_episode(
        events=[
            {
                "evidence_score": 0.8,
                "target_tonic_bars": 1,
            }
        ]
    )

    reference = make_tonal_journey([strongly_supported])

    strong_score = _tonal_journey_similarity(
        reference,
        make_tonal_journey([strongly_supported.copy()]),
        "episodes",
    )

    weak_score = _tonal_journey_similarity(
        reference,
        make_tonal_journey([weakly_supported]),
        "episodes",
    )

    assert strong_score == pytest.approx(1.0)
    assert weak_score < strong_score

def test_tonal_journey_remains_transposition_independent():
    episode_a = make_tonal_episode(
        relative_interval=7,
        target_mode="major",
    )

    episode_b = make_tonal_episode(
        relative_interval=7,
        target_mode="major",
    )

    # Absolute destination pitch is deliberately not compared.
    episode_a["target_pitch_class"] = 2
    episode_b["target_pitch_class"] = 9

    score = _tonal_journey_similarity(
        make_tonal_journey([episode_a]),
        make_tonal_journey([episode_b]),
        "episodes",
    )

    assert score == pytest.approx(1.0)


def test_different_tonal_destinations_reduce_similarity():
    episode_a = make_tonal_episode(relative_interval=7)
    episode_b = make_tonal_episode(relative_interval=5)

    score = _tonal_journey_similarity(
        make_tonal_journey([episode_a]),
        make_tonal_journey([episode_b]),
        "episodes",
    )

    assert score < 1.0


def test_tonal_journey_similarity_is_bounded():
    episode_a = make_tonal_episode(
        start_bar=1,
        end_bar=20,
    )

    episode_b = make_tonal_episode(
        start_bar=1,
        end_bar=1,
    )

    score = _tonal_journey_similarity(
        make_tonal_journey([episode_a]),
        make_tonal_journey([episode_b]),
        "episodes",
    )

    assert 0.0 <= score <= 1.0


def test_no_tonal_episodes_returns_none():
    tune_a = make_tonal_journey([])
    tune_b = make_tonal_journey([])

    assert _tonal_journey_similarity(
        tune_a,
        tune_b,
        "episodes",
    ) is None


def _make_persistence_tune(episodes):
    return {
        "tonal_journey": {
            "status": "analysed",
            "episodes": episodes,
            "tonicisation_episodes": episodes,
        }
    }


def _make_persistence_episode(
    start_bar,
    end_bar,
    relative_interval=2,
    target_mode="minor",
    position=0.5,
):
    return {
        "start_bar": start_bar,
        "end_bar": end_bar,
        "relative_interval": relative_interval,
        "target_mode": target_mode,
        "positions": [position],
    }


def test_identical_tonal_persistence_scores_one():
    episode = _make_persistence_episode(5, 9)

    a = _make_persistence_tune([episode])
    b = _make_persistence_tune([episode])

    assert _tonal_persistence_similarity(a, b) == 1.0


def test_different_supporting_spans_reduce_persistence_similarity():
    brief = _make_persistence_episode(5, 5)
    sustained = _make_persistence_episode(5, 9)

    a = _make_persistence_tune([brief])
    b = _make_persistence_tune([sustained])

    assert _tonal_persistence_similarity(a, b) == 0.2


def test_persistence_requires_matching_relative_destination():
    episode_a = _make_persistence_episode(
        5, 9, relative_interval=2
    )
    episode_b = _make_persistence_episode(
        5, 9, relative_interval=7
    )

    a = _make_persistence_tune([episode_a])
    b = _make_persistence_tune([episode_b])

    assert _tonal_persistence_similarity(a, b) is None


def test_persistence_requires_episodes_at_similar_positions():
    episode_a = _make_persistence_episode(5, 9, position=0.1)
    episode_b = _make_persistence_episode(5, 9, position=0.5)

    a = _make_persistence_tune([episode_a])
    b = _make_persistence_tune([episode_b])

    assert _tonal_persistence_similarity(a, b) is None


def test_persistence_returns_none_when_both_tunes_have_no_episodes():
    a = _make_persistence_tune([])
    b = _make_persistence_tune([])

    assert _tonal_persistence_similarity(a, b) is None



def test_identical_persistence_coverage_is_one():
    episode = _make_persistence_episode(5, 9)

    a = _make_persistence_tune([episode])
    b = _make_persistence_tune([episode.copy()])

    assert _tonal_persistence_coverage(a, b) == 1.0


def test_persistence_coverage_penalises_unmatched_episodes():
    episodes_a = [
        _make_persistence_episode(
            bar,
            bar,
            relative_interval=interval,
            target_mode=mode,
            position=position,
        )
        for bar, interval, mode, position in [
            (2, 8, "major", 0.05),
            (3, 4, "major", 0.10),
            (5, 5, "major", 0.15),
            (6, 1, "major", 0.20),
            (7, 9, "minor", 0.25),
            (10, 8, "major", 0.30),
            (11, 4, "major", 0.35),
            (13, 5, "major", 0.40),
            (14, 8, "major", 0.45),
            (15, 4, "major", 0.50),
            (19, 9, "major", 0.60),
            (20, 5, "major", 0.65),
            (23, 8, "major", 0.75),
            (27, 4, "major", 0.80),
            (29, 5, "major", 0.85),
            (30, 8, "major", 0.90),
            (31, 4, "major", 0.95),
        ]
    ]

    episodes_b = [
        _make_persistence_episode(
            11, 11,
            relative_interval=9,
            target_mode="minor",
            position=0.25,
        ),
        _make_persistence_episode(
            29, 29,
            relative_interval=2,
            target_mode="minor",
            position=0.90,
        ),
    ]

    a = _make_persistence_tune(episodes_a)
    b = _make_persistence_tune(episodes_b)

    assert _tonal_persistence_coverage(a, b) == pytest.approx(1 / 17)


def test_persistence_coverage_is_zero_without_matching_episodes():
    episode_a = _make_persistence_episode(
        5, 9,
        relative_interval=2,
        target_mode="minor",
        position=0.25,
    )

    episode_b = _make_persistence_episode(
        5, 9,
        relative_interval=7,
        target_mode="major",
        position=0.25,
    )

    a = _make_persistence_tune([episode_a])
    b = _make_persistence_tune([episode_b])

    assert _tonal_persistence_coverage(a, b) == 0.0


def test_persistence_coverage_does_not_require_valid_spans():
    episode_a = _make_persistence_episode(
        5, 5,
        relative_interval=2,
        target_mode="minor",
        position=0.5,
    )

    episode_b = _make_persistence_episode(
        5, 9,
        relative_interval=2,
        target_mode="minor",
        position=0.5,
    )

    del episode_a["start_bar"]
    del episode_a["end_bar"]

    a = _make_persistence_tune([episode_a])
    b = _make_persistence_tune([episode_b])

    assert _tonal_persistence_coverage(a, b) == 1.0


def test_persistence_coverage_returns_none_when_both_are_empty():
    a = _make_persistence_tune([])
    b = _make_persistence_tune([])

    assert _tonal_persistence_coverage(a, b) is None


def test_persistence_coverage_returns_zero_when_one_is_empty():
    episode = _make_persistence_episode(5, 9)

    a = _make_persistence_tune([episode])
    b = _make_persistence_tune([])

    assert _tonal_persistence_coverage(a, b) == 0.0


def test_persistence_coverage_requires_analysed_journeys():
    a = _make_persistence_tune([
        _make_persistence_episode(5, 9)
    ])
    b = _make_persistence_tune([
        _make_persistence_episode(5, 9)
    ])

    b["tonal_journey"]["status"] = "unavailable"

    assert _tonal_persistence_coverage(a, b) is None


def test_bar_progression_preserves_section_positions():
    tune = make_tune(
        "section_metadata",
        "Section Metadata",
        ["Cm7", "F7", "Bbmaj7", "Ebmaj7"],
    )

    tune["sections"] = [
        {
            "section_id": "A-1",
            "label": "A",
            "bars": [
                {
                    "bar_number": 1,
                    "chords": [{"symbol": "Cm7"}],
                },
                {
                    "bar_number": 2,
                    "chords": [{"symbol": "F7"}],
                },
            ],
        },
        {
            "section_id": "B-1",
            "label": "B",
            "bars": [
                {
                    "bar_number": 3,
                    "chords": [{"symbol": "Bbmaj7"}],
                },
                {
                    "bar_number": 4,
                    "chords": [{"symbol": "Ebmaj7"}],
                },
            ],
        },
    ]

    features = extract_tune_features(tune)
    bars = features["bar_progression"]

    assert bars[0]["section_label"] == "A"
    assert bars[0]["section_position"] == 0.0

    assert bars[1]["section_label"] == "A"
    assert bars[1]["section_position"] == 1.0

    assert bars[2]["section_label"] == "B"
    assert bars[2]["section_position"] == 0.0

    assert bars[3]["section_label"] == "B"
    assert bars[3]["section_position"] == 1.0

    assert bars[2]["chords"][0]["section_label"] == "B"
    assert bars[2]["chords"][0]["section_position"] == 0.0

def test_tonal_journey_scores_same_section_and_position_highly():
    episode_a = make_tonal_episode(
        relative_interval=7,
        target_mode="major",
        position=0.5,
    )

    episode_b = make_tonal_episode(
        relative_interval=7,
        target_mode="major",
        position=0.5,
    )

    episode_a["section_visits"] = [{
        "section_label": "B",
        "section_position": 0.4,
    }]

    episode_b["section_visits"] = [{
        "section_label": "B",
        "section_position": 0.4,
    }]

    score = _tonal_journey_similarity(
        make_tonal_journey([episode_a]),
        make_tonal_journey([episode_b]),
        "episodes",
    )

    assert score == pytest.approx(1.0)


def test_tonal_journey_penalises_different_sections():
    episode_a = make_tonal_episode(
        relative_interval=7,
        target_mode="major",
        position=0.5,
    )

    episode_b = make_tonal_episode(
        relative_interval=7,
        target_mode="major",
        position=0.5,
    )

    episode_a["section_visits"] = [{
        "section_label": "A",
        "section_position": 0.5,
    }]

    episode_b["section_visits"] = [{
        "section_label": "B",
        "section_position": 0.5,
    }]

    score = _tonal_journey_similarity(
        make_tonal_journey([episode_a]),
        make_tonal_journey([episode_b]),
        "episodes",
    )

    assert score < 1.0


def test_tonal_journey_compares_position_within_the_section():
    episode_a = make_tonal_episode(
        relative_interval=7,
        target_mode="major",
        position=0.5,
    )

    episode_b = make_tonal_episode(
        relative_interval=7,
        target_mode="major",
        position=0.5,
    )

    episode_a["section_visits"] = [{
        "section_label": "B",
        "section_position": 0.1,
    }]

    episode_b["section_visits"] = [{
        "section_label": "B",
        "section_position": 0.9,
    }]

    score = _tonal_journey_similarity(
        make_tonal_journey([episode_a]),
        make_tonal_journey([episode_b]),
        "episodes",
    )

    assert score < 1.0

def test_stronger_tonal_evidence_increases_similarity():
    strongly_supported = make_tonal_episode(
        events=[
            {
                "evidence_score": 0.9,
                "target_tonic_bars": 2,
            }
        ]
    )

    weakly_supported = make_tonal_episode(
        events=[
            {
                "evidence_score": 0.3,
                "target_tonic_bars": 2,
            }
        ]
    )

    reference = make_tonal_journey([strongly_supported])

    strong_score = _tonal_journey_similarity(
        reference,
        make_tonal_journey([strongly_supported.copy()]),
        "episodes",
    )

    weak_score = _tonal_journey_similarity(
        reference,
        make_tonal_journey([weakly_supported]),
        "episodes",
    )

    assert strong_score == pytest.approx(1.0)
    assert weak_score < strong_score

def test_all_events_contribute_to_episode_evidence():
    strongly_supported = make_tonal_episode(
        events=[
            {
                "evidence_score": 0.9,
                "target_tonic_bars": 3,
            },
            {
                "evidence_score": 0.9,
                "target_tonic_bars": 3,
            },
        ]
    )

    weakly_supported = make_tonal_episode(
        events=[
            {
                "evidence_score": 0.9,
                "target_tonic_bars": 3,
            },
            {
                "evidence_score": 0.2,
                "target_tonic_bars": 1,
            },
        ]
    )

    strong_score = _tonal_journey_similarity(
        make_tonal_journey([strongly_supported]),
        make_tonal_journey([strongly_supported.copy()]),
        "episodes",
    )

    weak_score = _tonal_journey_similarity(
        make_tonal_journey([strongly_supported]),
        make_tonal_journey([weakly_supported]),
        "episodes",
    )

    assert strong_score == pytest.approx(1.0)
    assert weak_score < strong_score


def test_ordinary_tonicisation_is_used_as_weaker_fallback():
    episode = make_tonal_episode(
        relative_interval=7,
        target_mode="major",
    )

    tune_a = make_tonal_journey([episode])
    tune_b = make_tonal_journey([episode.copy()])

    # Remove all strong tonal evidence.
    for tune in (tune_a, tune_b):
        tune["tonal_journey"]["episodes"] = []
        tune["tonal_journey"]["supported_tonicisation_episodes"] = []

    score = _combined_tonal_journey_similarity(
        tune_a,
        tune_b,
    )

    assert score == pytest.approx(0.75)


def test_strong_tonal_evidence_takes_priority_over_ordinary_tonicisation():
    strong_episode = make_tonal_episode(
        relative_interval=7,
        target_mode="major",
    )

    different_ordinary_episode = make_tonal_episode(
        relative_interval=5,
        target_mode="minor",
    )

    tune_a = make_tonal_journey([strong_episode])
    tune_b = make_tonal_journey([strong_episode.copy()])

    tune_a["tonal_journey"]["tonicisation_episodes"] = [
        different_ordinary_episode
    ]
    tune_b["tonal_journey"]["tonicisation_episodes"] = [
        make_tonal_episode(
            relative_interval=2,
            target_mode="major",
        )
    ]

    tune_a["tonal_journey"]["supported_tonicisation_episodes"] = []
    tune_b["tonal_journey"]["supported_tonicisation_episodes"] = []

    score = _combined_tonal_journey_similarity(
        tune_a,
        tune_b,
    )

    assert score == pytest.approx(1.0)
