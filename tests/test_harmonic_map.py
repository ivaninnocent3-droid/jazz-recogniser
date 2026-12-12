from dataclasses import FrozenInstanceError
from jazz_recogniser.harmony.harmonic_map import progression_to_harmonic_events, score_preceding_harmony
from jazz_recogniser.harmony.harmonic_map import analyse_harmonic_events
from jazz_recogniser.harmony.key_analysis import CandidateKey
from jazz_recogniser.harmony.progression import extract_chord_progression
from jazz_recogniser.harmony.harmonic_map import detect_tonicisations
from jazz_recogniser.harmony.harmonic_map import score_tonal_region
from jazz_recogniser.harmony.harmonic_map import calculate_modulation_evidence
from jazz_recogniser.harmony.harmonic_map import ModulationEvidence
from jazz_recogniser.harmony.harmonic_map import segment_tonal_regions
from jazz_recogniser.harmony.harmonic_map import analyse_harmonic_map
from jazz_recogniser.harmony.harmonic_map import (
    ModulationContextEvidence,
    assess_modulation_context,
    analyse_modulation_assessments,
    analyse_modulation_context,
)


import pytest

from jazz_recogniser.harmony.chord import Chord
from jazz_recogniser.harmony.harmonic_map import (
    HarmonicEvent,
    HarmonicMap,
    KeyCompatibility,
    KeyHypothesis,
    Modulation,
    Tonicisation,
    TonalRegion,
)
from jazz_recogniser.harmony.key_analysis import CandidateKey
from jazz_recogniser.harmony.harmonic_map import analyse_dominant_resolutions
from jazz_recogniser.harmony.harmonic_map import analyse_dominant_aftermath
from jazz_recogniser.harmony.harmonic_map import (
    compare_tonal_regions,
    RegionKeyComparison,
)


def test_harmonic_map_can_be_created():
    harmonic_map = HarmonicMap(chart_id="test_chart", events=())

    assert harmonic_map.chart_id == "test_chart"
    assert harmonic_map.events == ()
    assert harmonic_map.tonicisations == ()
    assert harmonic_map.tonal_regions == ()
    assert harmonic_map.modulations == ()


def test_key_hypothesis_can_store_score_and_confidence():
    key = CandidateKey(tonic="C", mode="major")
    hypothesis = KeyHypothesis(key=key, score=0.85, confidence=0.9)

    assert hypothesis.key == key
    assert hypothesis.score == 0.85
    assert hypothesis.confidence == 0.9


def test_key_compatibility_stores_chord_fit():
    key = CandidateKey(tonic="G", mode="major")
    compatibility = KeyCompatibility(key=key, compatibility=0.75)

    assert compatibility.key == key
    assert compatibility.compatibility == 0.75


def test_harmonic_event_has_empty_analysis_defaults():
    chord = Chord(
        root="C",
        root_pitch_class=0,
        quality="major",
        alterations=(),
    )

    event = HarmonicEvent(
        event_index=0,
        section_id="A",
        bar_number=1,
        beat=1.0,
        duration=4.0,
        symbol="C",
        chord=chord,
    )

    assert event.interpretations == ()
    assert event.key_compatibilities == ()


def test_tonal_region_can_contain_multiple_key_candidates():
    c_major = CandidateKey(tonic="C", mode="major")
    a_minor = CandidateKey(tonic="A", mode="minor")

    region = TonalRegion(
        start_event_index=0,
        end_event_index=8,
        candidates=(
            KeyHypothesis(key=c_major, score=0.9),
            KeyHypothesis(key=a_minor, score=0.85),
        ),
    )

    assert len(region.candidates) == 2
    assert region.candidates[0].key == c_major
    assert region.candidates[1].key == a_minor


def test_harmonic_map_is_immutable():
    harmonic_map = HarmonicMap(chart_id="test_chart", events=())

    with pytest.raises(FrozenInstanceError):
        harmonic_map.chart_id = "changed"

def test_progression_converts_to_harmonic_events():
    progression = {
        "chart_id": "test_chart",
        "progression": [
            {
                "section_id": "A",
                "bar_number": 1,
                "beat": 1,
                "duration": 4,
                "symbol": "Cm7",
                "root": "C",
                "root_pitch_class": 0,
                "quality": "minor7",
                "alterations": (),
                "pitch_classes": (0, 3, 7, 10),
            },
            {
                "section_id": "A",
                "bar_number": 2,
                "beat": 1,
                "duration": 4,
                "symbol": "F7",
                "root": "F",
                "root_pitch_class": 5,
                "quality": "dominant7",
                "alterations": (),
                "pitch_classes": (5, 9, 0, 3),
            },
        ],
    }

    events = progression_to_harmonic_events(progression)

    assert len(events) == 2
    assert events[0].event_index == 0
    assert events[1].event_index == 1

    assert events[0].chord == Chord(
        root="C",
        root_pitch_class=0,
        quality="minor7",
        alterations=(),
    )

    assert events[1].chord.root == "F"
    assert events[1].symbol == "F7"


def test_progression_conversion_preserves_timing_and_position():
    progression = {
        "chart_id": "test_chart",
        "progression": [
            {
                "section_id": "A",
                "bar_number": 3,
                "beat": 1,
                "duration": 2,
                "symbol": "Gm7",
                "root": "G",
                "root_pitch_class": 7,
                "quality": "minor7",
                "alterations": (),
                "pitch_classes": (7, 10, 2, 5),
            },
            {
                "section_id": "A",
                "bar_number": 3,
                "beat": 3,
                "duration": 2,
                "symbol": "Gb7",
                "root": "Gb",
                "root_pitch_class": 6,
                "quality": "dominant7",
                "alterations": (),
                "pitch_classes": (6, 10, 1, 4),
            },
        ],
    }

    events = progression_to_harmonic_events(progression)

    assert events[0].bar_number == 3
    assert events[0].beat == 1
    assert events[0].duration == 2

    assert events[1].bar_number == 3
    assert events[1].beat == 3
    assert events[1].duration == 2

    assert events[0].symbol == "Gm7"
    assert events[1].symbol == "Gb7"


def test_progression_conversion_returns_tuple():
    progression = {"chart_id": "empty", "progression": []}

    events = progression_to_harmonic_events(progression)

    assert events == ()
    assert isinstance(events, tuple)

def make_test_progression():
    chart = {
        "chart_id": "test_chart",
        "sections": [
            {
                "section_id": "A",
                "bars": [
                    {
                        "bar_number": 1,
                        "chords": [
                            {
                                "beat": 1,
                                "duration": 4,
                                "symbol": "Dm7",
                            }
                        ],
                    }
                ],
            }
        ],
    }

    progression = extract_chord_progression(chart)
    events = progression_to_harmonic_events(progression)

    return progression, events

def test_analyse_events_attaches_major_key_interpretations():
    progression, events = make_test_progression()

    analysed = analyse_harmonic_events(
        progression,
        events,
        (CandidateKey("C", "major"),),
    )

    assert len(analysed) == 1

    interpretations = analysed[0].interpretations

    assert any(
        interpretation.roman_numeral == "ii7"
        and interpretation.tonic == "C"
        and interpretation.interpretation_type == "diatonic"
        for interpretation in interpretations
    )

def test_analyse_events_preserves_multiple_candidate_keys():
    progression, events = make_test_progression()

    analysed = analyse_harmonic_events(
        progression,
        events,
        (
            CandidateKey("C", "major"),
            CandidateKey("G", "major"),
        ),
    )

    compatibilities = analysed[0].key_compatibilities

    assert len(compatibilities) == 2

    assert compatibilities[0].key == CandidateKey("C", "major")
    assert compatibilities[0].compatibility == pytest.approx(1.0)

    assert compatibilities[1].key == CandidateKey("G", "major")
    assert compatibilities[1].compatibility == pytest.approx(8 / 11)

def test_analyse_events_preserves_minor_scale_interpretations():
    chart = {
        "chart_id": "minor_test",
        "sections": [
            {
                "section_id": "A",
                "bars": [
                    {
                        "bar_number": 1,
                        "chords": [
                            {
                                "beat": 1,
                                "duration": 4,
                                "symbol": "E7",
                            }
                        ],
                    }
                ],
            }
        ],
    }

    progression = extract_chord_progression(chart)
    events = progression_to_harmonic_events(progression)

    analysed = analyse_harmonic_events(
        progression,
        events,
        (CandidateKey("A", "minor"),),
    )

    interpretations = analysed[0].interpretations
    scale_names = {
        interpretation.scale_name
        for interpretation in interpretations
    }

    assert "harmonic_minor" in scale_names
    assert "melodic_minor" in scale_names
    assert analysed[0].key_compatibilities[0].compatibility == pytest.approx(1.0)

def test_analyse_dominant_resolutions():
    chart = {
        "chart_id": "resolution_test",
        "sections": [
            {
                "section_id": "A",
                "bars": [
                    {
                        "bar_number": 1,
                        "chords": [
                            {"beat": 1, "duration": 2, "symbol": "A7"},
                            {"beat": 3, "duration": 2, "symbol": "Dm7"},
                            {"beat": 1, "duration": 4, "symbol": "G7"},
                        ],
                    }
                ],
            }
        ],
    }

    progression = extract_chord_progression(chart)

    resolutions = analyse_dominant_resolutions(progression)

    assert len(resolutions) == 1

    resolution = resolutions[0]

    assert resolution.from_event_index == 0
    assert resolution.to_event_index == 1
    assert resolution.root_motion_semitones == 5
    assert resolution.resolution_type == "minor_tonic"

def test_analyse_dominant_aftermath():
    chart = {
        "chart_id": "aftermath_test",
        "sections": [
            {
                "section_id": "A",
                "bars": [
                    {
                        "bar_number": 1,
                        "chords": [
                            {"beat": 1, "duration": 2, "symbol": "A7"},
                            {"beat": 3, "duration": 2, "symbol": "Dm7"},
                        ],
                    },
                    {
                        "bar_number": 2,
                        "chords": [
                            {"beat": 1, "duration": 4, "symbol": "Dm7"},
                        ],
                    },
                    {
                        "bar_number": 3,
                        "chords": [
                            {"beat": 1, "duration": 4, "symbol": "G7"},
                        ],
                    },
                ],
            }
        ],
    }

    progression = extract_chord_progression(chart)
    aftermath = analyse_dominant_aftermath(progression)

    assert len(aftermath) == 1

    result = aftermath[0]

    assert result.resolution.from_event_index == 0
    assert result.resolution.to_event_index == 1
    assert result.target_duration == 6
    assert result.target_event_count == 2
    assert result.dominant_duration == 2
    assert result.target_to_dominant_duration_ratio == pytest.approx(3.0)
    assert result.following_symbol == "G7"
    assert result.outcome == "moves_elsewhere"


def test_analyse_dominant_aftermath_handles_no_resolutions():
    chart = {
        "chart_id": "no_resolution_test",
        "sections": [
            {
                "section_id": "A",
                "bars": [
                    {
                        "bar_number": 1,
                        "chords": [
                            {"beat": 1, "duration": 4, "symbol": "Cmaj7"},
                        ],
                    },
                ],
            },
        ],
    }

    progression = extract_chord_progression(chart)

    assert analyse_dominant_aftermath(progression) == ()

def test_detect_tonicisation():
    chart = {
        "chart_id": "tonicisation_test",
        "sections": [
            {
                "section_id": "A",
                "bars": [
                    {
                        "bar_number": 1,
                        "chords": [
                            {"beat": 1, "duration": 2, "symbol": "A7"},
                            {"beat": 3, "duration": 2, "symbol": "Dm7"},
                        ],
                    },
                    {
                        "bar_number": 2,
                        "chords": [
                            {"beat": 1, "duration": 4, "symbol": "Dm7"},
                        ],
                    },
                    {
                        "bar_number": 3,
                        "chords": [
                            {"beat": 1, "duration": 4, "symbol": "G7"},
                        ],
                    },
                ],
            }
        ],
    }

    progression = extract_chord_progression(chart)
    events = progression_to_harmonic_events(progression)
    aftermaths = analyse_dominant_aftermath(progression)

    tonicisations = detect_tonicisations(events, aftermaths)

    assert len(tonicisations) == 1

    tonicisation = tonicisations[0]

    assert tonicisation.target_key == CandidateKey(
        tonic="D",
        mode="minor",
    )
    assert tonicisation.dominant_event_index == 0
    assert tonicisation.resolution_event_index == 1
    assert "dominant_resolves_to_minor_tonic" in tonicisation.evidence
    assert "target_chord_repeats" in tonicisation.evidence
    assert tonicisation.following_harmony_compatibility is not None
    assert 0 <= tonicisation.following_harmony_compatibility <= 1
    assert tonicisation.supporting_event_indices == (3,)

def test_following_harmony_compatibility_is_duration_weighted():
    chart = {
        "chart_id": "duration_weighting_test",
        "sections": [
            {
                "section_id": "A",
                "bars": [
                    {
                        "bar_number": 1,
                        "chords": [
                            {"beat": 1, "duration": 2, "symbol": "A7"},
                            {"beat": 3, "duration": 2, "symbol": "Dm7"},
                        ],
                    },
                    {
                        "bar_number": 2,
                        "chords": [
                            {"beat": 1, "duration": 1, "symbol": "Fmaj7"},
                            {"beat": 2, "duration": 3, "symbol": "Bm7"},
                        ],
                    },
                ],
            }
        ],
    }

    progression = extract_chord_progression(chart)
    events = progression_to_harmonic_events(progression)
    aftermaths = analyse_dominant_aftermath(progression)

    tonicisations = detect_tonicisations(events, aftermaths)

    assert len(tonicisations) == 1

    tonicisation = tonicisations[0]

    assert tonicisation.supporting_event_indices == (2, 3)

    # Fmaj7 scores 1.0 in D minor.
    # Bm7 scores 10/11 in D melodic minor.
    # Their durations are 1 and 3 beats respectively.
    expected_score = (1 + 3 * (10 / 11)) / 4

    assert tonicisation.following_harmony_compatibility == pytest.approx(
        expected_score
    )

def test_score_preceding_harmony_against_surrounding_key():
    chart = {
        "chart_id": "surrounding_key_test",
        "sections": [
            {
                "section_id": "A",
                "bars": [
                    {
                        "bar_number": 1,
                        "chords": [
                            {"beat": 1, "duration": 2, "symbol": "Fmaj7"},
                            {"beat": 3, "duration": 2, "symbol": "Cmaj7"},
                        ],
                    },
                    {
                        "bar_number": 2,
                        "chords": [
                            {"beat": 1, "duration": 4, "symbol": "A7"},
                        ],
                    },
                ],
            }
        ],
    }

    progression = extract_chord_progression(chart)
    events = progression_to_harmonic_events(progression)

    c_major_score, indices = score_preceding_harmony(
        events,
        CandidateKey(tonic="C", mode="major"),
        before_index=2,
    )

    f_major_score, _ = score_preceding_harmony(
        events,
        CandidateKey(tonic="F", mode="major"),
        before_index=2,
    )

    assert indices == (0, 1)
    assert c_major_score == pytest.approx(1.0)
    assert f_major_score < c_major_score

def test_tonicisation_compares_following_harmony_with_surrounding_key():
    chart = {
        "chart_id": "tonicisation_contrast_test",
        "sections": [
            {
                "section_id": "A",
                "bars": [
                    {
                        "bar_number": 1,
                        "chords": [
                            {"beat": 1, "duration": 2, "symbol": "Cmaj7"},
                            {"beat": 3, "duration": 2, "symbol": "G7"},
                        ],
                    },
                    {
                        "bar_number": 2,
                        "chords": [
                            {"beat": 1, "duration": 2, "symbol": "A7"},
                            {"beat": 3, "duration": 2, "symbol": "Dm7"},
                        ],
                    },
                    {
                        "bar_number": 3,
                        "chords": [
                            {"beat": 1, "duration": 2, "symbol": "Gm7"},
                            {"beat": 3, "duration": 2, "symbol": "Bbmaj7"},
                        ],
                    },
                ],
            }
        ],
    }

    progression = extract_chord_progression(chart)
    events = progression_to_harmonic_events(progression)
    aftermaths = analyse_dominant_aftermath(progression)

    tonicisations = detect_tonicisations(
        events,
        aftermaths,
        surrounding_key=CandidateKey(tonic="C", mode="major"),
    )

    assert len(tonicisations) == 1

    tonicisation = tonicisations[0]

    assert tonicisation.surrounding_key == CandidateKey(
        tonic="C",
        mode="major",
    )

    assert tonicisation.preceding_harmony_compatibility == pytest.approx(1.0)

    assert tonicisation.following_harmony_compatibility == pytest.approx(1.0)

    assert tonicisation.following_surrounding_key_compatibility < 1.0

    assert tonicisation.contrast > 0


def test_score_tonal_region_ranks_candidate_keys():
    chart = {
        "chart_id": "region_scoring_test",
        "sections": [
            {
                "section_id": "A",
                "bars": [
                    {
                        "bar_number": 1,
                        "chords": [
                            {"beat": 1, "duration": 4, "symbol": "Cmaj7"},
                        ],
                    },
                    {
                        "bar_number": 2,
                        "chords": [
                            {"beat": 1, "duration": 4, "symbol": "Dm7"},
                        ],
                    },
                    {
                        "bar_number": 3,
                        "chords": [
                            {"beat": 1, "duration": 4, "symbol": "G7"},
                        ],
                    },
                ],
            },
        ],
    }

    progression = extract_chord_progression(chart)
    events = progression_to_harmonic_events(progression)

    hypotheses = score_tonal_region(
        events,
        (
            CandidateKey("G", "major"),
            CandidateKey("C", "major"),
            CandidateKey("D", "major"),
        ),
    )

    assert len(hypotheses) == 3
    assert hypotheses[0].key == CandidateKey("C", "major")
    assert hypotheses[0].score > hypotheses[1].score
    assert hypotheses[1].score > hypotheses[2].score


def test_score_tonal_region_handles_empty_events():
    hypotheses = score_tonal_region(
        (),
        (CandidateKey("C", "major"),),
    )

    assert hypotheses == ()

def test_compare_tonal_regions_identifies_change_in_key_fit():
    chart = {
        "chart_id": "modulation_comparison_test",
        "sections": [
            {
                "section_id": "A",
                "bars": [
                    {"bar_number": 1, "chords": [
                        {"beat": 1, "duration": 4, "symbol": "Cmaj7"},
                    ]},
                    {"bar_number": 2, "chords": [
                        {"beat": 1, "duration": 4, "symbol": "Dm7"},
                    ]},
                    {"bar_number": 3, "chords": [
                        {"beat": 1, "duration": 4, "symbol": "G7"},
                    ]},
                    {"bar_number": 4, "chords": [
                        {"beat": 1, "duration": 4, "symbol": "Gmaj7"},
                    ]},
                    {"bar_number": 5, "chords": [
                        {"beat": 1, "duration": 4, "symbol": "Am7"},
                    ]},
                    {"bar_number": 6, "chords": [
                        {"beat": 1, "duration": 4, "symbol": "D7"},
                    ]},
                ],
            },
        ],
    }

    progression = extract_chord_progression(chart)
    events = progression_to_harmonic_events(progression)

    c_major = CandidateKey("C", "major")
    g_major = CandidateKey("G", "major")

    previous_region = TonalRegion(
        start_event_index=0,
        end_event_index=3,
        candidates=(KeyHypothesis(c_major, 1.0),),
    )

    next_region = TonalRegion(
        start_event_index=3,
        end_event_index=6,
        candidates=(KeyHypothesis(g_major, 1.0),),
    )

    comparison = compare_tonal_regions(
        events,
        previous_region,
        next_region,
    )

    assert isinstance(comparison, RegionKeyComparison)
    assert comparison.previous_key == c_major
    assert comparison.next_key == g_major

    assert comparison.previous_key_before > comparison.previous_key_after
    assert comparison.next_key_after > comparison.next_key_before


def test_compare_tonal_regions_handles_missing_candidates():
    _, events = make_test_progression()

    previous_region = TonalRegion(
        start_event_index=0,
        end_event_index=1,
        candidates=(),
    )

    next_region = TonalRegion(
        start_event_index=0,
        end_event_index=1,
        candidates=(KeyHypothesis(CandidateKey("C", "major"), 1.0),),
    )

    assert compare_tonal_regions(
        events,
        previous_region,
        next_region,
    ) is None

def test_calculate_modulation_evidence():
    comparison = RegionKeyComparison(
        previous_key=CandidateKey("C", "major"),
        next_key=CandidateKey("G", "major"),
        previous_key_before=0.95,
        previous_key_after=0.65,
        next_key_before=0.70,
        next_key_after=0.95,
    )

    evidence = calculate_modulation_evidence(comparison)

    assert isinstance(evidence, ModulationEvidence)

    assert evidence.previous_key_fit_change == pytest.approx(-0.30)
    assert evidence.next_key_fit_change == pytest.approx(0.25)

    assert evidence.relative_advantage_before == pytest.approx(-0.25)
    assert evidence.relative_advantage_after == pytest.approx(0.30)
    assert evidence.relative_advantage_change == pytest.approx(0.55)

def test_analyse_modulation_context_measures_early_and_late_fit():
    chart = {
        "chart_id": "context_evidence_test",
        "sections": [
            {
                "section_id": "A",
                "bars": [
                    {"bar_number": 1, "chords": [
                        {"beat": 1, "duration": 4, "symbol": "Gmaj7"},
                    ]},
                    {"bar_number": 2, "chords": [
                        {"beat": 1, "duration": 4, "symbol": "D7"},
                    ]},
                    {"bar_number": 3, "chords": [
                        {"beat": 1, "duration": 4, "symbol": "Gmaj7"},
                    ]},
                    {"bar_number": 4, "chords": [
                        {"beat": 1, "duration": 4, "symbol": "Am7"},
                    ]},
                ],
            },
        ],
    }

    progression = extract_chord_progression(chart)
    events = progression_to_harmonic_events(progression)

    c_major = CandidateKey("C", "major")
    g_major = CandidateKey("G", "major")

    comparison = RegionKeyComparison(
        previous_key=c_major,
        next_key=g_major,
        previous_key_before=0.9,
        previous_key_after=0.5,
        next_key_before=0.5,
        next_key_after=0.9,
    )

    compatibility = calculate_modulation_evidence(comparison)

    region = TonalRegion(
        start_event_index=0,
        end_event_index=4,
        candidates=(KeyHypothesis(g_major, 0.9),),
    )

    evidence = analyse_modulation_context(
        events,
        region,
        compatibility,
        (),
        (),
    )

    assert evidence.compatibility == compatibility
    assert evidence.early_previous_key_fit is not None
    assert evidence.early_next_key_fit is not None
    assert evidence.late_previous_key_fit is not None
    assert evidence.late_next_key_fit is not None

    assert evidence.early_next_key_fit > evidence.early_previous_key_fit
    assert evidence.late_next_key_fit > evidence.late_previous_key_fit

def test_segments_progression_when_harmony_changes_key():
    chart = {
        "chart_id": "automatic_modulation_test",
        "sections": [{
            "section_id": "A",
            "bars": [
                {"bar_number": 1, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Cmaj7"},
                ]},
                {"bar_number": 2, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Dm7"},
                ]},
                {"bar_number": 3, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "G7"},
                ]},
                {"bar_number": 4, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Cmaj7"},
                ]},
                {"bar_number": 5, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Gmaj7"},
                ]},
                {"bar_number": 6, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Am7"},
                ]},
                {"bar_number": 7, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "D7"},
                ]},
                {"bar_number": 8, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Gmaj7"},
                ]},
            ],
        }],
    }

    progression = extract_chord_progression(chart)
    events = progression_to_harmonic_events(progression)

    candidate_keys = (
        CandidateKey("C", "major"),
        CandidateKey("G", "major"),
        CandidateKey("D", "major"),
    )

    regions = segment_tonal_regions(
        events,
        candidate_keys,
        boundary_penalty=2.0,
        minimum_region_duration=8.0,
    )

    assert len(regions) == 2

    assert regions[0].start_event_index == 0
    assert regions[0].end_event_index == 4
    assert regions[0].candidates[0].key == CandidateKey("C", "major")

    assert regions[1].start_event_index == 4
    assert regions[1].end_event_index == 8
    assert regions[1].candidates[0].key == CandidateKey("G", "major")

def test_brief_chromatic_chord_does_not_create_new_region():
    chart = {
        "chart_id": "chromatic_chord_test",
        "sections": [{
            "section_id": "A",
            "bars": [
                {"bar_number": 1, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Cmaj7"},
                ]},
                {"bar_number": 2, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Dm7"},
                ]},
                {"bar_number": 3, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Ab7"},
                ]},
                {"bar_number": 4, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "G7"},
                ]},
                {"bar_number": 5, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Cmaj7"},
                ]},
            ],
        }],
    }

    progression = extract_chord_progression(chart)
    events = progression_to_harmonic_events(progression)

    candidate_keys = (
        CandidateKey("C", "major"),
        CandidateKey("G", "major"),
        CandidateKey("D", "major"),
    )

    regions = segment_tonal_regions(
        events,
        candidate_keys,
        boundary_penalty=2.0,
        minimum_region_duration=8.0,
    )

    assert len(regions) == 1
    assert regions[0].start_event_index == 0
    assert regions[0].end_event_index == 5
    assert regions[0].candidates[0].key == CandidateKey("C", "major")

def test_tonicisation_does_not_create_new_tonal_region():
    chart = {
        "chart_id": "tonicisation_test",
        "sections": [{
            "section_id": "A",
            "bars": [
                {"bar_number": 1, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Cmaj7"},
                ]},
                {"bar_number": 2, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "A7"},
                ]},
                {"bar_number": 3, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Dm7"},
                ]},
                {"bar_number": 4, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "G7"},
                ]},
                {"bar_number": 5, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Cmaj7"},
                ]},
            ],
        }],
    }

    progression = extract_chord_progression(chart)
    events = progression_to_harmonic_events(progression)

    candidate_keys = (
        CandidateKey("C", "major"),
        CandidateKey("G", "major"),
        CandidateKey("D", "minor"),
    )

    regions = segment_tonal_regions(
        events,
        candidate_keys,
        boundary_penalty=2.0,
        minimum_region_duration=8.0,
    )

    assert len(regions) == 1
    assert regions[0].start_event_index == 0
    assert regions[0].end_event_index == 5
    assert regions[0].candidates[0].key == CandidateKey("C", "major")

def test_segments_progression_with_multiple_modulations():
    chart = {
        "chart_id": "multiple_modulations_test",
        "sections": [{
            "section_id": "A",
            "bars": [
                {"bar_number": 1, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Cmaj7"},
                ]},
                {"bar_number": 2, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Dm7"},
                ]},
                {"bar_number": 3, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "G7"},
                ]},
                {"bar_number": 4, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Cmaj7"},
                ]},
                {"bar_number": 5, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Gmaj7"},
                ]},
                {"bar_number": 6, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Am7"},
                ]},
                {"bar_number": 7, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "D7"},
                ]},
                {"bar_number": 8, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Gmaj7"},
                ]},
                {"bar_number": 9, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Dmaj7"},
                ]},
                {"bar_number": 10, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Em7"},
                ]},
                {"bar_number": 11, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "A7"},
                ]},
                {"bar_number": 12, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Dmaj7"},
                ]},
            ],
        }],
    }

    progression = extract_chord_progression(chart)
    events = progression_to_harmonic_events(progression)

    candidate_keys = (
        CandidateKey("C", "major"),
        CandidateKey("G", "major"),
        CandidateKey("D", "major"),
    )

    regions = segment_tonal_regions(
        events,
        candidate_keys,
        boundary_penalty=2.0,
        minimum_region_duration=8.0,
    )

    assert len(regions) == 3

    assert regions[0].start_event_index == 0
    assert regions[0].end_event_index == 4
    assert regions[0].candidates[0].key == CandidateKey("C", "major")

    assert regions[1].start_event_index == 4
    assert regions[1].end_event_index == 8
    assert regions[1].candidates[0].key == CandidateKey("G", "major")

    assert regions[2].start_event_index == 8
    assert regions[2].end_event_index == 12
    assert regions[2].candidates[0].key == CandidateKey("D", "major")

def test_short_key_change_does_not_create_region():
    chart = {
        "chart_id": "short_key_change_test",
        "sections": [{
            "section_id": "A",
            "bars": [
                {"bar_number": 1, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Cmaj7"},
                ]},
                {"bar_number": 2, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Dm7"},
                ]},
                {"bar_number": 3, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "G7"},
                ]},
                {"bar_number": 4, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Cmaj7"},
                ]},
                {"bar_number": 5, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Dmaj7"},
                ]},
                {"bar_number": 6, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Cmaj7"},
                ]},
                {"bar_number": 7, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Dm7"},
                ]},
                {"bar_number": 8, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "G7"},
                ]},
                {"bar_number": 9, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Cmaj7"},
                ]},
            ],
        }],
    }

    progression = extract_chord_progression(chart)
    events = progression_to_harmonic_events(progression)

    candidate_keys = (
        CandidateKey("C", "major"),
        CandidateKey("D", "major"),
    )

    regions = segment_tonal_regions(
        events,
        candidate_keys,
        boundary_penalty=2.0,
        minimum_region_duration=8.0,
    )

    assert len(regions) == 1
    assert regions[0].start_event_index == 0
    assert regions[0].end_event_index == 9
    assert regions[0].candidates[0].key == CandidateKey("C", "major")

def test_retains_multiple_plausible_key_candidates():
    chart = {
        "chart_id": "ambiguous_key_test",
        "sections": [{
            "section_id": "A",
            "bars": [
                {"bar_number": 1, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Cmaj7"},
                ]},
                {"bar_number": 2, "chords": [
                    {"beat": 1, "duration": 4, "symbol": "Cmaj7"},
                ]},
            ],
        }],
    }

    progression = extract_chord_progression(chart)
    events = progression_to_harmonic_events(progression)

    candidate_keys = (
        CandidateKey("C", "major"),
        CandidateKey("G", "major"),
        CandidateKey("D", "major"),
    )

    regions = segment_tonal_regions(
        events,
        candidate_keys,
        boundary_penalty=2.0,
        minimum_region_duration=8.0,
    )

    assert len(regions) == 1

    plausible_keys = {
        hypothesis.key
        for hypothesis in regions[0].candidates
    }

    assert CandidateKey("C", "major") in plausible_keys
    assert CandidateKey("G", "major") in plausible_keys
    assert CandidateKey("D", "major") not in plausible_keys

@pytest.mark.parametrize(
    ("kwargs", "error_message"),
    [
        (
            {"boundary_penalty": -1.0},
            "boundary_penalty cannot be negative",
        ),
        (
            {"minimum_region_duration": 0.0},
            "minimum_region_duration must be positive",
        ),
        (
            {"candidate_score_tolerance": -0.1},
            "candidate_score_tolerance cannot be negative",
        ),
    ],
)
def test_segment_tonal_regions_rejects_invalid_parameters(
    kwargs,
    error_message,
):
    with pytest.raises(ValueError, match=error_message):
        segment_tonal_regions(
            events=(),
            candidate_keys=(),
            **kwargs,
        )

def test_analyse_harmonic_map_builds_complete_analysis():
    chart = {
        "chart_id": "harmonic_map_integration_test",
        "sections": [
            {
                "section_id": "A",
                "bars": [
                    {
                        "bar_number": 1,
                        "chords": [
                            {"beat": 1, "duration": 4, "symbol": "Dm7"},
                        ],
                    },
                ],
            },
        ],
    }

    progression = extract_chord_progression(chart)

    harmonic_map = analyse_harmonic_map(progression)

    assert harmonic_map.chart_id == "harmonic_map_integration_test"

    assert len(harmonic_map.events) == 1
    assert harmonic_map.events[0].symbol == "Dm7"

    # Every event should have compatibility scores for all 24 keys.
    assert len(harmonic_map.events[0].key_compatibilities) == 24

    # A single chord should still produce a tonal region.
    assert len(harmonic_map.tonal_regions) == 1

    # No dominant resolution is present in this progression.
    assert harmonic_map.dominant_resolutions == ()
    assert harmonic_map.resolution_aftermath == ()
    assert harmonic_map.tonicisations == ()

    # Segmentation alone must not imply confirmed modulation.
    assert harmonic_map.modulations == ()
    assert harmonic_map.modulation_assessments == ()

def test_confirms_persistent_modulation_with_cadential_support():
    c_major = CandidateKey("C", "major")
    g_major = CandidateKey("G", "major")

    previous_region = TonalRegion(
        start_event_index=0,
        end_event_index=4,
        candidates=(KeyHypothesis(c_major, 0.9),),
    )

    next_region = TonalRegion(
        start_event_index=4,
        end_event_index=8,
        candidates=(KeyHypothesis(g_major, 0.9),),
    )

    compatibility = ModulationEvidence(
        previous_key=c_major,
        next_key=g_major,
        previous_key_fit_change=-0.20,
        next_key_fit_change=0.20,
        relative_advantage_before=-0.20,
        relative_advantage_after=0.30,
        relative_advantage_change=0.50,
    )

    context = ModulationContextEvidence(
        compatibility=compatibility,
        dominant_resolution_indices=(6,),
        early_previous_key_fit=0.55,
        early_next_key_fit=0.60,
        late_previous_key_fit=0.35,
        late_next_key_fit=0.85,
    )

    assessment = assess_modulation_context(
        context,
        previous_region,
        next_region,
    )

    assert assessment.status == "confirmed"
    assert assessment.previous_key == c_major
    assert assessment.next_key == g_major

    assert "previous_key_fit_declines" in assessment.evidence
    assert "next_key_fit_improves" in assessment.evidence
    assert "dominant_resolution_to_new_tonic" in assessment.evidence
    assert (
        "new_key_remains_supported_in_later_harmony"
        in assessment.evidence
    )

def test_does_not_confirm_modulation_without_persistent_support():
    c_major = CandidateKey("C", "major")
    d_minor = CandidateKey("D", "minor")

    previous_region = TonalRegion(
        start_event_index=0,
        end_event_index=4,
        candidates=(KeyHypothesis(c_major, 0.9),),
    )

    next_region = TonalRegion(
        start_event_index=4,
        end_event_index=8,
        candidates=(KeyHypothesis(d_minor, 0.9),),
    )

    compatibility = ModulationEvidence(
        previous_key=c_major,
        next_key=d_minor,
        previous_key_fit_change=-0.20,
        next_key_fit_change=0.20,
        relative_advantage_before=-0.20,
        relative_advantage_after=0.30,
        relative_advantage_change=0.50,
    )

    context = ModulationContextEvidence(
        compatibility=compatibility,
        tonicisation_indices=(5,),
    )

    assessment = assess_modulation_context(
        context,
        previous_region,
        next_region,
    )

    # There is a strong apparent key change, but no evidence that
    # the new key persists into the later harmony.
    assert assessment.status == "possible"
    assert "tonicisation_towards_new_key" in assessment.evidence

def test_ambiguous_key_candidates_prevent_modulation_confirmation():
    c_major = CandidateKey("C", "major")
    g_major = CandidateKey("G", "major")

    previous_region = TonalRegion(
        start_event_index=0,
        end_event_index=4,
        candidates=(
            KeyHypothesis(c_major, 0.9),
            KeyHypothesis(g_major, 0.88),
        ),
    )

    next_region = TonalRegion(
        start_event_index=4,
        end_event_index=8,
        candidates=(
            KeyHypothesis(g_major, 0.9),
            KeyHypothesis(c_major, 0.88),
        ),
    )

    compatibility = ModulationEvidence(
        previous_key=c_major,
        next_key=g_major,
        previous_key_fit_change=-0.20,
        next_key_fit_change=0.20,
        relative_advantage_before=-0.20,
        relative_advantage_after=0.30,
        relative_advantage_change=0.50,
    )

    context = ModulationContextEvidence(
        compatibility=compatibility,
        dominant_resolution_indices=(6,),
        early_previous_key_fit=0.55,
        early_next_key_fit=0.60,
        late_previous_key_fit=0.35,
        late_next_key_fit=0.85,
    )

    assessment = assess_modulation_context(
        context,
        previous_region,
        next_region,
    )

    assert assessment.status == "possible"
    assert "both_leading_keys_remain_plausible" in assessment.evidence

def test_rejects_modulation_with_weak_compatibility_change():
    c_major = CandidateKey("C", "major")
    g_major = CandidateKey("G", "major")

    previous_region = TonalRegion(
        start_event_index=0,
        end_event_index=4,
        candidates=(KeyHypothesis(c_major, 0.9),),
    )

    next_region = TonalRegion(
        start_event_index=4,
        end_event_index=8,
        candidates=(KeyHypothesis(g_major, 0.9),),
    )

    compatibility = ModulationEvidence(
        previous_key=c_major,
        next_key=g_major,
        previous_key_fit_change=-0.01,
        next_key_fit_change=0.01,
        relative_advantage_before=-0.01,
        relative_advantage_after=0.01,
        relative_advantage_change=0.02,
    )

    context = ModulationContextEvidence(
        compatibility=compatibility,
    )

    assessment = assess_modulation_context(
        context,
        previous_region,
        next_region,
    )

    assert assessment.status == "not_modulation"

def test_analyse_modulation_assessments_handles_no_regions():
    assessments = analyse_modulation_assessments(
        events=(),
        tonal_regions=(),
        dominant_resolutions=(),
        tonicisations=(),
    )

    assert assessments == ()