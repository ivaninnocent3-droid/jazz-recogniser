from jazz_recogniser.harmony.chord import parse_chord_symbol
from jazz_recogniser.harmony.roman_numerals import (
    MAJOR_SCALE_INTERVALS,
    MINOR_SCALE_INTERVALS,
    build_scale_pitch_classes,
    chord_scale_compatibility,
    interpret_chord_in_key,
)
from dataclasses import dataclass
from jazz_recogniser.harmony.pitch import SHARP_NOTES

@dataclass(frozen=True)
class CandidateKey:
    """Represent a candidate tonal centre and mode."""

    tonic: str
    mode: str

    def __post_init__(self):
        if self.mode not in ("major", "minor"):
            raise ValueError(
                f"Unsupported key mode: {self.mode}"
            )

def generate_candidate_keys() -> tuple[CandidateKey, ...]:
    """Generate all 12 major and 12 minor candidate keys."""

    return tuple(
        CandidateKey(tonic=tonic, mode=mode)
        for tonic in SHARP_NOTES
        for mode in ("major", "minor")
    )

def score_progression_against_scale(
    progression: dict,
    tonic: str,
    scale_intervals: tuple[int, ...],
    scale_name: str = "major",
) -> dict:
    """Score every chord in a progression against a candidate scale."""

    scale_pitch_classes = build_scale_pitch_classes(
        tonic,
        scale_intervals,
    )

    scored_chords = []

    for event in progression["progression"]:
        chord = parse_chord_symbol(event["symbol"])

        compatibility = chord_scale_compatibility(
            chord,
            scale_pitch_classes,
        )
        interpretations = interpret_chord_in_key(
            chord,
            tonic,
            scale_pitch_classes,
            scale_name,
        )

        scored_chords.append({
            "section_id": event["section_id"],
            "bar_number": event["bar_number"],
            "beat": event["beat"],
            "duration": event["duration"],
            "symbol": event["symbol"],
            "compatibility": compatibility,
            "interpretations": [
                {
                    "roman_numeral": interpretation.roman_numeral,
                    "scale_name": interpretation.scale_name,
                    "interpretation_type": interpretation.interpretation_type,
                }
                for interpretation in interpretations
            ],
        })

    total_duration = sum(
        chord["duration"] for chord in scored_chords
    )

    duration_weighted_compatibility = (
        sum(
            chord["compatibility"] * chord["duration"]
            for chord in scored_chords
        ) / total_duration
        if total_duration > 0
        else None
    )

    return {
        "chart_id": progression["chart_id"],
        "tonic": tonic,
        "scale_name": scale_name,
        "chords": scored_chords,
        "duration_weighted_compatibility": duration_weighted_compatibility,
    }

def score_progression_against_candidate_keys(
    progression: dict,
    candidate_tonics: tuple[str, ...],
) -> list[dict]:
    """Score a progression against multiple candidate major keys."""

    results = []

    for tonic in candidate_tonics:
        result = score_progression_against_scale(
            progression,
            tonic,
            MAJOR_SCALE_INTERVALS,
            "major",
        )

        results.append(result)

    return results

def score_progression_against_minor_key(
    progression: dict,
    tonic: str,
) -> list[dict]:
    """Score a progression against all three forms of a candidate minor key."""

    results = []

    for scale_name, scale_intervals in MINOR_SCALE_INTERVALS.items():
        result = score_progression_against_scale(
            progression,
            tonic,
            scale_intervals,
            scale_name,
        )

        results.append(result)

    return results

def score_progression_against_candidate_key(
    progression: dict,
    candidate_key: CandidateKey,
) -> dict:
    """Score a progression against one candidate tonal centre."""

    if candidate_key.mode == "major":
        result = score_progression_against_scale(
            progression,
            candidate_key.tonic,
            MAJOR_SCALE_INTERVALS,
            "major",
        )
        result["mode"] = "major"
        return result

    scale_results = score_progression_against_minor_key(
        progression,
        candidate_key.tonic,
    )

    scored_chords = []

    for chord_index in range(len(progression["progression"])):
        variants = [
            result["chords"][chord_index]
            for result in scale_results
        ]

        scale_compatibilities = {
            result["scale_name"]: result["chords"][chord_index]["compatibility"]
            for result in scale_results
        }

        interpretations = [
            interpretation
            for variant in variants
            for interpretation in variant["interpretations"]
        ]

        scored_chords.append({
            **variants[0],
            "compatibility": max(scale_compatibilities.values()),
            "scale_compatibilities": scale_compatibilities,
            "interpretations": interpretations,
        })

    total_duration = sum(
        chord["duration"] for chord in scored_chords
    )

    duration_weighted_compatibility = (
        sum(
            chord["compatibility"] * chord["duration"]
            for chord in scored_chords
        ) / total_duration
        if total_duration > 0
        else None
    )

    return {
        "chart_id": progression["chart_id"],
        "tonic": candidate_key.tonic,
        "mode": "minor",
        "scale_name": "minor",
        "chords": scored_chords,
        "duration_weighted_compatibility": duration_weighted_compatibility,
    }

def score_progression_against_keys(
    progression: dict,
    candidate_keys: tuple[CandidateKey, ...],
) -> list[dict]:
    """Score a progression against multiple major and minor keys."""

    return [
        score_progression_against_candidate_key(
            progression,
            candidate_key,
        )
        for candidate_key in candidate_keys
    ]