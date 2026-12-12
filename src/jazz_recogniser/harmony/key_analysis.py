from jazz_recogniser.harmony.chord import parse_chord_symbol
from jazz_recogniser.harmony.roman_numerals import (
    MAJOR_SCALE_INTERVALS,
    build_scale_pitch_classes,
    chord_scale_compatibility,
    interpret_chord_in_key,
    interpret_chord_in_minor_key,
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

