
from jazz_recogniser.harmony.chord import (
    parse_chord_symbol,
    chord_to_pitch_classes,
)


def extract_chord_progression(chart: dict) -> dict:
    """Extract an ordered, detailed chord progression from a chart.

    The original chart is not modified.
    """
    progression = []

    for section in chart["sections"]:
        for bar in section["bars"]:
            for chord_event in bar["chords"]:
                symbol = chord_event["symbol"]

                chord = parse_chord_symbol(symbol)
                pitch_classes = chord_to_pitch_classes(chord)

                progression.append({
                    "section_id": section["section_id"],
                    "bar_number": bar["bar_number"],
                    "beat": chord_event["beat"],
                    "duration": chord_event["duration"],
                    "symbol": symbol,
                    "root": chord.root,
                    "root_pitch_class": chord.root_pitch_class,
                    "quality": chord.quality,
                    "alterations": chord.alterations,
                    "pitch_classes": pitch_classes,
                    "extensions": chord.extensions,
                    "bass": chord.bass,
                    "is_altered": chord.is_altered,
                })

    return {
        "chart_id": chart["chart_id"],
        "progression": progression,
    }
