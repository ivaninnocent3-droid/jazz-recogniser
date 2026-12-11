
from jazz_recogniser.harmony.chord import (
    parse_chord_symbol,
    chord_to_pitch_classes,
)


def analyse_chart_harmony(chart: dict) -> dict:
    """Create a separate harmonic analysis of a chart.

    The original chart is not modified.
    """
    analysed_sections = []

    for section in chart["sections"]:
        analysed_bars = []

        for bar in section["bars"]:
            analysed_chords = []

            for chord_event in bar["chords"]:
                symbol = chord_event["symbol"]

                chord = parse_chord_symbol(symbol)
                pitch_classes = chord_to_pitch_classes(chord)

                analysed_chords.append({
                    "beat": chord_event["beat"],
                    "duration": chord_event["duration"],
                    "symbol": symbol,
                    "root": chord.root,
                    "root_pitch_class": chord.root_pitch_class,
                    "quality": chord.quality,
                    "alterations": chord.alterations,
                    "pitch_classes": pitch_classes,
                })

            analysed_bars.append({
                "bar_number": bar["bar_number"],
                "chords": analysed_chords,
            })

        analysed_sections.append({
            "section_id": section["section_id"],
            "bars": analysed_bars,
        })

    return {
        "chart_id": chart["chart_id"],
        "sections": analysed_sections,
    }
