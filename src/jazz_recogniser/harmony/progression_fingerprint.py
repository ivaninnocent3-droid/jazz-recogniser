from collections import Counter

from jazz_recogniser.harmony.chord import parse_chord_symbol


def build_progression_fingerprint(chart: dict) -> dict:
    """Build a transposition-independent fingerprint from a database chart.

    Uses expanded_measures so that repeated measures are represented
    in the progression. Chords within each measure retain their order.
    """

    # Map original iReal symbols to the normalised symbols already
    # stored in the database.
    normalised_symbols = {}

    for section in chart["sections"]:
        for bar in section["bars"]:
            for chord_event in bar["chords"]:
                original = chord_event["symbol"]
                normalised = chord_event.get("normalised_symbol")

                if (
                    chord_event.get("parse_status") == "supported"
                    and normalised
                ):
                    normalised_symbols[original] = normalised

    events = []
    unsupported_symbols = []
    previous_root = None

    for measure_index, measure in enumerate(
        chart["expanded_measures"], start=1
    ):
        for chord_index, original_symbol in enumerate(measure):
            normalised = normalised_symbols.get(original_symbol)

            if normalised is None:
                unsupported_symbols.append(original_symbol)
                continue

            chord = parse_chord_symbol(normalised)

            movement = None

            if previous_root is not None:
                movement = (
                    chord.root_pitch_class - previous_root
                ) % 12

            events.append({
                "measure": measure_index,
                "chord_index": chord_index,
                "symbol": normalised,
                "root_pitch_class": chord.root_pitch_class,
                "quality": chord.quality,
                "extensions": list(chord.extensions),
                "alterations": list(chord.alterations),
                "is_altered": chord.is_altered,
                "root_movement": movement,
            })

            previous_root = chord.root_pitch_class

    # Root movement and chord-quality summaries.
    movements = [
        event["root_movement"]
        for event in events
        if event["root_movement"] is not None
    ]

    movement_counts = Counter(movements)
    quality_counts = Counter(
        event["quality"] for event in events
    )

    # Each transition records how we moved between two chords:
    # root interval, previous quality and next quality.
    transitions = []

    for previous, current in zip(events, events[1:]):
        transitions.append({
            "root_movement": current["root_movement"],
            "from_quality": previous["quality"],
            "to_quality": current["quality"],
        })

    # Count ordered motifs of 2, 3 and 4 consecutive transitions.
    motifs = []

    for length in (2, 3, 4):
        counts = Counter(
            tuple(
                (
                    transition["root_movement"],
                    transition["from_quality"],
                    transition["to_quality"],
                )
                for transition in transitions[start:start + length]
            )
            for start in range(len(transitions) - length + 1)
        )

        for pattern, count in counts.items():
            motifs.append({
                "length": length,
                "pattern": [
                    {
                        "root_movement": movement,
                        "from_quality": from_quality,
                        "to_quality": to_quality,
                    }
                    for movement, from_quality, to_quality in pattern
                ],
                "count": count,
            })

    motifs.sort(
        key=lambda motif: (
            motif["length"],
            -motif["count"],
            str(motif["pattern"]),
        )
    )

    return {
        "fingerprint_version": 1,
        "tune_id": chart.get("tune_id", chart.get("chart_id")),
        "event_count": len(events),
        "events": events,
        "root_movement_sequence": movements,
        "root_movement_counts": {
            interval: movement_counts.get(interval, 0)
            for interval in range(12)
        },
        "quality_counts": dict(sorted(quality_counts.items())),
        "transitions": transitions,
        "motifs": motifs,
        "unsupported_symbols": unsupported_symbols,
    }