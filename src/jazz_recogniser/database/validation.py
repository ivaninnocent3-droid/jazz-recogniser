
def validate_tune(tune: dict) -> list[str]:
    """Validate the structure of a tune database entry.

    Returns a list of errors. An empty list means the structure is valid.
    """
    errors = []

    # Check tune metadata
    for field in ("tune_id", "title", "composer", "charts"):
        if field not in tune:
            errors.append(f"Missing tune field: {field}")

    if errors:
        return errors

    if not isinstance(tune["charts"], list) or not tune["charts"]:
        return ["Tune must contain at least one chart"]

    chart_ids = set()

    for chart_index, chart in enumerate(tune["charts"]):
        chart_label = f"Chart {chart_index + 1}"

        for field in ("chart_id", "key", "time_signature", "sections"):
            if field not in chart:
                errors.append(f"{chart_label}: missing field '{field}'")

        if any(field not in chart for field in
               ("chart_id", "key", "time_signature", "sections")):
            continue

        # Check chart ID uniqueness
        chart_id = chart["chart_id"]

        if chart_id in chart_ids:
            errors.append(f"{chart_label}: duplicate chart ID '{chart_id}'")
        chart_ids.add(chart_id)

        # Check time signature
        time_signature = chart["time_signature"]

        if (
            not isinstance(time_signature, list)
            or len(time_signature) != 2
            or not all(isinstance(n, int) and not isinstance(n, bool) and n > 0
                       for n in time_signature)
        ):
            errors.append(f"{chart_label}: invalid time signature")
            continue

        numerator, denominator = time_signature
        bar_length = numerator * 4 / denominator

        if not isinstance(chart["sections"], list) or not chart["sections"]:
            errors.append(f"{chart_label}: must contain at least one section")
            continue

        expected_bar_number = 1

        for section_index, section in enumerate(chart["sections"]):
            section_label = f"{chart_label}, section {section_index + 1}"

            if "section_id" not in section or "bars" not in section:
                errors.append(f"{section_label}: missing section ID or bars")
                continue

            for bar in section["bars"]:
                if "bar_number" not in bar or "chords" not in bar:
                    errors.append(f"{section_label}: bar missing required fields")
                    continue

                if bar["bar_number"] != expected_bar_number:
                    errors.append(
                        f"{section_label}: expected bar {expected_bar_number}, "
                        f"got {bar['bar_number']}"
                    )

                expected_bar_number += 1

                if not isinstance(bar["chords"], list):
                    errors.append(
                        f"{section_label}, bar {bar['bar_number']}: "
                        "chords must be a list"
                    )
                    continue

                events = []

                for chord in bar["chords"]:
                    if not all(field in chord for field in
                               ("beat", "duration", "symbol")):
                        errors.append(
                            f"{section_label}, bar {bar['bar_number']}: "
                            "chord missing required fields"
                        )
                        continue

                    beat = chord["beat"]
                    duration = chord["duration"]

                    if (
                        not isinstance(beat, (int, float))
                        or isinstance(beat, bool)
                        or not isinstance(duration, (int, float))
                        or isinstance(duration, bool)
                        or beat < 1
                        or duration <= 0
                    ):
                        errors.append(
                            f"{section_label}, bar {bar['bar_number']}: "
                            "invalid chord position or duration"
                        )
                        continue

                    end_beat = beat + duration - 1

                    if end_beat > bar_length:
                        errors.append(
                            f"{section_label}, bar {bar['bar_number']}: "
                            "chord extends beyond the bar"
                        )

                    if not isinstance(chord["symbol"], str) or not chord["symbol"].strip():
                        errors.append(
                            f"{section_label}, bar {bar['bar_number']}: "
                            "invalid chord symbol"
                        )

                    events.append((beat, end_beat))

                # Check for overlapping chord events
                events.sort()

                for previous, current in zip(events, events[1:]):
                    if current[0] <= previous[1]:
                        errors.append(
                            f"{section_label}, bar {bar['bar_number']}: "
                            "overlapping chord events"
                        )

    return errors
