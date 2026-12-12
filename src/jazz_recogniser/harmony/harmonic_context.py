from jazz_recogniser.harmony.chord import (
    chord_to_pitch_classes,
    parse_chord_symbol,
)

def classify_resolution(target_chord) -> str:
    """Classify a dominant resolution by its target chord quality."""

    if target_chord.quality in ("major", "major7"):
        return "major_tonic"

    if target_chord.quality in ("minor", "minor7"):
        return "minor_tonic"

    if target_chord.quality == "dominant7":
        return "dominant"

    return "other"

def detect_dominant_resolutions(progression: dict) -> list[dict]:
    """Detect dominant chords resolving through their guide tones."""

    events = progression["progression"]
    resolutions = []

    for current_index, (current, following) in enumerate(
        zip(events, events[1:])
    ):
        current_chord = parse_chord_symbol(current["symbol"])
        following_chord = parse_chord_symbol(following["symbol"])

        # Only consider dominant seventh chords.
        if current_chord.quality != "dominant7":
            continue

        target_root = following_chord.root_pitch_class

        # The dominant third and seventh should be:
        # one semitone below the target root, and five above it.
        leading_tone = (target_root - 1) % 12
        target_fourth = (target_root + 5) % 12

        current_pitch_classes = chord_to_pitch_classes(current_chord)

        if not {
            leading_tone,
            target_fourth,
        }.issubset(current_pitch_classes):
            continue

        root_motion = (
            target_root - current_chord.root_pitch_class
        ) % 12

        resolutions.append({
            "from": {
                "section_id": current["section_id"],
                "bar_number": current["bar_number"],
                "beat": current["beat"],
                "symbol": current["symbol"],
            },
            "to": {
                "section_id": following["section_id"],
                "bar_number": following["bar_number"],
                "beat": following["beat"],
                "symbol": following["symbol"],
            },
            "root_motion_semitones": root_motion,
            "resolution_type": classify_resolution(following_chord),
            "from_event_index": current_index,
            "to_event_index": current_index + 1,
        })

    return resolutions

def analyse_resolution_aftermath(
    progression: dict,
    resolutions: list[dict],
) -> list[dict]:
    """Analyse what happens after each dominant resolution."""

    events = progression["progression"]
    aftermath = []

    for resolution in resolutions:
        target_index = resolution["to_event_index"]
        last_target_index = target_index

        target_symbol = events[target_index]["symbol"]
        target_duration = events[target_index]["duration"]
        target_event_count = 1

        # Combine consecutive repetitions of the target chord.
        while (
            last_target_index + 1 < len(events)
            and events[last_target_index + 1]["symbol"] == target_symbol
        ):
            last_target_index += 1
            target_duration += events[last_target_index]["duration"]
            target_event_count += 1

        # Combine consecutive repetitions of the dominant chord.
        dominant_index = resolution["from_event_index"]
        dominant_symbol = events[dominant_index]["symbol"]
        dominant_duration = events[dominant_index]["duration"]

        while (
            dominant_index > 0
            and events[dominant_index - 1]["symbol"] == dominant_symbol
        ):
            dominant_index -= 1
            dominant_duration += events[dominant_index]["duration"]

        next_index = last_target_index + 1

        result = {
            "resolution": resolution,
            "target_duration": target_duration,
            "target_event_count": target_event_count,
            "following_chord": None,
            "dominant_duration": dominant_duration,
            "target_to_dominant_duration_ratio": (
                target_duration / dominant_duration
                if dominant_duration > 0
                else None
            ),
        }

        if next_index >= len(events):
            result["outcome"] = "no_following_chord"
            aftermath.append(result)
            continue

        following = events[next_index]

        result["following_chord"] = {
            "section_id": following["section_id"],
            "bar_number": following["bar_number"],
            "beat": following["beat"],
            "symbol": following["symbol"],
        }

        if any(
            next_resolution["from_event_index"] == last_target_index
            for next_resolution in resolutions
        ):
            result["outcome"] = "next_dominant_resolution"
        else:
            result["outcome"] = "moves_elsewhere"

        aftermath.append(result)

    # Combine consecutive repetitions of the dominant chord.
    dominant_index = resolution["from_event_index"]
    dominant_symbol = events[dominant_index]["symbol"]
    dominant_duration = events[dominant_index]["duration"]

    while (
        dominant_index > 0
        and events[dominant_index - 1]["symbol"] == dominant_symbol
    ):
        dominant_index -= 1
        dominant_duration += events[dominant_index]["duration"]

    return aftermath