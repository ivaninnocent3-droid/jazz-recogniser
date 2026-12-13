
from __future__ import annotations

import re
from typing import Any

from jazz_recogniser.harmony.pitch import (
    note_to_pitch_class,
    pitch_class_to_note,
)


MAJOR_SCALE = frozenset({0, 2, 4, 5, 7, 9, 11})
MINOR_SCALE = frozenset({0, 2, 3, 5, 7, 8, 10})


def _parse_key(key: str | None) -> tuple[int, str] | None:
    """Parse a supplied key into pitch class and mode."""

    if not isinstance(key, str):
        return None

    match = re.fullmatch(
        r"\s*([A-Ga-g][#b]?)\s*(minor|min|m|major|maj)?\s*",
        key,
        flags=re.IGNORECASE,
    )

    if not match:
        return None

    note, mode_text = match.groups()

    mode = (
        "minor"
        if mode_text and mode_text.lower() in {"minor", "min", "m"}
        else "major"
    )

    try:
        return note_to_pitch_class(note), mode
    except ValueError:
        return None


def _scale_for(root: int, mode: str) -> frozenset[int]:
    """Return the pitch classes belonging to a major or minor scale."""

    intervals = MINOR_SCALE if mode == "minor" else MAJOR_SCALE

    return frozenset(
        (root + interval) % 12
        for interval in intervals
    )


def _target_mode(chord: dict[str, Any]) -> str:
    """Estimate the target key mode from its tonic chord."""

    quality = str(chord.get("quality", ""))

    if quality in {
        "minor",
        "minor6",
        "minor7",
        "minor_major7",
        "half_diminished7",
        "diminished",
        "diminished7",
    }:
        return "minor"

    return "major"


def _is_dominant_seventh(chord: dict[str, Any]) -> bool:
    """Identify dominant-seventh harmony, including altered dominants."""

    return chord.get("quality") == "dominant7"

def _is_tonic_chord(chord: dict[str, Any]) -> bool:
    """Check whether a chord can provide convincing tonic evidence."""

    return chord.get("quality") in {
        "major",
        "major6",
        "major7",
        "minor",
        "minor6",
        "minor7",
        "minor_major7",
    }



def _chord_fits_scale(
    chord: dict[str, Any],
    scale: frozenset[int],
) -> bool:
    """Check whether all chord tones belong to a candidate scale."""

    pitches = chord.get("pitch_classes", [])

    return bool(pitches) and all(
        pitch in scale
        for pitch in pitches
    )


def _has_target_key_evidence(
    chords: list[dict[str, Any]],
    target_scale: frozenset[int],
    home_scale: frozenset[int],
) -> bool:
    """
    Look for notes supporting the target key that are outside
    the original home-key scale.
    """

    for chord in chords:
        for pitch in chord.get("pitch_classes", []):
            if pitch in target_scale and pitch not in home_scale:
                return True

    return False


def analyse_tonic_centre_support(
    progression: list[dict[str, Any]],
    home_root: int,
    home_mode: str,
    target_root: int,
    target_mode: str,
    start_bar: int,
    end_bar: int,
) -> dict[str, Any]:
    """
    Compare evidence for a proposed target tonic against the
    original home tonic over a specified bar range.

    This is diagnostic only. It does not classify modulations.
    """

    if end_bar < start_bar:
        raise ValueError("end_bar must not precede start_bar")

    home_scale = _scale_for(home_root, home_mode)
    target_scale = _scale_for(target_root, target_mode)

    chords_by_bar: dict[int, list[dict[str, Any]]] = {
        bar: []
        for bar in range(start_bar, end_bar + 1)
    }

    for chord in progression:
        bar = chord.get("bar_number")

        if bar in chords_by_bar:
            chords_by_bar[bar].append(chord)

    target_cadences = []
    home_cadences = []

    for index in range(len(progression) - 1):
        dominant = progression[index]
        resolution = progression[index + 1]

        dominant_bar = dominant.get("bar_number")
        resolution_bar = resolution.get("bar_number")

        if (
            dominant_bar not in chords_by_bar
            or resolution_bar not in chords_by_bar
        ):
            continue

        if not _is_dominant_seventh(dominant):
            continue

        destination = (
            dominant["root_pitch_class"] + 5
        ) % 12

        if (
            resolution["root_pitch_class"] != destination
            or not _is_tonic_chord(resolution)
        ):
            continue

        cadence = {
            "dominant": dominant.get("symbol"),
            "resolution": resolution.get("symbol"),
            "bar": resolution_bar,
        }

        if destination == target_root:
            target_cadences.append(cadence)

        if destination == home_root:
            home_cadences.append(cadence)

    per_bar = []

    for bar, chords in chords_by_bar.items():
        target_tonics = [
            chord.get("symbol")
            for chord in chords
            if (
                chord["root_pitch_class"] == target_root
                and _is_tonic_chord(chord)
            )
        ]

        home_tonics = [
            chord.get("symbol")
            for chord in chords
            if (
                chord["root_pitch_class"] == home_root
                and _is_tonic_chord(chord)
            )
        ]

        target_fit = (
            sum(
                _chord_fits_scale(chord, target_scale)
                for chord in chords
            ) / len(chords)
            if chords else None
        )

        home_fit = (
            sum(
                _chord_fits_scale(chord, home_scale)
                for chord in chords
            ) / len(chords)
            if chords else None
        )

        per_bar.append({
            "bar": bar,
            "chords": [
                chord.get("symbol")
                for chord in chords
            ],
            "target_tonics": target_tonics,
            "home_tonics": home_tonics,
            "target_scale_fit": (
                round(target_fit, 3)
                if target_fit is not None else None
            ),
            "home_scale_fit": (
                round(home_fit, 3)
                if home_fit is not None else None
            ),
        })

    return {
        "target_key": {
            "pitch_class": target_root,
            "mode": target_mode,
        },
        "home_key": {
            "pitch_class": home_root,
            "mode": home_mode,
        },
        "target_tonic_bars": sum(
            bool(bar["target_tonics"])
            for bar in per_bar
        ),
        "home_tonic_bars": sum(
            bool(bar["home_tonics"])
            for bar in per_bar
        ),
        "target_cadence_count": len(target_cadences),
        "home_cadence_count": len(home_cadences),
        "target_cadences": target_cadences,
        "home_cadences": home_cadences,
        "per_bar": per_bar,
    }



def _classify_resolution(
    progression: list[dict[str, Any]],
    target_index: int,
    target_root: int,
    target_mode: str,
    home_scale: frozenset[int],
    home_root: int,
    home_mode: str,
) -> tuple[str, float, int]:
    """
    Classify a dominant resolution using scale fit and competing
    tonic-centre evidence over a four-bar window.
    """

    if not progression or target_index >= len(progression):
        return "tonicisation", 0.70, 1

    target_scale = _scale_for(target_root, target_mode)

    first_bar = progression[target_index].get("bar_number", 1)
    window_end_bar = first_bar + 3

    window = [
        chord
        for chord in progression[target_index:]
        if first_bar <= chord.get("bar_number", first_bar)
        <= window_end_bar
    ]

    if not window:
        return "tonicisation", 0.70, 1

    last_bar = max(
        chord.get("bar_number", first_bar)
        for chord in window
    )

    duration = last_bar - first_bar + 1

    # Give each bar equal importance.
    chords_by_bar: dict[int, list[dict[str, Any]]] = {}

    for chord in window:
        bar = chord.get("bar_number", first_bar)
        chords_by_bar.setdefault(bar, []).append(chord)

    bar_fit_ratios = []

    for bar_chords in chords_by_bar.values():
        fitting = sum(
            _chord_fits_scale(chord, target_scale)
            for chord in bar_chords
        )

        bar_fit_ratios.append(
            fitting / len(bar_chords)
        )

    fit_ratio = (
        sum(bar_fit_ratios) / len(bar_fit_ratios)
        if bar_fit_ratios
        else 0.0
    )

    has_new_key_evidence = _has_target_key_evidence(
        window,
        target_scale,
        home_scale,
    )

    # Compare the number of bars supporting each tonic centre.
    tonic_support = analyse_tonic_centre_support(
        progression=progression,
        home_root=home_root,
        home_mode=home_mode,
        target_root=target_root,
        target_mode=target_mode,
        start_bar=first_bar,
        end_bar=window_end_bar,
    )

    target_tonic_bars = tonic_support["target_tonic_bars"]
    home_tonic_bars = tonic_support["home_tonic_bars"]

    # Look for a later V-I cadence into the target key.
    # The original resolution does not count.
    reinforcing_cadence = False

    for index in range(target_index + 1, len(progression) - 1):
        dominant = progression[index]
        resolution = progression[index + 1]

        dominant_bar = dominant.get("bar_number", first_bar)
        resolution_bar = resolution.get("bar_number", first_bar)

        if dominant_bar > window_end_bar:
            break

        if resolution_bar > window_end_bar:
            continue

        if not _is_dominant_seventh(dominant):
            continue

        expected_root = (
            dominant["root_pitch_class"] + 5
        ) % 12

        if expected_root != target_root:
            continue

        if resolution["root_pitch_class"] != target_root:
            continue

        if not _is_tonic_chord(resolution):
            continue

        reinforcing_cadence = True
        break

    # A modulation needs sustained target tonic support that
    # outweighs the original home tonic.
    if (
        duration >= 3
        and fit_ratio >= 0.70
        and has_new_key_evidence
        and reinforcing_cadence
        and target_tonic_bars >= 3
        and target_tonic_bars > home_tonic_bars
    ):
        strength = min(
            0.95,
            0.75 + 0.20 * fit_ratio,
        )

        return "modulation", strength, duration

    strength = 0.70

    if fit_ratio >= 0.75:
        strength += 0.10

    if has_new_key_evidence:
        strength += 0.05

    return "tonicisation", min(strength, 0.90), duration



def extract_tonal_episodes(
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Group nearby modulation events into tonal episodes.

    Events are grouped when they target the same pitch class and
    mode, and the gap from the previous supporting event is no
    greater than four bars.

    start_bar and end_bar mark the first and last detected
    supporting cadences, not the full duration of the new key.
    """

    modulation_events = sorted(
        (
            event
            for event in events
            if event.get("type") == "modulation"
        ),
        key=lambda event: event["bar_number"],
    )

    episodes = []

    for event in modulation_events:
        event_bar = event["bar_number"]

        if (
            episodes
            and event["target_pitch_class"]
                == episodes[-1]["target_pitch_class"]
            and event["target_mode"]
                == episodes[-1]["target_mode"]
            and event_bar - episodes[-1]["end_bar"] <= 4
        ):
            episode = episodes[-1]

            episode["events"].append(event)
            episode["positions"].append(event["position"])
            episode["end_bar"] = event_bar
            episode["event_count"] += 1

        else:
            episodes.append({
                "target_key": event["target_key"],
                "target_pitch_class": event["target_pitch_class"],
                "target_mode": event["target_mode"],
                "start_bar": event_bar,
                "end_bar": event_bar,
                "event_count": 1,
                "events": [event],
                "positions": [event["position"]],
            })

            if "relative_interval" in event:
                episodes[-1]["relative_interval"] = event["relative_interval"]

    return episodes


def extract_tonicisation_episodes(
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Group repeated tonicisation detections into episodes.

    Two consecutive detections are grouped when they target the
    same relative key and mode, and the later detection falls
    inside the previous event's evidence window.

    This avoids treating overlapping detections as independent
    visits to a tonal centre.
    """

    tonicisation_events = sorted(
        (
            event
            for event in events
            if event.get("type") == "tonicisation"
        ),
        key=lambda event: event["bar_number"],
    )

    episodes = []

    for event in tonicisation_events:
        event_bar = event["bar_number"]

        if episodes:
            previous_episode = episodes[-1]
            previous_event = previous_episode["events"][-1]

            same_target = (
                event["relative_interval"]
                == previous_episode["relative_interval"]
                and event["target_mode"]
                == previous_episode["target_mode"]
            )

            gap = event_bar - previous_event["bar_number"]
            previous_duration = previous_event.get("duration_bars", 0)

            if same_target and gap < previous_duration:
                previous_episode["events"].append(event)
                previous_episode["positions"].append(event["position"])
                previous_episode["end_bar"] = event_bar
                previous_episode["event_count"] += 1
                continue

        episode = {
            "target_key": event["target_key"],
            "target_pitch_class": event["target_pitch_class"],
            "target_mode": event["target_mode"],
            "relative_interval": event["relative_interval"],
            "start_bar": event_bar,
            "end_bar": event_bar,
            "event_count": 1,
            "events": [event],
            "positions": [event["position"]],
        }
        episodes.append(episode)

    return episodes


def analyse_tonal_journey(
    progression: list[dict[str, Any]],
    home_key: str | None,
    bar_count: int,
) -> dict[str, Any]:
    """
    Detect secondary-dominant tonicisations and possible modulations.

    A candidate event is identified when a dominant seventh chord
    resolves up a perfect fourth (down a perfect fifth) to a chord
    on a different root from the supplied home key.

    Event positions are normalised across the tune, making the
    resulting representation independent of absolute key and
    approximately independent of tune length.
    """

    parsed_key = _parse_key(home_key)

    if parsed_key is None:
        return {
            "status": "unknown_home_key",
            "home_key": None,
            "events": [],
            "episodes": [],
            "tonicisation_episodes": [],
        }

    home_pitch_class, home_mode = parsed_key
    home_scale = _scale_for(home_pitch_class, home_mode)

    events = []

    for index in range(len(progression) - 1):
        dominant = progression[index]
        target = progression[index + 1]

        if not _is_dominant_seventh(dominant):
            continue

        dominant_root = dominant["root_pitch_class"]
        target_root = target["root_pitch_class"]

        # A dominant resolves to a root a perfect fourth above it.
        expected_target = (dominant_root + 5) % 12

        if target_root != expected_target:
            continue

        # The destination must be a plausible tonic chord.
        # A dominant seventh resolving to another dominant seventh
        # is part of a dominant chain, not sufficient tonic evidence.
        if not _is_tonic_chord(target):
            continue

        # Ordinary V7-I cadences are not treated as new tonal centres.
        if target_root == home_pitch_class:
            continue

        target_mode = _target_mode(target)

        event_type, strength, duration = _classify_resolution(
            progression,
            index + 1,
            target_root,
            target_mode,
            home_scale,
            home_pitch_class,
            home_mode,
        )

        bar_number = target.get("bar_number", 1)

        position = (
            (bar_number - 1) / max(bar_count - 1, 1)
        )

        events.append({
            "type": event_type,
            "target_key": pitch_class_to_note(target_root),
            "target_pitch_class": target_root,
            "target_mode": target_mode,
            "relative_interval": (
                target_root - home_pitch_class
            ) % 12,
            "bar_number": bar_number,
            "position": round(position, 4),
            "duration_bars": duration,
            "strength": round(strength, 4),
            "dominant_symbol": dominant.get("symbol"),
            "resolution_symbol": target.get("symbol"),
        })

    return {
        "status": "analysed",
        "home_key": {
            "note": pitch_class_to_note(home_pitch_class),
            "pitch_class": home_pitch_class,
            "mode": home_mode,
        },
        "events": events,
        "episodes": extract_tonal_episodes(events),
        "tonicisation_episodes": extract_tonicisation_episodes(events),
    }
