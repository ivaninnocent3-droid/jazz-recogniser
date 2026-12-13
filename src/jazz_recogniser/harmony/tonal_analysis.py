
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



def _classify_resolution(
    progression: list[dict[str, Any]],
    target_index: int,
    target_root: int,
    target_mode: str,
    home_scale: frozenset[int],
) -> tuple[str, float, int]:
    """
    Classify a dominant resolution as a tonicisation or possible
    modulation.

    A modulation requires:
    - Sustained harmonic support for the target scale.
    - Evidence distinguishing the target scale from the home scale.
    - A subsequent dominant-to-tonic cadence reinforcing the
      proposed new tonal centre.
    """

    target_scale = _scale_for(target_root, target_mode)

    # Inspect up to nine chord events, starting at the resolution.
    window = progression[target_index:target_index + 9]

    first_bar = window[0].get("bar_number", 1)
    last_bar = window[-1].get("bar_number", first_bar)
    duration = max(1, last_bar - first_bar + 1)

    if len(window) < 3:
        return "tonicisation", 0.70, duration

    fitting_chords = sum(
        _chord_fits_scale(chord, target_scale)
        for chord in window
    )

    fit_ratio = fitting_chords / len(window)

    has_new_key_evidence = _has_target_key_evidence(
        window,
        target_scale,
        home_scale,
    )

    # Look for a later V-I cadence into the same target key.
    # The original resolution itself does not count.
    reinforcing_cadence = False

    search_end = min(
        target_index + len(window),
        len(progression) - 1,
    )

    for index in range(target_index + 1, search_end):
        dominant = progression[index]
        resolution = progression[index + 1]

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

    if (
        duration >= 3
        and fit_ratio >= 0.70
        and has_new_key_evidence
        and reinforcing_cadence
    ):
        strength = min(
            0.95,
            0.75 + 0.20 * fit_ratio,
        )

        return "modulation", strength, duration

    # Otherwise retain the event as a tonicisation.
    strength = 0.70

    if fit_ratio >= 0.75:
        strength += 0.10

    if has_new_key_evidence:
        strength += 0.05

    return "tonicisation", min(strength, 0.90), duration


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
    }
