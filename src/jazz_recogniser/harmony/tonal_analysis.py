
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

    # iReal charts commonly use a trailing hyphen to denote minor,
    # e.g. "F-" for F minor and "Eb-" for E-flat minor.
    match = re.fullmatch(
        r"\s*([A-Ga-g][#b]?)\s*(minor|min|m|major|maj|-)?\s*",
        key,
        flags=re.IGNORECASE,
    )

    if not match:
        return None

    note, mode_text = match.groups()

    mode = (
        "minor"
        if mode_text and mode_text.lower() in {"minor", "min", "m", "-"}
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


def _count_repeated_minor_ii_v_i(
    progression: list[dict[str, Any]],
    target_index: int,
    target_root: int,
) -> int:
    """Count repeated minor iiø–V–i patterns near a target resolution."""

    tonic_bars = set()

    for index in range(len(progression) - 2):
        supertonic, dominant, tonic = progression[index:index + 3]

        # iiø must be two semitones above the proposed tonic.
        if supertonic.get("root_pitch_class") != (target_root + 2) % 12:
            continue

        if supertonic.get("quality") != "half_diminished7":
            continue

        # V must be a dominant seventh on the fifth degree.
        if dominant.get("root_pitch_class") != (target_root + 7) % 12:
            continue

        if not _is_dominant_seventh(dominant):
            continue

        # i must be a minor tonic chord.
        if tonic.get("root_pitch_class") != target_root:
            continue

        if tonic.get("quality") not in {
            "minor",
            "minor6",
            "minor7",
            "minor_major7",
        }:
            continue

        # Keep the three chords musically adjacent.
        bars = [
            supertonic.get("bar_number"),
            dominant.get("bar_number"),
            tonic.get("bar_number"),
        ]

        if not all(isinstance(bar, int) for bar in bars):
            continue

        if bars[1] - bars[0] not in (0, 1):
            continue

        if bars[2] - bars[1] not in (0, 1):
            continue

        tonic_bars.add(bars[2])

    if not tonic_bars:
        return 0

    event_bar = progression[target_index].get("bar_number")

    if not isinstance(event_bar, int):
        return 0

    # Count distinct tonic resolutions within four bars of this event.
    return sum(
        abs(bar - event_bar) <= 4
        for bar in tonic_bars
    )


def _functions_as_home_key_predominant(
    progression: list[dict[str, Any]],
    target_index: int,
    target_root: int,
    target_mode: str,
    home_root: int,
    home_mode: str,
    minimum_occurrences: int = 1,
) -> bool:
    """
    Detect when a proposed minor tonic repeatedly functions
    as the supertonic (ii) of the original major home key.

    Requires at least two distinct occurrences of the target
    chord followed by the home-key dominant and resolution.

    This avoids classifying an isolated secondary-dominant
    resolution as ordinary home-key predominant function.
    """

    if home_mode != "major" or target_mode != "minor":
        return False

    expected_supertonic = (home_root + 2) % 12

    if target_root != expected_supertonic:
        return False

    if target_index < 0 or target_index >= len(progression):
        return False

    home_dominant_root = (home_root + 7) % 12
    home_scale = _scale_for(home_root, home_mode)

    matching_bars = set()

    for index in range(len(progression) - 2):
        target = progression[index]
        home_dominant = progression[index + 1]
        resolution = progression[index + 2]

        if target.get("root_pitch_class") != target_root:
            continue

        if not _is_tonic_chord(target):
            continue

        if not _is_dominant_seventh(home_dominant):
            continue

        if (
            home_dominant.get("root_pitch_class")
            != home_dominant_root
        ):
            continue

        if not _chord_fits_scale(resolution, home_scale):
            continue

        target_bar = target.get("bar_number")
        dominant_bar = home_dominant.get("bar_number")
        resolution_bar = resolution.get("bar_number")

        if all(
            isinstance(bar, int) and not isinstance(bar, bool)
            for bar in (target_bar, dominant_bar, resolution_bar)
        ):
            if dominant_bar - target_bar not in (0, 1):
                continue

            if resolution_bar - dominant_bar not in (0, 1):
                continue

            matching_bars.add(target_bar)
        else:
            matching_bars.add(index)

    # The specific target event must itself participate in
    # a home-key ii-V-I pattern.
    target_bar = progression[target_index].get("bar_number")

    target_is_matching = (
        target_bar in matching_bars
        if isinstance(target_bar, int)
        and not isinstance(target_bar, bool)
        else target_index in matching_bars
    )

    return (
        target_is_matching
        and len(matching_bars) >= minimum_occurrences
    )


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


def infer_home_key(
    progression: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """
    Infer a home key conservatively from a chord progression.

    This is intended as a fallback when a chart does not provide
    a key. It returns None when the evidence is insufficient or
    ambiguous.

    The confidence value is a heuristic ranking score, not a
    calibrated probability.
    """

    if not progression:
        return None

    chords_by_bar: dict[int, list[dict[str, Any]]] = {}

    for chord in progression:
        bar = chord.get("bar_number")

        if isinstance(bar, int):
            chords_by_bar.setdefault(bar, []).append(chord)

    if not chords_by_bar:
        return None

    occupied_bars = sorted(chords_by_bar)
    total_bars = len(occupied_bars)

    first_bar = occupied_bars[0]
    last_bar = occupied_bars[-1]

    candidates = []

    major_qualities = {
        "major",
        "major6",
        "major7",
    }

    minor_qualities = {
        "minor",
        "minor6",
        "minor7",
        "minor_major7",
    }

    for root in range(12):
        for mode in ("major", "minor"):

            tonic_qualities = (
                major_qualities
                if mode == "major"
                else minor_qualities
            )

            scale = _scale_for(root, mode)

            tonic_bars = set()

            for bar, chords in chords_by_bar.items():
                if any(
                    chord.get("root_pitch_class") == root
                    and chord.get("quality") in tonic_qualities
                    for chord in chords
                ):
                    tonic_bars.add(bar)

            tonic_coverage = len(tonic_bars) / total_bars

            # A single tonic chord, even when preceded by its dominant,
            # is insufficient to establish the tune's home key.
            if len(tonic_bars) < 2:
                continue

            # Give every occupied bar equal importance.
            bar_fit_ratios = []

            for chords in chords_by_bar.values():
                bar_fit_ratios.append(
                    sum(
                        _chord_fits_scale(chord, scale)
                        for chord in chords
                    ) / len(chords)
                )

            scale_fit = sum(bar_fit_ratios) / len(bar_fit_ratios)

            # Count dominant seventh chords resolving to the
            # candidate tonic.
            cadence_count = 0

            for dominant, resolution in zip(
                progression,
                progression[1:],
            ):
                if not _is_dominant_seventh(dominant):
                    continue

                expected_root = (
                    dominant["root_pitch_class"] + 5
                ) % 12

                if expected_root != root:
                    continue

                if resolution.get("root_pitch_class") != root:
                    continue

                if resolution.get("quality") not in tonic_qualities:
                    continue

                cadence_count += 1

            cadence_support = min(cadence_count / 2, 1.0)

            boundary_support = (
                int(first_bar in tonic_bars)
                + int(last_bar in tonic_bars)
            ) / 2

            score = (
                0.55 * tonic_coverage
                + 0.20 * scale_fit
                + 0.15 * cadence_support
                + 0.10 * boundary_support
            )

            candidates.append({
                "pitch_class": root,
                "note": pitch_class_to_note(root),
                "mode": mode,
                "score": score,
                "tonic_bar_coverage": tonic_coverage,
                "scale_fit": scale_fit,
                "cadence_count": cadence_count,
                "boundary_support": boundary_support,
            })

    if not candidates:
        return None

    candidates.sort(
        key=lambda candidate: candidate["score"],
        reverse=True,
    )

    best = candidates[0]

    second_score = (
        candidates[1]["score"]
        if len(candidates) > 1
        else 0.0
    )

    margin = best["score"] - second_score

    # Conservative acceptance criteria.
    if best["tonic_bar_coverage"] < 0.25:
        return None

    if best["score"] < 0.35:
        return None

    if margin < 0.12:
        return None

    return {
        **best,
        "margin": margin,
    }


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
) -> tuple[str, float, int, dict[str, Any]]:
    """
    Classify a dominant resolution using evidence of a new
    tonic centre over a four-bar window.

    Distinguishes:
    - isolated_cadence
    - supported_tonicisation
    - sustained_modulation

    The event type remains tonicisation or modulation for
    compatibility with existing episode extraction.
    """

    if not progression or target_index >= len(progression):
        return (
            "tonicisation",
            0.70,
            1,
            {
                "evidence_level": "isolated_cadence",
                "evidence_score": 0.0,
                "target_tonic_bars": 0,
                "home_tonic_bars": 0,
                "target_scale_fit": 0.0,
                "has_new_key_evidence": False,
                "reinforcing_cadence": False,
            },
        )

    repeated_minor_ii_v_i_count = _count_repeated_minor_ii_v_i(
        progression=progression,
        target_index=target_index,
        target_root=target_root,
    )

    has_repeated_minor_ii_v_i = repeated_minor_ii_v_i_count >= 2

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
        return (
            "tonicisation",
            0.70,
            1,
            {
                "evidence_level": "isolated_cadence",
                "evidence_score": 0.0,
                "target_tonic_bars": 0,
                "home_tonic_bars": 0,
                "target_scale_fit": 0.0,
                "has_new_key_evidence": False,
                "reinforcing_cadence": False,
            },
        )

    last_bar = max(
        chord.get("bar_number", first_bar)
        for chord in window
    )

    duration = last_bar - first_bar + 1

    chords_by_bar: dict[int, list[dict[str, Any]]] = {}

    for chord in window:
        bar = chord.get("bar_number", first_bar)
        chords_by_bar.setdefault(bar, []).append(chord)

    # Equal importance for every occupied bar.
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


    # Check whether the proposed tonic is actually functioning
    # as a predominant chord in the original home key.
    functions_as_home_predominant = (
        _functions_as_home_key_predominant(
            progression=progression,
            target_index=target_index,
            target_root=target_root,
            target_mode=target_mode,
            home_root=home_root,
            home_mode=home_mode,
            minimum_occurrences=2,
        )
    )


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

    # A modulation needs sustained tonic-centre support,
    # new-key evidence and a reinforcing cadence.

    is_modulation = (
        duration >= 3
        and fit_ratio >= 0.70
        and has_new_key_evidence
        and reinforcing_cadence
        and target_tonic_bars >= 3
        and target_tonic_bars > home_tonic_bars
        and not functions_as_home_predominant
    )


    # A supported tonicisation needs more than one isolated
    # dominant resolution.


    is_supported_tonicisation = (
        (
            reinforcing_cadence
            and fit_ratio >= 0.60
            and (
                has_new_key_evidence
                or target_tonic_bars >= 1
            )
        )
        or (
            target_mode == "minor"
            and has_repeated_minor_ii_v_i
        )
    )




    evidence_score = (
        0.40 * fit_ratio
        + 0.25 * min(target_tonic_bars / 3, 1.0)
        + 0.20 * float(has_new_key_evidence)
        + 0.15 * float(reinforcing_cadence)
    )

    # A clear continuation into the home-key ii-V context
    # substantially weakens the independent-tonic hypothesis.
    if functions_as_home_predominant:
        evidence_score *= 0.5

    if has_repeated_minor_ii_v_i:
        evidence_score = min(1.0, evidence_score + 0.20)

    if is_modulation:
        event_type = "modulation"
        evidence_level = "sustained_modulation"

        strength = min(
            0.95,
            0.75 + 0.20 * fit_ratio,
        )

    else:
        event_type = "tonicisation"


        if functions_as_home_predominant:
            evidence_level = "home_key_functional_resolution"
        elif is_supported_tonicisation:
            evidence_level = "supported_tonicisation"
        else:
            evidence_level = "isolated_cadence"


        strength = 0.70

        if fit_ratio >= 0.75:
            strength += 0.10

        if has_new_key_evidence:
            strength += 0.05

        strength = min(strength, 0.90)

    evidence = {
        "evidence_level": evidence_level,
        "evidence_score": round(evidence_score, 4),
        "target_tonic_bars": target_tonic_bars,
        "home_tonic_bars": home_tonic_bars,
        "target_scale_fit": round(fit_ratio, 4),
        "has_new_key_evidence": has_new_key_evidence,
        "reinforcing_cadence": reinforcing_cadence,
        "functions_as_home_predominant": functions_as_home_predominant,
        "repeated_minor_ii_v_i": has_repeated_minor_ii_v_i,
        "minor_ii_v_i_count": repeated_minor_ii_v_i_count,
    }

    return event_type, strength, duration, evidence

def _section_visit_from_event(
    event: dict[str, Any],
) -> dict[str, Any] | None:
    """Extract the section-relative location of a tonal event."""

    section_label = event.get("section_label")
    section_position = event.get("section_position")

    if not isinstance(section_label, str) or not section_label.strip():
        return None

    if (
        not isinstance(section_position, (int, float))
        or isinstance(section_position, bool)
    ):
        return None

    return {
        "section_label": section_label.strip(),
        "section_position": float(section_position),
    }

def extract_tonal_episodes(
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Group nearby modulation events into tonal episodes."""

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
        section_visit = _section_visit_from_event(event)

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

            if section_visit is not None:
                episode["section_visits"].append(section_visit)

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
                "section_visits": (
                    [section_visit]
                    if section_visit is not None
                    else []
                ),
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
        section_visit = _section_visit_from_event(event)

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
            previous_duration = previous_event.get(
                "duration_bars",
                0,
            )

            if same_target and gap < previous_duration:
                previous_episode["events"].append(event)
                previous_episode["positions"].append(
                    event["position"]
                )
                previous_episode["end_bar"] = event_bar
                previous_episode["event_count"] += 1

                if section_visit is not None:
                    previous_episode["section_visits"].append(
                        section_visit
                    )

                continue

        episodes.append({
            "target_key": event["target_key"],
            "target_pitch_class": event["target_pitch_class"],
            "target_mode": event["target_mode"],
            "relative_interval": event["relative_interval"],
            "start_bar": event_bar,
            "end_bar": event_bar,
            "event_count": 1,
            "events": [event],
            "positions": [event["position"]],
            "section_visits": (
                [section_visit]
                if section_visit is not None
                else []
            ),
        })

    return episodes


def analyse_tonal_journey(
    progression: list[dict[str, Any]],
    home_key: str | None,
    bar_count: int,
) -> dict[str, Any]:
    """
    Detect secondary-dominant tonicisations and possible modulations.

    If the chart does not provide a valid home key, attempt a
    conservative inference from the chord progression.
    """

    parsed_key = _parse_key(home_key)

    home_key_source = "provided"
    inference = None

    if parsed_key is None:
        inference = infer_home_key(progression)

        if inference is not None:
            parsed_key = (
                inference["pitch_class"],
                inference["mode"],
            )
            home_key_source = "inferred"

    if parsed_key is None:
        return {
            "status": "unknown_home_key",
            "home_key": None,
            "home_key_source": None,
            "home_key_inference": None,
            "events": [],
            "episodes": [],
            "tonicisation_episodes": [],
            "supported_tonicisation_episodes": [],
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

        expected_target = (dominant_root + 5) % 12

        if target_root != expected_target:
            continue

        if not _is_tonic_chord(target):
            continue

        if target_root == home_pitch_class:
            continue

        target_mode = _target_mode(target)

        (
            event_type,
            strength,
            duration,
            evidence,
        ) = _classify_resolution(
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
            "section_label": target.get("section_label"),
            "section_position": target.get("section_position"),
            **evidence,
        })

    tonicisation_events = [
        event
        for event in events
        if (
            event["type"] == "tonicisation"
            and event["evidence_level"] == "supported_tonicisation"
        )
    ]

    return {
        "status": "analysed",
        "home_key": {
            "note": pitch_class_to_note(home_pitch_class),
            "pitch_class": home_pitch_class,
            "mode": home_mode,
        },
        "home_key_source": home_key_source,
        "home_key_inference": inference,
        "events": events,
        "episodes": extract_tonal_episodes(events),
        "tonicisation_episodes": extract_tonicisation_episodes(events),
        "supported_tonicisation_episodes": (
            extract_tonicisation_episodes(tonicisation_events)
        ),
    }
