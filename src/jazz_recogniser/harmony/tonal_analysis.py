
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
    """Group nearby modulation and mode-change events into tonal episodes."""

    tonal_events = sorted(
        (
            event
            for event in events
            if event.get("type") in {"modulation", "mode_change"}
        ),
        key=lambda event: event["bar_number"],
    )

    episodes = []

    for event in tonal_events:
        event_start = event["bar_number"]
        event_end = event.get("end_bar", event_start)
        section_visit = _section_visit_from_event(event)

        same_target = (
            episodes
            and event["target_pitch_class"]
                == episodes[-1]["target_pitch_class"]
            and event["target_mode"]
                == episodes[-1]["target_mode"]
            and event.get("type", "modulation")
                == episodes[-1].get("change_type", "modulation")
        )

        close_enough = (
            episodes
            and event_start - episodes[-1]["end_bar"] <= 4
        )

        if same_target and close_enough:
            episode = episodes[-1]

            episode["events"].append(event)
            episode["positions"].append(event["position"])
            episode["start_bar"] = min(
                episode["start_bar"],
                event_start,
            )
            episode["end_bar"] = max(
                episode["end_bar"],
                event_end,
            )
            episode["event_count"] += 1

            if section_visit is not None:
                episode["section_visits"].append(section_visit)

        else:
            episode = {
                "target_key": event["target_key"],
                "target_pitch_class": event["target_pitch_class"],
                "target_mode": event["target_mode"],
                "start_bar": event_start,
                "end_bar": event_end,
                "event_count": 1,
                "events": [event],
                "positions": [event["position"]],
                "section_visits": (
                    [section_visit]
                    if section_visit is not None
                    else []
                ),
                "change_type": event.get("type", "modulation"),
            }

            if "relative_interval" in event:
                episode["relative_interval"] = event["relative_interval"]

            episodes.append(episode)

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

# ---------------------------------------------------------------------
# Independent window-based tonal-centre detection
# ---------------------------------------------------------------------

WINDOW_SIZE_BARS = 6
WINDOW_STEP_BARS = 2
MIN_WINDOW_SCORE = 0.50
MIN_WINDOW_MARGIN = 0.06
MIN_TONIC_BARS = 2
MIN_CONSECUTIVE_WINDOWS = 2


def _mode_tonic_qualities(mode: str) -> set[str]:
    """Return chord qualities that can establish a tonic in a mode."""

    if mode == "minor":
        return {
            "minor",
            "minor6",
            "minor7",
            "minor_major7",
        }

    return {
        "major",
        "major6",
        "major7",
    }



def _is_tonic_for_mode(
    chord: dict[str, Any],
    root: int,
    mode: str,
    allow_dominant: bool = False,
) -> bool:
    """Check whether a chord can establish a tonic in the specified key.

    Dominant sevenths are permitted only when explicitly enabled.
    This supports dominant-tonic blues without treating ordinary
    secondary dominants as tonic chords.
    """

    if chord.get("root_pitch_class") != root:
        return False

    if chord.get("quality") in _mode_tonic_qualities(mode):
        return True

    return (
        allow_dominant
        and mode == "major"
        and chord.get("quality") == "dominant7"
    )


def _chord_fits_candidate(
    chord: dict[str, Any],
    scale: frozenset[int],
    root: int,
    mode: str,
    allow_dominant_tonic: bool = False,
) -> bool:
    """Check scale compatibility, including a blues tonic where allowed."""

    if (
        allow_dominant_tonic
        and mode == "major"
        and chord.get("root_pitch_class") == root
        and chord.get("quality") == "dominant7"
    ):
        # A dominant-seventh tonic is compatible with a
        # Mixolydian/blues interpretation of the major home key.
        return True

    return _chord_fits_scale(chord, scale)



def _group_chords_by_bar(
    progression: list[dict[str, Any]],
    first_bar: int,
    last_bar: int,
) -> dict[int, list[dict[str, Any]]]:
    """
    Group chords into bars, preserving empty bars.

    Invalid bar numbers are ignored. Empty bars remain represented
    because window duration and tonic coverage are measured in bars,
    not in the number of chords.
    """

    if last_bar < first_bar:
        raise ValueError("last_bar must not precede first_bar")

    grouped = {
        bar: []
        for bar in range(first_bar, last_bar + 1)
    }

    for chord in progression:
        bar = chord.get("bar_number")

        if (
            isinstance(bar, int)
            and not isinstance(bar, bool)
            and bar in grouped
        ):
            grouped[bar].append(chord)

    return grouped


def _count_window_cadences(
    progression: list[dict[str, Any]],
    root: int,
    mode: str,
    start_bar: int,
    end_bar: int,
) -> int:
    """Count V-I resolutions into a candidate key inside a window."""

    count = 0

    for dominant, resolution in zip(
        progression,
        progression[1:],
    ):
        dominant_bar = dominant.get("bar_number")
        resolution_bar = resolution.get("bar_number")

        if not (
            isinstance(dominant_bar, int)
            and isinstance(resolution_bar, int)
        ):
            continue

        if not (
            start_bar <= dominant_bar <= end_bar
            and start_bar <= resolution_bar <= end_bar
        ):
            continue

        if not _is_dominant_seventh(dominant):
            continue

        expected_root = (
            dominant["root_pitch_class"] + 5
        ) % 12

        if expected_root != root:
            continue

        if not _is_tonic_for_mode(resolution, root, mode):
            continue

        # Avoid counting a V-I if the two chords are separated
        # by more than one bar.
        if resolution_bar - dominant_bar not in (0, 1):
            continue

        count += 1

    return count



def _score_tonal_candidate(
    progression: list[dict[str, Any]],
    chords_by_bar: dict[int, list[dict[str, Any]]],
    root: int,
    mode: str,
    start_bar: int,
    end_bar: int,
    allow_dominant_tonic: bool = False,
) -> dict[str, Any]:
    """
    Score a candidate key within a fixed window.

    Every bar has equal influence on scale fit. Tonic coverage is
    measured against all bars, including empty bars.

    A dominant-seventh tonic is allowed only for the supplied
    major home key, supporting blues harmony.
    """

    scale = _scale_for(root, mode)

    total_bars = end_bar - start_bar + 1

    occupied_bar_fits = []
    tonic_bars = []
    chord_count = 0
    fitting_chord_count = 0

    for bar in range(start_bar, end_bar + 1):
        chords = chords_by_bar[bar]

        if not chords:
            continue

        chord_count += len(chords)

        fitting = sum(
            _chord_fits_candidate(
                chord=chord,
                scale=scale,
                root=root,
                mode=mode,
                allow_dominant_tonic=allow_dominant_tonic,
            )
            for chord in chords
        )

        fitting_chord_count += fitting

        occupied_bar_fits.append(
            fitting / len(chords)
        )

        if any(
            _is_tonic_for_mode(
                chord,
                root,
                mode,
                allow_dominant=allow_dominant_tonic,
            )
            for chord in chords
        ):
            tonic_bars.append(bar)

    scale_fit = (
        sum(occupied_bar_fits) / len(occupied_bar_fits)
        if occupied_bar_fits
        else 0.0
    )

    tonic_coverage = len(tonic_bars) / total_bars

    cadence_count = _count_window_cadences(
        progression=progression,
        root=root,
        mode=mode,
        start_bar=start_bar,
        end_bar=end_bar,
    )

    cadence_support = min(cadence_count, 1)

    score = (
        0.45 * scale_fit
        + 0.40 * tonic_coverage
        + 0.15 * cadence_support
    )

    return {
        "pitch_class": root,
        "note": pitch_class_to_note(root),
        "mode": mode,
        "score": round(score, 4),
        "scale_fit": round(scale_fit, 4),
        "tonic_coverage": round(tonic_coverage, 4),
        "tonic_bars": tonic_bars,
        "tonic_bar_count": len(tonic_bars),
        "cadence_count": cadence_count,
        "chord_count": chord_count,
        "fitting_chord_count": fitting_chord_count,
    }


def _score_tonal_window(
    progression: list[dict[str, Any]],
    chords_by_bar: dict[int, list[dict[str, Any]]],
    start_bar: int,
    end_bar: int,
    home_root: int,
    home_mode: str,
) -> dict[str, Any]:
    """Rank all 24 candidate keys within one window."""

    candidates = []

    for root in range(12):
        for mode in ("major", "minor"):
            candidates.append(
                _score_tonal_candidate(
                    progression=progression,
                    chords_by_bar=chords_by_bar,
                    root=root,
                    mode=mode,
                    start_bar=start_bar,
                    end_bar=end_bar,
                    allow_dominant_tonic=(
                        root == home_root
                        and mode == home_mode
                    ),
                )
            )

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

    margin = round(best["score"] - second_score, 4)

    ambiguous_candidates = [
        candidate
        for candidate in candidates
        if best["score"] - candidate["score"] < MIN_WINDOW_MARGIN
    ]

    is_ambiguous = len(ambiguous_candidates) > 1

    home_candidate = next(
        candidate
        for candidate in candidates
        if (
            candidate["pitch_class"] == home_root
            and candidate["mode"] == home_mode
        )
    )

    home_margin = round(
        best["score"] - home_candidate["score"],
        4,
    )

    is_home_key = (
        best["pitch_class"] == home_root
        and best["mode"] == home_mode
    )

    accepted = (
        not is_home_key
        and best["score"] >= MIN_WINDOW_SCORE
        and best["tonic_bar_count"] >= MIN_TONIC_BARS
        and margin >= MIN_WINDOW_MARGIN
        and home_margin >= MIN_WINDOW_MARGIN
    )

    return {
        "start_bar": start_bar,
        "end_bar": end_bar,
        "is_ambiguous": is_ambiguous,
        "ambiguous_candidates": ambiguous_candidates,
        "best_candidate": best,
        "second_best_score": round(second_score, 4),
        "margin": margin,
        "home_key_score": home_candidate["score"],
        "home_margin": home_margin,
        "accepted": accepted,
        "selected_key": (
            {
                "pitch_class": best["pitch_class"],
                "mode": best["mode"],
            }
            if accepted
            else None
        ),
        "top_candidates": candidates[:3],
    }


def analyse_window_tonal_centres(
    progression: list[dict[str, Any]],
    home_root: int,
    home_mode: str,
    bar_count: int,
    window_size: int = WINDOW_SIZE_BARS,
    step_size: int = WINDOW_STEP_BARS,
) -> dict[str, Any]:
    """
    Independently detect sustained tonal centres using overlapping
    windows.

    Unlike the cadence detector, this function does not require
    a V-I resolution to begin considering a new tonal centre.

    A candidate must:
    - Have sufficient scale compatibility.
    - Contain at least two tonic bars.
    - Beat competing candidate keys by a minimum margin.
    - Beat the original home key by a minimum margin.
    - Remain the selected candidate across consecutive windows.

    The function returns both accepted events and window diagnostics.
    """

    if window_size < 1:
        raise ValueError("window_size must be positive")

    if step_size < 1:
        raise ValueError("step_size must be positive")

    if home_mode not in {"major", "minor"}:
        raise ValueError("home_mode must be 'major' or 'minor'")

    valid_bars = [
        chord.get("bar_number")
        for chord in progression
        if (
            isinstance(chord.get("bar_number"), int)
            and not isinstance(chord.get("bar_number"), bool)
        )
    ]

    if not valid_bars:
        return {
            "events": [],
            "windows": [],
        }

    first_bar = min(1, min(valid_bars))
    last_bar = max(bar_count, max(valid_bars))

    if last_bar - first_bar + 1 < window_size:
        return {
            "events": [],
            "windows": [],
        }

    chords_by_bar = _group_chords_by_bar(
        progression,
        first_bar,
        last_bar,
    )

    windows = []

    for start_bar in range(
        first_bar,
        last_bar - window_size + 2,
        step_size,
    ):
        end_bar = start_bar + window_size - 1

        windows.append(
            _score_tonal_window(
                progression=progression,
                chords_by_bar=chords_by_bar,
                start_bar=start_bar,
                end_bar=end_bar,
                home_root=home_root,
                home_mode=home_mode,
            )
        )

    # Group consecutive windows that select the same key.
    runs = []
    current_run = []

    for window in windows:
        selected = window["selected_key"]

        if selected is None:
            if current_run:
                runs.append(current_run)
                current_run = []
            continue

        if not current_run:
            current_run = [window]
            continue

        previous_key = current_run[-1]["selected_key"]

        same_key = (
            selected["pitch_class"] == previous_key["pitch_class"]
            and selected["mode"] == previous_key["mode"]
        )

        consecutive = (
            window["start_bar"] - current_run[-1]["start_bar"]
            == step_size
        )

        if same_key and consecutive:
            current_run.append(window)
        else:
            runs.append(current_run)
            current_run = [window]

    if current_run:
        runs.append(current_run)

    events = []

    for run in runs:
        if len(run) < MIN_CONSECUTIVE_WINDOWS:
            continue

        first_window = run[0]
        last_window = run[-1]

        selected_key = first_window["selected_key"]

        start = first_window["start_bar"]
        end = last_window["end_bar"]
        duration = end - start + 1

        # Overlapping windows must provide genuinely sustained
        # evidence, rather than simply repeating one observation.
        if duration < window_size + step_size:
            continue

        supporting_scores = [
            window["best_candidate"]["score"]
            for window in run
        ]

        supporting_margins = [
            window["margin"]
            for window in run
        ]

        supporting_tonic_bars = sorted({
            bar
            for window in run
            for bar in window["best_candidate"]["tonic_bars"]
        })

        average_score = (
            sum(supporting_scores) / len(supporting_scores)
        )

        average_margin = (
            sum(supporting_margins) / len(supporting_margins)
        )

        first_chord = next(
            (
                chord
                for chord in progression
                if chord.get("bar_number") == start
            ),
            {},
        )

        position = (
            (start - 1) / max(bar_count - 1, 1)
        )

        same_tonic_different_mode = (
            selected_key["pitch_class"] == home_root
            and selected_key["mode"] != home_mode
        )

        events.append({
            "type": (
                "mode_change"
                if same_tonic_different_mode
                else "modulation"
            ),
            "tonal_change_type": (
                "mode_change"
                if same_tonic_different_mode
                else "modulation"
            ),
            "target_key": pitch_class_to_note(
                selected_key["pitch_class"]
            ),
            "target_pitch_class": selected_key["pitch_class"],
            "target_mode": selected_key["mode"],
            "relative_interval": (
                selected_key["pitch_class"] - home_root
            ) % 12,
            "bar_number": start,
            "end_bar": end,
            "position": round(position, 4),
            "duration_bars": duration,
            "strength": round(
                min(0.95, average_score),
                4,
            ),
            "evidence_level": "window_supported_modulation",
            "evidence_score": round(average_score, 4),
            "detection_source": "window",
            "window_count": len(run),
            "window_score": round(average_score, 4),
            "window_margin": round(average_margin, 4),
            "target_tonic_bars": len(supporting_tonic_bars),
            "supporting_tonic_bars": supporting_tonic_bars,
            "section_label": first_chord.get("section_label"),
            "section_position": first_chord.get("section_position"),
        })

    return {
        "events": events,
        "windows": windows,
    }


def _combine_tonal_events(
    cadence_events: list[dict[str, Any]],
    window_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Combine cadence and window events without duplicating the same
    tonal change.

    A cadence event is merged into a window event when it has the
    same target key and occurs within the window event's span,
    allowing a two-bar boundary tolerance.
    """

    combined = [
        {
            **event,
            "detection_source": "cadence",
            "detection_sources": ["cadence"],
        }
        for event in cadence_events
    ]

    for window_event in window_events:
        merged = {
            **window_event,
            "detection_sources": ["window"],
            "cadence_evidence": [],
        }

        matching_indices = []

        for index, cadence_event in enumerate(combined):
            same_key = (
                cadence_event.get("target_pitch_class")
                == window_event.get("target_pitch_class")
                and cadence_event.get("target_mode")
                == window_event.get("target_mode")
            )

            cadence_bar = cadence_event.get("bar_number")

            in_window = (
                isinstance(cadence_bar, int)
                and window_event["bar_number"] - 2
                <= cadence_bar
                <= window_event["end_bar"] + 2
            )

            if same_key and in_window:
                matching_indices.append(index)

        for index in reversed(matching_indices):
            cadence_event = combined.pop(index)

            merged["cadence_evidence"].append(cadence_event)

        if merged["cadence_evidence"]:
            merged["detection_sources"].append("cadence")

        combined.append(merged)

    return sorted(
        combined,
        key=lambda event: (
            event.get("bar_number", 0),
            event.get("target_pitch_class", 0),
        ),
    )

def analyse_tonal_journey(
    progression: list[dict[str, Any]],
    home_key: str | None,
    bar_count: int,
) -> dict[str, Any]:
    """
    Detect a tune's tonal journey using two complementary methods.

    A. Cadence-based detection:
       Finds secondary-dominant tonicisations and cadence-supported
       modulations.

    B. Window-based detection:
       Independently searches for sustained tonal centres, including
       centres that do not have conventional V-I resolutions.

    C. Combined journey:
       Merges the two sources while retaining their individual
       diagnostic outputs.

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
            "cadence_events": [],
            "window_events": [],
            "window_analysis": {
                "events": [],
                "windows": [],
            },
            "events": [],
            "episodes": [],
            "tonicisation_episodes": [],
            "supported_tonicisation_episodes": [],
        }

    home_pitch_class, home_mode = parsed_key
    home_scale = _scale_for(home_pitch_class, home_mode)

    # -------------------------------------------------------------
    # A. Existing cadence-based detector
    # -------------------------------------------------------------

    cadence_events = []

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

        cadence_events.append({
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

    # -------------------------------------------------------------
    # B. Independent window-based detector
    # -------------------------------------------------------------

    window_analysis = analyse_window_tonal_centres(
        progression=progression,
        home_root=home_pitch_class,
        home_mode=home_mode,
        bar_count=bar_count,
    )

    window_events = window_analysis["events"]

    # -------------------------------------------------------------
    # C. Combine the two sources
    # -------------------------------------------------------------

    events = _combine_tonal_events(
        cadence_events=cadence_events,
        window_events=window_events,
    )

    tonicisation_events = [
        event
        for event in cadence_events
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

        # Independent detector outputs.
        "cadence_events": cadence_events,
        "window_events": window_events,
        "window_analysis": {
            "events": window_events,
            "windows": window_analysis["windows"],
        },

        # Combined journey.
        "events": events,
        "episodes": extract_tonal_episodes(events),
        "tonicisation_episodes": (
            extract_tonicisation_episodes(events)
        ),
        "supported_tonicisation_episodes": (
            extract_tonicisation_episodes(tonicisation_events)
        ),
    }