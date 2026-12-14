
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import heapq
import json
import math
import re
from pathlib import Path
from typing import Any
from functools import lru_cache

from jazz_recogniser.harmony.chord import (
    chord_to_pitch_classes,
    parse_chord_symbol,
)
from jazz_recogniser.matching.sequence_alignment import align_progressions
from jazz_recogniser.harmony.tonal_analysis import (
    analyse_tonal_journey,
)


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

FEATURE_WEIGHTS = {
    "tonal_journey": 0.40,
    "harmony": 0.25,
    "structure": 0.15,
    "chord_vocabulary": 0.08,
    "time_signature": 0.07,
    "tempo": 0.05,
}

TEMPO_CATEGORIES = {
    "slow": 0,
    "medium": 1,
    "medium_up": 2,
    "fast": 3,
}


# ---------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------

def _weighted_jaccard(
    a: Counter,
    b: Counter,
) -> float:
    """Multiset Jaccard similarity."""

    if not a and not b:
        return 1.0

    if not a or not b:
        return 0.0

    keys = a.keys() | b.keys()

    intersection = sum(
        min(a[key], b[key])
        for key in keys
    )

    union = sum(
        max(a[key], b[key])
        for key in keys
    )

    return intersection / union if union else 1.0


def _levenshtein_similarity(
    a: tuple[str, ...],
    b: tuple[str, ...],
) -> float:
    """Normalised similarity between two sequences."""

    if not a and not b:
        return 1.0

    if not a or not b:
        return 0.0

    previous = list(range(len(b) + 1))

    for i, item_a in enumerate(a, start=1):
        current = [i]

        for j, item_b in enumerate(b, start=1):
            substitution = (
                previous[j - 1]
                + (item_a != item_b)
            )

            insertion = current[j - 1] + 1
            deletion = previous[j] + 1

            current.append(
                min(substitution, insertion, deletion)
            )

        previous = current

    distance = previous[-1]

    return 1.0 - distance / max(len(a), len(b))


def _normalise_time_signature(value: Any):
    if isinstance(value, str):
        match = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", value)

        if match:
            value = [
                int(match.group(1)),
                int(match.group(2)),
            ]

    if (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(
            isinstance(n, int)
            and not isinstance(n, bool)
            and n > 0
            for n in value
        )
    ):
        return tuple(value)

    return None


def _extract_bpm(*sources: dict) -> float | None:
    """Extract an explicitly supplied numerical tempo."""

    for source in sources:
        if not isinstance(source, dict):
            continue

        for field in ("tempo_bpm", "bpm", "tempo"):
            value = source.get(field)

            if isinstance(value, (int, float)) and not isinstance(value, bool):
                bpm = float(value)

            elif isinstance(value, str):
                match = re.fullmatch(
                    r"\s*(\d+(?:\.\d+)?)\s*(?:bpm)?\s*",
                    value,
                    flags=re.IGNORECASE,
                )

                if not match:
                    continue

                bpm = float(match.group(1))

            else:
                continue

            if 20 <= bpm <= 400:
                return bpm

    return None


def _extract_tempo_descriptor(style: str) -> str | None:
    """
    Extract a broad tempo category from descriptive style metadata.

    This is deliberately not converted into an invented BPM.
    """

    text = style.lower().replace("-", " ")
    text = re.sub(r"\s+", " ", text)

    if any(word in text for word in (
        "ballad",
        "slow",
        "adagio",
        "largo",
    )):
        return "slow"

    if "medium" in text and any(
        word in text for word in ("up", "fast", "bright")
    ):
        return "medium_up"

    if any(word in text for word in (
        "fast",
        "uptempo",
        "up tempo",
        "brisk",
        "allegro",
    )):
        return "fast"

    if "medium" in text or "moderate" in text:
        return "medium"

    if "up" in text:
        return "medium_up"

    return None


# ---------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------

def _get_chart(tune: dict) -> dict:
    """Support both imported iReal tunes and the older charts format."""

    charts = tune.get("charts")

    if isinstance(charts, list) and charts:
        return charts[0]

    return tune


def _extract_chord_progression(
    sections: list[dict],
) -> tuple[list[dict], int, tuple[str, ...], int, list[dict]]:
    """
    Extract chords from either imported iReal JSON or the older
    chart format.

    Repeated bars are expanded where their repeat type is known.
    """

    progression = []
    bar_progression = []
    bar_count = 0
    section_labels = []
    unsupported_chords = 0

    for section in sections:
        section_id = section.get("section_id", "")
        label = section.get("label", section_id)

        section_labels.append(str(label))

        previous_bars = []

        for bar in section.get("bars", []):
            bar_count += 1

            bar_number = bar.get("bar_number", bar_count)
            chord_events = bar.get("chords", [])

            repeat_symbol = bar.get("repeat_symbol")

            # Expand repeat bars when no explicit chords are present.
            if not chord_events and repeat_symbol == "single_bar_repeat":
                chord_events = (
                    previous_bars[-1]
                    if previous_bars
                    else []
                )

            elif not chord_events and repeat_symbol == "two_bar_repeat":
                chord_events = [
                    chord
                    for previous_bar in previous_bars[-2:]
                    for chord in previous_bar
                ]

            current_bar_chords = []

            for event in chord_events:
                if isinstance(event, str):
                    symbol = event

                else:
                    symbol = (
                        event.get("normalised_symbol")
                        or event.get("symbol")
                    )

                if not isinstance(symbol, str):
                    unsupported_chords += 1
                    continue

                if symbol.lower() in {"n", "nn"}:
                    continue

                try:
                    chord = parse_chord_symbol(symbol)
                    pitch_classes = chord_to_pitch_classes(chord)

                except ValueError:
                    unsupported_chords += 1
                    continue

                chord_data = {
                    "symbol": symbol,
                    "root_pitch_class": chord.root_pitch_class,
                    "pitch_classes": pitch_classes,
                    "quality": chord.quality,
                    "bar_number": bar_number,
                    "section_id": section_id,
                }

                progression.append(chord_data)
                current_bar_chords.append(chord_data)

            bar_progression.append({
                "section_id": section_id,
                "bar_number": bar_number,
                "chords": current_bar_chords.copy(),
            })

            previous_bars.append(current_bar_chords)

    return (
        progression,
        bar_count,
        tuple(section_labels),
        unsupported_chords,
        bar_progression,
    )


def _extract_bar_progression(sections: list[dict]) -> list[dict]:
    """
    Extract a bar-aware chord progression with repeat expansion.

    Each bar and chord retains its section identity and its
    position within that section.

    A single-bar repeat copies the previous measure.

    A two-bar repeat copies the previous two measures into the
    current measure and the following measure, respectively.
    """

    bar_progression = []
    previous_bars = []
    pending_two_bar_repeat = None
    bar_count = 0

    for section_index, section in enumerate(sections):
        section_id = section.get("section_id", "")
        section_label = str(
            section.get("label") or section_id
        )

        section_bars = section.get("bars", [])
        section_bar_count = len(section_bars)

        for section_bar_index, bar in enumerate(
            section_bars,
            start=1,
        ):
            bar_count += 1

            bar_number = bar.get("bar_number", bar_count)
            chord_events = bar.get("chords", [])
            repeat_symbol = bar.get("repeat_symbol")

            # A two-bar repeat also replaces the following measure,
            # even if that measure contains explicitly parsed chords.
            if pending_two_bar_repeat is not None:
                chord_events = pending_two_bar_repeat
                pending_two_bar_repeat = None

            elif (
                not chord_events
                and repeat_symbol == "single_bar_repeat"
            ):
                chord_events = (
                    previous_bars[-1]
                    if previous_bars
                    else []
                )

            elif (
                not chord_events
                and repeat_symbol == "two_bar_repeat"
            ):
                if len(previous_bars) >= 2:
                    chord_events = previous_bars[-2]
                    pending_two_bar_repeat = previous_bars[-1]
                else:
                    chord_events = []

            section_position = (
                (section_bar_index - 1)
                / max(section_bar_count - 1, 1)
            )

            current_bar_chords = []

            for event in chord_events:
                if isinstance(event, str):
                    symbol = event
                else:
                    symbol = (
                        event.get("normalised_symbol")
                        or event.get("symbol")
                    )

                if not isinstance(symbol, str):
                    continue

                if symbol.lower() in {"n", "nn"}:
                    continue

                try:
                    chord = parse_chord_symbol(symbol)
                    pitch_classes = chord_to_pitch_classes(chord)

                except ValueError:
                    continue

                current_bar_chords.append({
                    "symbol": symbol,
                    "root_pitch_class": chord.root_pitch_class,
                    "pitch_classes": pitch_classes,
                    "quality": chord.quality,
                    "bar_number": bar_number,
                    "section_id": section_id,
                    "section_label": section_label,
                    "section_index": section_index,
                    "section_bar_index": section_bar_index,
                    "section_bar_count": section_bar_count,
                    "section_position": round(
                        section_position,
                        4,
                    ),
                })

            bar_progression.append({
                "section_id": section_id,
                "section_label": section_label,
                "section_index": section_index,
                "section_bar_index": section_bar_index,
                "section_bar_count": section_bar_count,
                "section_position": round(
                    section_position,
                    4,
                ),
                "bar_number": bar_number,
                "chords": current_bar_chords,
            })

            previous_bars.append(chord_events)

    return bar_progression

def extract_tune_features(
    tune: dict,
    fallback_id: str | None = None,
) -> dict:
    """Extract all features required by the similarity engine."""

    chart = _get_chart(tune)

    sections = chart.get("sections", [])

    (
        progression,
        bar_count,
        section_labels,
        unsupported,
        _,
    ) = _extract_chord_progression(sections)

    bar_progression = _extract_bar_progression(sections)

    # Use the correctly expanded bar representation for tonal analysis.
    # This avoids the existing production progression's repeat-handling
    # behaviour affecting the tonal journey.
    tonal_progression = [
        chord
        for bar in bar_progression
        for chord in bar["chords"]
    ]

    home_key = (
        chart.get("key")
        or tune.get("key")
    )

    tonal_journey = analyse_tonal_journey(
        tonal_progression,
        home_key,
        bar_count,
    )

    shapes = []

    for chord in progression:
        root = chord["root_pitch_class"]

        shape = tuple(sorted(
            (pitch - root) % 12
            for pitch in chord["pitch_classes"]
        ))

        chord["shape"] = shape
        shapes.append(shape)

    shape_counts = Counter(shapes)

    transitions = Counter()

    for first, second in zip(progression, progression[1:]):
        shape_a = tuple(sorted(
            (pitch - first["root_pitch_class"]) % 12
            for pitch in first["pitch_classes"]
        ))

        shape_b = tuple(sorted(
            (pitch - second["root_pitch_class"]) % 12
            for pitch in second["pitch_classes"]
        ))

        root_movement = (
            second["root_pitch_class"]
            - first["root_pitch_class"]
        ) % 12

        transitions[
            (shape_a, shape_b, root_movement)
        ] += 1

    style = str(
        tune.get("style")
        or chart.get("style")
        or ""
    )

    bpm = _extract_bpm(chart, tune)

    descriptor = (
        _extract_tempo_descriptor(
            str(chart.get("tempo_label") or "")
        )
        or _extract_tempo_descriptor(style)
    )

    return {
        "tune_id": str(
            tune.get("tune_id")
            or fallback_id
            or tune.get("title", "unknown")
        ),
        "title": str(tune.get("title", "Unknown")),
        "composer": str(tune.get("composer", "")),
        "style": style,
        "time_signature": _normalise_time_signature(
            chart.get("time_signature")
            or tune.get("time_signature")
        ),
        "tempo_bpm": bpm,
        "tempo_descriptor": descriptor,
        "sections": section_labels,
        "bar_count": bar_count,
        "progression": progression,
        "bar_progression": bar_progression,
        "tonal_journey": tonal_journey,
        "shape_counts": shape_counts,
        "transition_counts": transitions,
        "unsupported_chords": unsupported,
    }


# ---------------------------------------------------------------------
# Individual feature similarities
# ---------------------------------------------------------------------

def _time_signature_similarity(
    a: tuple[int, int] | None,
    b: tuple[int, int] | None,
) -> float | None:

    if a is None or b is None:
        return None

    if a == b:
        return 1.0

    # Different signatures with the same bar duration receive
    # partial credit, but are not treated as equivalent.
    duration_a = a[0] * 4 / a[1]
    duration_b = b[0] * 4 / b[1]

    if math.isclose(duration_a, duration_b):
        return 0.35

    return 0.0


def _tempo_similarity(a: dict, b: dict):
    bpm_a = a["tempo_bpm"]
    bpm_b = b["tempo_bpm"]

    if bpm_a is not None and bpm_b is not None:
        # Logarithmic distance: small proportional changes matter
        # less than large proportional changes.
        score = math.exp(
            -abs(math.log(bpm_a / bpm_b)) / 0.7
        )

        return score, "numerical_bpm"

    descriptor_a = a["tempo_descriptor"]
    descriptor_b = b["tempo_descriptor"]

    if descriptor_a is not None and descriptor_b is not None:
        difference = abs(
            TEMPO_CATEGORIES[descriptor_a]
            - TEMPO_CATEGORIES[descriptor_b]
        )

        return 1.0 - difference / 3.0, "style_descriptor"

    return None, None


def _structure_similarity(a: dict, b: dict) -> float | None:
    bars_a = a["bar_count"]
    bars_b = b["bar_count"]

    if not bars_a or not bars_b:
        return None

    bar_similarity = min(bars_a, bars_b) / max(bars_a, bars_b)

    sections_a = a["sections"]
    sections_b = b["sections"]

    if sections_a and sections_b:
        section_similarity = _levenshtein_similarity(
            sections_a,
            sections_b,
        )

        return (
            0.65 * bar_similarity
            + 0.35 * section_similarity
        )

    return bar_similarity


@lru_cache(maxsize=8192)
def _cached_shape_similarity(
    shape_a: tuple[int, ...],
    shape_b: tuple[int, ...],
) -> float:
    """Jaccard similarity between two transposition-independent chord shapes."""

    a = frozenset(shape_a)
    b = frozenset(shape_b)

    union = a | b

    if not union:
        return 1.0

    return len(a & b) / len(union)


def _get_chord_shape(chord: dict) -> tuple[int, ...]:
    """Return a chord's intervals relative to its root."""

    if "shape" in chord:
        return chord["shape"]

    root = chord["root_pitch_class"]

    return tuple(sorted(
        (pitch - root) % 12
        for pitch in chord["pitch_classes"]
    ))



def _cached_progression_alignment(
    progression_a: list[dict],
    progression_b: list[dict],
) -> float:
    """
    Compare chord progressions using weighted longest-common-subsequence
    alignment.

    Chord matches contribute their transposition-independent shape
    similarity. Unmatched chords contribute zero.

    Normalising by the longer progression ensures the result is
    always between 0 and 1 and penalises additional or missing chords.
    """

    shapes_a = tuple(
        _get_chord_shape(chord)
        for chord in progression_a
    )

    shapes_b = tuple(
        _get_chord_shape(chord)
        for chord in progression_b
    )

    rows = len(shapes_a)
    columns = len(shapes_b)

    if rows == 0 or columns == 0:
        return 1.0 if rows == columns else 0.0

    previous = [0.0] * (columns + 1)

    for i in range(1, rows + 1):
        current = [0.0]

        for j in range(1, columns + 1):
            match = (
                previous[j - 1]
                + _cached_shape_similarity(
                    shapes_a[i - 1],
                    shapes_b[j - 1],
                )
            )

            skip_a = previous[j]
            skip_b = current[j - 1]

            current.append(max(match, skip_a, skip_b))

        previous = current

    return previous[-1] / max(rows, columns)


@lru_cache(maxsize=32768)

@lru_cache(maxsize=32768)
def _cached_bar_similarity(
    shapes_a: tuple[tuple[int, ...], ...],
    shapes_b: tuple[tuple[int, ...], ...],
) -> float:
    """
    Compare ordered chord sequences within two bars.

    Uses weighted longest-common-subsequence alignment.
    Additional or missing chords reduce the score.
    """
    rows = len(shapes_a)
    columns = len(shapes_b)

    if rows == 0 or columns == 0:
        return 1.0 if rows == columns else 0.0

    previous = [0.0] * (columns + 1)

    for i in range(1, rows + 1):
        current = [0.0]

        for j in range(1, columns + 1):
            match = (
                previous[j - 1]
                + _cached_shape_similarity(
                    shapes_a[i - 1],
                    shapes_b[j - 1],
                )
            )

            skip_a = previous[j]
            skip_b = current[j - 1]

            current.append(max(match, skip_a, skip_b))

        previous = current

    return previous[-1] / max(rows, columns)


def _bar_similarity(bar_a: dict, bar_b: dict) -> float:
    """Compare the ordered chords within two bars."""

    shapes_a = tuple(
        _get_chord_shape(chord)
        for chord in bar_a["chords"]
    )

    shapes_b = tuple(
        _get_chord_shape(chord)
        for chord in bar_b["chords"]
    )

    return _cached_bar_similarity(shapes_a, shapes_b)


@lru_cache(maxsize=8192)
def _cached_bar_progression_alignment(
    bars_a: tuple[tuple[tuple[int, ...], ...], ...],
    bars_b: tuple[tuple[tuple[int, ...], ...], ...],
) -> float:
    """
    Align two sequences of bars using weighted
    longest-common-subsequence dynamic programming.
    """
    rows = len(bars_a)
    columns = len(bars_b)

    if rows == 0 or columns == 0:
        return 1.0 if rows == columns else 0.0

    previous = [0.0] * (columns + 1)

    for i in range(1, rows + 1):
        current = [0.0]

        for j in range(1, columns + 1):
            match = (
                previous[j - 1]
                + _cached_bar_similarity(
                    bars_a[i - 1],
                    bars_b[j - 1],
                )
            )

            skip_a = previous[j]
            skip_b = current[j - 1]

            current.append(max(match, skip_a, skip_b))

        previous = current

    return previous[-1] / max(rows, columns)


def _bar_progression_alignment(
    bars_a: list[dict],
    bars_b: list[dict],
) -> float:
    """Align two bar progressions using cached chord shapes."""

    shapes_a = tuple(
        tuple(
            _get_chord_shape(chord)
            for chord in bar["chords"]
        )
        for bar in bars_a
    )

    shapes_b = tuple(
        tuple(
            _get_chord_shape(chord)
            for chord in bar["chords"]
        )
        for bar in bars_b
    )

    return _cached_bar_progression_alignment(
        shapes_a,
        shapes_b,
    )



def _position_sensitive_bar_similarity(
    bar_a: dict,
    bar_b: dict,
    root_reference_a: int,
    root_reference_b: int,
) -> float:
    """
    Compare two bars using both chord quality and relative root.

    Chord roots are measured relative to the first chord of each
    tune, making the comparison independent of absolute key.

    Chords must match in relative root to contribute their
    chord-shape similarity.
    """

    chords_a = bar_a["chords"]
    chords_b = bar_b["chords"]

    rows = len(chords_a)
    columns = len(chords_b)

    if rows == 0 or columns == 0:
        return 1.0 if rows == columns else 0.0

    previous = [0.0] * (columns + 1)

    for i in range(1, rows + 1):
        current = [0.0]

        chord_a = chords_a[i - 1]

        relative_root_a = (
            chord_a["root_pitch_class"]
            - root_reference_a
        ) % 12

        shape_a = _get_chord_shape(chord_a)

        for j in range(1, columns + 1):
            chord_b = chords_b[j - 1]

            relative_root_b = (
                chord_b["root_pitch_class"]
                - root_reference_b
            ) % 12

            if relative_root_a == relative_root_b:
                chord_match = _cached_shape_similarity(
                    shape_a,
                    _get_chord_shape(chord_b),
                )
            else:
                chord_match = 0.0

            match = previous[j - 1] + chord_match

            skip_a = previous[j]
            skip_b = current[j - 1]

            current.append(
                max(match, skip_a, skip_b)
            )

        previous = current

    return previous[-1] / max(rows, columns)


def _position_sensitive_bar_alignment(
    bars_a: list[dict],
    bars_b: list[dict],
    root_reference_a: int,
    root_reference_b: int,
) -> float:
    """
    Compare two complete bar progressions using edit distance.

    Unlike longest-common-subsequence alignment, this penalises
    chords occurring in different bar positions.

    Substitution cost is based on the similarity of the two bars.
    Inserting or deleting a bar has a cost of 1.
    """

    rows = len(bars_a)
    columns = len(bars_b)

    if rows == 0 or columns == 0:
        return 1.0 if rows == columns else 0.0

    previous = [
        float(index)
        for index in range(columns + 1)
    ]

    for i in range(1, rows + 1):
        current = [float(i)]

        for j in range(1, columns + 1):
            bar_similarity = _position_sensitive_bar_similarity(
                bars_a[i - 1],
                bars_b[j - 1],
                root_reference_a,
                root_reference_b,
            )

            substitution = (
                previous[j - 1]
                + (1.0 - bar_similarity)
            )

            deletion = previous[j] + 1.0
            insertion = current[j - 1] + 1.0

            current.append(
                min(
                    substitution,
                    deletion,
                    insertion,
                )
            )

        previous = current

    distance = previous[-1]

    return max(
        0.0,
        1.0 - distance / max(rows, columns),
    )


def _bar_harmony_similarity(
    a: dict,
    b: dict,
) -> float | None:
    """
    Calculate position-sensitive harmonic similarity.

    Combines transposition-independent chord shapes with
    position-sensitive relative chord roots.
    """

    bars_a = a.get("bar_progression", [])
    bars_b = b.get("bar_progression", [])

    if not bars_a or not bars_b:
        return None

    first_chord_a = next(
        (
            chord
            for bar in bars_a
            for chord in bar["chords"]
        ),
        None,
    )

    first_chord_b = next(
        (
            chord
            for bar in bars_b
            for chord in bar["chords"]
        ),
        None,
    )

    if first_chord_a is None or first_chord_b is None:
        return None

    root_reference_a = first_chord_a["root_pitch_class"]
    root_reference_b = first_chord_b["root_pitch_class"]

    return _position_sensitive_bar_alignment(
        bars_a,
        bars_b,
        root_reference_a,
        root_reference_b,
    )


def _harmony_similarity(
    a: dict,
    b: dict,
) -> float | None:
    """
    Production harmonic similarity.

    Uses position-sensitive, transposition-independent
    bar-level alignment.
    """

    return _bar_harmony_similarity(a, b)



# ---------------------------------------------------------------------
# Combined similarity
# ---------------------------------------------------------------------


def _episode_section_alignment(
    episode_a: dict,
    episode_b: dict,
) -> tuple[float, float] | None:
    """
    Compare the sections and section-relative positions of two
    tonal episodes.

    Returns:
        (section_match, local_position_match)

    Returns None when section metadata is unavailable.
    """

    visits_a = episode_a.get("section_visits", [])
    visits_b = episode_b.get("section_visits", [])

    if not visits_a or not visits_b:
        return None

    matching_section_found = False
    best_local_position = 0.0

    for visit_a in visits_a:
        label_a = str(
            visit_a.get("section_label") or ""
        ).strip().casefold()

        position_a = visit_a.get("section_position")

        if not label_a:
            continue

        if (
            not isinstance(position_a, (int, float))
            or isinstance(position_a, bool)
        ):
            continue

        for visit_b in visits_b:
            label_b = str(
                visit_b.get("section_label") or ""
            ).strip().casefold()

            position_b = visit_b.get("section_position")

            if label_a != label_b:
                continue

            if (
                not isinstance(position_b, (int, float))
                or isinstance(position_b, bool)
            ):
                continue

            matching_section_found = True

            position_difference = abs(
                position_a - position_b
            )

            local_position_score = max(
                0.0,
                1.0 - position_difference / 0.5,
            )

            best_local_position = max(
                best_local_position,
                local_position_score,
            )

    if not matching_section_found:
        return 0.0, 0.0

    return 1.0, best_local_position


def _episode_evidence_quality(
    episode: dict,
) -> float | None:
    """
    Estimate the evidence quality of a tonal episode.

    Uses every event in the episode. Missing evidence metadata
    is ignored to preserve compatibility with older data.
    """

    events = episode.get("events", [])

    if not isinstance(events, list) or not events:
        return None

    event_qualities = []

    for event in events:
        if not isinstance(event, dict):
            continue

        components = []

        evidence_score = event.get("evidence_score")

        if (
            isinstance(evidence_score, (int, float))
            and not isinstance(evidence_score, bool)
        ):
            components.append(
                max(0.0, min(1.0, evidence_score))
            )

        target_tonic_bars = event.get("target_tonic_bars")

        if (
            isinstance(target_tonic_bars, (int, float))
            and not isinstance(target_tonic_bars, bool)
            and target_tonic_bars >= 0
        ):
            components.append(
                min(target_tonic_bars / 3, 1.0)
            )

        if components:
            event_qualities.append(
                0.75 * (
                    sum(components) / len(components)
                )
                + 0.25 * min(
                    target_tonic_bars / 3, 1.0
                )
                if (
                    isinstance(target_tonic_bars, (int, float))
                    and not isinstance(target_tonic_bars, bool)
                    and target_tonic_bars >= 0
                )
                else sum(components) / len(components)
            )

    if not event_qualities:
        return None

    return sum(event_qualities) / len(event_qualities)


def _episode_evidence_similarity(
    episode_a: dict,
    episode_b: dict,
) -> float:
    """Compare the evidence quality of two tonal episodes."""

    quality_a = _episode_evidence_quality(episode_a)
    quality_b = _episode_evidence_quality(episode_b)

    # Old feature data without evidence remains comparable.
    if quality_a is None or quality_b is None:
        return 1.0

    strongest = max(quality_a, quality_b)

    if strongest == 0:
        return 1.0

    return min(quality_a, quality_b) / strongest


def _tonal_journey_similarity(
    a: dict,
    b: dict,
    episode_field: str = "episodes",
) -> float | None:
    """
    Compare ordered tonal episodes.

    Episode matching considers:
    - Relative destination from the home key.
    - Target mode.
    - Section identity.
    - Position within the section.
    - Global position within the tune.

    The comparison is transposition-independent.
    """

    journey_a = a.get("tonal_journey", {})
    journey_b = b.get("tonal_journey", {})

    if (
        journey_a.get("status") != "analysed"
        or journey_b.get("status") != "analysed"
    ):
        return None

    episodes_a = journey_a.get(episode_field, [])
    episodes_b = journey_b.get(episode_field, [])

    if not episodes_a and not episodes_b:
        return None

    if not episodes_a or not episodes_b:
        return 0.0

    rows = len(episodes_a)
    columns = len(episodes_b)

    previous = [0.0] * (columns + 1)

    for i in range(1, rows + 1):
        current = [0.0] * (columns + 1)
        episode_a = episodes_a[i - 1]

        for j in range(1, columns + 1):
            episode_b = episodes_b[j - 1]

            interval_score = float(
                episode_a.get("relative_interval")
                == episode_b.get("relative_interval")
            )

            mode_score = float(
                episode_a.get("target_mode")
                == episode_b.get("target_mode")
            )

            positions_a = episode_a.get("positions", [])
            positions_b = episode_b.get("positions", [])

            global_position_score = 0.0

            if positions_a and positions_b:
                position_a = positions_a[0]
                position_b = positions_b[0]

                if (
                    isinstance(position_a, (int, float))
                    and not isinstance(position_a, bool)
                    and isinstance(position_b, (int, float))
                    and not isinstance(position_b, bool)
                ):
                    difference = abs(position_a - position_b)

                    global_position_score = max(
                        0.0,
                        1.0 - difference / 0.25,
                    )

            section_alignment = _episode_section_alignment(
                episode_a,
                episode_b,
            )

            if section_alignment is None:
                # Backwards compatibility for old feature data
                # that has no section metadata.
                match_score = (
                    0.50 * interval_score
                    + 0.25 * mode_score
                    + 0.25 * global_position_score
                )

            else:
                section_score, local_position_score = (
                    section_alignment
                )

                match_score = (
                    0.35 * interval_score
                    + 0.20 * mode_score
                    + 0.25 * section_score
                    + 0.15 * local_position_score
                    + 0.05 * global_position_score
                )

            evidence_similarity = (
                _episode_evidence_similarity(
                    episode_a,
                    episode_b,
                )
            )

            match_score *= evidence_similarity

            current[j] = max(
                previous[j],
                current[j - 1],
                previous[j - 1] + match_score,
            )

        previous = current

    return previous[columns] / max(rows, columns)


def _combined_tonal_journey_similarity(
    a: dict,
    b: dict,
) -> float | None:
    """
    Combine strong tonal evidence, using ordinary tonicisations
    as a weaker fallback when no strong evidence is available.

    Ordinary tonicisation episodes include supported tonicisations,
    so they are deliberately not added to the strong scores.
    """

    modulation = _tonal_journey_similarity(
        a,
        b,
        "episodes",
    )

    supported_tonicisation = _tonal_journey_similarity(
        a,
        b,
        "supported_tonicisation_episodes",
    )

    strong_scores = [
        score
        for score in (
            modulation,
            supported_tonicisation,
        )
        if score is not None
    ]

    if strong_scores:
        return sum(strong_scores) / len(strong_scores)

    ordinary_tonicisation = _tonal_journey_similarity(
        a,
        b,
        "tonicisation_episodes",
    )

    if ordinary_tonicisation is None:
        return None

    # Do not penalise a tune when the other tune has no
    # ordinary tonicisation evidence to compare against.
    if ordinary_tonicisation == 0.0:
        return None

    # Ordinary tonicisations are useful, but weaker evidence.
    return 0.75 * ordinary_tonicisation


def _tonal_persistence_similarity(
    a: dict,
    b: dict,
    episode_field: str = "episodes",
) -> float | None:
    """
    Compare supporting spans of corresponding tonal episodes.

    Only episodes with matching relative destinations and modes,
    and sufficiently similar positions, are compared.

    The score measures agreement in detected supporting spans,
    not the actual duration of a tonal centre.
    """

    journey_a = a.get("tonal_journey", {})
    journey_b = b.get("tonal_journey", {})

    if (
        journey_a.get("status") != "analysed"
        or journey_b.get("status") != "analysed"
    ):
        return None

    episodes_a = journey_a.get(episode_field, [])
    episodes_b = journey_b.get(episode_field, [])

    if not episodes_a or not episodes_b:
        return None

    rows = len(episodes_a)
    columns = len(episodes_b)

    # Each cell stores:
    # (destination alignment score, matched span count, persistence sum)
    previous = [(0.0, 0, 0.0)] * (columns + 1)

    for i in range(1, rows + 1):
        current = [(0.0, 0, 0.0)] * (columns + 1)
        episode_a = episodes_a[i - 1]

        for j in range(1, columns + 1):
            episode_b = episodes_b[j - 1]

            interval_matches = (
                episode_a["relative_interval"]
                == episode_b["relative_interval"]
            )

            mode_matches = (
                episode_a["target_mode"]
                == episode_b["target_mode"]
            )

            position_difference = abs(
                episode_a["positions"][0]
                - episode_b["positions"][0]
            )

            position_score = max(
                0.0,
                1.0 - position_difference / 0.25,
            )

            destination_score = (
                0.50 * float(interval_matches)
                + 0.25 * float(mode_matches)
                + 0.25 * position_score
            )

            # Only compare persistence when the episodes
            # represent the same destination and mode,
            # at approximately the same point in the tune.
            persistence_score = 0.0
            persistence_count = 0

            start_a = episode_a.get("start_bar")
            end_a = episode_a.get("end_bar")
            start_b = episode_b.get("start_bar")
            end_b = episode_b.get("end_bar")

            valid_spans = all(
                isinstance(value, int) and not isinstance(value, bool)
                for value in (start_a, end_a, start_b, end_b)
            ) and end_a >= start_a and end_b >= start_b

            if (
                interval_matches
                and mode_matches
                and position_score > 0.0
                and valid_spans
            ):
                span_a = end_a - start_a + 1
                span_b = end_b - start_b + 1

                persistence_score = (
                    min(span_a, span_b)
                    / max(span_a, span_b)
                )
                persistence_count = 1

            previous_cell = previous[j]
            current_cell = current[j - 1]
            diagonal = previous[j - 1]

            match_cell = (
                diagonal[0] + destination_score,
                diagonal[1] + persistence_count,
                diagonal[2] + persistence_score,
            )

            current[j] = max(
                previous_cell,
                current_cell,
                match_cell,
            )

        previous = current

    _, matched_count, persistence_total = previous[columns]

    if matched_count == 0:
        return None

    return persistence_total / matched_count



def _tonal_persistence_coverage(
    a: dict,
    b: dict,
    episode_field: str = "episodes",
) -> float | None:
    """
    Measure how much of two tonal journeys can be matched.

    Episodes match when they have the same relative destination
    and mode, and occur at sufficiently similar positions.

    Unlike persistence similarity, matching does not require
    valid supporting spans.

    Coverage is the number of matched episodes divided by the
    length of the longer episode sequence.

    Returns None when either journey is unanalysed or both
    journeys contain no episodes.
    """

    journey_a = a.get("tonal_journey", {})
    journey_b = b.get("tonal_journey", {})

    if (
        journey_a.get("status") != "analysed"
        or journey_b.get("status") != "analysed"
    ):
        return None

    episodes_a = journey_a.get(episode_field, [])
    episodes_b = journey_b.get(episode_field, [])

    if not episodes_a and not episodes_b:
        return None

    if not episodes_a or not episodes_b:
        return 0.0

    rows = len(episodes_a)
    columns = len(episodes_b)

    # LCS-style alignment: count corresponding episodes
    # while preserving their order.
    previous = [0] * (columns + 1)

    for i in range(1, rows + 1):
        current = [0] * (columns + 1)
        episode_a = episodes_a[i - 1]

        for j in range(1, columns + 1):
            episode_b = episodes_b[j - 1]

            interval_matches = (
                episode_a.get("relative_interval")
                == episode_b.get("relative_interval")
            )

            mode_matches = (
                episode_a.get("target_mode")
                == episode_b.get("target_mode")
            )

            positions_a = episode_a.get("positions", [])
            positions_b = episode_b.get("positions", [])

            position_matches = False

            if positions_a and positions_b:
                position_a = positions_a[0]
                position_b = positions_b[0]

                if (
                    isinstance(position_a, (int, float))
                    and not isinstance(position_a, bool)
                    and isinstance(position_b, (int, float))
                    and not isinstance(position_b, bool)
                ):
                    position_matches = (
                        abs(position_a - position_b) < 0.25
                    )

            if (
                interval_matches
                and mode_matches
                and position_matches
            ):
                match = previous[j - 1] + 1
            else:
                match = 0

            current[j] = max(
                previous[j],
                current[j - 1],
                match,
            )

        previous = current

    matched_count = previous[columns]

    return matched_count / max(rows, columns)


def compare_tune_features(a: dict, b: dict) -> dict:
    """Compare two tunes and return an explainable similarity score."""

    harmony = _harmony_similarity(a, b)
    bar_harmony = harmony
    modulation_journey = _tonal_journey_similarity(
        a,
        b,
        "episodes",
    )
    tonal_journey = _combined_tonal_journey_similarity(a, b)

    tonicisation_journey = _tonal_journey_similarity(
        a,
        b,
        "tonicisation_episodes",
    )

    supported_tonicisation_journey = _tonal_journey_similarity(
        a,
        b,
        "supported_tonicisation_episodes",
    )

    modulation_persistence = _tonal_persistence_similarity(
        a,
        b,
        "episodes",
    )

    tonicisation_persistence = _tonal_persistence_similarity(
        a,
        b,
        "tonicisation_episodes",
    )


    modulation_persistence_coverage = _tonal_persistence_coverage(
        a,
        b,
        "episodes",
    )

    tonicisation_persistence_coverage = _tonal_persistence_coverage(
        a,
        b,
        "tonicisation_episodes",
    )


    time_signature = _time_signature_similarity(
        a["time_signature"],
        b["time_signature"],
    )

    tempo, tempo_basis = _tempo_similarity(a, b)

    structure = _structure_similarity(a, b)

    vocabulary = (
        _weighted_jaccard(a["shape_counts"], b["shape_counts"])
        if a["shape_counts"] and b["shape_counts"]
        else None
    )

    components = {
        "tonal_journey": tonal_journey,
        "harmony": harmony,
        "structure": structure,
        "chord_vocabulary": vocabulary,
        "time_signature": time_signature,
        "tempo": tempo,
    }

    # Missing information is excluded from the denominator rather
    # than treated as a mismatch.
    # A comparison without harmonic information is not meaningful.
    if harmony is None:
        overall = None
    else:
        # Missing secondary information is excluded from the denominator.
        available_weight = sum(
            FEATURE_WEIGHTS[name]
            for name, score in components.items()
            if score is not None
        )

        if available_weight:
            overall = sum(
                FEATURE_WEIGHTS[name] * score
                for name, score in components.items()
                if score is not None
            ) / available_weight
        else:
            overall = 0.0

    reasons = []

    if harmony is not None and harmony >= 0.85:
        reasons.append("Very similar harmonic progressions")

    if time_signature == 1.0:
        reasons.append("Same time signature")

    if tempo is not None and tempo >= 0.85:
        reasons.append("Similar tempo")

    if structure is not None and structure >= 0.85:
        reasons.append("Similar musical structure")

    if vocabulary is not None and vocabulary >= 0.85:
        reasons.append("Similar chord vocabulary")

    if tonal_journey is not None and tonal_journey >= 0.85:
        reasons.append("Very similar tonal journeys")

    return {
        "overall": (
            round(overall, 4)
            if overall is not None
            else None
        ),
        "components": {
            name: (
                round(score, 4)
                if score is not None
                else None
            )
            for name, score in components.items()
        },
        "tempo_basis": tempo_basis,
        "reasons": reasons,
        "diagnostics": {
            "bar_harmony": (
                round(bar_harmony, 4)
                if bar_harmony is not None
                else None
            ),
            "modulation_journey": (
                round(modulation_journey, 4)
                if modulation_journey is not None
                else None
            ),
            "tonicisation_journey": (
                round(tonicisation_journey, 4)
                if tonicisation_journey is not None
                else None
            ),
            "modulation_persistence": (
                round(modulation_persistence, 4)
                if modulation_persistence is not None
                else None
            ),
            "tonicisation_persistence": (
                round(tonicisation_persistence, 4)
                if tonicisation_persistence is not None
                else None
            ),
            "modulation_persistence_coverage": (
                round(modulation_persistence_coverage, 4)
                if modulation_persistence_coverage is not None
                else None
            ),
            "tonicisation_persistence_coverage": (
                round(tonicisation_persistence_coverage, 4)
                if tonicisation_persistence_coverage is not None
                else None
            ),
            "supported_tonicisation_journey": (
                round(supported_tonicisation_journey, 4)
                if supported_tonicisation_journey is not None
                else None
            ),
            "tonal_journey": (
                round(tonal_journey, 4)
                if tonal_journey is not None
                else None
            ),

        },
    }


# ---------------------------------------------------------------------
# Fast candidate selection
# ---------------------------------------------------------------------

def _prefilter_similarity(a: dict, b: dict) -> float:
    """
    Cheap first-stage comparison.

    Full sequence alignment is only performed on promising pairs.
    """

    components = []

    tonal_score = _combined_tonal_journey_similarity(a, b)

    transition_score = _weighted_jaccard(
        a["transition_counts"],
        b["transition_counts"],
    )

    vocabulary_score = _weighted_jaccard(
        a["shape_counts"],
        b["shape_counts"],
    )

    structure_score = _structure_similarity(a, b)

    time_score = _time_signature_similarity(
        a["time_signature"],
        b["time_signature"],
    )

    tempo_score, _ = _tempo_similarity(a, b)

    if tonal_score is not None:
        components.append((0.45, tonal_score))

    if a["transition_counts"] and b["transition_counts"]:
        components.append((0.35, transition_score))

    if a["shape_counts"] and b["shape_counts"]:
        components.append((0.10, vocabulary_score))

    if structure_score is not None:
        components.append((0.05, structure_score))

    if time_score is not None:
        components.append((0.03, time_score))

    if tempo_score is not None:
        components.append((0.02, tempo_score))

    if not components:
        return 0.0

    total_weight = sum(weight for weight, _ in components)

    return sum(
        weight * score
        for weight, score in components
    ) / total_weight


def _select_candidate_pairs(
    features: list[dict],
    candidate_pool: int,
) -> set[tuple[int, int]]:
    """Keep the best pre-filtered candidates for each tune."""

    if candidate_pool < 1:
        raise ValueError("candidate_pool must be at least 1")

    heaps = [[] for _ in features]

    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            # Both tunes must contain recognised chord progressions.
            if (
                not features[i]["progression"]
                or not features[j]["progression"]
            ):
                continue

            score = _prefilter_similarity(features[i], features[j])

            heapq.heappush(
                heaps[i],
                (score, -j, j),
            )

            if len(heaps[i]) > candidate_pool:
                heapq.heappop(heaps[i])

            heapq.heappush(
                heaps[j],
                (score, -i, i),
            )

            if len(heaps[j]) > candidate_pool:
                heapq.heappop(heaps[j])

    pairs = set()

    for i, heap in enumerate(heaps):
        for _, _, j in heap:
            pairs.add((min(i, j), max(i, j)))

    return pairs


# ---------------------------------------------------------------------
# Database loading and analysis
# ---------------------------------------------------------------------

def load_tune_database(directory: str | Path) -> list[dict]:
    directory = Path(directory)

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Tune database directory not found: {directory}"
        )

    tunes = []

    for path in sorted(directory.glob("*.json")):
        if path.name == "import_report.json":
            continue

        with path.open(encoding="utf-8") as file:
            tune = json.load(file)

        tunes.append(
            extract_tune_features(
                tune,
                fallback_id=path.stem,
            )
        )

    if not tunes:
        raise ValueError(
            f"No tune JSON files found in {directory}"
        )

    return tunes


def _build_groups(
    features: list[dict],
    pairs: list[dict],
    threshold: float,
) -> list[dict]:
    """Build connected similarity groups from qualifying pairs."""

    adjacency = defaultdict(set)

    for pair in pairs:
        score = pair["similarity"]["overall"]
        if score is not None and score >= threshold:
            a = pair["index_a"]
            b = pair["index_b"]

            adjacency[a].add(b)
            adjacency[b].add(a)

    visited = set()
    groups = []

    for start in adjacency:
        if start in visited:
            continue

        stack = [start]
        component = []

        while stack:
            current = stack.pop()

            if current in visited:
                continue

            visited.add(current)
            component.append(current)

            stack.extend(adjacency[current] - visited)

        if len(component) < 2:
            continue

        members = [
            {
                "tune_id": features[index]["tune_id"],
                "title": features[index]["title"],
            }
            for index in sorted(component)
        ]

        groups.append({
            "size": len(members),
            "members": members,
        })

    groups.sort(
        key=lambda group: group["size"],
        reverse=True,
    )

    for index, group in enumerate(groups, start=1):
        group["group_id"] = f"group_{index}"

    return groups


def analyse_tune_database(
    directory: str | Path,
    output_path: str | Path | None = None,
    candidate_pool: int = 30,
    threshold: float = 0.72,
    neighbours: int = 10,
) -> dict:
    """
    Analyse a tune database.

    Stage 1: cheap fingerprint comparisons.
    Stage 2: full harmonic sequence comparisons.
    Stage 3: ranked neighbours and similarity groups.
    """

    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    if neighbours < 1:
        raise ValueError("neighbours must be at least 1")

    features = load_tune_database(directory)

    candidate_pairs = _select_candidate_pairs(
        features,
        candidate_pool,
    )

    pair_results = []
    neighbour_lists = defaultdict(list)

    for index_a, index_b in sorted(candidate_pairs):
        a = features[index_a]
        b = features[index_b]

        similarity = compare_tune_features(a, b)

        pair = {
            "index_a": index_a,
            "index_b": index_b,
            "tune_a": {
                "tune_id": a["tune_id"],
                "title": a["title"],
            },
            "tune_b": {
                "tune_id": b["tune_id"],
                "title": b["title"],
            },
            "similarity": similarity,
            "diagnostics": similarity["diagnostics"],
        }

        pair_results.append(pair)

        neighbour_lists[index_a].append({
            "tune_id": b["tune_id"],
            "title": b["title"],
            "similarity": similarity,
        })

        neighbour_lists[index_b].append({
            "tune_id": a["tune_id"],
            "title": a["title"],
            "similarity": similarity,
        })

    pair_results.sort(
        key=lambda pair: (
            pair["similarity"]["overall"]
            if pair["similarity"]["overall"] is not None
            else -1.0
        ),
        reverse=True,
    )

    tune_results = []

    for index, feature in enumerate(features):
        ranked = sorted(
            neighbour_lists[index],
            key=lambda item: (
                item["similarity"]["overall"]
                if item["similarity"]["overall"] is not None
                else -1.0
            ),
            reverse=True,
        )

        tune_results.append({
            "tune_id": feature["tune_id"],
            "title": feature["title"],
            "composer": feature["composer"],
            "style": feature["style"],
            "time_signature": feature["time_signature"],
            "tempo_bpm": feature["tempo_bpm"],
            "tempo_descriptor": feature["tempo_descriptor"],
            "bar_count": feature["bar_count"],
            "chord_count": len(feature["progression"]),
            "unsupported_chords": feature["unsupported_chords"],
            "tonal_journey": feature["tonal_journey"],
            "nearest_neighbours": ranked[:neighbours],
        })

    groups = _build_groups(
        features,
        pair_results,
        threshold,
    )

    total_possible_pairs = (
        len(features) * (len(features) - 1) // 2
    )

    tempo_bpm_count = sum(
        feature["tempo_bpm"] is not None
        for feature in features
    )

    tempo_descriptor_count = sum(
        feature["tempo_descriptor"] is not None
        for feature in features
    )

    time_signature_count = sum(
        feature["time_signature"] is not None
        for feature in features
    )

    summary = {
        "tunes_analysed": len(features),
        "possible_pairs": total_possible_pairs,
        "candidate_pairs_scored": len(pair_results),
        "similarity_threshold": threshold,
        "groups_found": len(groups),
        "tunes_with_numeric_bpm": tempo_bpm_count,
        "tunes_with_tempo_descriptor": tempo_descriptor_count,
        "tunes_with_time_signature": time_signature_count,
        "tunes_with_chord_progressions": sum(
            bool(feature["progression"])
            for feature in features
        ),
    }

    report = {
        "method": {
            "description": (
                "Top-k fingerprint preselection followed by "
                "harmonic sequence alignment."
            ),
            "candidate_pool": candidate_pool,
            "feature_weights": FEATURE_WEIGHTS,
            "tempo_note": (
                "Numerical BPM is preferred. When unavailable, "
                "recognised style descriptions provide weaker "
                "categorical tempo evidence. Missing tempo is "
                "excluded from the overall score."
            ),
            "group_note": (
                "Groups are connected components of qualifying "
                "similarity pairs. Membership is therefore "
                "transitive, not a guarantee that every pair "
                "inside a group exceeds the threshold."
            ),
        },
        "summary": summary,
        "groups": groups,
        "tunes": tune_results,
        "pairs": [
            {
                key: value
                for key, value in pair.items()
                if key not in {"index_a", "index_b"}
            }
            for pair in pair_results
        ],
    }

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return report


# ---------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Find similar tunes in a jazz database."
    )

    parser.add_argument(
        "--database",
        default="data/jazz_database/jazz_full_1460",
    )

    parser.add_argument(
        "--output",
        default="reports/tune_similarity_report.json",
    )

    parser.add_argument(
        "--candidate-pool",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.72,
    )

    parser.add_argument(
        "--neighbours",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    print("Analysing jazz tune database...")
    print(f"Database: {args.database}")

    report = analyse_tune_database(
        directory=args.database,
        output_path=args.output,
        candidate_pool=args.candidate_pool,
        threshold=args.threshold,
        neighbours=args.neighbours,
    )

    summary = report["summary"]

    print("\nAnalysis complete.")
    print(f"Tunes analysed: {summary['tunes_analysed']}")
    print(f"Candidate pairs scored: {summary['candidate_pairs_scored']}")
    print(f"Similar groups found: {summary['groups_found']}")

    print(
        "Tunes with numerical BPM: "
        f"{summary['tunes_with_numeric_bpm']}"
    )

    print(
        "Tunes with tempo descriptions: "
        f"{summary['tunes_with_tempo_descriptor']}"
    )

    print("\nTop 20 similar pairs:")

    for pair in report["pairs"][:20]:
        score = pair["similarity"]["overall"]

        print(
            f"{score:.1%} | "
            f"{pair['tune_a']['title']} "
            f"<-> {pair['tune_b']['title']}"
        )

    print("\nLargest similarity groups:")

    for group in report["groups"][:10]:
        print(f"\n{group['group_id']} ({group['size']} tunes)")

        for member in group["members"]:
            print(f"  - {member['title']}")

    print(f"\nFull report saved to: {args.output}")


if __name__ == "__main__":
    main()
