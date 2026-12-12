from jazz_recogniser.harmony.pitch import note_to_pitch_class
from jazz_recogniser.harmony.chord import Chord, chord_to_pitch_classes
from jazz_recogniser.harmony.chord_qualities import CHORD_INTERVALS
from jazz_recogniser.harmony.chord import (
    Chord,
    chord_to_pitch_classes,
    ALTERATION_INTERVALS,
    EXTENSION_INTERVALS,
)
from dataclasses import dataclass

@dataclass(frozen=True)
class ChordInterpretation:
    tonic: str
    roman_numeral: str
    scale_name: str
    interpretation_type: str

CHORD_TONE_ROLES = {
    "major": ("root", "third", "fifth"),
    "minor": ("root", "third", "fifth"),
    "diminished": ("root", "third", "fifth"),
    "augmented": ("root", "third", "fifth"),

    "sus2": ("root", "suspension", "fifth"),
    "sus4": ("root", "suspension", "fifth"),

    "major6": ("root", "third", "fifth", "sixth"),
    "minor6": ("root", "third", "fifth", "sixth"),

    "dominant7": ("root", "third", "fifth", "seventh"),
    "major7": ("root", "third", "fifth", "seventh"),
    "minor7": ("root", "third", "fifth", "seventh"),
    "half_diminished7": ("root", "third", "fifth", "seventh"),
    "diminished7": ("root", "third", "fifth", "seventh"),
    "minor_major7": ("root", "third", "fifth", "seventh"),
    "dominant7sus4": ("root", "suspension", "fifth", "seventh"),
}

CHORD_TONE_ROLE_WEIGHTS = {
    "root": 4,
    "third": 3,
    "fifth": 1,
    "seventh": 3,
    "sixth": 2,
    "suspension": 3,
    "extension": 0.5,
    "slash_bass": 2,
}

MAJOR_SCALE_INTERVALS = (0, 2, 4, 5, 7, 9, 11)

MINOR_SCALE_INTERVALS = {
    "natural_minor": (0, 2, 3, 5, 7, 8, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "melodic_minor": (0, 2, 3, 5, 7, 9, 11),
}

def get_chord_tone_weights(chord: Chord) -> list[float]:
    """Return importance weights for chord tones and extensions."""

    roles = CHORD_TONE_ROLES[chord.quality]

    weights = [
        CHORD_TONE_ROLE_WEIGHTS[role]
        for role in roles
    ]

    for alteration in chord.alterations:
        if alteration not in ("b5", "#5"):
            weights.append(CHORD_TONE_ROLE_WEIGHTS["extension"])

    weights.extend(
        [CHORD_TONE_ROLE_WEIGHTS["extension"]] * len(chord.extensions)
    )

    if chord.bass is not None:
        weights.append(CHORD_TONE_ROLE_WEIGHTS["slash_bass"])

    return weights

def build_scale_pitch_classes(
    tonic: str,
    intervals: tuple[int, ...],
) -> tuple[int, ...]:
    """Build the pitch classes of a scale from its tonic and intervals."""
    tonic_pitch_class = note_to_pitch_class(tonic)

    return tuple(
        (tonic_pitch_class + interval) % 12
        for interval in intervals
    )

def find_scale_degree(
    root_pitch_class: int,
    scale_pitch_classes: tuple[int, ...],
) -> int | None:
    """Find the scale degree of a pitch class, or None if it is outside the scale."""
    try:
        return scale_pitch_classes.index(root_pitch_class) + 1
    except ValueError:
        return None

def build_scale_degree_numeral(
    degree: int,
    scale_pitch_classes: tuple[int, ...],
) -> str | None:
    """Build a Roman numeral using the diatonic quality of a scale degree."""
    if degree < 1 or degree > len(scale_pitch_classes):
        return None

    index = degree - 1
    root = scale_pitch_classes[index]
    third = scale_pitch_classes[(index + 2) % len(scale_pitch_classes)]
    fifth = scale_pitch_classes[(index + 4) % len(scale_pitch_classes)]

    third_interval = (third - root) % 12
    fifth_interval = (fifth - root) % 12

    if (third_interval, fifth_interval) == (3, 6):
        case, suffix = "lower", "°"
    elif (third_interval, fifth_interval) == (3, 7):
        case, suffix = "lower", ""
    elif (third_interval, fifth_interval) == (4, 7):
        case, suffix = "upper", ""
    elif (third_interval, fifth_interval) == (4, 8):
        case, suffix = "upper", "+"
    else:
        return None

    numeral = ROMAN_NUMERALS[degree]

    if case == "lower":
        numeral = numeral.lower()

    return numeral + suffix

def find_chromatic_degree(
    root_pitch_class: int,
    tonic_pitch_class: int,
) -> int:
    """Find the chromatic degree (1–12) relative to a tonic."""
    return (root_pitch_class - tonic_pitch_class) % 12 + 1

def find_dominant_target(root_pitch_class: int) -> int:
    """Return the pitch class a dominant seventh chord resolves towards."""
    return (root_pitch_class - 7) % 12


def interpret_secondary_dominant(
    chord: Chord,
    scale_pitch_classes: tuple[int, ...],
) -> str | None:
    """Interpret a dominant seventh chord as a secondary dominant."""
    if chord.quality != "dominant7":
        return None

    target_pitch_class = find_dominant_target(chord.root_pitch_class)

    target_degree = find_scale_degree(
        target_pitch_class,
        scale_pitch_classes,
    )

    if target_degree is None or target_degree == 1:
        return None

    target_numeral = build_scale_degree_numeral(
        target_degree,
        scale_pitch_classes,
    )

    if target_numeral is None:
        return None

    # Avoid treating diminished or augmented chords as
    # conventional secondary-dominant targets.
    if "°" in target_numeral or "+" in target_numeral:
        return None

    return f"V7/{target_numeral}"


def interpret_chord_in_key(
    chord: Chord,
    tonic: str,
    scale_pitch_classes: tuple[int, ...],
    scale_name: str = "major",
) -> tuple[ChordInterpretation, ...]:
    """Return all supported interpretations of a chord in a candidate key."""
    interpretations = []

    diatonic = interpret_chord_in_scale(
        chord,
        scale_pitch_classes,
    )

    if diatonic is not None:
        interpretations.append(
            ChordInterpretation(
                roman_numeral=diatonic[1],
                tonic=tonic,
                scale_name=scale_name,
                interpretation_type="diatonic",
            )
        )

    secondary_dominant = interpret_secondary_dominant(
        chord,
        scale_pitch_classes,
    )

    if secondary_dominant is not None:
        interpretations.append(
            ChordInterpretation(
                roman_numeral=secondary_dominant,
                tonic=tonic,
                scale_name=scale_name,
                interpretation_type="secondary_dominant",
            )
        )

    return tuple(interpretations)

def interpret_chord_in_minor_key(
    chord: Chord,
    tonic: str,
) -> tuple[ChordInterpretation, ...]:
    """Interpret a chord using all three minor scale forms."""
    interpretations = []

    for scale_name, intervals in MINOR_SCALE_INTERVALS.items():
        scale_pitch_classes = build_scale_pitch_classes(
            tonic,
            intervals,
        )

        interpretations.extend(
            interpret_chord_in_key(
                chord,
                tonic,
                scale_pitch_classes,
                scale_name,
            )
        )

    return tuple(interpretations)

def interpret_chord_in_scale(
    chord: Chord,
    scale_pitch_classes: tuple[int, ...],
) -> tuple[int, str] | None:
    """Interpret a chord's root and quality within a scale."""
    degree = find_scale_degree(
        chord.root_pitch_class,
        scale_pitch_classes,
    )

    if degree is None:
        return None

    numeral = build_roman_numeral(
        degree,
        chord.quality,
    )

    if numeral is None:
        return None

    if not chord_is_diatonic(chord, scale_pitch_classes):
        return None

    return degree, numeral


def chord_is_diatonic(
    chord: Chord,
    scale_pitch_classes: tuple[int, ...],
) -> bool:
    """Check whether every note in a chord belongs to a scale."""
    chord_pitch_classes = set(chord_to_pitch_classes(chord))

    return chord_pitch_classes.issubset(set(scale_pitch_classes))

def chord_scale_compatibility(
    chord: Chord,
    scale_pitch_classes: tuple[int, ...],
) -> float:
    """Weighted scale fit including extensions and slash bass."""

    intervals = list(CHORD_INTERVALS[chord.quality])
    weights = get_chord_tone_weights(chord)

    for alteration in chord.alterations:

        if alteration in ("b5", "#5"):
            intervals[2] = ALTERATION_INTERVALS[alteration]

        else:
            intervals.append(ALTERATION_INTERVALS[alteration])

    for extension in chord.extensions:
        intervals.append(EXTENSION_INTERVALS[extension])

    if chord.bass is not None:

        bass_interval = (
            note_to_pitch_class(chord.bass)
            - chord.root_pitch_class
        ) % 12

        intervals.append(bass_interval)

    total_weight = sum(weights)
    compatible_weight = 0

    for interval, weight in zip(intervals, weights):

        pitch_class = (
            chord.root_pitch_class + interval
        ) % 12

        if pitch_class in scale_pitch_classes:
            compatible_weight += weight

    return (
        compatible_weight / total_weight
        if total_weight
        else 0.0
    )


ROMAN_NUMERALS = {
    1: "I",
    2: "II",
    3: "III",
    4: "IV",
    5: "V",
    6: "VI",
    7: "VII",
}

QUALITY_ROMAN_STYLE = {
    "major": ("upper", ""),
    "minor": ("lower", ""),
    "diminished": ("lower", "°"),
    "augmented": ("upper", "+"),
    "major7": ("upper", "maj7"),
    "minor7": ("lower", "7"),
    "dominant7": ("upper", "7"),
    "half_diminished7": ("lower", "ø7"),
    "diminished7": ("lower", "°7"),
    "minor_major7": ("lower", "maj7"),
    "dominant7sus4": ("upper", "7sus4"),
}

def build_roman_numeral(
    scale_degree: int,
    quality: str,
) -> str | None:
    """Build a Roman numeral from a scale degree and chord quality."""
    if scale_degree not in ROMAN_NUMERALS:
        return None

    if quality not in QUALITY_ROMAN_STYLE:
        return None

    numeral = ROMAN_NUMERALS[scale_degree]
    case, suffix = QUALITY_ROMAN_STYLE[quality]

    if case == "lower":
        numeral = numeral.lower()

    return numeral + suffix