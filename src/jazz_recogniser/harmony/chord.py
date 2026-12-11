
from dataclasses import dataclass
import re

from jazz_recogniser.harmony.pitch import note_to_pitch_class
from jazz_recogniser.harmony.chord_qualities import CHORD_INTERVALS


@dataclass(frozen=True)
class Chord:
    root: str
    root_pitch_class: int
    quality: str
    alterations: tuple[str, ...]


QUALITY_SUFFIXES = {
    "m7b5": "half_diminished7",
    "maj7": "major7",
    "mmaj7": "minor_major7",
    "m7": "minor7",
    "7": "dominant7",
    "m6": "minor6",
    "6": "major6",
    "m": "minor",
    "dim": "diminished",
    "aug": "augmented",
    "sus2": "sus2",
    "sus4": "sus4",
    "": "major",
}

ALTERATION_PATTERN = re.compile(r"(b|#)(5|9|11|13)")


def parse_chord_symbol(symbol: str) -> Chord:
    if not isinstance(symbol, str):
        raise ValueError("Chord symbol must be a string")

    symbol = symbol.strip()

    match = re.fullmatch(r"([A-Ga-g][#b]?)(.*)", symbol)

    if not match:
        raise ValueError(f"Invalid chord symbol: {symbol}")

    root = match.group(1)
    suffix = match.group(2)

    root_pitch_class = note_to_pitch_class(root)

    # Find the longest matching quality suffix.
    quality_suffix = None

    for candidate in sorted(QUALITY_SUFFIXES, key=len, reverse=True):
        if suffix.startswith(candidate):
            quality_suffix = candidate
            break

    if quality_suffix is None:
        raise ValueError(f"Unknown chord quality: {symbol}")

    quality = QUALITY_SUFFIXES[quality_suffix]
    remaining = suffix[len(quality_suffix):]

    alterations = []

    # Parse any remaining alterations.
    while remaining:
        alteration_match = ALTERATION_PATTERN.match(remaining)

        if not alteration_match:
            raise ValueError(f"Invalid chord alteration: {remaining}")

        alterations.append(alteration_match.group())
        remaining = remaining[alteration_match.end():]

    return Chord(
        root=root,
        root_pitch_class=root_pitch_class,
        quality=quality,
        alterations=tuple(alterations),
    )


ALTERATION_INTERVALS = {
    "b5": 6,
    "#5": 8,
    "b9": 13,
    "#9": 15,
    "#11": 18,
    "b13": 20,
}


def chord_to_pitch_classes(chord: Chord) -> tuple[int, ...]:
    intervals = list(CHORD_INTERVALS[chord.quality])

    for alteration in chord.alterations:
        if alteration not in ALTERATION_INTERVALS:
            raise ValueError(f"Unsupported alteration: {alteration}")

        interval = ALTERATION_INTERVALS[alteration]

        # Altered fifths replace the perfect fifth.
        if alteration in ("b5", "#5"):
            fifth_index = intervals.index(7)
            intervals[fifth_index] = interval
        else:
            intervals.append(interval)

    # Convert intervals into pitch classes, avoiding duplicate notes.
    pitch_classes = []

    for interval in intervals:
        pitch_class = (chord.root_pitch_class + interval) % 12

        if pitch_class not in pitch_classes:
            pitch_classes.append(pitch_class)

    return tuple(pitch_classes)
