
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
    extensions: tuple[int, ...] = ()
    bass: str | None = None
    is_altered: bool = False


QUALITY_SUFFIXES = {
    "m7b5": "half_diminished7",
    "mmaj7": "minor_major7",
    "mmaj": "minor_major7",
    "maj7": "major7",
    "maj": "major7",
    "7sus4add3": "dominant7sus4add3",
    "7sus4": "dominant7sus4",
    "7sus": "dominant7sus4",
    "dim7": "diminished7",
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
    "add9": "major_add9",
}

ALTERATION_PATTERN = re.compile(r"(b|#)(5|6|9|11|13)")

EXTENSION_INTERVALS = {
    9: 14,
    11: 17,
    13: 21,
}

# An 11th chord includes its 9th.
# A 13th chord includes its 9th and 13th.
EXTENSION_CONTENTS = {
    9: (9,),
    11: (9, 11),
    13: (9, 13),
}


def parse_chord_symbol(symbol: str) -> Chord:
    """Parse chord symbols including extensions, alterations and slash basses."""

    if not isinstance(symbol, str):
        raise ValueError("Chord symbol must be a string")

    symbol = symbol.strip()

    if not symbol:
        raise ValueError("Chord symbol cannot be empty")

    bass = None

    if "/" in symbol:
        if symbol.count("/") != 1:
            raise ValueError(f"Invalid slash chord: {symbol}")

        symbol, bass = symbol.rsplit("/", 1)

        if not re.fullmatch(r"[A-Ga-g][#b]?", bass):
            raise ValueError(f"Invalid slash bass: {bass}")

    match = re.fullmatch(r"([A-Ga-g][#b]?)(.*)", symbol)

    if not match:
        raise ValueError(f"Invalid chord symbol: {symbol}")

    root, suffix = match.groups()
    root_pitch_class = note_to_pitch_class(root)

    is_altered = suffix.endswith("alt")

    if is_altered:
        suffix = suffix[:-3]

        if not suffix:
            suffix = "7"

    # A bare 9, 11 or 13 denotes a dominant extension.
    if suffix.startswith(("9", "11", "13")):
        quality = "dominant7"
        remaining = suffix

    else:
        quality_suffix = next(
            (
                candidate
                for candidate in sorted(
                    QUALITY_SUFFIXES,
                    key=len,
                    reverse=True,
                )
                if suffix.startswith(candidate)
            ),
            None,
        )

        if quality_suffix is None:
            raise ValueError(f"Unknown chord quality: {symbol}")

        quality = QUALITY_SUFFIXES[quality_suffix]
        remaining = suffix[len(quality_suffix):]

    extensions = []
    alterations = []

    while remaining:

        extension_match = re.match(r"(13|11|9)", remaining)

        if extension_match:
            extension = int(extension_match.group(1))

            extensions.extend(EXTENSION_CONTENTS[extension])

            remaining = remaining[extension_match.end():]
            continue

        alteration_match = ALTERATION_PATTERN.match(remaining)

        if alteration_match:
            alterations.append(alteration_match.group())

            remaining = remaining[alteration_match.end():]
            continue

        raise ValueError(f"Invalid chord suffix: {remaining}")

    # Extended minor and major chords conventionally contain a seventh.
    if extensions and quality == "minor":
        quality = "minor7"

    elif extensions and quality == "major":
        quality = "major7"

    extensions = list(dict.fromkeys(extensions))

    return Chord(
        root=root,
        root_pitch_class=root_pitch_class,
        quality=quality,
        alterations=tuple(alterations),
        extensions=tuple(extensions),
        bass=bass,
        is_altered=is_altered,
    )


ALTERATION_INTERVALS = {
    "b5": 6,
    "#5": 8,
    "b6": 8,
    "b9": 13,
    "#9": 15,
    "#11": 18,
    "b13": 20,
}


def chord_to_pitch_classes(chord: Chord) -> tuple[int, ...]:
    """Return pitch classes including extensions and slash bass."""

    intervals = list(CHORD_INTERVALS[chord.quality])

    for alteration in chord.alterations:

        if alteration not in ALTERATION_INTERVALS:
            raise ValueError(f"Unsupported alteration: {alteration}")

        interval = ALTERATION_INTERVALS[alteration]

        if alteration in ("b5", "#5"):

            if 7 not in intervals:
                raise ValueError(
                    f"{alteration} cannot replace a missing perfect fifth"
                )

            intervals[intervals.index(7)] = interval

        else:
            intervals.append(interval)

    for extension in chord.extensions:
        intervals.append(EXTENSION_INTERVALS[extension])

    pitch_classes = []

    for interval in intervals:

        pitch_class = (
            chord.root_pitch_class + interval
        ) % 12

        if pitch_class not in pitch_classes:
            pitch_classes.append(pitch_class)

    if chord.bass is not None:

        bass_pitch_class = note_to_pitch_class(chord.bass)

        if bass_pitch_class not in pitch_classes:
            pitch_classes.append(bass_pitch_class)

    return tuple(pitch_classes)
