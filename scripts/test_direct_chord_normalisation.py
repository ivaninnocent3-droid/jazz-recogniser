
from jazz_recogniser.database.ireal_import import (
    normalise_ireal_chord_symbol,
)
from jazz_recogniser.harmony.chord import parse_chord_symbol

examples = [
    "A-7",
    "D-7",
    "Bb-7",
    "B7",
    "G-7",
    "Ab^7",
    "E7at",
    "Dbo",
    "C9",
    "Dh",
]

for symbol in examples:
    try:
        normalised = normalise_ireal_chord_symbol(symbol)
        chord = parse_chord_symbol(normalised)

        print(
            f"{symbol:8} -> {normalised:12} "
            f"({chord.quality})"
        )

    except ValueError as error:
        print(f"{symbol:8} -> FAILED: {error}")
