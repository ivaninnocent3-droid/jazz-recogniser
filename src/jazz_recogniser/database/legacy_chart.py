"""Convert imported database tunes to the older hand-written chart format.

The older format (used by data/tunes/ and experiments/identify_tune.py)
places each chord at a beat with a duration:

    {"chart_id", "title", "key": "G minor", "time_signature": [4, 4],
     "sections": [{"section_id", "label",
                   "bars": [{"bar_number", "chords": [
                       {"beat": 1, "duration": 4, "symbol": "Cm7"}]}]}]}

Imported tunes only record which chords fall in each bar
(expanded_measures), not where, so beat positions are approximated:
- chords split the bar into whole beats, earlier chords taking any
  remainder (three chords in 4/4 last 2, 1, 1 beats, the usual
  iReal Pro reading);
- with more chords than beats, half beats are used instead;
- an empty bar, or one whose chords all fail to parse, continues the
  previous chord; leading bars with no chord yet are dropped.
"""

from jazz_recogniser.database.ireal_import import normalise_ireal_chord_symbol
from jazz_recogniser.harmony.chord import parse_chord_symbol


def convert_key(ireal_key: str | None) -> str:
    """'G-' -> 'G minor', 'Eb' -> 'Eb major'; unknown -> 'C major'."""

    key = (ireal_key or "").strip()

    if not key:
        return "C major"

    if key.endswith("-"):
        tonic, mode = key[:-1], "minor"
    else:
        tonic, mode = key, "major"

    if not tonic or tonic[0].upper() not in "ABCDEFG":
        return "C major"

    return f"{tonic[0].upper()}{tonic[1:]} {mode}"


def split_bar(beats_per_bar: int, chord_count: int) -> list[float]:
    """Durations in beats for chord_count chords sharing one bar."""

    if chord_count <= 0:
        raise ValueError("A bar needs at least one chord")

    # Whole beats where possible, otherwise half beats.
    units_per_beat = 1 if chord_count <= beats_per_bar else 2
    units = beats_per_bar * units_per_beat

    if chord_count > units:
        raise ValueError(
            f"Cannot fit {chord_count} chords into {beats_per_bar} beats"
        )

    base, remainder = divmod(units, chord_count)
    durations = [base + (1 if index < remainder else 0) for index in range(chord_count)]

    return [duration / units_per_beat for duration in durations]


def parseable_symbols(measure: list[str]) -> list[str]:
    """Normalised symbols of the chords in a bar that parse."""

    symbols = []

    for symbol in measure:
        try:
            normalised = normalise_ireal_chord_symbol(symbol)
            parse_chord_symbol(normalised)
        except ValueError:
            continue

        symbols.append(normalised)

    return symbols


def to_legacy_chart(tune: dict) -> dict:
    """Build a single-section legacy chart from a database tune."""

    beats_per_bar, beat_unit = tune["time_signature"]

    bars = []
    previous = None

    for measure in tune["expanded_measures"]:
        symbols = parseable_symbols(measure)

        if not symbols:
            if previous is None:
                continue

            symbols = [previous]

        durations = split_bar(beats_per_bar, len(symbols))

        chords = []
        beat = 1.0

        for symbol, duration in zip(symbols, durations):
            chords.append({"beat": beat, "duration": duration, "symbol": symbol})
            beat += duration

        bars.append({"bar_number": len(bars) + 1, "chords": chords})
        previous = symbols[-1]

    if not bars:
        raise ValueError(f"Tune {tune.get('tune_id')} has no usable chords")

    return {
        "chart_id": tune["tune_id"],
        "title": tune.get("title", tune["tune_id"]),
        "key": convert_key(tune.get("key")),
        "time_signature": [beats_per_bar, beat_unit],
        "sections": [{"section_id": "all", "label": "", "bars": bars}],
    }
