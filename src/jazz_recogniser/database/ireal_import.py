
from __future__ import annotations

from dataclasses import asdict, dataclass
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import urllib.parse

from pyRealParser import Tune

from jazz_recogniser.harmony.chord import parse_chord_symbol


# ---------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------

@dataclass
class ImportedChord:
    symbol: str
    normalised_symbol: str | None
    parse_status: str


@dataclass
class ImportedBar:
    bar_number: int
    chords: list[ImportedChord]
    repeat_symbol: str | None
    raw_content: str


@dataclass
class ImportedSection:
    section_id: str
    label: str
    bars: list[ImportedBar]


@dataclass
class ImportedTune:
    tune_id: str
    title: str
    composer: str
    style: str
    key: str
    time_signature: list[int]
    sections: list[ImportedSection]
    original_chart: str
    source_record: str
    structural_events: list[dict]
    expanded_measures: list[list[str]]
    warnings: list[str]


# ---------------------------------------------------------------------
# HTML playlist extraction
# ---------------------------------------------------------------------

class IRealLinkExtractor(HTMLParser):
    """Find iReal Pro playlist links in an exported HTML file."""

    def __init__(self):
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() != "a":
            return

        attributes = dict(attrs)
        href = attributes.get("href", "")

        if href.startswith("irealb://"):
            self.links.append(href)


def extract_ireal_link(html_path: str | Path) -> str:
    """Return the irealb:// link from an exported playlist."""

    html_path = Path(html_path)
    html = html_path.read_text(encoding="utf-8")

    parser = IRealLinkExtractor()
    parser.feed(html)

    if not parser.links:
        raise ValueError(f"No iReal Pro link found in {html_path}")

    if len(parser.links) > 1:
        raise ValueError(
            f"Expected one playlist link, found {len(parser.links)}"
        )

    return parser.links[0]


# ---------------------------------------------------------------------
# iReal URL decoding
# ---------------------------------------------------------------------

CHORDS_PREFIX = "1r34LbKcu7"

# Recognises common iReal chord symbols, including slash chords.
CHORD_PATTERN = re.compile(
    r"(?<!/)([A-GNn][^A-GN/]*(?:/[A-GN][#b]?)?)"
)


def extract_tune_records(ireal_url: str) -> list[str]:
    """
    Split a playlist URL into individual tune records.

    The final playlist-name field is excluded. We identify actual tune
    records by the iReal chart-data prefix rather than assuming that
    every segment is a song.
    """

    decoded_url = urllib.parse.unquote(ireal_url)

    if not decoded_url.startswith("irealb://"):
        raise ValueError("Not an iReal Pro playlist URL")

    payload = decoded_url[len("irealb://"):]

    records = payload.split("===")

    return [
        record
        for record in records
        if CHORDS_PREFIX in record
    ]


def decode_tune_records(records: list[str]):
    """Decode individual records using pyRealParser."""

    decoded = []
    failures = []

    for index, record in enumerate(records, start=1):
        try:
            tune = Tune(record)
            decoded.append((record, tune))
        except Exception as error:
            failures.append({
                "record_number": index,
                "error": str(error),
                "record": record,
            })

    return decoded, failures


# ---------------------------------------------------------------------
# Chord notation conversion
# ---------------------------------------------------------------------

def normalise_ireal_chord_symbol(symbol: str) -> str:
    """
    Convert common iReal chord notation into notation supported by
    jazz_recogniser.harmony.chord.parse_chord_symbol.

    The original symbol is always retained separately.
    """

    match = re.fullmatch(r"([A-G][#b]?)(.*)", symbol.strip())

    if not match:
        raise ValueError(f"Unrecognised chord symbol: {symbol}")

    root, suffix = match.groups()

    # iReal minor notation: C-, C-7, C-6
    if suffix.startswith("-"):
        suffix = "m" + suffix[1:]

    # iReal major-seventh notation: C^7
    elif suffix.startswith("^"):
        suffix = "maj" + suffix[1:]

    # iReal half-diminished notation: Ch7
    elif suffix.startswith("h"):
        suffix = "m7b5" + suffix[2:]

    # Common diminished and augmented notation
    elif suffix.startswith("o"):
        suffix = "dim" + suffix[1:]

    elif suffix.startswith("+"):
        suffix = "aug" + suffix[1:]

    return root + suffix


def inspect_chord_symbol(symbol: str) -> ImportedChord:
    """Normalise and check a chord without discarding the original."""

    try:
        normalised = normalise_ireal_chord_symbol(symbol)
        parse_chord_symbol(normalised)

        return ImportedChord(
            symbol=symbol,
            normalised_symbol=normalised,
            parse_status="supported",
        )

    except ValueError:
        return ImportedChord(
            symbol=symbol,
            normalised_symbol=None,
            parse_status="unsupported",
        )


# ---------------------------------------------------------------------
# Chart parsing
# ---------------------------------------------------------------------

SECTION_PATTERN = re.compile(r"\*([A-Z])")
TIME_SIGNATURE_PATTERN = re.compile(r"T(\d)(\d)")


def extract_prefix_markers(content: str) -> tuple[str, list[str]]:
    """
    Remove recognised structural markers appearing at the beginning
    of a chart segment.

    U is deliberately recorded as unresolved. We do not assume its
    meaning.
    """

    markers = []

    content = content.strip()

    while True:
        match = re.match(r"^(U|S|Q|N\d)", content)

        if not match:
            break

        marker = match.group(1)
        markers.append(marker)
        content = content[len(marker):].lstrip()

    return content, markers


def parse_chart_string(
    chart_string: str,
) -> tuple[list[ImportedSection], list[int], list[dict]]:
    """
    Parse a decoded iReal chart into sections, bars and structural
    events.

    This does not assign chord beats or durations.

    Bar delimiters are interpreted as boundaries, while the delimiter
    symbols themselves are preserved in structural_events.
    """

    sections: list[ImportedSection] = []
    structural_events: list[dict] = []

    active_label = "Unlabelled"
    current_section: ImportedSection | None = None

    time_signature = [4, 4]
    bar_number = 0

    # Retain delimiters so repeat and section structure is not lost.
    parts = re.split(r"([|{}\[\]])", chart_string)

    for part in parts:

        # Structural delimiters
        if part in {"|", "[", "]", "{", "}"}:
            structural_events.append({
                "type": "bar_delimiter",
                "symbol": part,
                "after_bar": bar_number,
            })
            continue

        content = part.strip()

        if not content:
            continue

        # Extract section labels
        labels = SECTION_PATTERN.findall(content)

        if labels:
            active_label = labels[-1]
            content = SECTION_PATTERN.sub("", content)

        # Extract time signature
        time_match = TIME_SIGNATURE_PATTERN.search(content)

        if time_match:
            time_signature = [
                int(time_match.group(1)),
                int(time_match.group(2)),
            ]
            content = TIME_SIGNATURE_PATTERN.sub("", content)

        # Extract leading structural markers
        content, markers = extract_prefix_markers(content)

        for marker in markers:
            structural_events.append({
                "type": "unresolved_or_structural_marker",
                "symbol": marker,
                "before_bar": bar_number + 1,
            })

        content = content.strip()

        if not content:
            continue

        # A new section is created whenever the label changes.
        if current_section is None or current_section.label != active_label:
            section_id = f"{active_label}-{len(sections) + 1}"

            current_section = ImportedSection(
                section_id=section_id,
                label=active_label,
                bars=[],
            )

            sections.append(current_section)

        bar_number += 1

        # Recognise standalone repeat symbols.
        repeat_symbol = None

        if content.lower() == "x":
            repeat_symbol = "single_bar_repeat"

        elif content.lower() == "r":
            repeat_symbol = "two_bar_repeat"

        # Use pyRealParser's chord recogniser to identify chord tokens.
        # We do not use its flattened measure output as the source of
        # section or bar boundaries.
        chord_symbols = [
            symbol.strip()
            for symbol in CHORD_PATTERN.findall(content)
            if symbol.strip()
        ]

        chords = []

        for symbol in chord_symbols:
            if symbol.lower() in {"n", "nn"}:
                structural_events.append({
                    "type": "no_chord",
                    "symbol": symbol,
                    "bar_number": bar_number,
                })
                continue

            chords.append(inspect_chord_symbol(symbol))

        current_section.bars.append(
            ImportedBar(
                bar_number=bar_number,
                chords=chords,
                repeat_symbol=repeat_symbol,
                raw_content=content,
            )
        )

    return sections, time_signature, structural_events


# ---------------------------------------------------------------------
# Optional repeat-expanded representation
# ---------------------------------------------------------------------

def extract_expanded_measures(tune: Tune) -> list[list[str]]:
    """
    Extract pyRealParser's repeat-expanded measures.

    This is a secondary representation only. It is not used to replace
    the original chart or the section-preserving representation.
    """

    expanded = []

    for measure in tune.measures_as_strings:
        symbols = [
            symbol.strip()
            for symbol in CHORD_PATTERN.findall(measure)
            if symbol.strip()
        ]

        expanded.append(symbols)

    return expanded


# ---------------------------------------------------------------------
# Complete tune import
# ---------------------------------------------------------------------

def slugify(value: str) -> str:
    value = value.lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def import_tune(record: str, tune: Tune) -> ImportedTune:
    """Convert one decoded pyRealParser Tune into our intermediate format."""

    # Some installed pyRealParser versions expose raw_chord_string;
    # older versions may expose only chord_string.
    original_chart = getattr(
        tune,
        "raw_chord_string",
        tune.chord_string,
    )

    sections, time_signature, structural_events = parse_chart_string(
        tune.chord_string
    )

    warnings = []

    if not sections:
        warnings.append("No sections or bars were extracted")

    unsupported = [
        chord.symbol
        for section in sections
        for bar in section.bars
        for chord in bar.chords
        if chord.parse_status != "supported"
    ]

    if unsupported:
        warnings.append(
            "Unsupported chord symbols: " + ", ".join(unsupported)
        )

    if any(
        event["type"] == "unresolved_or_structural_marker"
        and event["symbol"] == "U"
        for event in structural_events
    ):
        warnings.append(
            "The chart contains U markers whose meaning is unresolved"
        )

    return ImportedTune(
        tune_id=slugify(tune.title),
        title=tune.title,
        composer=tune.composer,
        style=tune.style,
        key=tune.key,
        time_signature=time_signature,
        sections=sections,
        original_chart=original_chart,
        source_record=record,
        structural_events=structural_events,
        expanded_measures=extract_expanded_measures(tune),
        warnings=warnings,
    )


# ---------------------------------------------------------------------
# JSON export
# ---------------------------------------------------------------------

def save_imported_tune(
    tune: ImportedTune,
    output_directory: str | Path,
) -> Path:
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = output_directory / f"{tune.tune_id}.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            asdict(tune),
            file,
            indent=2,
            ensure_ascii=False,
        )

    return output_path


def import_playlist(
    html_path: str | Path,
    output_directory: str | Path,
) -> dict:
    """Import every tune in an iReal Pro HTML playlist."""

    ireal_url = extract_ireal_link(html_path)
    records = extract_tune_records(ireal_url)

    decoded, failures = decode_tune_records(records)

    imported = []
    export_failures = []

    for record, tune in decoded:
        try:
            result = import_tune(record, tune)
            output_path = save_imported_tune(result, output_directory)

            imported.append({
                "title": result.title,
                "path": str(output_path),
                "sections": len(result.sections),
                "bars": sum(
                    len(section.bars)
                    for section in result.sections
                ),
                "chords": sum(
                    len(bar.chords)
                    for section in result.sections
                    for bar in section.bars
                ),
                "warnings": result.warnings,
            })

        except Exception as error:
            export_failures.append({
                "title": tune.title,
                "error": str(error),
            })

    report = {
        "source": str(html_path),
        "records_found": len(records),
        "tunes_imported": len(imported),
        "decode_failures": failures,
        "export_failures": export_failures,
        "tunes": imported,
    }

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    report_path = output_directory / "import_report.json"

    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return report
