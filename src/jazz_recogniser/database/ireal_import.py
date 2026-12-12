
from __future__ import annotations

from dataclasses import asdict, dataclass
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import urllib.parse

from pyRealParser import Tune

from jazz_recogniser.harmony.chord import parse_chord_symbol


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
# HTML extraction
# ---------------------------------------------------------------------

class IRealLinkExtractor(HTMLParser):

    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):

        if tag.lower() != "a":
            return

        href = dict(attrs).get("href", "")

        if href.startswith("irealb://"):
            self.links.append(href)


def extract_ireal_link(html_path: str | Path) -> str:

    html_path = Path(html_path)

    parser = IRealLinkExtractor()
    parser.feed(html_path.read_text(encoding="utf-8"))

    if not parser.links:
        raise ValueError(f"No iReal Pro link found in {html_path}")

    if len(parser.links) > 1:
        raise ValueError(
            f"Expected one playlist link, found {len(parser.links)}"
        )

    return parser.links[0]


# ---------------------------------------------------------------------
# URL decoding
# ---------------------------------------------------------------------

CHORDS_PREFIX = "1r34LbKcu7"


def extract_tune_records(ireal_url: str) -> list[str]:

    decoded_url = urllib.parse.unquote(ireal_url)

    if not decoded_url.startswith("irealb://"):
        raise ValueError("Not an iReal Pro playlist URL")

    payload = decoded_url[len("irealb://"):]

    return [
        record
        for record in payload.split("===")
        if CHORDS_PREFIX in record
    ]


def decode_tune_records(records: list[str]):

    decoded = []
    failures = []

    for index, record in enumerate(records, start=1):

        try:
            decoded.append((record, Tune(record)))

        except Exception as error:
            failures.append({
                "record_number": index,
                "error": str(error),
                "record": record,
            })

    return decoded, failures


# ---------------------------------------------------------------------
# Chord normalisation
# ---------------------------------------------------------------------

def normalise_ireal_chord_symbol(symbol: str) -> str:
    """Convert iReal chord notation into the project's notation."""

    symbol = symbol.strip()

    if symbol.count("/") > 1:
        raise ValueError(f"Invalid slash chord: {symbol}")

    bass = None

    if "/" in symbol:
        symbol, bass = symbol.rsplit("/", 1)

        if not re.fullmatch(r"[A-G][#b]?", bass):
            raise ValueError(f"Invalid slash bass: {bass}")

    match = re.fullmatch(r"([A-G][#b]?)(.*)", symbol)

    if not match:
        raise ValueError(f"Unrecognised chord symbol: {symbol}")

    root, suffix = match.groups()

    if suffix.startswith("-^"):
        suffix = "mmaj" + suffix[2:]

    elif suffix.startswith("-"):
        suffix = "m" + suffix[1:]

    elif suffix.startswith("^"):
        suffix = "maj" + suffix[1:]

    elif suffix.startswith("h7"):
        suffix = "m7b5" + suffix[2:]

    elif suffix.startswith("h"):
        suffix = "m7b5" + suffix[1:]

    elif suffix.startswith("o7"):
        suffix = "dim7" + suffix[2:]

    elif suffix.startswith("o"):
        suffix = "dim" + suffix[1:]

    elif suffix.startswith("+"):
        suffix = "aug" + suffix[1:]

    if suffix.startswith("7sus") and not suffix.startswith("7sus4"):
        suffix = "7sus4" + suffix[4:]

    result = root + suffix

    if bass is not None:
        result += "/" + bass

    return result


def inspect_chord_symbol(symbol: str) -> ImportedChord:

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
# Tokenisation
# ---------------------------------------------------------------------

SECTION_OR_DELIMITER_PATTERN = re.compile(
    r"(\*[A-Z]|[|{}\[\]])"
)

TIME_SIGNATURE_PATTERN = re.compile(r"T(\d)(\d)")

ROOT_PATTERN = re.compile(
    r"^([A-Ga-g][#b]?)(.*)$"
)

# Finds consecutive iReal chord symbols in measures where
# pyRealParser has removed the spaces between them.
#
# Examples:
#   D-7G7       -> D-7, G7
#   C#-7F#7     -> C#-7, F#7
#   Gh7C7b9     -> Gh7, C7b9
#   B-7/A       -> B-7/A
CONCATENATED_CHORD_PATTERN = re.compile(
    r"(?<!/)([A-G][#b]?[^A-G/]*(?:/[A-G][#b]?)?)"
)

CHORD_SUFFIX_STARTS = (
    "-", "^", "h", "o", "+", "m", "maj",
    "dim", "aug", "sus", "6", "7", "9",
    "11", "13",
)


def _looks_like_chord_token(token: str) -> bool:
    """Reject ordinary text such as Fine>, D.C. and C. al."""

    match = ROOT_PATTERN.fullmatch(token)

    if not match:
        return False

    suffix = match.group(2)

    return (
        not suffix
        or suffix.startswith(CHORD_SUFFIX_STARTS)
    )


def _split_chart_tokens(content: str):

    annotations = re.findall(r"<([^>]*)>", content)

    content = re.sub(r"<[^>]*>", " ", content)

    tokens = []
    buffer = []
    parenthesis_depth = 0

    def flush():

        if buffer:
            token = "".join(buffer).strip()

            if token:
                tokens.append(token)

            buffer.clear()

    for character in content:

        if character == "(":

            if parenthesis_depth == 0:
                flush()

            parenthesis_depth += 1

        elif character == ")":

            if parenthesis_depth:
                parenthesis_depth -= 1

        elif parenthesis_depth:
            continue

        elif character.isspace() or character == ",":
            flush()

        else:
            buffer.append(character)

    flush()

    return tokens, annotations


def extract_chord_symbols(content: str):

    tokens, annotations = _split_chart_tokens(content)

    symbols = []

    for token in tokens:

        if token.lower() in {"n", "nn"}:
            symbols.append(token)

        elif _looks_like_chord_token(token):
            symbols.append(token)

    return symbols, annotations


# ---------------------------------------------------------------------
# Structural markers
# ---------------------------------------------------------------------

def extract_prefix_markers(content: str):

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


# ---------------------------------------------------------------------
# Chart parsing
# ---------------------------------------------------------------------

def parse_chart_string(chart_string: str):

    sections = []
    structural_events = []

    section_counts = {}

    current_section = None

    time_signature = [4, 4]
    bar_number = 0

    parts = SECTION_OR_DELIMITER_PATTERN.split(chart_string)

    for part in parts:

        if not part:
            continue

        # Every section marker starts a new section occurrence.
        if re.fullmatch(r"\*[A-Z]", part):

            label = part[1]

            section_counts[label] = (
                section_counts.get(label, 0) + 1
            )

            current_section = ImportedSection(
                section_id=f"{label}-{section_counts[label]}",
                label=label,
                bars=[],
            )

            sections.append(current_section)

            structural_events.append({
                "type": "section_start",
                "symbol": part,
                "section_id": current_section.section_id,
                "after_bar": bar_number,
            })

            continue

        # Preserve chart delimiters.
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

        # Time signature.
        time_match = TIME_SIGNATURE_PATTERN.search(content)

        if time_match:

            time_signature = [
                int(time_match.group(1)),
                int(time_match.group(2)),
            ]

            content = TIME_SIGNATURE_PATTERN.sub(
                "",
                content,
                count=1,
            )

        # Prefix markers.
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

        if current_section is None:

            section_counts["Unlabelled"] = (
                section_counts.get("Unlabelled", 0) + 1
            )

            current_section = ImportedSection(
                section_id=(
                    f"Unlabelled-{section_counts['Unlabelled']}"
                ),
                label="Unlabelled",
                bars=[],
            )

            sections.append(current_section)

        bar_number += 1

        repeat_symbol = None

        if content.lower() == "x":
            repeat_symbol = "single_bar_repeat"

        elif content.lower() == "r":
            repeat_symbol = "two_bar_repeat"

        chord_symbols, annotations = extract_chord_symbols(content)

        for annotation in annotations:

            structural_events.append({
                "type": "text_annotation",
                "text": annotation,
                "bar_number": bar_number,
            })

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
# Repeat-expanded representation
# ---------------------------------------------------------------------

def _split_concatenated_chord_token(token: str) -> list[str]:
    """
    Split multiple chord symbols that have been concatenated
    without spaces.

    Preserve a token unchanged if it is already a valid chord,
    or if it cannot be safely split.
    """

    # First check whether the entire token is already a valid chord.
    inspected = inspect_chord_symbol(token)

    if inspected.parse_status == "supported":
        return [token]

    # Attempt to identify multiple consecutive chord symbols.
    candidates = CONCATENATED_CHORD_PATTERN.findall(token)

    # Only accept the split if every character belongs to a
    # recognised chord candidate.
    if (
        len(candidates) > 1
        and "".join(candidates) == token
    ):
        return candidates

    # Retain unsupported or ambiguous symbols rather than
    # silently discarding them.
    return [token]


def extract_expanded_measures(tune: Tune):
    """
    Extract expanded measures while preserving individual
    chord boundaries.

    pyRealParser can concatenate multiple chords within a measure,
    so each token is checked for possible chord boundaries.
    """

    expanded = []

    for measure in tune.measures_as_strings:

        symbols, _ = extract_chord_symbols(measure)

        expanded_symbols = []

        for symbol in symbols:

            if symbol.lower() in {"n", "nn"}:
                continue

            expanded_symbols.extend(
                _split_concatenated_chord_token(symbol)
            )

        expanded.append(expanded_symbols)

    return expanded


# ---------------------------------------------------------------------
# Complete tune import
# ---------------------------------------------------------------------

def slugify(value: str) -> str:

    value = value.lower()

    value = re.sub(r"[^a-z0-9]+", "_", value)

    return value.strip("_")


def import_tune(record: str, tune: Tune):

    original_chart = getattr(
        tune,
        "raw_chord_string",
        tune.chord_string,
    )

    sections, time_signature, structural_events = (
        parse_chart_string(original_chart)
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
            "Unsupported chord symbols: "
            + ", ".join(unsupported)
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

def save_imported_tune(tune: ImportedTune, output_directory):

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


def import_playlist(html_path, output_directory):

    ireal_url = extract_ireal_link(html_path)

    records = extract_tune_records(ireal_url)

    decoded, failures = decode_tune_records(records)

    imported = []
    export_failures = []

    for record, tune in decoded:

        try:

            result = import_tune(record, tune)

            output_path = save_imported_tune(
                result,
                output_directory,
            )

            explicit_chords = sum(
                len(bar.chords)
                for section in result.sections
                for bar in section.bars
            )

            expanded_chord_events = sum(
                len(measure)
                for measure in result.expanded_measures
            )

            imported.append({
                "title": result.title,
                "path": str(output_path),
                "sections": len(result.sections),
                "bars": sum(
                    len(section.bars)
                    for section in result.sections
                ),
                "chords": explicit_chords,
                "explicit_chords": explicit_chords,
                "expanded_chord_events": expanded_chord_events,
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
