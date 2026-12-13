
import json
from pathlib import Path

from jazz_recogniser.matching.tune_similarity import (
    _get_chart,
    _extract_bar_progression,
)
from jazz_recogniser.harmony.tonal_analysis import (
    analyse_tonal_journey,
)

DATABASE = Path("data/jazz_database/jazz_full_1460")
COVERAGE = Path("reports/tonal_analysis_coverage.json")

with COVERAGE.open(encoding="utf-8") as f:
    coverage = json.load(f)

entries = coverage["tunes"]

# Three named examples with no detected events.
named_examples = [
    "Zhivago",
    "Chega De Saudade",
    "Reincarnation Of A Lovebird",
    "Jeannine",
    "All Blues",
    "Afro Blue",
    "Bemsha Swing",
]

selected = []

for title in named_examples:
    match = next(
        (t for t in entries if t["title"].lower() == title.lower()),
        None,
    )
    if match:
        selected.append(match)

# Three longest tunes for which home-key inference failed.
unknown = sorted(
    (
        t for t in entries
        if t["status"] == "unknown_home_key"
    ),
    key=lambda t: t["bar_count"],
    reverse=True,
)

selected.extend(unknown[:3])

# Index raw database files by tune ID.
raw_tunes = {}

for path in DATABASE.glob("*.json"):
    if path.name == "import_report.json":
        continue

    with path.open(encoding="utf-8") as f:
        tune = json.load(f)

    tune_id = str(tune.get("tune_id") or path.stem)
    raw_tunes[tune_id] = tune

for entry in selected:
    tune_id = entry["tune_id"]
    tune = raw_tunes.get(tune_id)

    print("\n" + "=" * 75)
    print(f'{entry["title"]} ({tune_id})')
    print(f'Coverage status: {entry["status"]}')
    print(f'Bars: {entry["bar_count"]}')

    if tune is None:
        print("RAW TUNE NOT FOUND")
        continue

    chart = _get_chart(tune)
    home_key = chart.get("key") or tune.get("key")
    bars = _extract_bar_progression(chart.get("sections", []))

    print(f"Chart key: {home_key}")

    chords = [
        chord
        for bar in bars
        for chord in bar["chords"]
    ]

    result = analyse_tonal_journey(
        chords,
        home_key,
        len(bars),
    )

    print(f'Analysis status: {result["status"]}')
    print(f'Inferred/provided key: {result["home_key"]}')

    print("\nWINDOW ANALYSIS")

for window in result["window_analysis"]["windows"]:
    best = window["best_candidate"]

    print(
        f'Bars {window["start_bar"]:>3}-{window["end_bar"]:<3} '
        f'Best: {best["note"]} {best["mode"]:<5} '
        f'Score: {best["score"]:.3f} '
        f'Margin: {window["margin"]:.3f} '
        f'Home margin: {window["home_margin"]:.3f} '
        f'Accepted: {window["accepted"]}'
    )

    for candidate in window["top_candidates"]:
        print(
            f'    {candidate["note"]} {candidate["mode"]:<5} '
            f'score={candidate["score"]:.3f}, '
            f'tonics={candidate["tonic_bars"]}, '
            f'fit={candidate["scale_fit"]:.3f}'
        )

    for bar in bars:
        symbols = [c["symbol"] for c in bar["chords"]]
        print(f'{bar["bar_number"]:>3}: {" | ".join(symbols) or "(no chord)"}')
