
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


def print_json(title, data):
    """Print structured diagnostic data in a readable format."""
    print(f"\n{title}")

    if not data:
        print("  None")
        return

    print(json.dumps(data, indent=2, ensure_ascii=False))


with COVERAGE.open(encoding="utf-8") as f:
    coverage = json.load(f)

entries = coverage["tunes"]

# Named examples selected for investigating tonal-centre behaviour.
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
        (
            tune
            for tune in entries
            if tune["title"].lower() == title.lower()
        ),
        None,
    )

    if match:
        selected.append(match)
    else:
        print(f"WARNING: Could not find {title!r} in coverage data.")


# Add the three longest tunes for which home-key inference failed.
unknown = sorted(
    (
        tune
        for tune in entries
        if tune["status"] == "unknown_home_key"
    ),
    key=lambda tune: tune["bar_count"],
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


# Analyse each selected tune independently.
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

    # Flatten the chord progression across all bars.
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
    print(f'Home key: {result["home_key"]}')
    print(f'Home key source: {result["home_key_source"]}')

    # ---------------------------------------------------------
    # 1. WINDOW ANALYSIS
    # ---------------------------------------------------------

    print("\nWINDOW ANALYSIS")

    windows = result["window_analysis"]["windows"]

    if not windows:
        print("  No windows analysed.")

    for window in windows:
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

    # ---------------------------------------------------------
    # 2. FINAL TONAL EVENTS
    # ---------------------------------------------------------

    print_json(
        "FINAL COMBINED TONAL EVENTS",
        result["events"],
    )

    # ---------------------------------------------------------
    # 3. MODULATION EPISODES
    # ---------------------------------------------------------

    print_json(
        "MODULATION EPISODES",
        result["episodes"],
    )

    # ---------------------------------------------------------
    # 4. TONICISATION EPISODES
    # ---------------------------------------------------------

    print_json(
        "TONICISATION EPISODES",
        result["tonicisation_episodes"],
    )

    # ---------------------------------------------------------
    # 5. SUPPORTED TONICISATIONS
    # ---------------------------------------------------------

    print_json(
        "SUPPORTED TONICISATION EPISODES",
        result["supported_tonicisation_episodes"],
    )

    # ---------------------------------------------------------
    # 6. CHORD PROGRESSION
    # ---------------------------------------------------------

    print("\nCHORD PROGRESSION")

    for bar in bars:
        symbols = [
            chord["symbol"]
            for chord in bar["chords"]
        ]

        print(
            f'{bar["bar_number"]:>3}: '
            f'{" | ".join(symbols) or "(no chord)"}'
        )
