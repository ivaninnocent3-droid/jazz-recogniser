"""Adapter: experiments/identify_tune.py as an evaluation-harness method.

Converts database tunes to the legacy chart format, runs the DTW
alignment over all 12 transpositions, and ranks tunes by their best
(lowest) mean distance. Very slow (~25 s per candidate tune), so use it
with --distractors:

    python -m jazz_recogniser.evaluation.harness \
        --method experiments/identify_tune_method.py:rank_tunes --distractors 7
"""

import contextlib
import io
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import identify_tune  # noqa: E402

from jazz_recogniser.database.legacy_chart import to_legacy_chart  # noqa: E402


def to_candidates(tunes: list[dict]) -> tuple[list[dict], list[str]]:
    """Legacy chart entries for identify_tune, plus skipped tune IDs."""

    candidates = []
    skipped = []

    for tune in tunes:
        try:
            chart = to_legacy_chart(tune)
            identify_tune.load_chart_templates(chart)
        except ValueError:
            skipped.append(tune["tune_id"])
            continue

        candidates.append({
            "tune_id": tune["tune_id"],
            "title": tune.get("title", tune["tune_id"]),
            "composer": tune.get("composer", "Unknown"),
            "chart": chart,
            "source_file": f"{tune['tune_id']}.json",
        })

    return candidates, skipped


def rank_tunes(audio_path: Path, tunes: list[dict]) -> list[tuple[str, float]]:
    candidates, skipped = to_candidates(tunes)

    if skipped:
        print(f"    (skipped {len(skipped)} unconvertible tunes: {skipped[:5]})")

    # identify_tune prints a line per chart; keep the harness output short.
    with contextlib.redirect_stdout(io.StringIO()):
        results = identify_tune.identify_tune(Path(audio_path), charts=candidates)

    best = {}

    for result in results:
        tune_id = result["tune_id"]
        distance = result["mean_distance"]

        if tune_id not in best or distance < best[tune_id]:
            best[tune_id] = distance

    # Higher score = better match.
    return sorted(
        ((tune_id, -distance) for tune_id, distance in best.items()),
        key=lambda item: item[1],
        reverse=True,
    )
