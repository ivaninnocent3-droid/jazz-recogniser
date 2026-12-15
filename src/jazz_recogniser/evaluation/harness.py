"""Evaluate a tune-identification method on labelled recordings.

A method is a callable

    rank_tunes(audio_path: Path, tunes: list[dict]) -> list[tuple[str, float]]

that receives the recording and the candidate tunes (database JSON
dicts) and returns (tune_id, score) pairs, best match first. Candidates
it cannot handle may be left out; they count as not ranked.

Usage (from the repo root, after building the database):

    python -m jazz_recogniser.evaluation.harness --method chance
    python -m jazz_recogniser.evaluation.harness \
        --method experiments/identify_tune_method.py:rank_tunes --distractors 7

Slow methods can be run against the labelled tunes plus a seeded sample
of distractors instead of the whole database; the report records the
candidate count, and results from different candidate counts are not
comparable.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import random
import time
from typing import Callable

from jazz_recogniser.evaluation.families import (
    DEFAULT_FAMILY_THRESHOLD,
    harmonic_family,
)
from jazz_recogniser.evaluation.labels import LabelledRecording, load_labels
from jazz_recogniser.evaluation.metrics import TOP_K, evaluate_predictions, summarise


Method = Callable[[Path, list[dict]], list[tuple[str, float]]]

DEFAULT_LABELS = Path("data/evaluation/recordings.json")
DEFAULT_DATABASE = Path("data/jazz_database/jazz_full_1460")
SHOWN_PREDICTIONS = 5


def load_raw_tunes(directory: str | Path) -> dict[str, dict]:
    """Load database tune JSON files keyed by tune_id."""

    directory = Path(directory)

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Tune database not found: {directory}. "
            f"Build it with: python scripts/rebuild_database.py"
        )

    tunes = {}

    for path in sorted(directory.glob("*.json")):
        if path.name == "import_report.json":
            continue

        with path.open(encoding="utf-8") as file:
            tune = json.load(file)

        tunes[tune.get("tune_id", path.stem)] = tune

    return tunes


def select_candidates(
    all_tune_ids: list[str],
    required_tune_ids: set[str],
    distractors: int | None,
    seed: int,
) -> list[str]:
    """Required tunes plus a seeded sample of others (None = all)."""

    missing = required_tune_ids - set(all_tune_ids)

    if missing:
        raise ValueError(f"Labelled tunes not in database: {sorted(missing)}")

    if distractors is None:
        return sorted(all_tune_ids)

    others = sorted(set(all_tune_ids) - required_tune_ids)
    sample = random.Random(seed).sample(others, min(distractors, len(others)))

    return sorted(required_tune_ids | set(sample))


def chance_method(seed: int = 0) -> Method:
    """Baseline: a random ranking, reproducible per recording."""

    def rank_tunes(audio_path: Path, tunes: list[dict]) -> list[tuple[str, float]]:
        tune_ids = [tune["tune_id"] for tune in tunes]
        random.Random(f"{seed}:{Path(audio_path).name}").shuffle(tune_ids)
        # Distinct scores: equal scores would count as one big tie.
        return [(tune_id, -float(index)) for index, tune_id in enumerate(tune_ids)]

    return rank_tunes


def load_method(spec: str, seed: int = 0) -> tuple[str, Method]:
    """Resolve a method spec.

    'chance', 'package.module:function' (importable) or
    'path/to/file.py:function'.
    """

    if spec == "chance":
        return "chance", chance_method(seed)

    path_text, separator, function_name = spec.rpartition(":")

    if not separator or not path_text or not function_name:
        raise ValueError(
            "Method must be 'chance', 'package.module:function' or "
            f"'path/to/file.py:function', got {spec!r}"
        )

    if not path_text.endswith(".py"):
        module = importlib.import_module(path_text)
        short_name = path_text.rsplit(".", 1)[-1]
        return f"{short_name}.{function_name}", getattr(module, function_name)

    path = Path(path_text)
    module_spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)

    return f"{path.stem}.{function_name}", getattr(module, function_name)


def run_evaluation(
    method: Method,
    recordings: list[LabelledRecording],
    candidates: list[dict],
    families: dict[str, set[str]] | None = None,
    on_result: Callable[[dict], None] | None = None,
) -> dict:
    """Run method on every recording and score its rankings."""

    families = families or {}
    results = []

    for recording in recordings:
        started = time.perf_counter()
        predictions = method(recording.audio_path, candidates)
        seconds = time.perf_counter() - started

        # Keep each tune's first (best-listed) prediction.
        predictions = list({
            tune_id: (tune_id, score) for tune_id, score in reversed(predictions)
        }.values())[::-1]
        family = families.get(recording.tune_id, {recording.tune_id})

        result = {
            "recording_id": recording.recording_id,
            "tune_id": recording.tune_id,
            "source": recording.source,
            "family": sorted(family),
            **evaluate_predictions(predictions, recording.tune_id, family),
            "predictions": [
                {"tune_id": tune_id, "score": score}
                for tune_id, score in predictions[:SHOWN_PREDICTIONS]
            ],
            "seconds": round(seconds, 2),
        }

        results.append(result)

        if on_result:
            on_result(result)

    return {
        "summary": summarise(results, len(candidates)),
        "recordings": results,
    }


def format_summary(summary: dict) -> str:
    def percent(value):
        return f"{value:6.1%}"

    lines = [
        f"Recordings: {summary['recordings']}   "
        f"Candidates: {summary['candidates']}",
        f"{'':16}{'exact':>8}{'family':>8}{'chance':>8}",
    ]

    for k in TOP_K:
        lines.append(
            f"{f'top-{k} accuracy':16}"
            f"  {percent(summary[f'top{k}_accuracy'])}"
            f"  {percent(summary[f'family_top{k}_accuracy'])}"
            f"  {percent(summary[f'chance_top{k}'])}"
        )

    median = summary["median_rank"]
    median_text = "-" if median is None else f"{median:.1f}"

    lines.append(
        f"Mean reciprocal rank: {summary['mean_reciprocal_rank']:.3f}   "
        f"Median rank: {median_text}   "
        f"Not ranked: {summary['not_ranked']}"
    )
    lines.append(
        f"Mean rank percentile: {summary['mean_rank_percentile']:.1%} "
        f"(chance ~50%; lower = more of the database can be dropped)"
    )

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(
        description="Evaluate tune identification on labelled recordings."
    )
    parser.add_argument(
        "--method",
        default="chance",
        help="'chance' or 'path/to/file.py:function' (default: chance)",
    )
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument(
        "--distractors",
        type=int,
        default=None,
        help="Use the labelled tunes plus this many random others "
        "(default: the whole database)",
    )
    parser.add_argument(
        "--recordings",
        help="Comma-separated recording_ids to evaluate (default: all)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--family-threshold",
        type=float,
        default=DEFAULT_FAMILY_THRESHOLD,
        help="Chart similarity for counting tunes as one harmonic family; "
        "0 disables family credit",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Report path (default: reports/evaluation/<method>.json)",
    )
    args = parser.parse_args(argv)

    method_name, method = load_method(args.method, args.seed)

    recordings = load_labels(args.labels, project_root=Path.cwd())

    # Every labelled tune is a candidate, even when only some recordings
    # are evaluated, so the candidate set doesn't depend on --recordings.
    labelled = {r.tune_id for r in recordings}

    if args.recordings:
        wanted = set(args.recordings.split(","))
        recordings = [r for r in recordings if r.recording_id in wanted]

        if missing := wanted - {r.recording_id for r in recordings}:
            parser.error(f"Unknown recording_ids: {sorted(missing)}")

    if missing := [str(r.audio_path) for r in recordings if not r.audio_path.exists()]:
        parser.error(f"Audio files not found: {missing}")

    tunes = load_raw_tunes(args.database)
    candidate_ids = select_candidates(
        list(tunes), labelled, args.distractors, args.seed
    )
    candidates = [tunes[tune_id] for tune_id in candidate_ids]

    families = {}

    if args.family_threshold > 0:
        from jazz_recogniser.matching.tune_similarity import load_tune_database

        features = load_tune_database(args.database)

        for tune_id in sorted(labelled):
            families[tune_id] = harmonic_family(
                tune_id, features, args.family_threshold
            )

    print(
        f"Method: {method_name}   Recordings: {len(recordings)}   "
        f"Candidates: {len(candidates)}"
    )

    def show(result):
        def rank_text(value):
            return "-" if value is None else f"{value:g}"

        print(
            f"  {result['recording_id']:<20} rank {rank_text(result['rank']):>7}   "
            f"family rank {rank_text(result['family_rank']):>7}   "
            f"top: {result['predictions'][0]['tune_id'] if result['predictions'] else '-'}"
            f"   ({result['seconds']}s)"
        )

    report = run_evaluation(method, recordings, candidates, families, show)
    report["config"] = {
        "method": method_name,
        "method_spec": args.method,
        "labels": str(args.labels),
        "database": str(args.database),
        "distractors": args.distractors,
        "seed": args.seed,
        "family_threshold": args.family_threshold,
        "candidate_ids": candidate_ids if args.distractors is not None else "all",
    }

    output = args.output or Path("reports/evaluation") / f"{method_name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print()
    print(format_summary(report["summary"]))
    print(f"\nReport saved to: {output}")

    return report


if __name__ == "__main__":
    main()
