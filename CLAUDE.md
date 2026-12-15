# Jazz Tune Recogniser

Python system for jazz harmony analysis and tune matching. Goal: identify
a jazz tune from its harmonic structure (eventually from audio).

Keep this file up to date when you learn something useful about the project.

## Commands
- Python 3.13+ (`requires-python = ">=3.13"`). Install as an editable package
  with dev extras: `pip install -e ".[dev]"`.
- Run tests: `pytest` (only `tests/` is collected; `test_*.py` files in
  `scripts/` and `experiments/` are ad-hoc scripts, not tests).
- Main entry point, the tune-similarity analysis over the whole database:
  `python -m jazz_recogniser.matching.tune_similarity`
  (options: `--database`, `--output`, `--candidate-pool`, `--threshold`,
  `--neighbours`; writes `reports/tune_similarity_report.json` by default).
- Audio pipeline modules also have CLIs (`python -m jazz_recogniser.audio.<module>`):
  `bar_segmentation`, `chord_evidence`, `downbeat`, `downbeat_listening`,
  `symbolic_dataset`, `voice_leading`.
- Run scripts in `scripts/` and `experiments/` from the repo root: they use
  paths relative to it (`data/...`, `reports/...`).

## Layout
- `src/jazz_recogniser/`: `harmony/` (chord parsing, keys, tonal analysis),
  `matching/` (alignment and tune similarity), `database/` (iReal Pro import,
  validation), `audio/` (audio features, NNLS evidence, beats/bars, chords).
- `scripts/`: one-off analysis, audit and diagnostic scripts.
- `experiments/`: audio and NNLS experiments, plus their plots and results.
- `reports/`: generated output (gitignored, apart from `harmonic_analysis.md`).
  Point new scripts' output here, not at the repo root.
- `data/`: see "Large files" below.

## Domain notes and traps
- Harmony is compared transposition-independently; never compare raw chord roots.
- iReal Pro minor chords use "-" (e.g. "F-" is F minor). This was previously
  parsed as major; keep the regression tests in `tests/database/test_ireal_import.py`
  passing.
- Chords are normalised before comparison. `normalise_ireal_chord_symbol`
  (`database/ireal_import.py`) rewrites iReal notation as root + suffix
  (+ optional `/bass`): `-`→`m`, `-^`→`mmaj`, `^`→`maj`, `h`/`h7`→`m7b5`,
  `o`→`dim`, `o7`→`dim7`, `+`→`aug`, `sus`→`sus4`, `7sus`→`7sus4`
  (e.g. `F-^9`→`Fmmaj9`). `parse_chord_symbol` (`harmony/chord.py`) then
  turns that into a `Chord` (root pitch class, quality name such as
  `minor7`, extensions, alterations, bass).
- Tune similarity combines several features with sequence alignment.

## Current status
- Built: chord parsing/normalisation, tonal-centre and tonal-journey analysis,
  similarity scoring and grouping, tests.
- Working on: audio-to-chord recognition, formal labelled evaluation, and cleaning up.

## Working rules
- Run `pytest` after every change; do not leave tests failing.
- Work on a branch; make small commits with clear messages.
- Never commit audio files, stems, datasets or secrets (.env).
- Add or update tests for any parser or similarity change.
- Ask before large refactors or changing the tune JSON format.

## Large files: do not read in full
- The tune database is a directory of per-tune JSON files, not one file. The
  default is `data/jazz_database/jazz_full_1460/` (1,460 tunes plus
  `import_report.json`, which must be skipped when loading tunes). The only
  other versions are `jazz_full_1460_rebuild_test/` (read by the fingerprint
  scripts in `scripts/`) and `tunes/` (the default output of
  `experiments/import_ireal_playlist.py`).
  Trap: `jazz_full_1460` is out of date. Re-importing
  `data/ireal_exports/Jazz_full_1460.html` with the current importer
  (`import_playlist`, as in `scripts/test_rebuild_database.py`) reproduces
  `jazz_full_1460_rebuild_test` exactly. The result differs from
  `jazz_full_1460` for 662 tunes (`sections`, `structural_events`,
  `expanded_measures`). Separately, `data/tunes/` holds two
  small fixture tunes used by tests.
  Never list, cat or read the database directories wholesale; inspect them
  with small Python scripts (counts, keys, one or two sample tunes).
  Each tune has: `tune_id`, `title`, `composer`, `style`, `key`,
  `time_signature`, `sections`, `original_chart`, `source_record`,
  `structural_events`, `expanded_measures`, `warnings`.
- `data/ireal_exports/*.html` are raw iReal Pro playlist exports, and
  `data/processed/` holds large generated JSONL datasets. Don't open these in full.
- Do not open audio files (`data/audio/`, `stems/`, `*.wav`, `*.mp3`,
  `*.flac`). Work with them only through code, and show me file names,
  durations and shapes rather than contents.
- When running analysis, print summaries (counts, top-k results, a few
  examples), not full dumps. The database has 1,065,070 possible pairs; the
  similarity run scores a candidate subset (~35,000 pairs).
