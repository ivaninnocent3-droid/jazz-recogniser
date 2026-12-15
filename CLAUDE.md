# Jazz Tune Recogniser

Python system for jazz harmony analysis and tune matching. Goal: identify
a jazz tune from its harmonic structure (eventually from audio).

Keep this file up to date when you learn something useful about the project.

## Commands
- Python 3.13+ (`requires-python = ">=3.13"`). Install as an editable package
  with dev extras: `pip install -e ".[dev]"`.
- Run tests: `pytest` (~3 s; only `tests/` is collected; `test_*.py` files in
  `scripts/` and `experiments/` are ad-hoc scripts, not tests). Tests marked
  `slow` are skipped by default: run `pytest -m slow` (~30-45 s) after any
  change to the iReal importer.
- Build the tune database from the iReal export: `python scripts/rebuild_database.py`
  (writes `data/jazz_database/jazz_full_1460/`, ~20 s). It is not tracked in
  git, so run this once after cloning, before the similarity analysis or scripts.
- Main entry point, the tune-similarity analysis over the whole database:
  `python -m jazz_recogniser.matching.tune_similarity`
  (options: `--database`, `--output`, `--candidate-pool`, `--threshold`,
  `--neighbours`; writes `reports/tune_similarity_report.json` by default;
  takes ~3 minutes).
- Evaluate tune identification on the labelled recordings:
  `python -m jazz_recogniser.evaluation.harness --method chance`, or
  `--method path/to/file.py:function` for any `rank_tunes(audio_path, tunes)`
  that returns `(tune_id, score)` pairs, best first. Labels are in
  `data/evaluation/recordings.json`; reports go to `reports/evaluation/`.
  Results only compare at equal candidate counts: `--distractors N` uses the
  labelled tunes plus N random others instead of the whole database.
  "family" metrics also accept contrafacts (chart similarity >= 0.9).
  Baseline: `experiments/identify_tune_method.py:rank_tunes` (DTW alignment).
  It is far too slow for the full database (~25 s per candidate for a
  36-second clip, growing roughly with the square of recording length).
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
- `experiments/`: audio and NNLS experiments. Their output in
  `experiments/plots/`, `experiments/results/` and `experiments/reports/` is
  gitignored.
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
- Trap: beat tracking (`audio/tempo.py`) is unreliable on the short mono
  recordings. Its errors are not just half/double tempo but ratios like 4/3
  and 3/2, e.g. april_in_paris_2 reads 129 BPM where its repetition implies
  ~92. Anything measured in bars inherits these errors; prefer measuring
  in seconds, or cross-check the tempo against the form.
- Form discovery (`audio/form_discovery.py`, experiment
  `experiments/analyse_form_discovery.py`): bar or time-window chroma ->
  self-similarity -> mean similarity per lag. Multiples of the chorus length
  score as high as the chorus itself, so don't just take the highest peak.
  Findings (December 2026): on the 3 stereo recordings (exactly 3.0 choruses
  each, steady tempo, confirmed by the user) the bar lag finds the chorus
  (rank 1, z ~4). The time-window period finds repetition even where the bar
  grid fails. Scores alone don't separate real from spurious repetition (a
  real period scored 0.23, a spurious one 0.14). Tempo drift within a
  recording is not a concern (user, December 2026).
- Form consistency (`matching/form_consistency.py`, a harness method): each
  tune predicts a repeat period from its chorus length and the detected tempo
  times common beat-tracker error ratios. It scores R at that period, less
  ratio and distance penalties. Untestable tunes get the background level.
  It is a shortlist filter only: tunes with equal chorus lengths tie, and 663
  tunes (45%) are 32 bars, so a 32-bar tune can't rank better than ~332.
  Judge it by mean rank percentile, not top-k. Results (7 recordings, all
  1,460 tunes): rank percentile 28% vs chance 44%; on the steady-tempo
  recordings it is at or near the best possible (16.9%). It fails on
  april_in_paris_2 (true period 5% off the 3/4-ratio prediction) and
  can't help with less than about one chorus of audio. Penalty values are
  untuned guesses; don't tune them on 7 recordings.

## Current status
- Built: chord parsing/normalisation, tonal-centre and tonal-journey analysis,
  similarity scoring and grouping, tests.
- Repo clean-up done (December 2026): data and generated output are untracked,
  and one-off scripts live in `scripts/`.
- Target input (decided December 2026): live audio recorded on a phone at a
  gig, analysed offline after the recording ends. A recording may hold part
  of a chorus, one chorus or several; the count is unknown, and it may start
  mid-form.
- Approach (decided): "abstract first, then refine". Extract features that
  survive improvisation and phone audio (form/chorus length, key regions and
  modulations relative to the home key, bass-root movement, harmonic rhythm,
  chord-quality classes), use them to shortlist candidate tunes, then rerank
  the shortlist by aligning audio evidence against each chart in all 12 keys.
- Built (evaluation): the harness above, with 7 labelled recordings of
  3 tunes. Too few to measure progress reliably; more labelled phone-at-gig
  recordings are needed. Their `source` is still `unknown` in the manifest.
- Built (abstract first): form-consistency shortlist filter (see above).
- Tried (December 2026), weak: `matching/key_regions.py` renders charts as
  chord-tone timelines and runs the same key estimator on charts and audio.
  Rank percentile: global pitch profile 35.6%, order-free key-region
  histogram 38.8%, chance 43.8%. The cause is the representation, not
  tuning: random chart pairs already overlap 0.52 (median) on key
  histograms, since most tunes sit mostly in the home key. Audio key
  patterns are roughly right, with spurious extra keys. Key templates also
  mislabel jazz minor and relative keys (Blue Bossa comes out F minor;
  April in Paris A minor).
- Built (December 2026), best method so far: `matching/ordered_match.py`.
  For each tune and plausible tempo (refined to the repetition peak), it
  folds the recording into a mean chorus and circularly correlates it with
  the chart's chord-tone timeline (12 transpositions x all offsets, FFT).
  Score = (best mean cosine - ratio penalty) x sqrt(steps compared).
  Results, 7 recordings vs all 1,460 tunes: top-1 1/7, top-5 3/7, top-100
  6/7, median rank 8, mean rank percentile 2.5%. It works even on
  autumn_leaves_3 (0.6 choruses, rank 8). Weakest: april_in_paris_2 (154)
  and blue_bossa_2 (75). Runtime is ~10 s per recording.
  Trap: don't score alignments by how far the best stands out from the
  tune's other alignments (z-score). That penalises self-repeating (AABA)
  forms and favours long, partly covered charts (34.6% vs 2.5%). The final
  rule was picked on that diagnosis and these same 7 recordings, so the
  numbers are somewhat optimistic; confirm on new recordings.
- Next: more labelled recordings to confirm the ordered-match results;
  then possibly combine with form consistency and refine the top of the
  ranking (contrafact families, april_in_paris_2's tempo).
- Known importer gaps: 55 of 70,085 chords fail to parse (e.g. leftover
  `N2` ending markers, `W` tokens), and Sidewinder has no parseable chords.

## Working rules
- Run `pytest` after every change; do not leave tests failing.
- Work on a branch; make small commits with clear messages.
- Never commit audio files, stems, datasets or secrets (.env).
- Add or update tests for any parser or similarity change.
- Ask before large refactors or changing the tune JSON format.

## Large files: do not read in full
- The tune database is a directory of per-tune JSON files, not one file. The
  default is `data/jazz_database/jazz_full_1460/` (1,460 tunes plus
  `import_report.json`, which must be skipped when loading tunes). It is
  generated from `data/ireal_exports/Jazz_full_1460.html` by
  `scripts/rebuild_database.py`, is gitignored (the iReal export is the
  tracked source), and the code and scripts read it. The only other version is
  `data/jazz_database/tunes/` (generated from `Up.html` by
  `experiments/import_ireal_playlist.py`).
  Trap: a local copy goes stale whenever the importer changes. This once
  left 662 tunes out of date. After importer changes, run `pytest -m slow`:
  if it fails, rebuild the database, and refresh any stale test fixtures.
  Never list, cat or read the database directories wholesale; inspect them
  with small Python scripts (counts, keys, one or two sample tunes).
  Each tune has: `tune_id`, `title`, `composer`, `style`, `key`,
  `time_signature`, `sections`, `original_chart`, `source_record`,
  `structural_events`, `expanded_measures`, `warnings`.
- Test fixtures: `tests/fixtures/imported_tunes/` holds copies of two imported
  tunes (`autumn_leaves.json`, `blue_bossa.json`) in the database format, so
  the default tests don't need the database. `data/tunes/` holds two
  hand-written tunes in an older format (`charts` rather than `sections`),
  used by other tests and `experiments/identify_tune.py`.
- `data/ireal_exports/*.html` are raw iReal Pro playlist exports (tracked):
  `Jazz_full_1460.html` is the database source, `Up.html` feeds the
  experiments, and `Jazz_full.html` (340 tunes) is currently unused.
  `data/processed/` (gitignored) holds large generated JSONL datasets. Don't
  open the exports or these datasets in full.
- Do not open audio files (`data/audio/`, `stems/`, `*.wav`, `*.mp3`,
  `*.flac`). Work with them only through code, and show me file names,
  durations and shapes rather than contents.
- When running analysis, print summaries (counts, top-k results, a few
  examples), not full dumps. The database has 1,065,070 possible pairs; the
  similarity run scores a candidate subset (~34,000 pairs).
