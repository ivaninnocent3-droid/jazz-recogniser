"""Guard against the committed tune database drifting from the importer.

Slow (re-imports all 1,460 tunes), so it is skipped by default. Run it with
`pytest -m slow` after any change to the importer. If it fails, regenerate
the database with `python scripts/rebuild_database.py` and commit the result.
"""

from pathlib import Path

import pytest

from jazz_recogniser.database.ireal_import import import_playlist


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PLAYLIST = PROJECT_ROOT / "data" / "ireal_exports" / "Jazz_full_1460.html"
DATABASE = PROJECT_ROOT / "data" / "jazz_database" / "jazz_full_1460"


@pytest.mark.slow
def test_committed_database_matches_current_importer(tmp_path):
    import_playlist(html_path=PLAYLIST, output_directory=tmp_path)

    rebuilt = {
        path.name: path.read_bytes()
        for path in tmp_path.glob("*.json")
        if path.name != "import_report.json"
    }
    committed = {
        path.name: path.read_bytes()
        for path in DATABASE.glob("*.json")
        if path.name != "import_report.json"
    }

    assert rebuilt.keys() == committed.keys()

    stale = sorted(
        name for name in rebuilt if rebuilt[name] != committed[name]
    )

    assert not stale, (
        f"{len(stale)} tunes in {DATABASE.name} differ from a fresh import "
        f"(e.g. {stale[:5]}); run scripts/rebuild_database.py"
    )
