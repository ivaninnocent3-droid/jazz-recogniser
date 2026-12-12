
from pathlib import Path
import sys

# Make the src package available when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from jazz_recogniser.database.ireal_import import import_playlist


def main():
    playlist_path = (
        PROJECT_ROOT / "data" / "ireal_exports" / "Up.html"
    )

    output_directory = (
        PROJECT_ROOT / "data" / "jazz_database" / "tunes"
    )

    report = import_playlist(
        html_path=playlist_path,
        output_directory=output_directory,
    )

    print()
    print("iReal Pro import complete")
    print("-------------------------")
    print(f"Records found: {report['records_found']}")
    print(f"Tunes imported: {report['tunes_imported']}")
    print(
        f"Decode failures: "
        f"{len(report['decode_failures'])}"
    )
    print(
        f"Export failures: "
        f"{len(report['export_failures'])}"
    )

    print()
    print("Imported tunes:")

    for tune in report["tunes"]:

        print(
            f"- {tune['title']}: "
            f"{tune['sections']} sections, "
            f"{tune['bars']} bars, "
            f"{tune['explicit_chords']} explicit chords, "
            f"{tune['expanded_chord_events']} expanded chord events"
        )

        for warning in tune["warnings"]:
            print(f"    WARNING: {warning}")

    print()
    print("Report saved to:")
    print(
        output_directory / "import_report.json"
    )


if __name__ == "__main__":
    main()
