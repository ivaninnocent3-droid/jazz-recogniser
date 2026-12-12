
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote
import json


class IRealLinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "a":
            href = dict(attrs).get("href", "")
            if href.startswith("irealb://"):
                self.links.append(href)


def split_metadata(value):
    """Split a metadata field into its two components."""
    parts = value.split("=", 1)

    if len(parts) != 2:
        raise ValueError(f"Unexpected metadata field: {value}")

    return parts


def extract_playlist(file_path):
    html = file_path.read_text(encoding="utf-8")

    parser = IRealLinkParser()
    parser.feed(html)

    if len(parser.links) != 1:
        raise ValueError(
            f"Expected one playlist link, found {len(parser.links)}"
        )

    data = unquote(parser.links[0][len("irealb://"):])
    records = data.split("===")

    playlist_name = records.pop()
    songs = []

    for index, record in enumerate(records, start=1):
        if not record:
            continue

        fields = record.split("==", 3)

        if len(fields) < 3:
            raise ValueError(
                f"Unexpected record structure at tune {index}"
            )

        title, composer = split_metadata(fields[0])
        style, key = split_metadata(fields[1])

        trailing_fields = fields[3] if len(fields) == 4 else ""

        songs.append({
            "index": index,
            "title": title,
            "composer": composer,
            "style": style,
            "key": key,
            "raw_chart": fields[2],
            "trailing_fields": trailing_fields,
        })

    return {
        "playlist_name": playlist_name,
        "song_count": len(songs),
        "songs": songs,
    }


def main():
    input_path = Path("data/ireal_exports/Up.html")
    output_path = Path("data/ireal_exports/Up_extracted.json")

    playlist = extract_playlist(input_path)

    output_path.write_text(
        json.dumps(playlist, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Playlist: {playlist['playlist_name']}")
    print(f"Tunes extracted: {playlist['song_count']}")
    print(f"Saved to: {output_path}")

    print("\nFirst five tunes:")

    for song in playlist["songs"][:5]:
        print(
            f"{song['index']}. {song['title']} "
            f"({song['composer']}) | "
            f"{song['key']} | {song['style']}"
        )

    print("\nComplete first chart:")
    print(playlist["songs"][0]["raw_chart"])


if __name__ == "__main__":
    main()
