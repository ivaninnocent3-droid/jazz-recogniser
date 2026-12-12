
from html.parser import HTMLParser
from pathlib import Path
from pyRealParser import Tune

import inspect

print("\nActual Tune implementation:")
print(inspect.getsource(Tune.__init__))


class IRealLinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "a":
            href = dict(attrs).get("href", "")
            if href.startswith("irealb://"):
                self.links.append(href)


def main():
    html = Path("data/ireal_exports/Up.html").read_text(
        encoding="utf-8"
    )

    parser = IRealLinkParser()
    parser.feed(html)

    tunes = Tune.parse_ireal_url(parser.links[0])

    print(f"Tunes parsed: {len(tunes)}")

    tune = tunes[0]

    print("\nIndividual chart segments:")

    for index, segment in enumerate(tune.chord_string.split("|"), start=1):
        print(f"{index}: {segment!r}")

    print("\nAvailable tune data:")
    for name, value in vars(tune).items():
        print(f"{name}: {value}")

    print("\nCleaned chord data:")
    print(tune.chord_string)

    print("\nMeasure 10 (as stored by parser):")
    print(repr(tune.measures_as_strings[9]))

    print("\nInstalled measure extraction:")
    print(inspect.getsource(Tune._get_measures))

    import pyRealParser

    print("\nInstalled module:")
    print(pyRealParser.__file__)

    print("\nChord-related class attributes:")
    print([name for name in dir(Tune) if "chord" in name.lower()])

    print("\nRepeat and annotation handling:")
    for method in [
        "_remove_annotations",
        "_fill_long_repeats",
        "_fill_codas",
        "_fill_single_double_repeats",
        "_fill_slashes",
    ]:
        print(f"\n--- {method} ---")
        print(inspect.getsource(getattr(Tune, method)))

    print("\nMarker handling:")
    for method in [
        "_remove_markers",
        "_cleanup_chord_string",
        "_unscramble_chord_string",
    ]:
        print(f"\n--- {method} ---")
        print(inspect.getsource(getattr(Tune, method)))

    print("\nInstalled module:")
    import pyRealParser
    print(pyRealParser.__file__)

    print("\nFirst tune:")
    print("Title:", tune.title)
    print("Composer:", tune.composer)
    print("Style:", tune.style)
    print("Key:", tune.key)
    print("Time signature:", tune.time_signature)

    print("\nOriginal chord structure:")
    print(tune.chord_string)

    print("\nFlattened measures:")
    for number, measure in enumerate(tune.measures_as_strings, start=1):
        print(f"Bar {number}: {measure}")


if __name__ == "__main__":
    main()
