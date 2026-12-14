
import pytest

from jazz_recogniser.harmony.chord_qualities import CHORD_INTERVALS


@pytest.mark.parametrize(
    "quality, expected",
    [
        ("major", (0, 4, 7)),
        ("minor", (0, 3, 7)),
        ("diminished", (0, 3, 6)),
        ("augmented", (0, 4, 8)),
        ("sus2", (0, 2, 7)),
        ("sus4", (0, 5, 7)),
        ("major6", (0, 4, 7, 9)),
        ("minor6", (0, 3, 7, 9)),
        ("dominant7", (0, 4, 7, 10)),
        ("major7", (0, 4, 7, 11)),
        ("minor7", (0, 3, 7, 10)),
        ("half_diminished7", (0, 3, 6, 10)),
        ("diminished7", (0, 3, 6, 9)),
        ("minor_major7", (0, 3, 7, 11)),
        ("major_add9", (0, 4, 7, 14)),
    ],
)
def test_chord_intervals(quality, expected):
    assert CHORD_INTERVALS[quality] == expected


def test_all_chord_intervals_start_with_root():
    for intervals in CHORD_INTERVALS.values():
        assert intervals[0] == 0


def test_all_chord_intervals_are_ascending():
    for intervals in CHORD_INTERVALS.values():
        assert tuple(sorted(intervals)) == intervals
