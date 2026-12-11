
from jazz_recogniser.harmony.root_movement import extract_root_movements


def make_progression(roots):
    return {
        "progression": [
            {"root_pitch_class": root}
            for root in roots
        ]
    }


def test_extract_root_movements():
    progression = make_progression([0, 5, 10, 3])

    assert extract_root_movements(progression) == [5, 5, 5]


def test_root_movements_are_transposition_invariant():
    original = make_progression([0, 5, 10, 3])
    transposed = make_progression([2, 7, 0, 5])

    assert (
        extract_root_movements(original)
        == extract_root_movements(transposed)
    )


def test_single_chord_has_no_root_movements():
    progression = make_progression([0])

    assert extract_root_movements(progression) == []


def test_empty_progression_has_no_root_movements():
    progression = make_progression([])

    assert extract_root_movements(progression) == []
