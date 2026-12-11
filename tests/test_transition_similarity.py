
from jazz_recogniser.harmony.chord import (
    parse_chord_symbol,
    chord_to_pitch_classes,
)
from jazz_recogniser.harmony.transition_similarity import (
    transition_similarity,
)


def make_chord(symbol):
    chord = parse_chord_symbol(symbol)

    return {
        "root_pitch_class": chord.root_pitch_class,
        "pitch_classes": chord_to_pitch_classes(chord),
    }


def test_identical_transposed_transitions_score_one():
    transition_a = (make_chord("Cm7"), make_chord("F7"))
    transition_b = (make_chord("Dm7"), make_chord("G7"))

    assert transition_similarity(transition_a, transition_b) == 1.0


def test_different_root_movement_reduces_similarity():
    transition_a = (make_chord("Cm7"), make_chord("F7"))
    transition_b = (make_chord("Dm7"), make_chord("A7"))

    similarity = transition_similarity(transition_a, transition_b)

    assert similarity < 1.0


def test_chord_weight_can_be_adjusted():
    transition_a = (make_chord("Cm7"), make_chord("F7"))
    transition_b = (make_chord("Dm7"), make_chord("A7"))

    chord_only = transition_similarity(
        transition_a,
        transition_b,
        chord_weight=1,
        root_weight=0,
    )

    root_only = transition_similarity(
        transition_a,
        transition_b,
        chord_weight=0,
        root_weight=1,
    )

    assert chord_only == 1.0
    assert root_only == 0.0


def test_weights_cannot_both_be_zero():
    transition = (make_chord("Cm7"), make_chord("F7"))

    try:
        transition_similarity(
            transition,
            transition,
            chord_weight=0,
            root_weight=0,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")


def test_negative_weights_are_rejected():
    transition = (make_chord("Cm7"), make_chord("F7"))

    try:
        transition_similarity(
            transition,
            transition,
            chord_weight=-1,
            root_weight=1,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")

def test_print_transition_weighting_experiment():
    transition_a = (make_chord("Cm7"), make_chord("F7"))
    transition_b = (make_chord("Dm7"), make_chord("A7"))

    for chord_weight, root_weight in [
        (1.0, 0.0),
        (0.75, 0.25),
        (0.5, 0.5),
        (0.25, 0.75),
        (0.0, 1.0),
    ]:
        score = transition_similarity(
            transition_a,
            transition_b,
            chord_weight=chord_weight,
            root_weight=root_weight,
        )

        print(
            f"Chord weight: {chord_weight:.2f}, "
            f"Root weight: {root_weight:.2f}, "
            f"Score: {score:.3f}"
        )