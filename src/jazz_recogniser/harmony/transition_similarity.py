
from jazz_recogniser.harmony.similarity import chord_similarity


def transition_similarity(
    transition_a: tuple[dict, dict],
    transition_b: tuple[dict, dict],
    chord_weight: float = 0.5,
    root_weight: float = 0.5,
) -> float:
    """Compare two chord transitions.

    Considers both chord shapes and relative root movement.
    """

    if chord_weight < 0 or root_weight < 0:
        raise ValueError("Weights cannot be negative")

    if chord_weight + root_weight == 0:
        raise ValueError("At least one weight must be positive")

    a_start, a_end = transition_a
    b_start, b_end = transition_b

    start_similarity = chord_similarity(a_start, b_start)
    end_similarity = chord_similarity(a_end, b_end)

    chord_score = (
        start_similarity + end_similarity
    ) / 2

    movement_a = (
        a_end["root_pitch_class"]
        - a_start["root_pitch_class"]
    ) % 12

    movement_b = (
        b_end["root_pitch_class"]
        - b_start["root_pitch_class"]
    ) % 12

    root_score = 1.0 if movement_a == movement_b else 0.0

    total_weight = chord_weight + root_weight

    return (
        chord_weight * chord_score
        + root_weight * root_score
    ) / total_weight
