import json
from pathlib import Path

from jazz_recogniser.harmony.progression import (
    extract_chord_progression,
)
from jazz_recogniser.harmony.transposition import (
    transpose_progression,
)
from jazz_recogniser.matching.progression_similarity import (
    progression_similarity,
)
from jazz_recogniser.matching.sequence_alignment import (
    align_progressions,
)
from jazz_recogniser.matching.alignment_details import (
    align_progressions_with_details,
)
from jazz_recogniser.harmony.root_movement import extract_root_movements
from jazz_recogniser.matching.root_movement_similarity import (
    root_movement_similarity,
)


def load_autumn_leaves():
    path = Path("data/tunes/autumn_leaves.json")

    with path.open(encoding="utf-8") as file:
        tune = json.load(file)

    chart = tune["charts"][0]
    return extract_chord_progression(chart)


def test_autumn_leaves_matches_itself():
    progression = load_autumn_leaves()

    similarity = progression_similarity(
        progression,
        progression,
    )

    assert similarity == 1.0


def test_autumn_leaves_matches_transposed_version():
    original = load_autumn_leaves()
    transposed = transpose_progression(original, 5)

    similarity = progression_similarity(
        original,
        transposed,
    )

    assert similarity == 1.0

def test_autumn_leaves_differs_when_chord_order_is_reversed():
    original = load_autumn_leaves()

    reversed_progression = {
        **original,
        "progression": list(reversed(original["progression"])),
    }

    similarity = progression_similarity(
        original,
        reversed_progression,
    )

    print(f"\nReversed progression similarity: {similarity:.4f}")

    assert similarity < 1.0

def test_autumn_leaves_vs_fly_me_to_the_moon():
    autumn_leaves = load_autumn_leaves()

    path = Path("data/tunes/fly_me_to_the_moon.json")
    with path.open(encoding="utf-8") as file:
        tune = json.load(file)

    fly_me_to_the_moon = extract_chord_progression(
        tune["charts"][0]
    )

    similarity = align_progressions(
        autumn_leaves,
        fly_me_to_the_moon,
    )

    print(f"\nAlignment similarity: {similarity:.4f}")

    print(f"\nAutumn Leaves vs Fly Me to the Moon: {similarity:.4f}")

    assert 0 <= similarity < 1

def test_alignment_details_autumn_leaves_vs_fly_me_to_the_moon():
    autumn_leaves = load_autumn_leaves()

    path = Path("data/tunes/fly_me_to_the_moon.json")
    with path.open(encoding="utf-8") as file:
        tune = json.load(file)

    fly_me_to_the_moon = extract_chord_progression(tune["charts"][0])

    result = align_progressions_with_details(
        autumn_leaves,
        fly_me_to_the_moon,
    )

    alignment = result["alignment"]

    matches = [step for step in alignment if step["type"] == "match"]
    skips_a = [step for step in alignment if step["type"] == "skip_a"]
    skips_b = [step for step in alignment if step["type"] == "skip_b"]

    print(f"\nAlignment similarity: {result['similarity']:.4f}")
    print(f"Matched chords: {len(matches)}")
    print(f"Autumn Leaves skipped: {len(skips_a)}")
    print(f"Fly Me to the Moon skipped: {len(skips_b)}")

    print("\nDetailed alignment:")

    for step in alignment:
        if step["type"] == "match":
            a = step["chord_a"]
            b = step["chord_b"]

            print(
                f"{a['symbol']:8} (bar {a['bar_number']})"
                f" <-> {b['symbol']:8} (bar {b['bar_number']})"
                f" | similarity: {step['similarity']:.2f}"
            )

        elif step["type"] == "skip_a":
            chord = step["chord_a"]
            print(
                f"{chord['symbol']:8} (bar {chord['bar_number']})"
                " | skipped from Autumn Leaves"
            )

        elif step["type"] == "skip_b":
            chord = step["chord_b"]
            print(
                f"{chord['symbol']:8} (bar {chord['bar_number']})"
                " | skipped from Fly Me to the Moon"
            )

    assert 0 <= result["similarity"] <= 1
    assert len(matches) + len(skips_a) == len(autumn_leaves["progression"])
    assert len(matches) + len(skips_b) == len(fly_me_to_the_moon["progression"])

def test_autumn_leaves_vs_fly_me_root_movement():
    autumn_leaves = load_autumn_leaves()

    path = Path("data/tunes/fly_me_to_the_moon.json")
    with path.open(encoding="utf-8") as file:
        tune = json.load(file)

    fly_me_to_the_moon = extract_chord_progression(tune["charts"][0])

    movements_a = extract_root_movements(autumn_leaves)
    movements_b = extract_root_movements(fly_me_to_the_moon)

    similarity = root_movement_similarity(movements_a, movements_b)

    print(f"\nAutumn Leaves movements: {len(movements_a)}")
    print(f"Fly Me to the Moon movements: {len(movements_b)}")
    print(f"Root movement similarity: {similarity:.4f}")

    assert 0 <= similarity <= 1

def test_autumn_leaves_root_movement_matches_transposed_version():
    original = load_autumn_leaves()
    transposed = transpose_progression(original, 5)

    movements_a = extract_root_movements(original)
    movements_b = extract_root_movements(transposed)

    similarity = root_movement_similarity(movements_a, movements_b)

    assert similarity == 1.0