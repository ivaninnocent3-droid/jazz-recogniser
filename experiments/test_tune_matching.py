
import json
from pathlib import Path

from jazz_recogniser.harmony.progression import extract_chord_progression
from jazz_recogniser.harmony.transposition import transpose_progression
from jazz_recogniser.matching.transition_alignment import (
    build_transition_alignment_matrices,
    trace_transition_alignment,
    normalise_transition_alignment_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TUNE_DIRECTORY = PROJECT_ROOT / "data" / "tunes"


def load_tune_progression(filename: str) -> dict:
    file_path = TUNE_DIRECTORY / filename

    with file_path.open("r", encoding="utf-8") as file:
        tune_data = json.load(file)

    chart = tune_data["charts"][0]

    return extract_chord_progression(chart)

def compare_progressions(progression_a: dict, progression_b: dict) -> dict:
    matrices = build_transition_alignment_matrices(
        progression_a,
        progression_b,
    )

    result = trace_transition_alignment(
        progression_a,
        progression_b,
        matrices,
    )

    normalised_score = normalise_transition_alignment_score(
        result["score"],
        progression_a,
        progression_b,
    )

    alignment = result["alignment"]

    matches = sum(
        step["type"] == "match"
        for step in alignment
    )

    gaps = len(alignment) - matches

    return {
        "raw_score": result["score"],
        "normalised_score": normalised_score,
        "matches": matches,
        "gaps": gaps,
        "alignment": alignment,
    }

def main():
    autumn_leaves = load_tune_progression("autumn_leaves.json")
    fly_me_to_the_moon = load_tune_progression("fly_me_to_the_moon.json")

    # Create a version of Autumn Leaves transposed up two semitones.
    autumn_leaves_transposed = transpose_progression(autumn_leaves, 2)

    comparisons = [
        (
            "Autumn Leaves vs itself",
            autumn_leaves,
            autumn_leaves,
        ),
        (
            "Autumn Leaves vs transposed version",
            autumn_leaves,
            autumn_leaves_transposed,
        ),
        (
            "Autumn Leaves vs Fly Me to the Moon",
            autumn_leaves,
            fly_me_to_the_moon,
        ),
    ]

    for name, progression_a, progression_b in comparisons:
        result = compare_progressions(progression_a, progression_b)
        if name == "Autumn Leaves vs Fly Me to the Moon":
            print("\nDetailed alignment:")

            for step in result["alignment"]:
                if step["type"] == "match":
                    chord_a = step["chord_a"]
                    chord_b = step["chord_b"]

                    print(
                        f"MATCH: "
                        f"{chord_a['symbol']:10} "
                        f"(bar {chord_a['bar_number']:2})  <->  "
                        f"{chord_b['symbol']:10} "
                        f"(bar {chord_b['bar_number']:2})  "
                        f"similarity: {step['similarity']:.3f}"
                    )

                elif step["type"] == "skip_a":
                    chord = step["chord_a"]
                    print(
                        f"SKIP Autumn Leaves: "
                        f"{chord['symbol']} (bar {chord['bar_number']})"
                    )

                elif step["type"] == "skip_b":
                    chord = step["chord_b"]
                    print(
                        f"SKIP Fly Me to the Moon: "
                        f"{chord['symbol']} (bar {chord['bar_number']})"
                    )

        print(f"\n{name}")
        print("-" * len(name))
        print(f"Raw score:        {result['raw_score']:.3f}")
        print(f"Normalised score: {result['normalised_score']:.3f}")
        print(f"Chord matches:    {result['matches']}")
        print(f"Gaps:             {result['gaps']}")


if __name__ == "__main__":
    main()