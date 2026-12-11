
def root_movement_similarity(
    movements_a: list[int],
    movements_b: list[int],
) -> float:
    """Compare root-movement sequences using longest common subsequence."""

    rows = len(movements_a) + 1
    columns = len(movements_b) + 1

    scores = [
        [0 for _ in range(columns)]
        for _ in range(rows)
    ]

    for i in range(1, rows):
        for j in range(1, columns):
            if movements_a[i - 1] == movements_b[j - 1]:
                scores[i][j] = scores[i - 1][j - 1] + 1
            else:
                scores[i][j] = max(
                    scores[i - 1][j],
                    scores[i][j - 1],
                )

    if not movements_a and not movements_b:
        return 1.0

    if not movements_a or not movements_b:
        return 0.0

    return scores[-1][-1] / max(len(movements_a), len(movements_b))
