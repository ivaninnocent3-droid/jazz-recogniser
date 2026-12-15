"""Harmonic families: tunes that share their chord changes.

Chart similarity separates these cleanly: contrafacts such as
Cherokee / Ko Ko or Dig / Sweet Georgia Brown score 1.0, while the next
closest tunes score around 0.6 or less.
"""

from jazz_recogniser.matching.tune_similarity import compare_tune_features


DEFAULT_FAMILY_THRESHOLD = 0.9


def harmonic_family(
    tune_id: str,
    features: list[dict],
    threshold: float = DEFAULT_FAMILY_THRESHOLD,
) -> set[str]:
    """Tune IDs whose charts score at least threshold against tune_id.

    features are tune features as returned by load_tune_database. The
    result always includes tune_id itself.
    """

    by_id = {feature["tune_id"]: feature for feature in features}

    if tune_id not in by_id:
        raise KeyError(f"Tune not in database: {tune_id}")

    target = by_id[tune_id]
    family = {tune_id}

    for other_id, other in by_id.items():
        if other_id == tune_id:
            continue

        score = compare_tune_features(target, other).get("overall")

        if score is not None and score >= threshold:
            family.add(other_id)

    return family
