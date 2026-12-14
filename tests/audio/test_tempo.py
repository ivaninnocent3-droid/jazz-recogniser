
import numpy as np
import pytest

from jazz_recogniser.audio.tempo import (
    _calculate_interval_statistics,
    _tempo_alternatives,
)


def test_tempo_alternatives_include_half_and_double_time():
    result = _tempo_alternatives(120.0)

    assert result == (120.0, 60.0, 240.0)


def test_tempo_alternatives_exclude_implausible_values():
    result = _tempo_alternatives(80.0)

    assert result == (80.0, 40.0, 160.0)


def test_tempo_alternatives_remove_duplicate_values():
    result = _tempo_alternatives(60.0)

    assert result == (60.0, 120.0)


def test_regular_beats_have_high_stability():
    beat_times = np.arange(0.0, 10.0, 0.5)

    interval_cv, stability = _calculate_interval_statistics(
        beat_times
    )

    assert interval_cv == pytest.approx(0.0)
    assert stability == pytest.approx(1.0)


def test_irregular_beats_have_lower_stability():
    beat_times = np.array([
        0.0,
        0.5,
        1.0,
        1.6,
        2.0,
        2.5,
    ])

    _, stability = _calculate_interval_statistics(
        beat_times
    )

    assert stability is not None
    assert stability < 1.0


def test_too_few_beats_have_no_stability_estimate():
    interval_cv, stability = _calculate_interval_statistics(
        np.array([0.0, 0.5])
    )

    assert interval_cv is None
    assert stability is None


def test_invalid_beat_order_is_rejected():
    with pytest.raises(ValueError):
        _calculate_interval_statistics(
            np.array([0.0, 0.5, 0.4])
        )
