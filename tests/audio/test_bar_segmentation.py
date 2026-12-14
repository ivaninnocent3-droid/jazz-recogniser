
import numpy as np
import pytest

from jazz_recogniser.audio.bar_segmentation import (
    analysis_to_dict,
    segment_bars,
)


def test_four_beats_form_one_complete_bar():
    result = segment_bars(
        np.array([0.0, 0.5, 1.0, 1.5])
    )

    assert len(result.bars) == 1
    assert result.bars[0].complete
    assert len(result.bars[0].beats) == 4


def test_eight_beats_form_two_complete_bars():
    result = segment_bars(
        np.arange(0.0, 4.0, 0.5)
    )

    assert len(result.bars) == 2
    assert all(bar.complete for bar in result.bars)


def test_partial_final_bar_is_retained():
    result = segment_bars(
        np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    )

    assert len(result.bars) == 2
    assert result.bars[0].complete
    assert not result.bars[1].complete
    assert len(result.bars[1].beats) == 2


def test_first_beat_can_be_assigned_to_another_bar_position():
    result = segment_bars(
        np.arange(0.0, 4.0, 0.5),
        first_beat_in_bar=3,
    )

    assert result.beats[0].beat_in_bar == 3
    assert result.beats[1].beat_in_bar == 4
    assert result.beats[2].beat_in_bar == 1
    assert result.beats[2].bar_number == 2


def test_beat_strengths_are_preserved():
    times = np.array([0.0, 0.5, 1.0, 1.5])
    strengths = np.array([0.1, 0.2, 0.3, 0.4])

    result = segment_bars(
        times,
        beat_strengths=strengths,
    )

    np.testing.assert_allclose(
        [beat.onset_strength for beat in result.beats],
        strengths,
    )


def test_beat_end_time_is_next_beat_time():
    result = segment_bars(
        np.array([0.0, 0.5, 1.0, 1.5])
    )

    assert result.beats[0].end_seconds == pytest.approx(0.5)
    assert result.beats[1].end_seconds == pytest.approx(1.0)


def test_last_beat_uses_median_interval_for_end_time():
    result = segment_bars(
        np.array([0.0, 0.5, 1.0, 1.5])
    )

    assert result.beats[-1].end_seconds == pytest.approx(2.0)


def test_empty_beat_array_is_rejected():
    with pytest.raises(ValueError):
        segment_bars(np.array([]))


def test_non_increasing_beat_times_are_rejected():
    with pytest.raises(ValueError):
        segment_bars(
            np.array([0.0, 0.5, 0.4, 1.0])
        )


def test_invalid_first_beat_position_is_rejected():
    with pytest.raises(ValueError):
        segment_bars(
            np.array([0.0, 0.5, 1.0, 1.5]),
            first_beat_in_bar=5,
        )


def test_incorrect_beat_strength_shape_is_rejected():
    with pytest.raises(ValueError):
        segment_bars(
            np.array([0.0, 0.5, 1.0, 1.5]),
            beat_strengths=np.array([0.1, 0.2]),
        )
