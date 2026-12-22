import numpy as np
import pytest

from ikizulive_pipeline.steady_grid import build_grid, music_end

SECTIONS = [{"label": "intro", "start": 0, "end": 9.9}, {"label": "verse", "start": 9.9, "end": 27.3},
            {"label": "chorus", "start": 27.3, "end": 60.0}]


def grid():
    period = 0.5
    downbeats = 0.1 + period * np.arange(2, 100, 4) + 0.02
    return build_grid(120, 0.1, downbeats, SECTIONS, 50.0)


def test_beats_are_perfectly_even():
    assert np.diff(grid()["beats"]) == pytest.approx(0.5, abs=1e-3)


def test_every_section_starts_on_a_count_of_one():
    result = grid()
    starts = [b["start_sec"] for b in result["bars_8count"]]
    for section in result["segments"][1:]:
        assert section["start"] in starts
        assert section["start"] in result["downbeats"]


def test_counts_are_eights_with_a_four_left_before_a_section():
    lengths = [round((b["end_sec"] - b["start_sec"]) / 0.5) for b in grid()["bars_8count"][:-1]]
    assert set(lengths) <= {4, 8}


def test_half_bars_move_the_bar_line_and_the_count():
    result = build_grid(120, 0.1, 0.1 + 0.5 * np.arange(2, 40, 4), SECTIONS, 50.0, restart_sec=(20.1,))
    starts = [round((b["start_sec"] - 0.1) / 0.5) for b in result["bars_8count"]]
    assert {18, 26, 34, 40, 48} <= set(starts)
    beats = [round((t - 0.1) / 0.5) for t in result["downbeats"]]
    assert 38 in beats and 40 in beats and 42 not in beats


def test_carried_section_keeps_the_running_count():
    downbeats = 0.1 + 0.5 * np.arange(2, 100, 4)
    result = build_grid(120, 0.1, downbeats, SECTIONS, 50.0, carry_sec=(27.1,))
    assert result["segments"][2]["start"] not in [b["start_sec"] for b in result["bars_8count"]]
    assert {round((b["end_sec"] - b["start_sec"]) / 0.5) for b in result["bars_8count"][:-1]} == {8}


def test_music_ends_before_the_announcement():
    rate = 1000
    tone = lambda seconds: np.sin(np.arange(int(seconds * rate)))
    audio = np.r_[tone(60), np.zeros(2 * rate), 0.6 * tone(8)]
    assert music_end(audio, rate) == pytest.approx(60, abs=0.5)
