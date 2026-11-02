import numpy as np
import polars as pl

from hawkes_cbb import baseline
from hawkes_cbb.preprocess import Dataset


def _toy() -> Dataset:
	games = pl.DataFrame({"game_id": [1, 2], "duration": [2400.0, 2700.0]})
	events = pl.DataFrame(
		{
			"game_id": [1, 1, 2],
			"season": [2024] * 3,
			"side": ["home", "away", "away"],
			"points": [2, 3, 2],
			"period": [1, 2, 2],
			"t": [130.0, 1500.0, 2500.5],
			"margin": [0, 2, 0],
		}
	)
	return Dataset(games=games, events=events)


def test_segment_lengths_sum_to_duration() -> None:
	d = _toy()
	seg = baseline.segments(d.games, d.events)
	totals = seg.group_by("game_id").agg(pl.col("length").sum()).sort("game_id")
	assert totals["length"].to_list() == [2400.0, 2700.0]
	assert seg["bin"].max() == baseline.N_BINS - 1


def test_segment_margin_follows_scores() -> None:
	d = _toy()
	seg = baseline.segments(d.games, d.events).filter(pl.col("game_id") == 1)
	# Margin is 0 until the home score at 130 s, then +2, then -1 after the away 3.
	assert set(seg["margin"].to_list()) == {0, 2, -1}


def test_constant_fit_is_event_rate() -> None:
	d = _toy()
	home = baseline.side_data(d, "home")
	theta = baseline.fit("constant", home)
	assert np.isclose(np.exp(theta[0]), 1 / 5100.0, rtol=1e-4)


def test_fitted_beats_zero_on_train() -> None:
	d = _toy()
	away = baseline.side_data(d, "away")
	theta = baseline.fit("time", away)
	assert baseline.loglik(theta, "time", away) >= baseline.loglik(
		np.zeros_like(theta), "time", away
	)
