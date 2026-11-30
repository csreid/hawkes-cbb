from __future__ import annotations

import numpy as np
import polars as pl

from hawkes_cbb import multitype, simulate
from hawkes_cbb.baseline import N_BINS
from hawkes_cbb.plays import N_TYPES, PlayData

SLOW = (0.01,)
N_PAR = multitype.N_THETA + N_TYPES + 2 * len(SLOW)


def _truth() -> simulate.GenModel:
	"""Two scoring types: inhibited by own scores fast, excited by them slowly."""
	x = np.zeros((N_TYPES, N_PAR))
	x[:, :N_BINS] = -np.inf
	off = multitype.N_THETA + N_TYPES
	for ty, other in ((0, 1), (1, 0)):
		x[ty, :N_BINS] = -3.6
		x[ty, multitype.N_THETA + ty] = -1.5  # own score, fast
		x[ty, multitype.N_THETA + other] = 0.8  # opponent score, fast
		x[ty, off + ty] = 0.1  # own score, slow
	pts = np.array([0.0, 0.1, 0.6, 0.3])
	return simulate.GenModel(0.1, SLOW, multitype.SCORE_TYPES, x, (pts, pts))


def _as_play_data(sim: pl.DataFrame) -> PlayData:
	games = pl.DataFrame({"game_id": sim["game_id"].unique().sort()}).join(
		sim.group_by("game_id").agg(pl.col("period").max().alias("n_periods")),
		on="game_id",
	)
	games = games.with_columns(
		pl.when(pl.col("n_periods") <= 2)
		.then(2400.0)
		.otherwise(2400.0 + 300.0 * (pl.col("n_periods") - 2))
		.alias("duration")
	)
	plays = sim.with_columns(
		pl.lit(2025).alias("season"), pl.int_range(pl.len()).alias("play")
	)
	return PlayData(games, plays)


def test_fit_recovers_parameters_of_simulated_games() -> None:
	m = _truth()
	sim = simulate.simulate(m, n_games=400, seed=3)
	assert not sim["exploded"].any()
	assert set(sim["type"].unique().to_list()) == {0, 1}
	fit = simulate.fit_all(_as_play_data(sim), m.beta, SLOW, types=(0, 1))
	off = multitype.N_THETA + N_TYPES
	for ty, other in ((0, 1), (1, 0)):
		est, true = fit.x[ty], m.x[ty]
		assert abs(est[multitype.N_THETA + ty] - true[multitype.N_THETA + ty]) < 0.25
		got = est[multitype.N_THETA + other]
		assert abs(got - true[multitype.N_THETA + other]) < 0.25
		assert abs(est[off + ty] - true[off + ty]) < 0.06
		assert abs(est[:N_BINS].mean() - true[:N_BINS].mean()) < 0.25


def test_games_end_untied_and_margins_are_consistent() -> None:
	sim = simulate.simulate(_truth(), n_games=50, seed=1)
	for _, raw in sim.group_by("game_id"):
		g = raw.sort("t")
		signed = np.where(g["type"].to_numpy() % 2 == 0, 1, -1) * g["points"].to_numpy()
		before = np.concatenate([[0], np.cumsum(signed)[:-1]])
		assert (g["margin"].to_numpy() == before).all()
		assert np.cumsum(signed)[-1] != 0
		assert np.all(np.diff(g["t"].to_numpy()) > 0)


def test_runs_counts_unanswered_points() -> None:
	plays = pl.DataFrame(
		{
			"game_id": [0] * 5,
			"type": [0, 0, 1, 0, 0],
			"points": [2, 3, 2, 1, 2],
			"t": [1.0, 2.0, 3.0, 4.0, 5.0],
		}
	)
	r = simulate.runs(plays)
	assert sorted(r["points"].to_list()) == [2, 3, 5]


def test_explosive_model_is_cut_off_and_flagged() -> None:
	m = _truth()
	x = m.x.copy()
	off = multitype.N_THETA + N_TYPES
	x[0, off] = x[1, off + 1] = 1.0  # strong slow self-excitation
	boom = simulate.GenModel(m.beta, m.slow_betas, m.slow_sources, x, m.points)
	sim = simulate.simulate(boom, n_games=2, seed=0)
	assert sim["exploded"].all()
	assert sim.group_by("game_id").len()["len"].to_numpy().max() <= simulate.MAX_PLAYS
