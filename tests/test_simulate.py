from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hawkes_cbb import multitype, simulate
from hawkes_cbb.baseline import N_BINS
from hawkes_cbb.plays import N_SCORE_TYPES, N_TYPES, SCORE_TYPES, PlayData

SLOW = (0.01,)
N_PAR = multitype.N_THETA + N_TYPES + N_SCORE_TYPES * len(SLOW)


def _truth() -> simulate.GenModel:
	"""Home and away rim scoring: own scores inhibit fast and excite slowly."""
	x = np.zeros((N_TYPES, N_PAR))
	x[:, :N_BINS] = -np.inf
	off = multitype.N_THETA + N_TYPES
	for ty, other in ((0, 1), (1, 0)):
		x[ty, :N_BINS] = -3.6
		x[ty, multitype.N_THETA + ty] = -1.5  # own score, fast
		x[ty, multitype.N_THETA + other] = 0.8  # opponent score, fast
		x[ty, off + ty] = 0.1  # own score, slow
	pts = np.array([0.0, 0.1, 0.6, 0.3])
	return simulate.GenModel(0.1, SLOW, SCORE_TYPES, x, (pts,) * N_SCORE_TYPES)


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


def test_save_and_load_round_trip(tmp_path: Path) -> None:
	m = _truth()
	m.save(tmp_path / "m.npz")
	back = simulate.GenModel.load(tmp_path / "m.npz")
	assert back.beta == m.beta
	assert back.slow_betas == m.slow_betas
	assert back.slow_sources == m.slow_sources
	assert np.array_equal(back.x, m.x)
	assert all(np.array_equal(a, b) for a, b in zip(back.points, m.points, strict=True))


def _slow_exciting() -> simulate.GenModel:
	"""Rim scores that excite each other on the slow timescale only (stable)."""
	x = np.zeros((N_TYPES, N_PAR))
	x[:, :N_BINS] = -np.inf
	off = multitype.N_THETA + N_TYPES
	for ty in (0, 1):
		x[ty, :N_BINS] = -4.0
		x[ty, off + 0] = x[ty, off + 1] = 0.05  # any rim score, slow
	pts = np.array([0.0, 0.0, 1.0])
	return simulate.GenModel(0.1, SLOW, SCORE_TYPES, x, (pts,) * N_SCORE_TYPES)


def test_break_decays_slow_terms_by_its_gap() -> None:
	m = _slow_exciting()
	breaks = [(np.array([100.0, 200.0]), np.array([50.0, 300.0]))]
	st = simulate._Games(m, 1, None, breaks)
	g = np.array([0])
	st.r[:] = 1.0
	st.s[:] = 1.0
	st.t[:] = 150.0  # past the first break only
	st.apply_breaks(g)
	assert np.allclose(st.r, np.exp(-SLOW[0] * 50.0))
	assert np.allclose(st.s, 1.0)  # the fast term stays on the game clock
	assert st.next_break(g)[0] == 200.0
	base = st.base(g)
	c, dk = st.parts(g)
	w, _, _ = st.window(g, base, c, dk)
	assert w[0] <= 200.0  # a window never runs past the next break


def test_breaks_damp_slow_self_excitation() -> None:
	m = _slow_exciting()
	n = 300
	cuts = np.arange(60.0, 2400.0, 60.0)
	breaks = [(cuts, np.full(len(cuts), 1e4))] * n  # wipe slow terms each minute
	free = simulate.simulate(m, n, seed=4)
	cooled = simulate.simulate(m, n, seed=4, breaks=breaks)
	assert not free["exploded"].any()
	assert cooled.height < 0.9 * free.height


def test_break_schedules_must_match_games() -> None:
	m = _slow_exciting()
	with pytest.raises(ValueError, match="break schedules"):
		simulate.simulate_batch(
			m, 3, np.random.default_rng(0), None, [(np.array([]), np.array([]))]
		)
