from __future__ import annotations

import numpy as np
import polars as pl
from scipy.optimize import approx_fprime

from hawkes_cbb import multitype, ratings
from hawkes_cbb.baseline import FloatArray
from hawkes_cbb.plays import KINDS, PlayData
from helpers import synthetic_plays

SOURCES = (0, 1, 3, 4, 7)


def _sides(data: PlayData, **kw: object) -> ratings.Sides:
	sh = multitype.shared_data(data, 0.1, SOURCES, **kw)  # type: ignore[arg-type]
	return ratings.sides(sh, data.games, ratings.TeamIndex.build(data.games, 2))


def _random_z(s: ratings.Sides, seed: int) -> FloatArray:
	rng = np.random.default_rng(seed)
	z = ratings.start_point(s)
	z[: 2 * s.n_x] += rng.normal(0, 0.1, 2 * s.n_x)
	z[2 * s.n_x :] = rng.normal(0, 0.3, 2 * s.n_slots)
	return z


def test_team_index_pools_rare_and_unseen_teams() -> None:
	games = pl.DataFrame({"home_team_id": [1, 1, 2, 3], "away_team_id": [2, 3, 1, 1]})
	index = ratings.TeamIndex.build(games, min_games=2)
	assert index.n_slots == 4  # teams 1, 2, 3 plus the pooled slot
	slots = index.slot(np.array([1, 2, 3, 99]))
	assert slots.tolist() == [0, 1, 2, 3]
	index = ratings.TeamIndex.build(games, min_games=3)
	assert index.slot(np.array([1, 2, 99])).tolist() == [0, 1, 1]


def test_zero_ratings_match_separate_targets() -> None:
	s = _sides(synthetic_plays(n_games=5, seed=2))
	z = _random_z(s, 1)
	z[2 * s.n_x :] = 0.0
	xh, xa, _, _ = ratings.split(z, s)
	expect = multitype.nll(xh, s.targets[0])[0] + multitype.nll(xa, s.targets[1])[0]
	assert np.isclose(ratings.joint_nll(z, s, 0.3)[0], expect)


def test_joint_gradient_matches_finite_differences() -> None:
	s = _sides(synthetic_plays(n_games=6, seed=3), slow_betas=(0.01,))
	z = _random_z(s, 4)

	def value(v: FloatArray) -> float:
		return ratings.joint_nll(v, s, 0.05)[0]

	_, grad = ratings.joint_nll(z, s, 0.05)
	assert np.allclose(grad, approx_fprime(z, value, 1e-7), rtol=1e-4, atol=1e-6)


def _rated_games(n_games: int, seed: int) -> tuple[PlayData, dict[int, float]]:
	"""Poisson scoring whose rate is exp(o[team] + d[opponent]); no excitation."""
	rng = np.random.default_rng(seed)
	team_ids = np.arange(10, 18)
	o = dict(zip(team_ids.tolist(), rng.normal(0, 0.3, 8).tolist(), strict=True))
	dd = dict(zip(team_ids.tolist(), rng.normal(0, 0.3, 8).tolist(), strict=True))
	rows: list[dict[str, float | int]] = []
	games: list[dict[str, int]] = []
	for g in range(n_games):
		h, a = (int(t) for t in rng.choice(team_ids, 2, replace=False))
		games.append({"game_id": g, "home_team_id": h, "away_team_id": a})
		n_h = rng.poisson(35 * np.exp(o[h] + dd[a]))
		n_a = rng.poisson(35 * np.exp(o[a] + dd[h]))
		ty = np.concatenate([np.zeros(n_h, int), np.ones(n_a, int)])
		t = rng.uniform(0, 2400, len(ty))
		margin = 0
		for k in np.argsort(t):
			rows.append(
				{
					"game_id": g,
					"season": 2024,
					"type": int(ty[k]),
					"points": 2,
					"period": 1,
					"t": float(t[k]),
					"margin": margin,
					"play": len(rows),
				}
			)
			margin += 2 if ty[k] == 0 else -2
	games_df = pl.DataFrame(games).with_columns(
		pl.lit(2400.0).alias("duration"), pl.lit(2).alias("n_periods")
	)
	return PlayData(games_df, pl.DataFrame(rows)), o


def test_recovers_planted_scoring_ratings() -> None:
	data, o_true = _rated_games(n_games=300, seed=5)
	index = ratings.TeamIndex.build(data.games)
	sh = multitype.shared_data(data, 1.0, ())
	s = ratings.sides(sh, data.games, index)
	z = ratings.fit(s, rho=1e-4)
	_, _, o, _ = ratings.split(z, s)
	est = o[index.slot(np.array(list(o_true)))]
	truth = np.array(list(o_true.values()))
	# Only differences are identified (the level sits in theta and in d).
	assert np.corrcoef(est, truth)[0, 1] > 0.9


def test_sides_for_other_kinds_use_that_kinds_types() -> None:
	data = synthetic_plays(n_games=4, seed=6)
	sh = multitype.shared_data(data, 0.1, SOURCES)
	index = ratings.TeamIndex.build(data.games, 1)
	for kind in range(len(KINDS)):
		s = ratings.sides(sh, data.games, index, kind)
		assert [t.type for t in s.targets] == [2 * kind, 2 * kind + 1]
		n = (data.plays["type"] // 2 == kind).sum()
		assert s.targets[0].n_events + s.targets[1].n_events == n


def test_joint_gradient_for_a_non_score_kind() -> None:
	data = synthetic_plays(n_games=6, seed=7)
	sh = multitype.shared_data(
		data, 0.1, SOURCES, slow_betas=(0.01,), slow_sources=SOURCES
	)
	s = ratings.sides(sh, data.games, ratings.TeamIndex.build(data.games, 2), 4)
	z = _random_z(s, 8)

	def value(v: FloatArray) -> float:
		return ratings.joint_nll(v, s, 0.05)[0]

	_, grad = ratings.joint_nll(z, s, 0.05)
	assert np.allclose(grad, approx_fprime(z, value, 1e-7), rtol=1e-4, atol=1e-6)


def test_parallel_evaluate_matches_serial() -> None:
	data = synthetic_plays(n_games=30, seed=9)
	models = {"fast": ratings.Model(SOURCES)}
	kw = {"kinds": (0, 1, 4), "min_games": 2}
	one, _, _ = ratings.evaluate(data, 0.1, models, 0.01, n_jobs=1, **kw)  # type: ignore[arg-type]
	many, _, _ = ratings.evaluate(data, 0.1, models, 0.01, n_jobs=3, **kw)  # type: ignore[arg-type]
	assert one.height == 3
	assert np.allclose(one["test_ll"].to_numpy(), many["test_ll"].to_numpy())


def test_slow_penalty_value_and_gradient() -> None:
	s = _sides(synthetic_plays(n_games=6, seed=3), slow_betas=(0.01,))
	z = _random_z(s, 4)
	mask = ratings.slow_mask(s)
	assert mask.sum() == 2 * (s.n_x - multitype.N_THETA - s.targets[0].n_fast) > 0
	base, g0 = ratings.joint_nll(z, s, 0.05)
	value, grad = ratings.joint_nll(z, s, 0.05, kappa=0.7)
	assert np.isclose(value - base, 0.7 * float((z * mask) @ (z * mask)))
	assert np.allclose(grad - g0, 1.4 * z * mask)

	def f(v: FloatArray) -> float:
		return ratings.joint_nll(v, s, 0.05, kappa=0.7)[0]

	assert np.allclose(grad, approx_fprime(z, f, 1e-7), rtol=1e-4, atol=1e-6)


def test_slow_penalty_shrinks_slow_coefficients() -> None:
	s = _sides(synthetic_plays(n_games=20, seed=5), slow_betas=(0.01,))
	mask = ratings.slow_mask(s) > 0
	free = ratings.fit(s, 0.05)
	held = ratings.fit(s, 0.05, kappa=10.0)
	assert np.linalg.norm(held[mask]) < 0.5 * np.linalg.norm(free[mask])
