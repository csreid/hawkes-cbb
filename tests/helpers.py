"""Shared synthetic datasets for tests."""

from __future__ import annotations

import numpy as np
import polars as pl

from hawkes_cbb.plays import N_SCORE_TYPES, N_TYPES, PlayData
from hawkes_cbb.preprocess import Dataset


def synthetic(n_games: int = 40, seed: int = 0) -> Dataset:
	rng = np.random.default_rng(seed)
	rows: list[dict[str, float | int | str]] = []
	for g in range(n_games):
		times = np.sort(rng.uniform(1, 2399, size=rng.integers(30, 60)))
		margin = 0
		for t in times:
			side = "home" if rng.random() < 0.5 else "away"
			pts = int(rng.integers(1, 4))
			rows.append(
				{
					"game_id": g,
					"season": 2024,
					"side": side,
					"points": pts,
					"period": 1,
					"t": float(t),
					"margin": margin,
				}
			)
			margin += pts if side == "home" else -pts
	events = pl.DataFrame(rows)
	games = pl.DataFrame(
		{
			"game_id": list(range(n_games)),
			"duration": [2400.0] * n_games,
			"n_periods": [2] * n_games,
		}
	)
	return Dataset(games=games, events=events)


def with_timeouts(d: Dataset, per_game: int = 10, seed: int = 11) -> Dataset:
	rng = np.random.default_rng(seed)
	kinds = np.array(["OfficialTVTimeOut", "ShortTimeOut", "RegularTimeOut"])
	rows = [
		{
			"game_id": g,
			"kind": str(rng.choice(kinds)),
			"t": float(rng.uniform(20, 2380)),
		}
		for g in d.games["game_id"].to_list()
		for _ in range(per_game)
	]
	return Dataset(games=d.games, events=d.events, timeouts=pl.DataFrame(rows))


def synthetic_plays(n_games: int = 6, seed: int = 0, per_game: int = 70) -> PlayData:
	"""Random multi-type plays with consistent running margins."""
	rng = np.random.default_rng(seed)
	rows: list[dict[str, float | int]] = []
	for g in range(n_games):
		t = np.sort(rng.uniform(1.0, 2399.0, size=per_game))
		margin = 0
		for k, tk in enumerate(t):
			ty = int(rng.integers(N_TYPES))
			pts = int(rng.integers(1, 4)) if ty < N_SCORE_TYPES else 0
			rows.append(
				{
					"game_id": g,
					"season": 2024,
					"type": ty,
					"points": pts,
					"period": 1,
					"t": float(tk),
					"margin": margin,
					"play": k,
				}
			)
			margin += pts if ty % 2 == 0 else -pts
	teams = rng.permuted(np.tile(np.arange(100, 106), (n_games, 1)), axis=1)[:, :2]
	games = pl.DataFrame(
		{
			"game_id": list(range(n_games)),
			"duration": [2400.0] * n_games,
			"n_periods": [2] * n_games,
			"home_team_id": teams[:, 0].tolist(),
			"away_team_id": teams[:, 1].tolist(),
		}
	)
	return PlayData(games=games, plays=pl.DataFrame(rows))
