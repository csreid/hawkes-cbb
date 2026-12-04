from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hawkes_cbb import boxscore, multitype, ratings
from hawkes_cbb.baseline import N_BINS
from hawkes_cbb.plays import KINDS, type_index
from helpers import synthetic_plays


def test_box_score_counts_shots_and_free_throws() -> None:
	plays = [
		("rim", 0, 2),
		("rim", 0, 3),  # and-one
		("three", 0, 3),
		("three_miss", 0, 0),
		("jumper_miss", 0, 0),
		("ft", 0, 2),
		("ft_miss", 0, 0),
		("oreb", 0, 0),
		("dunk", 1, 2),
		("turnover", 1, 0),
	]
	df = pl.DataFrame(
		{
			"game_id": [0] * len(plays),
			"team": [s for _, s, _ in plays],
			"type": [type_index(k, s) for k, s, _ in plays],
			"points": [p for _, _, p in plays],
		}
	)
	box = boxscore.box_score(df).to_dicts()
	a, b = box[0], box[1]
	assert (a["PTS"], a["FGM"], a["FGA"], a["3PM"], a["3PA"]) == (10, 3, 5, 1, 2)
	assert (a["FTM"], a["FTA"], a["OREB"], a["REB"]) == (3, 4, 1, 1)
	assert (b["PTS"], b["FGM"], b["FGA"], b["DNK"], b["TOV"]) == (2, 1, 1, 1, 1)


def _fake_fit(s: ratings.Sides, rho: float) -> np.ndarray:
	"""Baseline rates, zero excitation, and ratings tagged with the kind."""
	z = ratings.start_point(s)
	z[2 * s.n_x : 2 * s.n_x + s.n_slots] = 0.01 * s.kind  # o
	z[2 * s.n_x + s.n_slots :] = -0.01 * s.kind  # d
	return z


@pytest.fixture(scope="module")
def model() -> Iterator[boxscore.TeamModel]:
	with pytest.MonkeyPatch.context() as mp:
		mp.setattr(ratings, "fit", _fake_fit)
		yield _fit()


def _fit() -> boxscore.TeamModel:
	data = synthetic_plays(n_games=12, seed=4)
	ids = sorted(set(data.games["home_team_id"]) | set(data.games["away_team_id"]))
	names = pl.DataFrame(
		{
			"team_id": ids,
			"name": [f"Team {i} Owls" for i in ids],
			"school": [f"Team {i}" for i in ids],
			"abbrev": [f"T{i}" for i in ids],
		}
	)
	return boxscore.fit(data, names, 0.1, rho=1.0, min_games=1)


def test_fit_save_load_and_simulate(model: boxscore.TeamModel, tmp_path: Path) -> None:
	m = model
	m.save(tmp_path / "m.npz")
	back = boxscore.TeamModel.load(tmp_path / "m.npz")
	assert np.array_equal(back.o, m.o)
	assert np.array_equal(back.gen.x, m.gen.x)
	assert back.names == m.names
	a, b = back.find("t100"), back.find("team 101")
	assert back.find("Team 101 Owls") == b
	assert back.names[a] == "Team 100 Owls"
	sim = boxscore.matchup(back, a, b, 2, neutral=True)
	assert sim["game_id"].n_unique() == 2
	box = boxscore.box_score(sim)
	assert set(box["team"].to_list()) <= {0, 1}
	table = boxscore.summarize(box, ["A", "B"])
	assert table.columns == ["", "A", "B"]


def test_offset_uses_own_offense_and_opponent_defense(
	model: boxscore.TeamModel,
) -> None:
	m = model
	off = m.offset(0, 1)
	assert np.allclose(off[0::2], m.o[:, 0] + m.d[:, 1])
	assert np.allclose(off[1::2], m.o[:, 1] + m.d[:, 0])


def test_find_rejects_ambiguous_and_unknown(model: boxscore.TeamModel) -> None:
	m = model
	with pytest.raises(LookupError, match="ambiguous"):
		m.find("Owls")
	with pytest.raises(LookupError, match="no rated team"):
		m.find("Gonzaga")
	with pytest.raises(LookupError, match="no rated team"):
		m.find("Owl")  # whole words only


def test_fit_puts_each_kinds_fit_in_its_slots(model: boxscore.TeamModel) -> None:
	k = KINDS.index("three")
	assert np.allclose(model.o[k], 0.01 * k)
	assert np.allclose(model.d[k], -0.01 * k)
	for ty in (2 * k, 2 * k + 1):  # baseline start point: flat bins, no excitation
		assert np.isfinite(model.gen.x[ty, :N_BINS]).all()
		assert not model.gen.x[ty, multitype.N_THETA :].any()
