from pathlib import Path

import polars as pl
import pytest

from hawkes_cbb import synth
from hawkes_cbb.data import season_path
from hawkes_cbb.preprocess import (
	HALF_SECONDS,
	REGULATION_SECONDS,
	_period_start,
	collapse_free_throws,
	load_dataset,
)


def test_period_start() -> None:
	periods = pl.DataFrame({"p": [1, 2, 3, 4]})
	out = periods.select(_period_start(pl.col("p")))["p"].to_list()
	assert out == [0, HALF_SECONDS, REGULATION_SECONDS, REGULATION_SECONDS + 300]


def test_collapse_free_throws() -> None:
	rows = [
		# (side, points, second): and-one, FT pair, FG then a FT one second later
		("home", 2, 100.0),
		("home", 1, 100.0),
		("away", 1, 100.0),
		("away", 1, 100.0),
		("away", 2, 150.0),
		("away", 1, 151.0),
	]
	ev = pl.DataFrame(
		{
			"game_id": [1] * len(rows),
			"season": [2024] * len(rows),
			"side": [r[0] for r in rows],
			"points": [r[1] for r in rows],
			"period": [1] * len(rows),
			"second": [r[2] for r in rows],
			"margin": list(range(len(rows))),
			"play": list(range(10, 10 + len(rows))),
		}
	)
	out = collapse_free_throws(ev)
	assert out["points"].to_list() == [3, 2, 3]
	assert out["n_plays"].to_list() == [2, 2, 2]
	assert out["margin"].to_list() == [0, 2, 4]
	assert out["side"].to_list() == ["home", "away", "away"]


def test_timeout_is_placed_between_scores_in_the_same_second(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setenv("HAWKES_CBB_DATA", str(tmp_path))
	# (play, type, period, clock, team, scoring, value, home, away)
	plays = [
		(1, "JumpShot", 1, "18:00", 1, True, 2, 2, 0),
		(2, "OfficialTVTimeOut", 1, "18:00", None, False, 0, 2, 0),
		(3, "JumpShot", 1, "18:00", 2, True, 2, 2, 2),
		(4, "ShortTimeOut", 1, "10:00", None, False, 0, 2, 2),
		(5, "JumpShot", 2, "10:00", 1, True, 2, 4, 2),
		(6, "End Game", 2, "0:00", None, False, 0, 4, 2),
	]
	cols = ["game_play_number", "type_text", "period_number", "clock_display_value"]
	cols += ["team_id", "scoring_play", "score_value", "home_score", "away_score"]
	df = pl.DataFrame(plays, schema=cols, orient="row").with_columns(
		pl.lit(1).alias("game_id"),
		pl.lit(synth.SynthConfig().season).alias("season"),
		pl.lit(2).alias("season_type"),
		pl.lit(1).alias("home_team_id"),
		pl.lit(2).alias("away_team_id"),
		pl.lit(None, dtype=pl.Date).alias("game_date"),
		pl.lit(0).alias("start_game_seconds_remaining"),
	)
	path = season_path(synth.SynthConfig().season)
	path.parent.mkdir(parents=True, exist_ok=True)
	df.write_parquet(path)

	data = load_dataset([synth.SynthConfig().season])
	t_scores = data.events.sort("t")["t"].to_list()
	tv = data.timeouts.filter(pl.col("kind") == "OfficialTVTimeOut")["t"][0]
	# two scores share second 120 (positions 1/3, 2/3); the timeout sits between
	assert t_scores[0] < tv < t_scores[1]
	assert tv == pytest.approx(119.5)
	short = data.timeouts.filter(pl.col("kind") == "ShortTimeOut")["t"][0]
	assert short == pytest.approx(599.5)  # no score that second: mid-second


def _plays(rows: list[tuple[str, int, float]], period: int = 1) -> pl.DataFrame:
	return pl.DataFrame(
		{
			"game_id": [1] * len(rows),
			"season": [2024] * len(rows),
			"side": [r[0] for r in rows],
			"points": [r[1] for r in rows],
			"period": [period] * len(rows),
			"second": [r[2] for r in rows],
			"margin": list(range(len(rows))),
			"play": list(range(len(rows))),
		}
	)


def test_free_throws_split_across_a_clock_tick_still_merge() -> None:
	out = collapse_free_throws(
		_plays(
			[
				("home", 2, 100.0),  # and-one, shot stamped 2 s later
				("home", 1, 102.0),
				("away", 1, 140.0),  # pair split by one second
				("away", 1, 141.0),
				("home", 1, 200.0),  # triple
				("home", 1, 200.0),
				("home", 1, 202.0),
			]
		)
	)
	assert out["points"].to_list() == [3, 2, 3]
	assert out["n_plays"].to_list() == [2, 2, 3]


def test_lone_or_distant_free_throws_stay_separate() -> None:
	out = collapse_free_throws(
		_plays(
			[
				("home", 2, 100.0),
				("home", 1, 140.0),  # same side but a separate possession
				("away", 2, 150.0),
				("home", 1, 151.0),  # preceded by the *other* side's score
				("home", 2, 300.0),
				("home", 1, 304.0),  # just outside the 3 s window
			]
		)
	)
	assert out["n_plays"].to_list() == [1] * 6
	assert out["points"].to_list() == [2, 1, 2, 1, 2, 1]


def test_trips_do_not_merge_across_periods() -> None:
	a = _plays([("home", 2, 1199.0)], period=1)
	b = _plays([("home", 1, 1200.0)], period=2)
	assert collapse_free_throws(pl.concat([a, b]))["n_plays"].to_list() == [1, 1]
