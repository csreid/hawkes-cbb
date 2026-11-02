from pathlib import Path

import polars as pl
import pytest

from hawkes_cbb import synth
from hawkes_cbb.data import scoring_events
from hawkes_cbb.preprocess import load_dataset


def test_simulation_is_deterministic() -> None:
	cfg = synth.SynthConfig(n_games=5, seed=7)
	assert synth.simulate_season(cfg).equals(synth.simulate_season(cfg))


def test_scores_are_consistent() -> None:
	df = synth.simulate_season(synth.SynthConfig(n_games=20, seed=1))
	assert list(df.columns) == list(synth.SCHEMA)
	for _, g in df.group_by("game_id", maintain_order=True):
		final = g.tail(1)
		assert final["type_text"][0] == "End Game"
		assert final["home_score"][0] != final["away_score"][0]
		scored = g.filter(pl.col("scoring_play"))
		assert (
			scored["score_value"].sum()
			== final["home_score"][0] + final["away_score"][0]
		)
		# the clock never runs backwards within a period
		for _, per in scored.group_by("period_number"):
			clock = per["start_game_seconds_remaining"].to_list()
			assert clock == sorted(clock, reverse=True)


def test_momentum_raises_scoring_clustering() -> None:
	def trips_per_game(momentum: float) -> float:
		cfg = synth.SynthConfig(n_games=400, seed=3, momentum=momentum, team_sd=0.0)
		df = synth.simulate_season(cfg)
		return df.filter(pl.col("scoring_play")).height / cfg.n_games

	assert trips_per_game(1.0) > trips_per_game(0.0)


def test_pipeline_runs_on_synthetic_season(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setenv("HAWKES_CBB_DATA", str(tmp_path))
	cfg = synth.SynthConfig(n_games=30, seed=2)
	synth.write_season(cfg)
	assert scoring_events([cfg.season], download=False).collect().height > 0
	data = load_dataset([cfg.season])
	assert data.games.height > 0
	assert (data.events["t"] > 0).all()


def test_timeouts_are_emitted_with_expected_kinds() -> None:
	df = synth.simulate_season(synth.SynthConfig(n_games=40, seed=5))
	kinds = set(df["type_text"].unique().to_list())
	assert {"OfficialTVTimeOut", "ShortTimeOut"} <= kinds
	tv = df.filter(pl.col("type_text") == "OfficialTVTimeOut")
	assert 6.0 < tv.height / 40 < 9.0
	assert not df.filter(pl.col("type_text").str.contains("TimeOut"))[
		"scoring_play"
	].any()
	none = synth.simulate_season(synth.SynthConfig(n_games=10, seed=5, timeouts=False))
	assert not none["type_text"].str.contains("TimeOut").any()


def test_timeouts_do_not_change_the_scoring_process_without_effects() -> None:
	def scores(timeouts: bool) -> list[int]:
		cfg = synth.SynthConfig(n_games=30, seed=9, momentum=0.0, timeouts=timeouts)
		df = synth.simulate_season(cfg).filter(pl.col("scoring_play"))
		return df["score_value"].to_list()

	# same seed, momentum off: timeout draws consume randomness, so the games
	# differ, but the scoring totals stay statistically alike
	a, b = scores(True), scores(False)
	assert abs(sum(a) - sum(b)) / sum(b) < 0.1


def test_timeout_cancel_removes_momentum() -> None:
	def per_game(cancels: bool) -> float:
		cfg = synth.SynthConfig(
			n_games=300, seed=2, momentum=1.5, team_sd=0.0, timeout_cancels=cancels
		)
		return synth.simulate_season(cfg).filter(pl.col("scoring_play")).height / 300

	assert per_game(True) < per_game(False)
