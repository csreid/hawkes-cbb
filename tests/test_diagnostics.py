import numpy as np
import polars as pl

from hawkes_cbb import baseline, diagnostics, hawkes
from hawkes_cbb.preprocess import Dataset
from helpers import synthetic


# points=0 keeps the running margin at 0, consistent with the events' margin column
def _poisson_games(n_games: int, rate: float, seed: int) -> Dataset:
	"""Homogeneous Poisson scoring for each side: the model is correctly specified."""
	rng = np.random.default_rng(seed)
	rows = []
	for g in range(n_games):
		for side in ("home", "away"):
			t = np.cumsum(rng.exponential(1 / rate, size=400))
			rows += [
				{
					"game_id": g,
					"season": 1,
					"side": side,
					"points": 0,
					"period": 1,
					"t": float(x),
					"margin": 0,
				}
				for x in t[t < 2400.0]
			]
	games = pl.DataFrame(
		{
			"game_id": range(n_games),
			"duration": [2400.0] * n_games,
			"n_periods": [2] * n_games,
		}
	)
	return Dataset(games=games, events=pl.DataFrame(rows).sort("game_id", "t"))


def test_correct_model_gives_exponential_intervals() -> None:
	d = _poisson_games(200, 1 / 36, seed=1)
	h = hawkes.hawkes_data(d, "home", 0.1)
	tau = diagnostics.rescaled_intervals(hawkes.fit_lbfgs(h), h)
	assert len(tau) == h.n_events
	s = diagnostics.summarize(tau)
	assert abs(s["mean"] - 1.0) < 0.05
	assert s["ks"] < 0.03


def test_misspecified_model_is_detected() -> None:
	# regular (clock-like) scoring is far from Poisson: intervals are not Exp(1)
	rng = np.random.default_rng(2)
	rows = [
		{
			"game_id": g,
			"season": 1,
			"side": "home",
			"points": 0,
			"period": 1,
			"t": float(t + rng.uniform(-1, 1)),
			"margin": 0,
		}
		for g in range(100)
		for t in np.arange(20.0, 2390.0, 30.0)
	]
	games = pl.DataFrame(
		{"game_id": range(100), "duration": [2400.0] * 100, "n_periods": [2] * 100}
	)
	d = Dataset(games=games, events=pl.DataFrame(rows).sort("game_id", "t"))
	h = hawkes.hawkes_data(d, "home", 0.1)
	s = diagnostics.summarize(diagnostics.rescaled_intervals(hawkes.fit_lbfgs(h), h))
	# the dead-time term absorbs part of the regularity, but not all: far from
	# the correct-model case (ks < 0.03) and with a visibly distorted shape
	assert s["ks"] > 0.05
	assert s["q10"] > 1.3


def test_intervals_sum_to_compensator() -> None:
	d = synthetic(n_games=5, seed=3)
	h = hawkes.hawkes_data(d, "away", (0.3, 0.02))
	x = hawkes.baseline_start(h)
	x[hawkes.N_THETA :] = 0.05
	tau = diagnostics.rescaled_intervals(x, h)
	_, integral, _ = hawkes.compensator_terms(x, h)
	# everything up to each game's last away score is accounted for
	assert tau.sum() <= integral.sum() + 1e-9
	assert (tau > 0).all()
	assert baseline.N_BINS > 0
