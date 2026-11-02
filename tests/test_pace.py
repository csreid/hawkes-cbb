import numpy as np
import polars as pl
from scipy.integrate import quad
from scipy.optimize import approx_fprime

from hawkes_cbb import baseline, hawkes, pace
from hawkes_cbb.baseline import FloatArray
from hawkes_cbb.preprocess import Dataset
from helpers import synthetic as _synthetic
from helpers import with_timeouts as _with_timeouts


def _params(d: pace.PaceData, seed: int, log_sigma: float) -> FloatArray:
	rng = np.random.default_rng(seed)
	p = hawkes.N_THETA + d.home.n_alpha
	z = np.concatenate([rng.normal(-4.5, 0.1, 2 * p), [log_sigma]])
	for off in (0, p):
		z[off + hawkes.N_THETA : off + p] = rng.normal(0, 0.3, d.home.n_alpha)
	return z


def test_gradient_matches_finite_differences() -> None:
	d = pace.pace_data(_synthetic(n_games=15, seed=1), (0.3, 0.02))
	z = _params(d, 0, np.log(0.4))

	def value(v: FloatArray) -> float:
		return pace.pace_nll(v, d)[0]

	_, grad = pace.pace_nll(z, d)
	assert np.allclose(grad, approx_fprime(z, value, 1e-7), rtol=1e-4, atol=1e-6)


def test_tiny_sigma_recovers_independent_sides() -> None:
	data = _synthetic(n_games=15, seed=2)
	d = pace.pace_data(data, (0.3, 0.02))
	z = _params(d, 1, -30.0)
	p = hawkes.N_THETA + d.home.n_alpha
	independent = hawkes.nll(z[:p], d.home)[0] + hawkes.nll(z[p : 2 * p], d.away)[0]
	assert np.isclose(pace.pace_nll(z, d)[0], independent)


def test_marginal_matches_numerical_integration_over_pace() -> None:
	data = _with_timeouts(_synthetic(n_games=3, seed=3))
	betas = (0.3, 0.02)
	gaps = hawkes.ClockGaps()
	d = pace.pace_data(data, betas, gaps=gaps)
	z = _params(d, 4, np.log(0.35))
	p = hawkes.N_THETA + d.home.n_alpha
	sigma = float(np.exp(z[-1]))

	total = 0.0
	for g in data.games["game_id"].to_list():
		ids = pl.Series("game_id", [g])
		dh = hawkes.hawkes_data(data, "home", betas, ids, gaps=gaps)
		da = hawkes.hawkes_data(data, "away", betas, ids, gaps=gaps)

		def log_joint(
			u: float, dh: hawkes.HawkesData = dh, da: hawkes.HawkesData = da
		) -> float:
			shift = np.zeros(hawkes.N_THETA + dh.n_alpha)
			shift[: baseline.N_BINS] = u  # a shift of every time bin shifts log-rate
			return float(
				hawkes.loglik_per_game(z[:p] + shift, dh)
				+ hawkes.loglik_per_game(z[p : 2 * p] + shift, da)
			)

		peak = max(log_joint(u) for u in np.linspace(-1.5, 1.5, 31))

		def integrand(u: float, peak: float = peak, sigma: float = sigma) -> float:
			prior = np.exp(-0.5 * (u / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
			return float(np.exp(log_joint(u) - peak) * prior)

		total += peak + np.log(quad(integrand, -6 * sigma, 6 * sigma, epsabs=1e-12)[0])
	assert np.isclose(-pace.pace_nll(z, d)[0] * d.home.n_games, total, rtol=1e-6)


def test_pace_term_improves_fit_when_games_differ_in_rate() -> None:
	# half the games score at twice the rate: a shared pace term should help
	data = _synthetic(n_games=60, seed=6)
	rng = np.random.default_rng(1)
	fast = rng.random(60) < 0.5
	extra = data.events.filter(pl.col("game_id").is_in(np.flatnonzero(fast).tolist()))
	extra = extra.with_columns(((pl.col("t") + 0.37) % 2399.0 + 0.5).alias("t"))
	doubled = Dataset(
		games=data.games, events=pl.concat([data.events, extra]).sort("game_id", "t")
	)
	d = pace.pace_data(doubled, 0.1)
	z0 = np.concatenate([hawkes.fit_lbfgs(d.home), hawkes.fit_lbfgs(d.away), [-30.0]])
	z = pace.fit_pace(d)
	assert pace.pace_nll(z, d)[0] < pace.pace_nll(z0, d)[0] - 0.05
	assert np.exp(z[-1]) > 0.1
