"""Hawkes model with a shared per-game pace term.

Each game gets a latent log-rate shift ``u_g ~ N(0, sigma^2)`` applied to *both*
sides' intensities. It absorbs game-level heterogeneity (fast or slow games,
shared team strength) that would otherwise load onto the Hawkes excitation
terms. For a game, with ``A`` the summed log-intensity at its scores, ``N`` its
score count and ``I`` its total integrated intensity (both sides, at ``u = 0``),

    log p(game | u) = A + N u - exp(u) I,

so the marginal likelihood needs only per-game sums and a one-dimensional
integral, done by Gauss-Hermite quadrature. Held-out games are scored by this
marginal, so the pace of a test game is never peeked at; the marginal equals
the product of one-step predictive densities that update their belief about
``u`` as the game unfolds. Both sides share ``u``, so the two sides are fit
jointly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import logsumexp

from hawkes_cbb.baseline import FloatArray, split_games
from hawkes_cbb.hawkes import (
	N_THETA,
	ClockGaps,
	HawkesData,
	alpha_tensor,
	compensator_terms,
	fit_lbfgs,
	gradient_sum,
	hawkes_data,
)
from hawkes_cbb.preprocess import Dataset

N_NODES = 48
_NODES, _WEIGHTS = np.polynomial.hermite.hermgauss(N_NODES)
_XI = np.sqrt(2.0) * _NODES  # standard-normal quadrature nodes
_LOG_OMEGA = np.log(_WEIGHTS / np.sqrt(np.pi))
INIT_LOG_SIGMA = np.log(0.2)


@dataclass(frozen=True)
class PaceData:
	home: HawkesData
	away: HawkesData

	@property
	def n_params(self) -> int:
		return 2 * (N_THETA + self.home.n_alpha) + 1


def pace_data(
	data: Dataset,
	betas: float | Sequence[float],
	game_ids: pl.Series | None = None,
	*,
	gaps: ClockGaps | None = None,
) -> PaceData:
	return PaceData(
		home=hawkes_data(data, "home", betas, game_ids, gaps=gaps),
		away=hawkes_data(data, "away", betas, game_ids, gaps=gaps),
	)


def _bincount(index: np.ndarray, weights: FloatArray | None, n: int) -> FloatArray:
	return np.bincount(index, weights=weights, minlength=n).astype(np.float64)


def pace_nll(z: FloatArray, d: PaceData) -> tuple[float, FloatArray]:
	"""Negative marginal log-likelihood per game and its gradient.

	``z = [x_home, x_away, log sigma]``.
	"""
	p = N_THETA + d.home.n_alpha
	x_h, x_a, sigma = z[:p], z[p : 2 * p], float(np.exp(z[2 * p]))
	n_games = d.home.n_games
	eta_h, int_h, dc_h = compensator_terms(x_h, d.home)
	eta_a, int_a, dc_a = compensator_terms(x_a, d.away)

	a = _bincount(d.home.ev_game, eta_h, n_games) + _bincount(
		d.away.ev_game, eta_a, n_games
	)
	n = _bincount(d.home.ev_game, None, n_games) + _bincount(
		d.away.ev_game, None, n_games
	)
	i = _bincount(d.home.seg_game, int_h, n_games) + _bincount(
		d.away.seg_game, int_a, n_games
	)

	u = sigma * _XI
	e_u = np.exp(u)
	expo = n[:, None] * u[None, :] - i[:, None] * e_u[None, :] + _LOG_OMEGA[None, :]
	lse = logsumexp(expo, axis=1)
	post = np.exp(expo - lse[:, None])  # posterior weight of each node, per game
	m = post @ e_u  # posterior mean of exp(u), per game

	value = -(a + lse).sum() / n_games
	grad_h = gradient_sum(d.home, int_h, dc_h, m[d.home.seg_game])
	grad_a = gradient_sum(d.away, int_a, dc_a, m[d.away.seg_game])
	d_sigma = (post * (n[:, None] - i[:, None] * e_u[None, :]) * _XI[None, :]).sum()
	grad = np.concatenate([grad_h, grad_a, [-d_sigma * sigma]]) / n_games
	return float(value), grad


def fit_pace(d: PaceData, z0: FloatArray | None = None) -> FloatArray:
	"""Maximum marginal likelihood, warm-started from independent side fits."""
	if z0 is None:
		z0 = np.concatenate([fit_lbfgs(d.home), fit_lbfgs(d.away), [INIT_LOG_SIGMA]])
	res = minimize(
		pace_nll,
		z0,
		args=(d,),
		jac=True,
		method="L-BFGS-B",
		options={"maxiter": 500},
	)
	return np.asarray(res.x, dtype=np.float64)


def evaluate_pace(
	data: Dataset,
	betas: Sequence[float],
	test_frac: float = 0.2,
	seed: int = 0,
	gaps: ClockGaps | None = None,
) -> pl.DataFrame:
	"""Fit with and without pace on the same split; one row per timescale.

	Likelihood columns are per game (summed over sides); ``pace_test_ll`` is
	the marginal over each held-out game's unknown pace.
	"""
	train_ids, test_ids = split_games(data.games["game_id"], test_frac, seed)
	train = pace_data(data, betas, train_ids, gaps=gaps)
	test = pace_data(data, betas, test_ids, gaps=gaps)
	z = fit_pace(train)
	p = N_THETA + train.home.n_alpha
	alpha = alpha_tensor(z[:p], z[p : 2 * p])
	base = np.concatenate([fit_lbfgs(train.home), fit_lbfgs(train.away)])
	base_alpha = alpha_tensor(base[:p], base[p:])
	zero = np.concatenate([base, [-30.0]])  # sigma ~ 0: no pace
	rows = []
	for k, beta in enumerate(betas):
		rows.append(
			{
				"beta": beta,
				"sigma": float(np.exp(z[-1])),
				"nopace_test_ll": -pace_nll(zero, test)[0],
				"pace_test_ll": -pace_nll(z, test)[0],
				"nopace_hh": base_alpha[k, 0, 0],
				"nopace_ha": base_alpha[k, 0, 1],
				"nopace_ah": base_alpha[k, 1, 0],
				"nopace_aa": base_alpha[k, 1, 1],
				"pace_hh": alpha[k, 0, 0],
				"pace_ha": alpha[k, 0, 1],
				"pace_ah": alpha[k, 1, 0],
				"pace_aa": alpha[k, 1, 1],
			}
		)
	return pl.DataFrame(rows)
