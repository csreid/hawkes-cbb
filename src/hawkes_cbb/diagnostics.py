"""Goodness of fit by the time-rescaling theorem.

If the fitted intensity ``lambda_i`` is right, then for each side the
integrated intensity between consecutive scores,

    tau_k = Lambda_i(t_k) - Lambda_i(t_{k-1}),

is an i.i.d. Exp(1) sample (the first interval of a game starts at tip-off).
Departures show what the model misses: too many small ``tau`` means clustering
it doesn't capture, too many large ones means dead time it doesn't capture.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import kstest

from hawkes_cbb.baseline import FloatArray, IntArray
from hawkes_cbb.hawkes import HawkesData, compensator_terms

KEY_SCALE = 1.0e5
QUANTILES = (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)


def rescaled_intervals(x: FloatArray, d: HawkesData) -> FloatArray:
	"""Compensator increments between a side's consecutive scores, per game."""
	_, integral, _ = compensator_terms(x, d)
	return intervals_from_pieces(
		d.ev_game, d.ev_t, d.seg_game, d.seg_len, integral, d.n_games
	)


def intervals_from_pieces(  # noqa: PLR0913, PLR0917
	ev_game: IntArray,
	ev_t: FloatArray,
	seg_game: IntArray,
	seg_len: FloatArray,
	integral: FloatArray,
	n_games: int,
) -> FloatArray:
	"""``tau_k`` for events given per-piece integrals.

	Pieces tile each game from tip-off, in order, and every event is a piece
	boundary, so cumulative lengths are piece end times and cumulative integrals
	are Lambda at those times.
	"""
	first = np.searchsorted(seg_game, np.arange(n_games))
	cum_len, cum_int = np.cumsum(seg_len), np.cumsum(integral)
	len_before = np.concatenate([[0.0], cum_len])[first]
	int_before = np.concatenate([[0.0], cum_int])[first]
	ends = seg_game * KEY_SCALE + (cum_len - len_before[seg_game])
	big_lambda = cum_int - int_before[seg_game]

	at = np.searchsorted(ends, ev_game * KEY_SCALE + ev_t - 1e-6, side="left")
	lam = big_lambda[at]
	previous = np.concatenate([[0.0], lam[:-1]])
	new_game = np.concatenate([[True], ev_game[1:] != ev_game[:-1]])
	return np.asarray(lam - np.where(new_game, 0.0, previous))


def summarize(tau: FloatArray) -> dict[str, float]:
	"""Distance from Exp(1): KS statistic, mean, and quantile ratios.

	Each ``q_*`` is the observed quantile divided by the Exp(1) quantile, so 1
	means a perfect match, below 1 too many short intervals.
	"""
	out = {
		"n": float(len(tau)),
		"mean": float(tau.mean()),
		"ks": float(kstest(tau, "expon").statistic),
	}
	for q in QUANTILES:
		out[f"q{int(q * 100):02d}"] = float(np.quantile(tau, q) / -np.log1p(-q))
	return out


def residual_table(
	taus: dict[str, FloatArray],
) -> pl.DataFrame:
	"""One row per model, from a mapping of model name to rescaled intervals."""
	return pl.DataFrame([{"model": name, **summarize(t)} for name, t in taus.items()])
