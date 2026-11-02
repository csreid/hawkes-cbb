"""Multi-type Hawkes process: every play type can excite every scoring rate.

Target intensity (a scoring type ``i``; the model factorises over targets):

    lambda_i(t) = exp( log mu_i(t, m) + sum_j alpha_ij * S_j(t) )
    S_j(t)      = sum_{t_n of type j, t_n < t} exp(-beta (t - t_n))

``j`` runs over the chosen source types (any subset of the 16 play types in
:mod:`hawkes_cbb.plays`) and ``mu_i`` is the baseline of
:mod:`hawkes_cbb.baseline`. There is a single timescale: possession structure
(who has the ball, how it changed hands) enters through the *types* of the
plays, not through extra kernels. Intensity is smooth between plays, so with
pieces cut at every play the integral is exact (see
:func:`hawkes_cbb.hawkes.kernel_integral`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import minimize

from hawkes_cbb.baseline import (
	BIN_SECONDS,
	N_BINS,
	N_REG_BINS,
	FloatArray,
	IntArray,
	Side,
	_log_rate,
	_scaled_lead,
	segments,
	split_games,
)
from hawkes_cbb.diagnostics import intervals_from_pieces
from hawkes_cbb.hawkes import kernel_integral
from hawkes_cbb.plays import N_TYPES, SCORE, PlayData
from hawkes_cbb.preprocess import REGULATION_SECONDS

N_THETA = N_BINS + 2
SCORE_TYPES = (2 * SCORE, 2 * SCORE + 1)  # home, away


@dataclass(frozen=True)
class Shared:
	"""Features shared by all targets, for a fixed ``beta`` and source set."""

	beta: float
	sources: tuple[int, ...]
	n_games: int
	ev_type: IntArray
	ev_game: IntArray
	ev_t: FloatArray
	ev_margin: FloatArray
	ev_s: FloatArray  # (n_plays, n_sources): excitation just before each play
	seg_game: IntArray
	seg_bin: IntArray
	seg_len: FloatArray
	seg_margin: FloatArray
	seg_u: FloatArray  # exp(-beta * length)
	seg_s: FloatArray  # (n_pieces, n_sources): excitation at piece start


@dataclass(frozen=True)
class Target:
	"""One scoring type's data: its own plays plus the shared pieces."""

	type: int
	shared: Shared
	ev_bin: IntArray
	ev_lead: FloatArray
	ev_s: FloatArray
	ev_t: FloatArray
	ev_game: IntArray
	seg_lead: FloatArray

	@property
	def n_alpha(self) -> int:
		return len(self.shared.sources)

	@property
	def n_games(self) -> int:
		return self.shared.n_games

	@property
	def n_events(self) -> int:
		return len(self.ev_bin)


def _excitation_before(
	game: IntArray, t: FloatArray, type_: IntArray, cols: IntArray, beta: float
) -> FloatArray:
	"""``S`` just before every play, recursion over play rank across games.

	``game`` must be sorted and ``cols[type]`` maps a play type to its source
	column (or -1 if that type is not a source).
	"""
	n_src = int(cols.max()) + 1 if len(cols) else 0
	n_games = int(game.max()) + 1
	lengths = np.bincount(game, minlength=n_games)
	starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
	order = np.argsort(-lengths, kind="stable")
	lens, st = lengths[order], starts[order]
	out = np.zeros((len(t), n_src))
	cur = np.zeros((n_games, n_src))
	prev_t = np.zeros(n_games)
	for r in range(int(lens.max())):
		m = int(np.searchsorted(-lens, -r, side="left"))  # games with length > r
		idx = st[:m] + r
		if r > 0:
			cur[:m] *= np.exp(-beta * (t[idx] - prev_t[:m]))[:, None]
		out[idx] = cur[:m]
		col = cols[type_[idx]]
		hit = col >= 0
		cur[np.flatnonzero(hit), col[hit]] += 1.0
		prev_t[:m] = t[idx]
	return out


def shared_data(
	data: PlayData,
	beta: float,
	sources: Sequence[int],
	game_ids: pl.Series | None = None,
) -> Shared:
	games, plays = data.games, data.plays
	if game_ids is not None:
		games = games.filter(pl.col("game_id").is_in(game_ids.implode()))
		plays = plays.filter(pl.col("game_id").is_in(game_ids.implode()))
	plays = plays.sort("game_id", "t")
	rank = np.sort(games["game_id"].to_numpy())
	game = np.searchsorted(rank, plays["game_id"].to_numpy())
	t = plays["t"].to_numpy().astype(np.float64)
	type_ = plays["type"].to_numpy().astype(np.int64)
	cols = np.full(N_TYPES, -1, dtype=np.int64)
	for k, j in enumerate(sources):
		cols[j] = k
	s_ev = _excitation_before(game, t, type_, cols, beta)

	# Pieces cut at every play (the margin only moves at scores, whose points
	# are nonzero); `segments` wants string sides to sign the points.
	pieces = segments(
		games,
		plays.select(
			"game_id",
			"t",
			"margin",
			"points",
			pl.when(pl.col("type") % 2 == 0)
			.then(pl.lit("home"))
			.otherwise(pl.lit("away"))
			.alias("side"),
		),
	)
	prev = pieces["prev"].to_numpy().astype(np.int64)
	has = prev >= 0
	p = np.where(has, prev, 0)
	base = s_ev[p].copy()
	col = cols[type_[p]]
	hit = has & (col >= 0)
	base[np.flatnonzero(hit), col[hit]] += 1.0
	start = pieces["start"].to_numpy()
	decay = np.exp(-beta * (start - t[p]))
	seg_s = np.where(has[:, None], base * decay[:, None], 0.0)
	length = pieces["length"].to_numpy().astype(np.float64)
	return Shared(
		beta=beta,
		sources=tuple(sources),
		n_games=games.height,
		ev_type=type_,
		ev_game=game,
		ev_t=t,
		ev_margin=plays["margin"].to_numpy().astype(np.float64),
		ev_s=s_ev,
		seg_game=np.searchsorted(rank, pieces["game_id"].to_numpy()),
		seg_bin=pieces["bin"].to_numpy().astype(np.int64),
		seg_len=length,
		seg_margin=pieces["margin"].to_numpy().astype(np.float64),
		seg_u=np.exp(-beta * length),
		seg_s=seg_s,
	)


def target(shared: Shared, type_: int) -> Target:
	mine = shared.ev_type == type_
	side: Side = "home" if type_ % 2 == 0 else "away"
	t = shared.ev_t[mine]
	return Target(
		type=type_,
		shared=shared,
		ev_bin=_bins(t),
		ev_lead=_scaled_lead(shared.ev_margin[mine], side),
		ev_s=shared.ev_s[mine],
		ev_t=t,
		ev_game=shared.ev_game[mine],
		seg_lead=_scaled_lead(shared.seg_margin, side),
	)


def _bins(t: FloatArray) -> IntArray:
	"""Time bin of each time (the last bin is all overtime), as in the baseline."""
	reg = np.minimum(t // BIN_SECONDS, N_REG_BINS - 1)
	return np.where(t >= REGULATION_SECONDS, N_REG_BINS, reg).astype(np.int64)


def compensator(x: FloatArray, d: Target) -> tuple[FloatArray, FloatArray, FloatArray]:
	"""Log-intensity at the target's plays; per-piece integral and its c-derivative."""
	theta, alpha = x[:N_THETA], x[N_THETA:]
	sh = d.shared
	with np.errstate(over="ignore", invalid="ignore"):
		eta = _log_rate(theta, "time+margin", d.ev_bin, d.ev_lead) + d.ev_s @ alpha
		a = _log_rate(theta, "time+margin", sh.seg_bin, d.seg_lead)
		f, df = kernel_integral(sh.seg_s @ alpha, sh.seg_u)
		scale = np.exp(a) / sh.beta
	return eta, scale * f, scale * df


def nll(x: FloatArray, d: Target) -> tuple[float, FloatArray]:
	"""Negative log-likelihood per game and its gradient."""
	sh = d.shared
	eta, integral, d_dc = compensator(x, d)
	grad = np.zeros_like(x)
	grad[:N_BINS] = np.bincount(
		sh.seg_bin, weights=integral, minlength=N_BINS
	) - np.bincount(d.ev_bin, minlength=N_BINS)
	grad[N_BINS] = (integral * d.seg_lead).sum() - d.ev_lead.sum()
	grad[N_BINS + 1] = (integral * d.seg_lead**2).sum() - (d.ev_lead**2).sum()
	grad[N_THETA:] = d_dc @ sh.seg_s - d.ev_s.sum(axis=0)
	value = -eta.sum() + integral.sum()
	return float(value) / d.n_games, grad / d.n_games


def start_point(d: Target) -> FloatArray:
	x = np.zeros(N_THETA + d.n_alpha)
	x[:N_BINS] = np.log(d.n_events / d.shared.seg_len.sum())
	return x


def fit(d: Target, x0: FloatArray | None = None) -> FloatArray:
	res = minimize(
		nll,
		start_point(d) if x0 is None else x0,
		args=(d,),
		jac=True,
		method="L-BFGS-B",
		options={"maxiter": 500},
	)
	return np.asarray(res.x, dtype=np.float64)


def rescaled(x: FloatArray, d: Target) -> FloatArray:
	_, integral, _ = compensator(x, d)
	sh = d.shared
	return intervals_from_pieces(
		d.ev_game, d.ev_t, sh.seg_game, sh.seg_len, integral, d.n_games
	)


def evaluate_sources(
	data: PlayData,
	beta: float,
	source_sets: dict[str, Sequence[int]],
	test_frac: float = 0.2,
	seed: int = 0,
) -> tuple[pl.DataFrame, dict[str, FloatArray]]:
	"""Fit each source set on the same split; held-out log-lik per game.

	Returns a table and, per source set, the held-out rescaled intervals (both
	scoring types together) for :func:`hawkes_cbb.diagnostics.summarize`.
	"""
	train_ids, test_ids = split_games(data.games["game_id"], test_frac, seed)
	rows, taus = [], {}
	for name, sources in source_sets.items():
		train = shared_data(data, beta, sources, train_ids)
		test = shared_data(data, beta, sources, test_ids)
		ll, tau = 0.0, []
		for ty in SCORE_TYPES:
			dtr, dte = target(train, ty), target(test, ty)
			x = fit(dtr)
			ll -= nll(x, dte)[0]
			tau.append(rescaled(x, dte))
		rows.append(
			{"sources": name, "n_sources": len(sources), "beta": beta, "test_ll": ll}
		)
		taus[name] = np.concatenate(tau)
	return pl.DataFrame(rows), taus
