"""Multi-type Hawkes process: every play type can excite every scoring rate.

Target intensity (a scoring type ``i``; the model factorises over targets):

    lambda_i(t) = exp( log mu_i(t, m) + sum_j alpha_ij * S_j(t) )
    S_j(t)      = sum_{t_n of type j, t_n < t} exp(-beta (t - t_n))

``j`` runs over the chosen source types (any subset of the play types in
:mod:`hawkes_cbb.plays`) and ``mu_i`` is the baseline of
:mod:`hawkes_cbb.baseline`. This fast timescale carries possession structure
(who has the ball, how it changed hands) through the *types* of the plays.
Intensity is smooth between plays, so with pieces cut at every play its
integral is exact (see :func:`hawkes_cbb.hawkes.kernel_integral`).

Optional slow timescales add momentum terms on top of that structure:

    + sum_k sum_{j in slow sources} gamma_ijk * R_jk(t)
    R_jk(t) = sum_{t_n of type j, t_n < t} exp(-beta_k (tau(t) - tau(t_n)))

usually with the slow sources the score types (each shot kind by side), so
``gamma`` for a side's own scores is the momentum quantity, measured *after*
the fast kernel has absorbed possession effects. As in
:mod:`hawkes_cbb.hawkes`, slow terms decay on the decay clock ``tau`` (which
jumps at timeouts and between periods when ``gaps`` is given) and are frozen at
each piece's midpoint, with pieces cut at breaks and to at most ``max_piece``
seconds. The fast term stays on the
game clock and exact. The model stays convex in ``(theta, alpha, gamma)``.

Parameters are laid out ``[theta, alpha (fast, per source), gamma (slow,
k * n_slow_sources + c)]``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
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
from hawkes_cbb.hawkes import (
	MAX_PIECE_SECONDS,
	BreakIndex,
	ClockGaps,
	build_breaks,
	kernel_integral,
	split_pieces,
)
from hawkes_cbb.plays import N_TYPES, SCORE_TYPES, PlayData, type_name
from hawkes_cbb.preprocess import REGULATION_SECONDS

N_THETA = N_BINS + 2


@dataclass(frozen=True)
class Shared:
	"""Features shared by all targets, for fixed timescales and source sets."""

	beta: float
	sources: tuple[int, ...]
	slow_betas: tuple[float, ...]
	slow_sources: tuple[int, ...]
	n_games: int
	game_ids: IntArray  # game_id of each game index (sorted)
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
	ev_r: FloatArray  # (n_plays, K * n_slow): slow excitation just before plays
	seg_r: FloatArray  # (n_pieces, K * n_slow): slow excitation at piece midpoint


@dataclass(frozen=True)
class Target:
	"""One scoring type's data: its own plays plus the shared pieces."""

	type: int
	shared: Shared
	ev_bin: IntArray
	ev_lead: FloatArray
	ev_s: FloatArray
	ev_r: FloatArray
	ev_t: FloatArray
	ev_game: IntArray
	seg_lead: FloatArray

	@property
	def n_fast(self) -> int:
		return len(self.shared.sources)

	@property
	def n_alpha(self) -> int:
		"""All excitation parameters, fast then slow."""
		return self.n_fast + int(self.shared.ev_r.shape[1])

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


def _source_cols(sources: Sequence[int]) -> IntArray:
	cols = np.full(N_TYPES, -1, dtype=np.int64)
	for k, j in enumerate(sources):
		cols[j] = k
	return cols


def _at_pieces(  # noqa: PLR0913, PLR0917
	s_ev: FloatArray,
	cols: IntArray,
	type_: IntArray,
	t_ev: FloatArray,
	prev: IntArray,
	start: FloatArray,
	beta: float,
) -> FloatArray:
	"""Excitation at each piece start from the play that began it (on one clock)."""
	has = prev >= 0
	p = np.where(has, prev, 0)
	base = s_ev[p].copy()
	col = cols[type_[p]]
	hit = has & (col >= 0)
	base[np.flatnonzero(hit), col[hit]] += 1.0
	decay = np.exp(-beta * (start - t_ev[p]))
	return np.asarray(np.where(has[:, None], base * decay[:, None], 0.0))


def shared_data(  # noqa: PLR0913
	data: PlayData,
	beta: float,
	sources: Sequence[int],
	game_ids: pl.Series | None = None,
	*,
	slow_betas: Sequence[float] = (),
	slow_sources: Sequence[int] = SCORE_TYPES,
	gaps: ClockGaps | None = None,
	max_piece: float = MAX_PIECE_SECONDS,
) -> Shared:
	"""Features for every target.

	``beta`` is the fast, exact timescale over ``sources``; ``slow_betas`` are
	extra timescales over ``slow_sources``. ``gaps`` puts the slow terms on the
	decay clock (``gaps.apply_to_fast`` is not supported here); with no slow
	timescales the pieces are exactly the single-timescale ones.
	"""
	if gaps is not None and gaps.apply_to_fast:
		msg = "multitype keeps the fast timescale on the game clock"
		raise ValueError(msg)
	games, plays, stops = data.games, data.plays, data.timeouts
	if game_ids is not None:
		keep = pl.col("game_id").is_in(game_ids.implode())
		games, plays, stops = games.filter(keep), plays.filter(keep), stops.filter(keep)
	plays = plays.sort("game_id", "t")
	rank = np.sort(games["game_id"].to_numpy())
	game = np.searchsorted(rank, plays["game_id"].to_numpy())
	t = plays["t"].to_numpy().astype(np.float64)
	type_ = plays["type"].to_numpy().astype(np.int64)
	cols = _source_cols(sources)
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
	slow_t = tuple(float(b) for b in slow_betas)
	index: BreakIndex | None = None
	if slow_t:
		if gaps is not None:
			index = BreakIndex.build(games, build_breaks(games, stops, gaps))
			pieces = index.cut(pieces)
		pieces = split_pieces(pieces, max_piece)
	prev = pieces["prev"].to_numpy().astype(np.int64)
	start = pieces["start"].to_numpy().astype(np.float64)
	length = pieces["length"].to_numpy().astype(np.float64)
	seg_s = _at_pieces(s_ev, cols, type_, t, prev, start, beta)

	# Slow timescales, on the decay clock.
	tau_ev, tau_start = t, start
	if index is not None:
		gid = plays["game_id"].to_numpy().astype(np.int64)
		tau_ev = t + index.gap_through(gid, t)
		pg = pieces["game_id"].to_numpy().astype(np.int64)
		tau_start = start + index.gap_through(pg, start)
	slow_cols = _source_cols(slow_sources)
	ev_r, seg_r = [np.zeros((len(t), 0))], [np.zeros((len(start), 0))]
	for b in slow_t:
		r_ev = _excitation_before(game, tau_ev, type_, slow_cols, b)
		r_seg = _at_pieces(r_ev, slow_cols, type_, tau_ev, prev, tau_start, b)
		ev_r.append(r_ev)
		seg_r.append(r_seg * np.exp(-b * length / 2)[:, None])
	return Shared(
		beta=beta,
		sources=tuple(sources),
		slow_betas=slow_t,
		slow_sources=tuple(slow_sources),
		n_games=games.height,
		game_ids=rank.astype(np.int64),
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
		ev_r=np.concatenate(ev_r, axis=1),
		seg_r=np.concatenate(seg_r, axis=1),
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
		ev_r=shared.ev_r[mine],
		ev_t=t,
		ev_game=shared.ev_game[mine],
		seg_lead=_scaled_lead(shared.seg_margin, side),
	)


def _bins(t: FloatArray) -> IntArray:
	"""Time bin of each time (the last bin is all overtime), as in the baseline."""
	reg = np.minimum(t // BIN_SECONDS, N_REG_BINS - 1)
	return np.where(t >= REGULATION_SECONDS, N_REG_BINS, reg).astype(np.int64)


Offset = tuple[FloatArray, FloatArray]  # extra log-rate at (target plays, pieces)


def compensator(
	x: FloatArray, d: Target, offset: Offset | None = None
) -> tuple[FloatArray, FloatArray, FloatArray]:
	"""Log-intensity at the target's plays; per-piece integral and its c-derivative.

	``offset`` adds a fixed log-rate (e.g. team ratings) at plays and pieces.
	"""
	n_f = N_THETA + d.n_fast
	theta, alpha, gamma = x[:N_THETA], x[N_THETA:n_f], x[n_f:]
	sh = d.shared
	with np.errstate(over="ignore", invalid="ignore"):
		eta = _log_rate(theta, "time+margin", d.ev_bin, d.ev_lead) + d.ev_s @ alpha
		eta = eta + d.ev_r @ gamma
		a = _log_rate(theta, "time+margin", sh.seg_bin, d.seg_lead)
		a = a + sh.seg_r @ gamma  # slow terms, frozen per piece
		if offset is not None:
			eta, a = eta + offset[0], a + offset[1]
		f, df = kernel_integral(sh.seg_s @ alpha, sh.seg_u)
		scale = np.exp(a) / sh.beta
	return eta, scale * f, scale * df


def nll(x: FloatArray, d: Target) -> tuple[float, FloatArray]:
	"""Negative log-likelihood per game and its gradient."""
	value, grad, _ = nll_parts(x, d)
	return value, grad


def nll_parts(
	x: FloatArray, d: Target, offset: Offset | None = None
) -> tuple[float, FloatArray, FloatArray]:
	"""Per-game NLL, its gradient in ``x``, and the per-piece integrals (not
	scaled per game), which give the gradient in any offset parameters."""
	sh = d.shared
	eta, integral, d_dc = compensator(x, d, offset)
	grad = np.zeros_like(x)
	grad[:N_BINS] = np.bincount(
		sh.seg_bin, weights=integral, minlength=N_BINS
	) - np.bincount(d.ev_bin, minlength=N_BINS)
	grad[N_BINS] = (integral * d.seg_lead).sum() - d.ev_lead.sum()
	grad[N_BINS + 1] = (integral * d.seg_lead**2).sum() - (d.ev_lead**2).sum()
	n_f = N_THETA + d.n_fast
	grad[N_THETA:n_f] = d_dc @ sh.seg_s - d.ev_s.sum(axis=0)
	grad[n_f:] = integral @ sh.seg_r - d.ev_r.sum(axis=0)
	value = -eta.sum() + integral.sum()
	return float(value) / d.n_games, grad / d.n_games, integral


def start_point(d: Target) -> FloatArray:
	x = np.zeros(N_THETA + d.n_alpha)
	x[:N_BINS] = np.log(d.n_events / d.shared.seg_len.sum())
	return x


def hessian_diag(
	x: FloatArray, d: Target, offset: Offset | None = None
) -> tuple[FloatArray, FloatArray]:
	"""Approximate diagonal of the per-game NLL Hessian in ``x`` (the fast
	features taken at each piece's start), and the per-piece integrals."""
	sh = d.shared
	_, integral, _ = compensator(x, d, offset)
	h = np.concatenate(
		[
			np.bincount(sh.seg_bin, weights=integral, minlength=N_BINS),
			[integral @ d.seg_lead**2, integral @ d.seg_lead**4],
			integral @ sh.seg_s**2,
			integral @ sh.seg_r**2,
		]
	)
	return h / d.n_games, integral


def preconditioned(
	f: Callable[[FloatArray], tuple[float, FloatArray]],
	x0: FloatArray,
	h: FloatArray,
	maxiter: int,
) -> FloatArray:
	"""L-BFGS on ``f`` in coordinates scaled by ``sqrt(h)`` (a Hessian
	diagonal). The slow features are far larger than the fast ones, and
	without the scaling L-BFGS can take thousands of iterations."""
	scale = np.sqrt(np.maximum(h, 1e-8))

	def scaled(w: FloatArray) -> tuple[float, FloatArray]:
		value, grad = f(w / scale)
		return value, grad / scale

	res = minimize(
		scaled,
		x0 * scale,
		jac=True,
		method="L-BFGS-B",
		options={"maxiter": maxiter},
	)
	return np.asarray(res.x / scale, dtype=np.float64)


def fit(d: Target, x0: FloatArray | None = None) -> FloatArray:
	x0 = start_point(d) if x0 is None else x0
	h, _ = hessian_diag(x0, d)
	return preconditioned(lambda x: nll(x, d), x0, h, maxiter=500)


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

	Returns a table and, per source set, the held-out rescaled intervals (all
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


def evaluate_slow(  # noqa: PLR0913
	data: PlayData,
	beta: float,
	slow_sets: Sequence[Sequence[float]],
	*,
	sources: Sequence[int] = tuple(range(N_TYPES)),
	slow_sources: Sequence[int] = SCORE_TYPES,
	gaps: ClockGaps | None = None,
	test_frac: float = 0.2,
	seed: int = 0,
) -> pl.DataFrame:
	"""Fit the fast model plus each set of slow timescales on one split.

	One row per (slow set, slow timescale, target, slow source) with the slow
	coefficient ``gamma``; ``test_ll`` (all score targets, per game) repeats across
	a set's rows. An empty slow set gives the fast-only reference (one row,
	null ``slow_beta``).
	"""
	train_ids, test_ids = split_games(data.games["game_id"], test_frac, seed)
	rows: list[dict[str, float | str | None]] = []
	for slow in slow_sets:
		tr, te = (
			shared_data(
				data,
				beta,
				sources,
				ids,
				slow_betas=slow,
				slow_sources=slow_sources,
				gaps=gaps,
			)
			for ids in (train_ids, test_ids)
		)
		ll, xs = 0.0, {}
		for ty in SCORE_TYPES:
			xs[ty] = fit(target(tr, ty))
			ll -= nll(xs[ty], target(te, ty))[0]
		name = "+".join(str(b) for b in slow) or "none"
		if not slow:
			rows.append({"slow": name, "slow_beta": None, "test_ll": ll})
		off = N_THETA + len(sources)
		for k, b in enumerate(slow):
			for ty in SCORE_TYPES:
				for c, src in enumerate(slow_sources):
					rows.append(
						{
							"slow": name,
							"slow_beta": b,
							"test_ll": ll,
							"target": type_name(ty),
							"source": type_name(src),
							"gamma": float(xs[ty][off + k * len(slow_sources) + c]),
						}
					)
	return pl.DataFrame(rows)
