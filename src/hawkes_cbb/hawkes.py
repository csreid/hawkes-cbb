"""Two-dimensional (home/away) log-link Hawkes process, multiple timescales.

    lambda_i(t) = exp( log mu_i(t, m) + sum_k sum_j alpha_ijk * S_jk(t) )
    S_jk(t)     = sum_{t_n^(j) < t} exp(-beta_k (t - t_n))

``mu_i`` is the baseline from :mod:`hawkes_cbb.baseline` (time bins plus a
quadratic in the side's own lead). The log link keeps ``lambda`` positive
whatever the sign of ``alpha``, so inhibition is representable, and it makes
the negative log-likelihood *convex* in ``(theta, alpha)``. ``alpha_ijk`` is the
log-boost to side ``i``'s rate right after a score by ``j``, decaying at rate
``beta_k``: the rate is multiplied by ``exp(alpha_ijk)``.

The first timescale (``betas[0]``, intended fast) is integrated exactly. On a
piece of length ``L`` the intensity is ``exp(a + g + c e^{-beta s})`` with
``c = alpha_fast . S_fast(start)``, whose integral is
``(e^{a+g} / beta) * (Ei(c) - Ei(c e^{-beta L}))``. Slower timescales enter
through ``g``, frozen at the piece midpoint; segments are cut into pieces of at
most ``max_piece`` seconds so that is accurate. At events every timescale is
exact. The likelihood factorises over the two sides.

Slow excitation decays over *decay-clock* time, not game-clock time: at each break
(timeout, halftime, the gap before an overtime) the decay clock jumps forward
by a flat gap (:class:`ClockGaps`), so ``S`` is multiplied by ``exp(-beta *
gap)`` instantly. The baseline and exposure stay on the game clock, which
really does stop. Segments are cut at breaks so the intensity is smooth within
every piece.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expi

from hawkes_cbb.baseline import (
	N_BINS,
	FloatArray,
	IntArray,
	Side,
	_bin,
	_log_rate,
	_scaled_lead,
	segments,
	split_games,
)
from hawkes_cbb.preprocess import (
	HALF_SECONDS,
	OVERTIME_SECONDS,
	REGULATION_SECONDS,
	Dataset,
)

N_THETA = N_BINS + 2  # baseline params: time bins, lead, lead^2
SIDES: tuple[Side, ...] = ("home", "away")
SERIES_MAX_C = 3.0
SERIES_TERMS = 28  # |c|^K / (K K!) < 1e-17 at |c| = 3
# Coefficients of Ein*(z) = sum_k z^k / (k k!), highest power first.
_SERIES_COEF = tuple(1.0 / (k * math.factorial(k)) for k in range(SERIES_TERMS, 0, -1))
MAX_PIECE_SECONDS = 15.0


@dataclass(frozen=True)
class ClockGaps:
	"""Real-time seconds that excitation decays across at each kind of break.

	Defaults are rough NCAA figures: a 15-minute halftime, about two minutes
	before overtime, 30 s and 60 s team timeouts and ~2 minute TV timeouts.

	By default only the slower timescales (index 1 onward, intended as
	momentum) decay across breaks. The first, fast timescale models dead time
	after a score, which depends on possession length in game-clock seconds, so
	it stays on the game clock; ``apply_to_fast`` puts it on the decay clock too.
	"""

	half: float = 900.0
	overtime: float = 120.0
	tv: float = 120.0
	short: float = 30.0
	regular: float = 60.0
	apply_to_fast: bool = False

	def timeout_gaps(self) -> dict[str, float]:
		return {
			"OfficialTVTimeOut": self.tv,
			"ShortTimeOut": self.short,
			"RegularTimeOut": self.regular,
		}


NO_GAPS = ClockGaps(half=0.0, overtime=0.0, tv=0.0, short=0.0, regular=0.0)
KEY_SCALE = 1.0e5  # game rank * KEY_SCALE + t orders (game, time) as one float


def build_breaks(
	games: pl.DataFrame, timeouts: pl.DataFrame, gaps: ClockGaps
) -> pl.DataFrame:
	"""Breaks as ``game_id, t, gap``, sorted by game and time."""
	half = games.select(
		"game_id",
		pl.lit(float(HALF_SECONDS)).alias("t"),
		pl.lit(gaps.half).alias("gap"),
	)
	overtimes = (
		games.select(
			"game_id",
			pl.int_ranges(3, pl.col("n_periods") + 1).alias("period"),
		)
		.explode("period")
		.drop_nulls("period")
		.select(
			"game_id",
			(REGULATION_SECONDS + (pl.col("period") - 3) * OVERTIME_SECONDS)
			.cast(pl.Float64)
			.alias("t"),
			pl.lit(gaps.overtime).alias("gap"),
		)
	)
	stops = timeouts.select(
		"game_id",
		"t",
		pl.col("kind")
		.replace_strict(gaps.timeout_gaps(), return_dtype=pl.Float64)
		.alias("gap"),
	)
	return pl.concat([half, overtimes, stops]).sort("game_id", "t")


@dataclass(frozen=True)
class BreakIndex:
	"""Fast lookup of cumulative decay-clock gap and breaks inside intervals."""

	game_ids: IntArray  # sorted ids of all games
	keys: FloatArray  # sorted (game rank, break time) keys
	times: FloatArray
	cum: FloatArray  # cum[i] = total gap of the first i breaks

	@classmethod
	def build(cls, games: pl.DataFrame, breaks: pl.DataFrame) -> BreakIndex:
		ids = np.sort(games["game_id"].to_numpy().astype(np.int64))
		b = breaks.sort("game_id", "t")
		bg = b["game_id"].to_numpy().astype(np.int64)
		times = b["t"].to_numpy().astype(np.float64)
		keys = np.searchsorted(ids, bg) * KEY_SCALE + times
		cum = np.concatenate([[0.0], np.cumsum(b["gap"].to_numpy())])
		return cls(ids, keys, times, cum)

	def key(self, game_id: IntArray, t: FloatArray) -> FloatArray:
		return np.asarray(np.searchsorted(self.game_ids, game_id) * KEY_SCALE + t)

	def gap_through(self, game_id: IntArray, t: FloatArray) -> FloatArray:
		"""Total gap of breaks at or before ``t`` in each row's game."""
		hi = np.searchsorted(self.keys, self.key(game_id, t), side="right")
		first = np.searchsorted(self.keys, self.key(game_id, np.zeros_like(t)), "left")
		return np.asarray(self.cum[hi] - self.cum[first])

	def cut(self, seg: pl.DataFrame) -> pl.DataFrame:
		"""Split segments at the breaks strictly inside them."""
		game = seg["game_id"].to_numpy().astype(np.int64)
		start = seg["start"].to_numpy().astype(np.float64)
		end = start + seg["length"].to_numpy()
		lo = np.searchsorted(self.keys, self.key(game, start), side="right")
		hi = np.searchsorted(self.keys, self.key(game, end), side="left")
		n_in = np.maximum(hi - lo, 0)
		reps = n_in + 1
		src = np.repeat(np.arange(len(seg)), reps)
		j = np.arange(len(src)) - np.repeat(np.cumsum(reps) - reps, reps)
		last = len(self.times) - 1
		new_start = np.where(
			j == 0, start[src], self.times[np.minimum(lo[src] + j - 1, last).clip(0)]
		)
		new_end = np.where(
			j == n_in[src], end[src], self.times[np.minimum(lo[src] + j, last)]
		)
		return seg[src].with_columns(
			pl.Series("start", new_start), pl.Series("length", new_end - new_start)
		)


@dataclass(frozen=True)
class HawkesData:
	"""Everything the likelihood of one side needs, for a fixed ``beta``."""

	betas: tuple[float, ...]
	ev_bin: IntArray
	ev_lead: FloatArray
	# Excitation columns are ordered (timescale, source side): k * 2 + j.
	ev_s: FloatArray  # (n_events_of_side, 2K): just before each event
	seg_bin: IntArray
	seg_lead: FloatArray
	seg_len: FloatArray
	seg_s: FloatArray  # (n_pieces, 2K): at piece start; slow columns at midpoint
	n_games: int
	ev_t: FloatArray  # event times, by game then time
	ev_game: IntArray  # game index (rank of game_id among the games) per event
	seg_game: IntArray  # ... and per piece

	@property
	def beta(self) -> float:
		"""The fast, exactly integrated timescale."""
		return self.betas[0]

	@property
	def n_alpha(self) -> int:
		return 2 * len(self.betas)

	@property
	def n_events(self) -> int:
		return len(self.ev_bin)


def excitation_at_events(
	events: pl.DataFrame, beta: float, tau: FloatArray | None = None
) -> FloatArray:
	"""``S_j(t_k)`` just before every event; rows follow ``events``.

	``events`` must be sorted by ``(game_id, t)``. The recursion
	``S(t_n) = exp(-beta dtau) (S(t_{n-1}) + onehot(side_{n-1}))`` runs over event
	rank, vectorised across games. ``tau`` is each event's decay-clock time
	(default: game-clock ``t``, i.e. no breaks).
	"""
	ev = events.with_columns(
		pl.int_range(pl.len()).over("game_id").alias("rank"),
		(pl.col("side") == "away").cast(pl.Int64).alias("s"),
	)
	game_idx = ev["game_id"].rank("dense").to_numpy().astype(np.int64) - 1
	rank = ev["rank"].to_numpy().astype(np.int64)
	n_games, width = int(game_idx.max()) + 1, int(rank.max()) + 1
	tt = np.zeros((n_games, width))
	ss = np.zeros((n_games, width), dtype=np.int64)
	tt[game_idx, rank] = ev["t"].to_numpy() if tau is None else tau
	ss[game_idx, rank] = ev["s"].to_numpy()

	out = np.zeros((n_games, width, 2))
	rows = np.arange(n_games)
	for k in range(1, width):
		decay = np.exp(-beta * np.maximum(tt[:, k] - tt[:, k - 1], 0.0))
		prev = out[:, k - 1, :].copy()
		prev[rows, ss[:, k - 1]] += 1.0
		out[:, k, :] = decay[:, None] * prev
	return np.asarray(out[game_idx, rank, :])


def excitation_at_segments(
	events: pl.DataFrame,
	s_ev: FloatArray,
	seg: pl.DataFrame,
	beta: float,
	tau: tuple[FloatArray, FloatArray] | None = None,
) -> FloatArray:
	"""``S_j`` at the start of each segment (zero before a game's first score).

	``tau = (event decay times, segment-start decay times)``; default is the
	game clock for both.
	"""
	t = events["t"].to_numpy() if tau is None else tau[0]
	away = (events["side"] == "away").to_numpy()
	prev = seg["prev"].to_numpy().astype(np.int64)
	has = prev >= 0
	p = np.where(has, prev, 0)
	base = s_ev[p].copy()
	base[np.arange(len(p)), away[p].astype(np.int64)] += 1.0
	start = seg["start"].to_numpy() if tau is None else tau[1]
	decay = np.exp(-beta * (start - t[p]))
	return np.asarray(np.where(has[:, None], base * decay[:, None], 0.0))


def split_pieces(seg: pl.DataFrame, max_len: float) -> pl.DataFrame:
	"""Cut each segment into equal pieces no longer than ``max_len`` seconds."""
	n = (pl.col("length") / max_len).ceil().cast(pl.Int64).clip(lower_bound=1)
	return (
		seg.with_columns(n.alias("n_sub"))
		.with_columns(pl.int_ranges(pl.col("n_sub")).alias("k"))
		.explode("k")
		.with_columns(
			(pl.col("length") / pl.col("n_sub")).alias("piece"),
		)
		.with_columns(
			(pl.col("start") + pl.col("k") * pl.col("piece")).alias("start"),
			pl.col("piece").alias("length"),
		)
		.drop("n_sub", "k", "piece")
	)


def hawkes_data(  # noqa: PLR0913
	data: Dataset,
	side: Side,
	betas: float | Sequence[float],
	game_ids: pl.Series | None = None,
	*,
	max_piece: float = MAX_PIECE_SECONDS,
	gaps: ClockGaps | None = None,
) -> HawkesData:
	"""Features for ``side``; ``betas[0]`` is the fast, exactly integrated rate.

	``gaps`` sets how long excitation decays across timeouts and between
	periods; the default (``None``) is a continuous game clock with no breaks.
	"""
	beta_t = (betas,) if isinstance(betas, float | int) else tuple(betas)
	games, events = data.games, data.events
	if game_ids is not None:
		games = games.filter(pl.col("game_id").is_in(game_ids.implode()))
		events = events.filter(pl.col("game_id").is_in(game_ids.implode()))
	events = events.sort("game_id", "t")
	seg = segments(games, events)
	index: BreakIndex | None = None
	if gaps is not None:
		stops = data.timeouts
		if game_ids is not None:
			stops = stops.filter(pl.col("game_id").is_in(game_ids.implode()))
		index = BreakIndex.build(games, build_breaks(games, stops, gaps))
		seg = index.cut(seg)
	seg = split_pieces(seg, max_piece)

	tau_ev: FloatArray | None = None
	tau_seg: tuple[FloatArray, FloatArray] | None = None
	if index is not None:
		t_ev = events["t"].to_numpy()
		g_ev = events["game_id"].to_numpy().astype(np.int64)
		tau_ev = t_ev + index.gap_through(g_ev, t_ev)
		start = seg["start"].to_numpy()
		g_seg = seg["game_id"].to_numpy().astype(np.int64)
		tau_seg = (tau_ev, start + index.gap_through(g_seg, start))
	# The fast timescale stays on the game clock unless gaps.apply_to_fast.
	use_tau = [
		gaps is not None and (k > 0 or gaps.apply_to_fast) for k in range(len(beta_t))
	]
	s_ev = np.concatenate(
		[
			excitation_at_events(events, b, tau_ev if u else None)
			for b, u in zip(beta_t, use_tau, strict=True)
		],
		axis=1,
	)
	length = seg["length"].to_numpy().astype(np.float64)
	cols = []
	for k, (b, u) in enumerate(zip(beta_t, use_tau, strict=True)):
		s_k = excitation_at_segments(
			events, s_ev[:, 2 * k : 2 * k + 2], seg, b, tau_seg if u else None
		)
		if k > 0:  # slow timescales are frozen at the piece midpoint
			s_k = s_k * np.exp(-b * length / 2)[:, None]
		cols.append(s_k)
	game_rank = np.sort(games["game_id"].to_numpy())
	mine = (events["side"] == side).to_numpy()
	mine_ev = events.filter(pl.col("side") == side).with_columns(
		_bin(pl.col("t")).alias("bin")
	)
	return HawkesData(
		betas=beta_t,
		ev_bin=mine_ev["bin"].to_numpy().astype(np.int64),
		ev_lead=_scaled_lead(mine_ev["margin"].to_numpy().astype(np.float64), side),
		ev_s=s_ev[mine],
		seg_bin=seg["bin"].to_numpy().astype(np.int64),
		seg_lead=_scaled_lead(seg["margin"].to_numpy().astype(np.float64), side),
		seg_len=length,
		seg_s=np.concatenate(cols, axis=1),
		n_games=games.height,
		ev_t=mine_ev["t"].to_numpy().astype(np.float64),
		ev_game=np.searchsorted(game_rank, mine_ev["game_id"].to_numpy()),
		seg_game=np.searchsorted(game_rank, seg["game_id"].to_numpy()),
	)


def _split(x: FloatArray) -> tuple[FloatArray, FloatArray]:
	return x[:N_THETA], x[N_THETA:]


def _ein(z: FloatArray) -> FloatArray:
	"""``sum_{k>=1} z^k / (k k!)`` by Horner's rule, in place."""
	acc = np.full_like(z, _SERIES_COEF[0])
	for a in _SERIES_COEF[1:]:
		np.multiply(acc, z, out=acc)
		acc += a
	acc *= z
	return acc


def _series(c: FloatArray, u: FloatArray) -> FloatArray:
	"""``F(c, u) = -log u + Ein*(c) - Ein*(c u)``, accurate for ``|c| <= 3``."""
	f = _ein(c)
	f -= _ein(c * u)
	f -= np.log(u)
	return f


def kernel_integral(c: FloatArray, u: FloatArray) -> tuple[FloatArray, FloatArray]:
	"""``F(c, u) = int_u^1 e^{c x} / x dx`` and ``dF/dc = int_u^1 e^{c x} dx``.

	``u = exp(-beta L)`` is the decay across the segment. Uses the entire-function
	series for ``|c|`` small and the exponential integral otherwise.
	"""
	small = np.abs(c) <= SERIES_MAX_C
	if small.all():
		f = _series(c, u)
	else:
		f = np.empty_like(c)
		f[small] = _series(c[small], u[small])
		big = ~small
		f[big] = expi(c[big]) - expi(c[big] * u[big])

	safe_c = np.where(np.abs(c) < 1e-8, 1.0, c)
	df = np.where(
		np.abs(c) < 1e-8,
		1.0 - u,
		np.exp(c * u) * np.expm1(c * (1.0 - u)) / safe_c,
	)
	return f, df


def compensator_terms(
	x: FloatArray, d: HawkesData
) -> tuple[FloatArray, FloatArray, FloatArray]:
	"""Log-intensity at events, and per-piece integral and its derivative in ``c``."""
	theta, alpha = _split(x)
	with np.errstate(over="ignore", invalid="ignore"):
		eta_ev = _log_rate(theta, "time+margin", d.ev_bin, d.ev_lead) + d.ev_s @ alpha
		a = _log_rate(theta, "time+margin", d.seg_bin, d.seg_lead)
		a = a + d.seg_s[:, 2:] @ alpha[2:]  # slower timescales, frozen per piece
		c = d.seg_s[:, :2] @ alpha[:2]
		f, df = kernel_integral(c, np.exp(-d.beta * d.seg_len))
		scale = np.exp(a) / d.beta
	return eta_ev, scale * f, scale * df


def gradient_sum(
	d: HawkesData,
	integral: FloatArray,
	d_integral_dc: FloatArray,
	weight: FloatArray | None = None,
) -> FloatArray:
	"""Gradient (summed over games) of ``-sum eta + sum w * integral``.

	``weight`` is a per-piece multiplier on the compensator (default 1); the
	pace model uses each game's posterior mean of ``exp(u)``.
	"""
	w = np.ones_like(integral) if weight is None else weight
	grad = np.zeros(N_THETA + d.n_alpha)
	wi = w * integral
	grad[:N_BINS] = np.bincount(d.seg_bin, weights=wi, minlength=N_BINS) - np.bincount(
		d.ev_bin, minlength=N_BINS
	)
	grad[N_BINS] = (wi * d.seg_lead).sum() - d.ev_lead.sum()
	grad[N_BINS + 1] = (wi * d.seg_lead**2).sum() - (d.ev_lead**2).sum()
	g_alpha = grad[N_THETA:]
	g_alpha[:2] = (w * d_integral_dc) @ d.seg_s[:, :2]
	g_alpha[2:] = wi @ d.seg_s[:, 2:]
	g_alpha -= d.ev_s.sum(axis=0)
	return grad


def nll(x: FloatArray, d: HawkesData) -> tuple[float, FloatArray]:
	"""Negative log-likelihood per game and its gradient."""
	eta_ev, integral, d_dc = compensator_terms(x, d)
	value = -eta_ev.sum() + integral.sum()
	grad = gradient_sum(d, integral, d_dc)
	return float(value) / d.n_games, grad / d.n_games


def loglik_per_game(x: FloatArray, d: HawkesData) -> float:
	return -nll(x, d)[0]


def baseline_start(d: HawkesData) -> FloatArray:
	"""Warm start: alpha = 0 and a constant baseline rate."""
	x = np.zeros(N_THETA + d.n_alpha)
	x[:N_BINS] = np.log(d.n_events / d.seg_len.sum())
	return x


def fit_lbfgs(d: HawkesData, x0: FloatArray | None = None) -> FloatArray:
	"""Unpenalised maximum likelihood (rho = 0)."""
	res = minimize(
		nll,
		baseline_start(d) if x0 is None else x0,
		args=(d,),
		jac=True,
		method="L-BFGS-B",
		options={"maxiter": 500},
	)
	return np.asarray(res.x, dtype=np.float64)


def soft_threshold(v: FloatArray, tau: float) -> FloatArray:
	return np.asarray(np.sign(v) * np.maximum(np.abs(v) - tau, 0.0))


@dataclass(frozen=True)
class ProxResult:
	x: FloatArray
	objective: float
	n_iter: int
	converged: bool


def fit_prox(
	d: HawkesData,
	rho: float,
	x0: FloatArray | None = None,
	*,
	max_iter: int = 5000,
	tol: float = 1e-9,
) -> ProxResult:
	"""Minimise ``nll(x) + rho * ||alpha||_1`` by FISTA with backtracking.

	Only ``alpha`` is penalised; ``theta`` takes plain gradient steps. ``rho``
	is per game, matching the per-game scaling of :func:`nll`. Uses function-value
	restart so the momentum never makes the objective climb.
	"""

	def prox(v: FloatArray, step: float) -> FloatArray:
		out = v.copy()
		out[N_THETA:] = soft_threshold(v[N_THETA:], step * rho)
		return out

	x = baseline_start(d) if x0 is None else x0.copy()
	y, t, step = x.copy(), 1.0, 1.0
	f_x = nll(x, d)[0] + rho * float(np.abs(x[N_THETA:]).sum())
	converged = False
	n_iter = 0
	for n_iter in range(1, max_iter + 1):
		f_y, g_y = nll(y, d)
		while True:
			x_new = prox(y - step * g_y, step)
			diff = x_new - y
			f_new, _ = nll(x_new, d)
			if f_new <= f_y + g_y @ diff + (diff @ diff) / (2 * step) + 1e-15:
				break
			step *= 0.5
			if step < 1e-16:
				return ProxResult(x, f_x, n_iter, False)
		obj_new = f_new + rho * float(np.abs(x_new[N_THETA:]).sum())
		if obj_new > f_x:  # restart momentum
			y, t = x.copy(), 1.0
			continue
		t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
		y = x_new + ((t - 1) / t_new) * (x_new - x)
		change = f_x - obj_new
		x, t, f_x = x_new, t_new, obj_new
		if change < tol:
			converged = True
			break
		step *= 1.05  # let the step size recover after backtracking
	return ProxResult(x, f_x, n_iter, converged)


def alpha_tensor(x_home: FloatArray, x_away: FloatArray) -> FloatArray:
	"""``alpha[k, i, j]``: timescale k, target side i, source side j."""
	k = len(x_home[N_THETA:]) // 2
	return np.stack(
		[x_home[N_THETA:].reshape(k, 2), x_away[N_THETA:].reshape(k, 2)], axis=1
	)


def evaluate_timescales(
	data: Dataset,
	beta_sets: Sequence[Sequence[float]],
	test_frac: float = 0.2,
	seed: int = 0,
	gaps: ClockGaps | None = None,
) -> pl.DataFrame:
	"""Fit each set of timescales (rho = 0); score train/test log-lik per game.

	Uses the same train/test partition as :func:`hawkes_cbb.baseline.evaluate`.
	One row per (timescale set, timescale); the likelihood columns repeat.
	"""
	train_ids, test_ids = split_games(data.games["game_id"], test_frac, seed)
	rows: list[dict[str, float | str]] = []
	for betas in beta_sets:
		xs: dict[Side, FloatArray] = {}
		train_ll = test_ll = 0.0
		for side in SIDES:
			dtr = hawkes_data(data, side, betas, train_ids, gaps=gaps)
			dte = hawkes_data(data, side, betas, test_ids, gaps=gaps)
			xs[side] = fit_lbfgs(dtr)
			train_ll += loglik_per_game(xs[side], dtr)
			test_ll += loglik_per_game(xs[side], dte)
		alpha = alpha_tensor(xs["home"], xs["away"])
		for k, beta in enumerate(betas):
			rows.append(
				{
					"betas": "+".join(str(b) for b in betas),
					"beta": beta,
					"train_ll": train_ll,
					"test_ll": test_ll,
					"a_hh": alpha[k, 0, 0],
					"a_ha": alpha[k, 0, 1],
					"a_ah": alpha[k, 1, 0],
					"a_aa": alpha[k, 1, 1],
				}
			)
	return pl.DataFrame(rows)
