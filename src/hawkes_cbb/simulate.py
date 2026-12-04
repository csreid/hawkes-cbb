"""Simulate whole games from a fitted multi-type model, by Ogata thinning.

The scoring model in :mod:`hawkes_cbb.multitype` is *conditional*: it predicts
scores given the history of every play type. To generate a game we need a
model for every type, so :func:`fit_all` fits one target per play type (all
are fit the same way: time bins, lead, fast excitation from every type, slow
excitation from each score type). Together they are a full generative point process.

Between plays every target's log-intensity is

    eta_i(t + s) = base_i(bin, lead) + c_i e^{-beta s} + sum_k d_ik e^{-beta_k s}

Each term is monotone in ``s``, so over a window ``[0, L]`` inside one time
bin its maximum is at ``s = 0`` (positive coefficient) or ``s = L`` (negative).
That gives the thinning bound. ``L`` is chosen so every negative term moves
by at most ``SLACK`` over the window, keeping the bound within ``e^SLACK`` of
the true rate even when large inhibition (own-score alpha near -10) cancels
large excitation.

A log-link Hawkes process can be explosive (positive feedback on the log
scale grows without bound), so a game that passes ``MAX_PLAYS`` plays is cut
off and flagged ``exploded``.

Simulation is on the game clock. By default there are no breaks (fit with
``gaps=None`` to match). A model fit on the decay clock (``gaps`` given) needs
the same breaks: ``breaks`` gives each game ``(times, gaps)``, and when a
game's clock reaches a break its slow terms decay by ``exp(-beta_k * gap)``,
as the decay clock jumps there in the fit; the fast term stays on the game
clock (``ClockGaps.apply_to_fast`` is not supported).

Regulation is 2400 s; tied games add 300 s overtimes. Points of each score are
drawn from the empirical distribution for that score type (and-ones and
multi-shot free-throw trips make it more than the shot's value).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from hawkes_cbb import multitype
from hawkes_cbb.baseline import (
	BIN_SECONDS,
	MARGIN_CLIP,
	MARGIN_SCALE,
	N_BINS,
	N_REG_BINS,
	FloatArray,
	IntArray,
)
from hawkes_cbb.plays import KINDS, N_TYPES, SCORE_TYPES, PlayData
from hawkes_cbb.preprocess import OVERTIME_SECONDS, REGULATION_SECONDS

WINDOW_SECONDS = 20.0
SLACK = 0.5
MAX_OVERTIMES = 6
MAX_PLAYS = 2000  # real games have 163-521; beyond this the process exploded
NOMINAL_POINTS = (2, 2, 2, 3, 1)  # per score kind, as in plays.SCORE_KINDS
# Per game: break times (game clock, ascending) and their decay-clock gaps.
Breaks = Sequence[tuple[FloatArray, FloatArray]]


@dataclass(frozen=True)
class GenModel:
	"""Parameters of every play type's intensity."""

	beta: float
	slow_betas: tuple[float, ...]
	slow_sources: tuple[int, ...]
	x: FloatArray  # (N_TYPES, n_params): [theta, alpha (all types), gamma]
	points: tuple[FloatArray, ...]  # P(points = k) for k = 0.., per score type

	@property
	def n_types(self) -> int:
		"""Play types in the model (``N_TYPES`` unless it uses another layout)."""
		return int(self.x.shape[0])

	@property
	def n_slow(self) -> int:
		return len(self.slow_betas) * len(self.slow_sources)

	def arrays(self) -> dict[str, np.ndarray]:
		"""Everything needed to rebuild the model, with the play kinds it was fit on."""
		width = max(len(p) for p in self.points)
		pts = np.stack([np.pad(p, (0, width - len(p))) for p in self.points])
		return {
			"beta": np.asarray(self.beta),
			"slow_betas": np.asarray(self.slow_betas, dtype=np.float64),
			"slow_sources": np.asarray(self.slow_sources, dtype=np.int64),
			"x": self.x,
			"points": pts,
			"kinds": np.asarray(KINDS),
		}

	def save(self, path: str | Path) -> None:
		np.savez(path, **self.arrays())

	@classmethod
	def load(cls, path: str | Path) -> GenModel:
		"""Read a model written by :meth:`save`; the play kinds must match."""
		return cls.from_arrays(np.load(path), str(path))

	@classmethod
	def from_arrays(cls, z: Mapping[str, np.ndarray], where: str = "") -> GenModel:
		if tuple(z["kinds"].tolist()) != KINDS:
			msg = f"{where} was fit on kinds {z['kinds'].tolist()}, not {list(KINDS)}"
			raise ValueError(msg)
		return cls(
			beta=float(z["beta"]),
			slow_betas=tuple(float(b) for b in z["slow_betas"]),
			slow_sources=tuple(int(j) for j in z["slow_sources"]),
			x=z["x"],
			points=tuple(np.asarray(p) for p in z["points"]),
		)


def empirical_points(plays: pl.DataFrame) -> tuple[FloatArray, ...]:
	"""Points distribution of each score type, indexed by type; a type with no
	plays in ``plays`` always scores its nominal value."""
	out = []
	for ty in SCORE_TYPES:
		pts = plays.filter(pl.col("type") == ty)["points"].to_numpy().astype(int)
		p = np.bincount(pts, minlength=4).astype(np.float64)
		if p.sum() == 0:
			p[NOMINAL_POINTS[ty // 2]] = 1.0
		out.append(p / p.sum())
	return tuple(out)


def fit_all(
	data: PlayData,
	beta: float,
	slow_betas: Sequence[float] = (),
	game_ids: pl.Series | None = None,
	types: Sequence[int] = tuple(range(N_TYPES)),
) -> GenModel:
	"""Fit every play type's intensity on ``game_ids`` (no timeout gaps).

	``types`` other than all of them is for tests; unfit types get a rate of zero.
	"""
	sh = multitype.shared_data(
		data, beta, tuple(range(N_TYPES)), game_ids, slow_betas=slow_betas
	)
	n_par = multitype.N_THETA + N_TYPES + len(sh.slow_betas) * len(sh.slow_sources)
	x = np.zeros((N_TYPES, n_par))
	x[:, :N_BINS] = -np.inf
	for ty in types:
		x[ty] = multitype.fit(multitype.target(sh, ty))
	plays = data.plays
	if game_ids is not None:
		plays = plays.filter(pl.col("game_id").is_in(game_ids.implode()))
	return GenModel(beta, sh.slow_betas, sh.slow_sources, x, empirical_points(plays))


def _bins(t: FloatArray) -> IntArray:
	reg = np.minimum(t // BIN_SECONDS, N_REG_BINS - 1)
	return np.where(t >= REGULATION_SECONDS, N_REG_BINS, reg).astype(np.int64)


def _bin_ends(t: FloatArray) -> FloatArray:
	ends = (np.floor(t / BIN_SECONDS) + 1) * BIN_SECONDS
	return np.where(t >= REGULATION_SECONDS, np.inf, ends)


class _Games:
	"""State of a batch of simulated games (one row per game)."""

	def __init__(
		self,
		m: GenModel,
		n: int,
		offset: FloatArray | None,
		breaks: Breaks | None = None,
	) -> None:
		n_t, n_ty = multitype.N_THETA, m.n_types
		self.m = m
		self.theta_bins = m.x[:, :N_BINS].T  # (bin, type)
		self.theta_lead = m.x[:, N_BINS]
		self.theta_lead2 = m.x[:, N_BINS + 1]
		self.alpha_t = m.x[:, n_t : n_t + n_ty].T  # (source, target)
		self.gamma = m.x[:, n_t + n_ty :].reshape(
			n_ty, len(m.slow_betas), len(m.slow_sources)
		)
		self.side_sign = np.where(np.arange(n_ty) % 2 == 0, 1.0, -1.0)
		self.slow_col = np.full(n_ty, -1)
		self.slow_col[list(m.slow_sources)] = np.arange(len(m.slow_sources))
		self.slow_b = np.asarray(m.slow_betas, dtype=np.float64)
		self.offset = np.zeros(n_ty) if offset is None else offset
		self.s = np.zeros((n, n_ty))
		self.r = np.zeros((n, len(m.slow_betas), len(m.slow_sources)))
		self.margin = np.zeros(n, dtype=np.int64)
		self.t = np.zeros(n)
		self.end = np.full(n, float(REGULATION_SECONDS))
		self.n_ot = np.zeros(n, dtype=np.int64)
		self.n_plays = np.zeros(n, dtype=np.int64)
		self.done = np.zeros(n, dtype=bool)
		self.exploded = np.zeros(n, dtype=bool)
		width = max((len(p) for p in m.points), default=1)
		cdf = np.ones((n_ty, width))
		for ty, p in enumerate(m.points):
			cdf[ty, : len(p)] = np.cumsum(p)
			cdf[ty, len(p) - 1 :] = 1.0  # no rounding past the last value
		self.points_cdf = cdf  # non-score rows are all ones: zero points
		# Breaks, padded with t = inf; nb is each game's next unapplied break.
		width = max((len(b[0]) for b in breaks), default=0) if breaks else 0
		self.break_t = np.full((n, width + 1), np.inf)
		self.break_gap = np.zeros((n, width + 1))
		for i, (bt, bg) in enumerate(breaks or ()):
			self.break_t[i, : len(bt)] = bt
			self.break_gap[i, : len(bg)] = bg
		self.nb = np.zeros(n, dtype=np.int64)

	def next_break(self, g: IntArray) -> FloatArray:
		return np.asarray(self.break_t[g, self.nb[g]])

	def apply_breaks(self, g: IntArray) -> None:
		"""Decay the slow terms across every break games ``g`` have reached."""
		while True:
			hit = g[self.t[g] >= self.next_break(g)]
			if len(hit) == 0:
				return
			gap = self.break_gap[hit, self.nb[hit]]
			self.r[hit] *= np.exp(-self.slow_b[None, :] * gap[:, None])[:, :, None]
			self.nb[hit] += 1

	def base(self, g: IntArray) -> FloatArray:
		"""Log baseline of every type for games ``g`` (constant until the next
		play or bin edge)."""
		lead = self.side_sign * self.margin[g, None]
		lead = np.clip(lead, -MARGIN_CLIP, MARGIN_CLIP) / MARGIN_SCALE
		return np.asarray(
			self.theta_bins[_bins(self.t[g])]
			+ self.theta_lead * lead
			+ self.theta_lead2 * lead**2
			+ self.offset
		)

	def parts(self, g: IntArray) -> tuple[FloatArray, FloatArray]:
		"""Fast ``c`` (game, type) and slow ``d`` (game, type, k)."""
		return self.s[g] @ self.alpha_t, np.einsum(
			"ikc,gkc->gik", self.gamma, self.r[g]
		)

	def decay(self, g: IntArray, dt: FloatArray) -> None:
		self.s[g] *= np.exp(-self.m.beta * dt)[:, None]
		self.r[g] *= np.exp(-self.slow_b[None, :] * dt[:, None])[:, :, None]

	def window(
		self, g: IntArray, base: FloatArray, c: FloatArray, dk: FloatArray
	) -> tuple[FloatArray, FloatArray, FloatArray]:
		"""Window end, length and thinning bound for games ``g``. Each term is
		monotone, so its max over the window is at an end; the window is kept
		short enough that rising negative terms move by at most ``SLACK``."""
		live = np.isfinite(base)
		rate = np.maximum(  # how fast each live negative term can rise
			np.where(live & (c < 0), -c, 0.0).max(1) * self.m.beta,
			(np.where(live[:, :, None] & (dk < 0), -dk, 0.0) * self.slow_b)
			.reshape(len(g), -1)
			.max(1, initial=0.0),
		)
		with np.errstate(divide="ignore"):
			span = np.minimum(WINDOW_SECONDS, np.where(rate > 0, SLACK / rate, np.inf))
		t = self.t[g]
		w = np.minimum(np.minimum(t + span, _bin_ends(t)), self.end[g])
		w = np.minimum(w, self.next_break(g))
		ln = w - t
		c_hi = np.where(c > 0, c, c * np.exp(-self.m.beta * ln)[:, None])
		decay_k = np.exp(-self.slow_b[None, :] * ln[:, None])[:, None, :]
		d_hi = np.where(dk > 0, dk, dk * decay_k)
		with np.errstate(over="ignore", invalid="ignore"):
			bound = np.exp(base + c_hi + d_hi.sum(2)).sum(1)
		return w, ln, bound

	def add(self, g: IntArray, ty: IntArray, points: IntArray) -> None:
		self.s[g, ty] += 1.0
		col = self.slow_col[ty]
		hit = col >= 0
		self.r[g[hit], :, col[hit]] += 1.0
		self.margin[g] += (self.side_sign[ty] * points).astype(np.int64)
		self.n_plays[g] += 1


def _frame(
	out: list[tuple[IntArray, ...]], ftimes: list[FloatArray], exploded: IntArray
) -> pl.DataFrame:
	if not out:
		return pl.DataFrame(
			schema={
				"game_id": pl.Int64,
				"type": pl.Int64,
				"points": pl.Int64,
				"t": pl.Float64,
				"margin": pl.Int64,
				"period": pl.Int64,
				"exploded": pl.Boolean,
			}
		)
	cols = [np.concatenate(c) for c in zip(*out, strict=True)]
	game = cols[0]
	return pl.DataFrame(
		{
			"game_id": game,
			"type": cols[1],
			"points": cols[2],
			"t": np.concatenate(ftimes),
			"margin": cols[3],
			"period": cols[4],
			"exploded": exploded[game],
		}
	).sort("game_id", "t")


def simulate_batch(  # noqa: PLR0915
	m: GenModel,
	n_games: int,
	rng: np.random.Generator,
	offset: FloatArray | None = None,
	breaks: Breaks | None = None,
) -> pl.DataFrame:
	"""``n_games`` games stepped together by Ogata thinning, each with its own
	clock, windows and bound (as in the module docstring). Play rows are
	``game_id, type, points, t, margin, period, exploded``. ``breaks`` has one
	entry per game."""
	if breaks is not None and len(breaks) != n_games:
		msg = f"{len(breaks)} break schedules for {n_games} games"
		raise ValueError(msg)
	st = _Games(m, n_games, offset, breaks)
	out: list[tuple[IntArray, ...]] = []
	ftimes: list[FloatArray] = []
	while True:
		# End of regulation or an overtime: stop, or play another overtime.
		at_end = ~st.done & (st.t >= st.end - 1e-12)
		stop = at_end & ((st.margin != 0) | (st.n_ot >= MAX_OVERTIMES))
		st.done |= stop
		more = at_end & ~stop
		st.n_ot[more] += 1
		st.end[more] += OVERTIME_SECONDS
		g = np.flatnonzero(~st.done)
		if len(g) == 0:
			break
		st.apply_breaks(g)
		base = st.base(g)
		c, dk = st.parts(g)
		w, ln, bound = st.window(g, base, c, dk)
		t = st.t[g]
		boom = ~np.isfinite(bound)  # intensity overflowed: exploded
		st.done[g[boom]] = st.exploded[g[boom]] = True
		with np.errstate(divide="ignore"):
			dt = rng.exponential(1.0, len(g)) / bound
		dt = np.where(boom | (bound <= 0), np.inf, dt)
		past = ~boom & (t + dt >= w)  # no candidate in the window
		st.decay(g[past], ln[past])
		st.t[g[past]] = w[past]
		cand = ~boom & ~past
		if not cand.any():
			continue
		gc, dtc = g[cand], dt[cand]
		eta = (
			base[cand]
			+ c[cand] * np.exp(-m.beta * dtc)[:, None]
			+ (dk[cand] * np.exp(-st.slow_b[None, :] * dtc[:, None])[:, None, :]).sum(2)
		)
		lam = np.exp(eta)
		total = lam.sum(1)
		st.decay(gc, dtc)
		st.t[gc] += dtc
		keep = rng.random(len(gc)) * bound[cand] < total
		if not keep.any():
			continue
		ga, lam, total = gc[keep], lam[keep], total[keep]
		cum = np.cumsum(lam, axis=1)
		ty = (cum < (rng.random(len(ga)) * total)[:, None]).sum(1)
		ty = np.minimum(ty, m.n_types - 1)
		pts = (st.points_cdf[ty] < rng.random(len(ga))[:, None]).sum(1)
		ta = st.t[ga]
		period = np.where(
			ta < REGULATION_SECONDS, 1 + ta // 1200, 3 + st.n_ot[ga] - 1
		).astype(np.int64)
		out.append((ga.copy(), ty, pts, st.margin[ga].copy(), period))
		ftimes.append(ta.copy())
		st.add(ga, ty, pts)
		full = ga[st.n_plays[ga] >= MAX_PLAYS]
		st.done[full] = st.exploded[full] = True
	return _frame(out, ftimes, st.exploded)


def simulate(  # noqa: PLR0913
	m: GenModel,
	n_games: int,
	seed: int = 0,
	offset: FloatArray | None = None,
	batch: int = 1000,
	*,
	breaks: Breaks | None = None,
) -> pl.DataFrame:
	"""``n_games`` games; ``margin`` is home minus away *before* each play.

	Games are simulated ``batch`` at a time. Exploded games (intensity
	overflow, or ``MAX_PLAYS`` plays) are kept, with ``exploded = True``.
	``breaks``, one per game, puts the slow terms on the decay clock (see the
	module docstring).
	"""
	rng = np.random.default_rng(seed)
	frames = []
	for first in range(0, n_games, batch):
		n = min(batch, n_games - first)
		part = None if breaks is None else breaks[first : first + n]
		sim = simulate_batch(m, n, rng, offset, part)
		frames.append(sim.with_columns(pl.col("game_id") + first))
	return pl.concat(frames)


def simulate_poisson(
	data: PlayData, n_games: int, game_ids: pl.Series | None = None, seed: int = 0
) -> pl.DataFrame:
	"""Reference: scores only, from the fitted time+lead Poisson baseline."""
	sh = multitype.shared_data(data, 1.0, (), game_ids)
	x = np.zeros((N_TYPES, multitype.N_THETA + N_TYPES))  # alpha stays zero
	x[:, :N_BINS] = -np.inf
	for ty in SCORE_TYPES:
		x[ty, : multitype.N_THETA] = multitype.fit(multitype.target(sh, ty))
	plays = data.plays
	if game_ids is not None:
		plays = plays.filter(pl.col("game_id").is_in(game_ids.implode()))
	m = GenModel(1.0, (), (), x, empirical_points(plays))
	return simulate(m, n_games, seed)


def runs(plays: pl.DataFrame) -> pl.DataFrame:
	"""Unanswered-points runs: ``game_id, side, points`` per maximal run."""
	s = (
		plays.filter(pl.col("type").is_in(SCORE_TYPES))
		.sort("game_id", "t")
		.with_columns((pl.col("type") % 2).alias("side"))
	)
	new = (pl.col("side") != pl.col("side").shift(1).over("game_id")).fill_null(True)
	return (
		s.with_columns(new.cum_sum().over("game_id").alias("run"))
		.group_by("game_id", "run")
		.agg(pl.col("side").first(), pl.col("points").sum())
		.select("game_id", "side", "points")
	)


def summary(plays: pl.DataFrame) -> dict[str, float]:
	"""Per-game summary statistics for comparing real and simulated games."""
	sc = plays.filter(pl.col("type").is_in(SCORE_TYPES))
	home = pl.col("type") % 2 == 0
	per = sc.group_by("game_id").agg(
		pl.col("points").filter(home).sum().alias("home"),
		pl.col("points").filter(~home).sum().alias("away"),
		pl.len().alias("n_scores"),
	)
	total = (per["home"] + per["away"]).to_numpy()
	diff = (per["home"] - per["away"]).to_numpy()
	gaps = (
		sc.sort("game_id", "t")
		.with_columns(pl.col("t").diff().over("game_id").alias("gap"))
		.drop_nulls("gap")["gap"]
		.to_numpy()
	)
	r = runs(plays)
	best = r.group_by("game_id").agg(pl.col("points").max())["points"].to_numpy()
	n_plays = plays.group_by("game_id").len()["len"].to_numpy()
	return {
		"games": float(per.height),
		"plays/game": float(n_plays.mean()),
		"scores/game": float(per["n_scores"].to_numpy().mean()),
		"points/game": float(total.mean()),
		"points sd": float(total.std()),
		"home margin": float(diff.mean()),
		"|margin| median": float(np.median(np.abs(diff))),
		"gap median s": float(np.median(gaps)),
		"gap p90 s": float(np.quantile(gaps, 0.9)),
		"gap <5s %": float(100 * (gaps < 5).mean()),
		"max run median": float(np.median(best)),
		"games w/ 10+ run %": float(100 * (best >= 10).mean()),
		"games w/ 15+ run %": float(100 * (best >= 15).mean()),
	}
