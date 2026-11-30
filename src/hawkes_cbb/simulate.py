"""Simulate whole games from a fitted multi-type model, by Ogata thinning.

The scoring model in :mod:`hawkes_cbb.multitype` is *conditional*: it predicts
scores given the history of every play type. To generate a game we need a
model for every type, so :func:`fit_all` fits one target per play type (all 16
are fit the same way: time bins, lead, fast excitation from every type, slow
excitation from scores). Together they are a full generative point process.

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

Simulation is on the game clock with no timeouts (fit with ``gaps=None`` to
match). Regulation is 2400 s; tied games add 300 s overtimes. Points of each
score are drawn from the empirical distribution for that side.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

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
)
from hawkes_cbb.plays import N_TYPES, PlayData
from hawkes_cbb.preprocess import OVERTIME_SECONDS, REGULATION_SECONDS

WINDOW_SECONDS = 20.0
SLACK = 0.5
MAX_OVERTIMES = 6
MAX_PLAYS = 2000  # real games have 163-521; beyond this the process exploded


@dataclass(frozen=True)
class GenModel:
	"""Parameters of every play type's intensity."""

	beta: float
	slow_betas: tuple[float, ...]
	slow_sources: tuple[int, ...]
	x: FloatArray  # (N_TYPES, n_params): [theta, alpha (all types), gamma]
	points: tuple[FloatArray, FloatArray]  # P(points = k) for k = 0.., per side

	@property
	def n_slow(self) -> int:
		return len(self.slow_betas) * len(self.slow_sources)


def empirical_points(plays: pl.DataFrame) -> tuple[FloatArray, FloatArray]:
	out = []
	for ty in multitype.SCORE_TYPES:
		pts = plays.filter(pl.col("type") == ty)["points"].to_numpy().astype(int)
		p = np.bincount(pts).astype(np.float64)
		out.append(p / p.sum())
	return out[0], out[1]


def fit_all(
	data: PlayData,
	beta: float,
	slow_betas: Sequence[float] = (),
	game_ids: pl.Series | None = None,
	types: Sequence[int] = tuple(range(N_TYPES)),
) -> GenModel:
	"""Fit every play type's intensity on ``game_ids`` (no timeout gaps).

	``types`` other than all 16 is for tests; unfit types get a rate of zero.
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


def _bin(t: float) -> int:
	return N_REG_BINS if t >= REGULATION_SECONDS else int(t // BIN_SECONDS)


def _bin_end(t: float) -> float:
	return float("inf") if t >= REGULATION_SECONDS else (_bin(t) + 1) * BIN_SECONDS


class _Game:
	"""State of one simulated game."""

	def __init__(self, m: GenModel) -> None:
		n_t = multitype.N_THETA
		self.m = m
		self.theta = m.x[:, :n_t]
		self.alpha = m.x[:, n_t : n_t + N_TYPES]
		self.gamma = m.x[:, n_t + N_TYPES :].reshape(
			N_TYPES, len(m.slow_betas), len(m.slow_sources)
		)
		self.side_sign = np.where(np.arange(N_TYPES) % 2 == 0, 1.0, -1.0)
		self.slow_col = {j: c for c, j in enumerate(m.slow_sources)}
		self.slow_b = np.asarray(m.slow_betas)
		self.s = np.zeros(N_TYPES)
		self.r = np.zeros((len(m.slow_betas), len(m.slow_sources)))
		self.margin = 0

	def base(self, t: float) -> FloatArray:
		lead = np.clip(self.side_sign * self.margin, -MARGIN_CLIP, MARGIN_CLIP)
		lead = lead / MARGIN_SCALE
		th = self.theta
		return np.asarray(
			th[:, _bin(t)] + th[:, N_BINS] * lead + th[:, N_BINS + 1] * lead**2
		)

	def parts(self) -> tuple[FloatArray, FloatArray]:
		"""Fast ``c_i`` and slow ``d_ik`` at the current state."""
		return self.alpha @ self.s, np.einsum("ikc,kc->ik", self.gamma, self.r)

	def decay(self, dt: float) -> None:
		self.s *= np.exp(-self.m.beta * dt)
		self.r *= np.exp(-self.slow_b * dt)[:, None]

	def add(self, ty: int, points: int) -> None:
		self.s[ty] += 1.0
		if ty in self.slow_col:
			self.r[:, self.slow_col[ty]] += 1.0
		self.margin += int(self.side_sign[ty]) * points


def simulate_game(
	m: GenModel, rng: np.random.Generator, game_id: int = 0
) -> tuple[list[dict[str, float | int]], bool]:
	"""One game as play rows (``game_id, type, points, t, margin, period``),
	and whether it exploded (hit ``MAX_PLAYS``)."""
	g = _Game(m)
	rows: list[dict[str, float | int]] = []
	t, end = 0.0, float(REGULATION_SECONDS)
	n_ot = 0
	while True:
		if len(rows) >= MAX_PLAYS:
			return rows, True
		if t >= end - 1e-12:
			if g.margin != 0 or n_ot >= MAX_OVERTIMES:
				break
			n_ot += 1
			end += OVERTIME_SECONDS
		base = g.base(t)  # constant until the next play or bin edge
		c, dk = g.parts()
		live = np.isfinite(base)
		rate = np.concatenate(  # how fast each live negative term can rise
			[
				np.where(live & (c < 0), -c, 0.0) * m.beta,
				(np.where(live[:, None] & (dk < 0), -dk, 0.0) * g.slow_b).ravel(),
			]
		).max()
		span = WINDOW_SECONDS if rate <= 0 else min(WINDOW_SECONDS, SLACK / rate)
		w = min(t + span, _bin_end(t), end)
		ln = w - t
		c_hi = np.where(c > 0, c, c * np.exp(-m.beta * ln))
		d_hi = np.where(dk > 0, dk, dk * np.exp(-g.slow_b * ln))
		with np.errstate(over="ignore", invalid="ignore"):
			bound = np.exp(base + c_hi + d_hi.sum(1)).sum()
		if not np.isfinite(bound):
			return rows, True  # intensity overflowed: exploded
		dt = rng.exponential(1.0 / bound) if bound > 0 else np.inf
		if t + dt >= w:
			g.decay(w - t)
			t = w
			continue
		s = dt
		eta = base + c * np.exp(-m.beta * s) + (dk * np.exp(-g.slow_b * s)).sum(1)
		lam = np.exp(eta)
		g.decay(dt)
		t += dt
		if rng.random() * bound >= lam.sum():
			continue  # rejected candidate
		ty = int(rng.choice(N_TYPES, p=lam / lam.sum()))
		pts = 0
		if ty in multitype.SCORE_TYPES:
			pts = int(rng.choice(len(m.points[ty]), p=m.points[ty]))
		period = 1 + int(t // 1200) if t < REGULATION_SECONDS else 3 + n_ot - 1
		rows.append(
			{
				"game_id": game_id,
				"type": ty,
				"points": pts,
				"t": t,
				"margin": g.margin,
				"period": period,
			}
		)
		g.add(ty, pts)
	return rows, False


def simulate(m: GenModel, n_games: int, seed: int = 0) -> pl.DataFrame:
	"""``n_games`` games; ``margin`` is home minus away *before* each play.

	Exploded games are kept, with ``exploded = True`` on all their rows.
	"""
	rng = np.random.default_rng(seed)
	frames = []
	for g in range(n_games):
		rows, boom = simulate_game(m, rng, g)
		frames.append(pl.DataFrame(rows).with_columns(pl.lit(boom).alias("exploded")))
	return pl.concat(frames)


def simulate_poisson(
	data: PlayData, n_games: int, game_ids: pl.Series | None = None, seed: int = 0
) -> pl.DataFrame:
	"""Reference: scores only, from the fitted time+lead Poisson baseline."""
	sh = multitype.shared_data(data, 1.0, (), game_ids)
	x = np.zeros((N_TYPES, multitype.N_THETA + N_TYPES))  # alpha stays zero
	x[:, :N_BINS] = -np.inf
	for ty in multitype.SCORE_TYPES:
		x[ty, : multitype.N_THETA] = multitype.fit(multitype.target(sh, ty))
	plays = data.plays
	if game_ids is not None:
		plays = plays.filter(pl.col("game_id").is_in(game_ids.implode()))
	m = GenModel(1.0, (), (), x, empirical_points(plays))
	return simulate(m, n_games, seed)


def runs(plays: pl.DataFrame) -> pl.DataFrame:
	"""Unanswered-points runs: ``game_id, side, points`` per maximal run."""
	s = (
		plays.filter(pl.col("type").is_in(multitype.SCORE_TYPES))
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
	sc = plays.filter(pl.col("type").is_in(multitype.SCORE_TYPES))
	per = sc.group_by("game_id").agg(
		pl.col("points").filter(pl.col("type") == 0).sum().alias("home"),
		pl.col("points").filter(pl.col("type") == 1).sum().alias("away"),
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
