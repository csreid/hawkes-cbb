"""Team ratings in the baseline of the multi-type model, for every play kind.

For a play kind ``k`` (rim, three, miss, dreb, ...), each team ``T`` gets two
log-rate ratings: ``o_k[T]`` (how often it makes plays of kind ``k``) and
``d_k[T]`` (how often it lets the opponent make them). The target of kind ``k``
for a side with team ``T`` against opponent ``O`` has

    log lambda(t) = (multitype log-rate) + o_k[T] + d_k[O].

A shared pace term is not identifiable separately (it folds into ``o`` and
``d``), so two numbers per team per kind are all there is. A kind's ratings
are shared by its home and away targets, so those two are fit jointly; the
fit factorises over kinds, which run in parallel. The objective adds a ridge
penalty ``rho * ||(o, d)||^2`` (per game, like the likelihood), and optionally
``kappa * ||gamma||^2`` on the slow excitation coefficients of both targets,
and stays convex. Without ``kappa`` the slow coefficients are unpenalized, and
when the slow sources include plays that move together (misses, rebounds,
blocks) they can grow large and of opposite sign. With every kind fit, the
summed log-likelihood is that of the whole play-by-play, not just the scores
given the other plays.

Teams with fewer than ``min_games`` training games (mostly non-D-I opponents),
and teams never seen in training, share one pooled "other" rating. With no
excitation sources, the model is the Poisson baseline plus ratings, so the
Poisson and Hawkes fits are nested and compare by held-out likelihood.
"""

from __future__ import annotations

import multiprocessing as mp
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from hawkes_cbb import multitype
from hawkes_cbb.baseline import FloatArray, IntArray, split_games
from hawkes_cbb.hawkes import ClockGaps
from hawkes_cbb.plays import KINDS, N_KINDS, SCORE_TYPES, PlayData

MIN_GAMES = 5
ALL_KINDS = tuple(range(N_KINDS))


@dataclass(frozen=True)
class TeamIndex:
	"""Rating slot of each team; the last slot is the pooled "other" team."""

	team_ids: IntArray  # sorted ids of rated teams; slot = position

	@classmethod
	def build(cls, games: pl.DataFrame, min_games: int = MIN_GAMES) -> TeamIndex:
		counts = pl.concat([games["home_team_id"], games["away_team_id"]]).value_counts(
			name="n"
		)
		keep = np.sort(
			counts.filter(pl.col("n") >= min_games)[:, 0].to_numpy().astype(np.int64)
		)
		return cls(keep)

	@property
	def n_slots(self) -> int:
		return len(self.team_ids) + 1

	def slot(self, team_id: IntArray) -> IntArray:
		i = np.searchsorted(self.team_ids, team_id).clip(max=len(self.team_ids) - 1)
		found = len(self.team_ids) > 0
		hit = (self.team_ids[i] == team_id) if found else np.zeros(len(team_id), bool)
		return np.where(hit, i, len(self.team_ids)).astype(np.int64)


@dataclass(frozen=True)
class Sides:
	"""A kind's home and away targets on the same games, with team slots."""

	kind: int
	targets: tuple[multitype.Target, multitype.Target]
	ev_team: tuple[IntArray, IntArray]  # own team slot at each target play
	ev_opp: tuple[IntArray, IntArray]
	seg_team: tuple[IntArray, IntArray]  # ... and at each piece
	seg_opp: tuple[IntArray, IntArray]
	n_slots: int

	@property
	def n_games(self) -> int:
		return self.targets[0].n_games

	@property
	def n_x(self) -> int:
		"""Per-target parameters (theta, alpha, gamma)."""
		return multitype.N_THETA + self.targets[0].n_alpha


def game_slots(
	sh: multitype.Shared, games: pl.DataFrame, index: TeamIndex
) -> tuple[IntArray, IntArray]:
	"""Home and away rating slot of each of ``sh``'s games."""
	g = (
		pl.DataFrame({"game_id": sh.game_ids})
		.with_columns(pl.col("game_id").cast(games["game_id"].dtype))
		.join(games.select("game_id", "home_team_id", "away_team_id"), on="game_id")
	)
	if g.height != sh.n_games:
		msg = "every game needs home_team_id and away_team_id"
		raise ValueError(msg)
	home = index.slot(g["home_team_id"].to_numpy().astype(np.int64))
	away = index.slot(g["away_team_id"].to_numpy().astype(np.int64))
	return home, away


def sides(
	sh: multitype.Shared, games: pl.DataFrame, index: TeamIndex, kind: int = 0
) -> Sides:
	return sides_from_slots(sh, game_slots(sh, games, index), index.n_slots, kind)


def sides_from_slots(
	sh: multitype.Shared,
	slots: tuple[IntArray, IntArray],
	n_slots: int,
	kind: int,
) -> Sides:
	"""As :func:`sides`, from :func:`game_slots`; numpy only, so it is safe in a
	forked worker (polars can deadlock after a fork)."""
	home, away = slots
	h, a = multitype.target(sh, 2 * kind), multitype.target(sh, 2 * kind + 1)
	return Sides(
		kind=kind,
		targets=(h, a),
		ev_team=(home[h.ev_game], away[a.ev_game]),
		ev_opp=(away[h.ev_game], home[a.ev_game]),
		seg_team=(home[sh.seg_game], away[sh.seg_game]),
		seg_opp=(away[sh.seg_game], home[sh.seg_game]),
		n_slots=n_slots,
	)


Parts = tuple[FloatArray, FloatArray, FloatArray, FloatArray]


def split(z: FloatArray, s: Sides) -> Parts:
	"""``z = [x_home, x_away, o, d]``."""
	n, k = s.n_x, s.n_slots
	return z[:n], z[n : 2 * n], z[2 * n : 2 * n + k], z[2 * n + k :]


def slow_mask(s: Sides) -> FloatArray:
	"""1.0 at the slow coefficients (``gamma``) of both targets in ``z``."""
	n_f = multitype.N_THETA + s.targets[0].n_fast
	one = np.zeros(s.n_x)
	one[n_f:] = 1.0
	return np.concatenate([one, one, np.zeros(2 * s.n_slots)])


def joint_nll(
	z: FloatArray, s: Sides, rho: float, kappa: float = 0.0
) -> tuple[float, FloatArray]:
	"""Per-game NLL of both sides plus ``rho * ||(o, d)||^2`` and
	``kappa * ||gamma||^2``, and its gradient."""
	xh, xa, o, d = split(z, s)
	grad = np.zeros_like(z)
	g_o, g_d = np.zeros(s.n_slots), np.zeros(s.n_slots)
	total = 0.0
	for i, x in enumerate((xh, xa)):
		tg = s.targets[i]
		off = (
			o[s.ev_team[i]] + d[s.ev_opp[i]],
			o[s.seg_team[i]] + d[s.seg_opp[i]],
		)
		value, gx, integral = multitype.nll_parts(x, tg, off)
		total += value
		grad[i * s.n_x : (i + 1) * s.n_x] = gx
		n_ev = np.ones(tg.n_events)
		g_o += np.bincount(s.seg_team[i], integral, s.n_slots) - np.bincount(
			s.ev_team[i], n_ev, s.n_slots
		)
		g_d += np.bincount(s.seg_opp[i], integral, s.n_slots) - np.bincount(
			s.ev_opp[i], n_ev, s.n_slots
		)
	r = z[2 * s.n_x :]
	grad[2 * s.n_x :] = np.concatenate([g_o, g_d]) / s.n_games + 2 * rho * r
	total += rho * float(r @ r)
	if kappa:
		g = z * slow_mask(s)
		grad += 2 * kappa * g
		total += kappa * float(g @ g)
	return total, grad


def start_point(s: Sides) -> FloatArray:
	xs = [multitype.start_point(t) for t in s.targets]
	return np.concatenate([*xs, np.zeros(2 * s.n_slots)])


def hessian_diag(z: FloatArray, s: Sides, rho: float, kappa: float = 0.0) -> FloatArray:
	"""Approximate diagonal of the Hessian of :func:`joint_nll` in ``z``."""
	xh, xa, o, d = split(z, s)
	hs, h_o, h_d = [], np.zeros(s.n_slots), np.zeros(s.n_slots)
	for i, x in enumerate((xh, xa)):
		off = (
			o[s.ev_team[i]] + d[s.ev_opp[i]],
			o[s.seg_team[i]] + d[s.seg_opp[i]],
		)
		h, integral = multitype.hessian_diag(x, s.targets[i], off)
		hs.append(h)
		h_o += np.bincount(s.seg_team[i], integral, s.n_slots)
		h_d += np.bincount(s.seg_opp[i], integral, s.n_slots)
	r = np.concatenate([h_o, h_d]) / s.n_games + 2 * rho
	return np.concatenate([*hs, r]) + 2 * kappa * slow_mask(s)


def fit(
	s: Sides,
	rho: float,
	z0: FloatArray | None = None,
	kappa: float = 0.0,
	maxiter: int = 2000,
) -> FloatArray:
	z0 = start_point(s) if z0 is None else z0
	return multitype.preconditioned(
		lambda z: joint_nll(z, s, rho, kappa),
		z0,
		hessian_diag(z0, s, rho, kappa),
		maxiter=maxiter,
	)


def loglik(z: FloatArray, s: Sides) -> float:
	"""Held-out log-likelihood per game (no penalty)."""
	return -joint_nll(z, s, 0.0)[0]


@dataclass(frozen=True)
class Model:
	"""Which excitation a fit uses; ``sources=()`` and no slow is the Poisson."""

	sources: tuple[int, ...] = ()
	slow_betas: tuple[float, ...] = ()
	slow_sources: tuple[int, ...] = field(default=SCORE_TYPES)


def _shared(
	data: PlayData,
	beta: float,
	model: Model,
	ids: pl.Series,
	gaps: ClockGaps | None,
) -> multitype.Shared:
	return multitype.shared_data(
		data,
		beta,
		model.sources,
		ids,
		slow_betas=model.slow_betas,
		slow_sources=model.slow_sources,
		gaps=gaps,
	)


# Work for forked workers: set before the pool starts, read by index in children
# (fork shares the big arrays copy-on-write instead of pickling them).
_JOBS: list[Any] = []


def _run(i: int) -> Any:  # noqa: ANN401
	fn, args = _JOBS[i]
	return fn(*args)


def _map(
	fn: Callable[..., Any], arg_list: Sequence[tuple[Any, ...]], n_jobs: int
) -> list[Any]:
	"""``[fn(*a) for a in arg_list]``, in forked worker processes if ``n_jobs > 1``."""
	if n_jobs <= 1 or len(arg_list) <= 1:
		return [fn(*a) for a in arg_list]
	_JOBS[:] = [(fn, a) for a in arg_list]
	try:
		with mp.get_context("fork").Pool(min(n_jobs, len(arg_list))) as pool:
			return pool.map(_run, range(len(arg_list)))
	finally:
		_JOBS.clear()


def _rho_path(
	s_fit: Sides, s_val: Sides, rhos: Sequence[float]
) -> list[dict[str, Any]]:
	rows, z = [], None
	for rho in sorted(rhos, reverse=True):  # strong to weak, warm-started
		z = fit(s_fit, rho, z)
		rows.append({"kind": KINDS[s_fit.kind], "rho": rho, "val_ll": loglik(z, s_val)})
	return rows


def choose_rho(  # noqa: PLR0913
	data: PlayData,
	rhos: Sequence[float],
	*,
	train_ids: pl.Series,
	kinds: Sequence[int] = ALL_KINDS,
	val_frac: float = 0.2,
	seed: int = 1,
	min_games: int = MIN_GAMES,
	n_jobs: int = 1,
) -> pl.DataFrame:
	"""Validation log-lik of the Poisson-plus-ratings model, per kind and ``rho``.

	Splits ``train_ids`` again so the test games are never touched.
	"""
	fit_ids, val_ids = split_games(train_ids, val_frac, seed)
	games = data.games.filter(pl.col("game_id").is_in(fit_ids.implode()))
	index = TeamIndex.build(games, min_games)
	sh_fit = _shared(data, 1.0, Model(), fit_ids, None)
	sh_val = _shared(data, 1.0, Model(), val_ids, None)
	jobs = [
		(sides(sh_fit, data.games, index, k), sides(sh_val, data.games, index, k), rhos)
		for k in kinds
	]
	return pl.DataFrame([r for rows in _map(_rho_path, jobs, n_jobs) for r in rows])


def best_rho(table: pl.DataFrame) -> dict[int, float]:
	"""Best validation ``rho`` for each kind of a :func:`choose_rho` table."""
	best = table.sort("val_ll", descending=True).unique("kind", keep="first")
	return {KINDS.index(k): float(r) for k, r in best.select("kind", "rho").iter_rows()}


def _fit_kind(s_tr: Sides, s_te: Sides, rho: float) -> tuple[FloatArray, float, float]:
	z = fit(s_tr, rho)
	return z, loglik(z, s_tr), loglik(z, s_te)


def evaluate(  # noqa: PLR0913
	data: PlayData,
	beta: float,
	models: dict[str, Model],
	rho: float | dict[int, float],
	*,
	kinds: Sequence[int] = ALL_KINDS,
	gaps: ClockGaps | None = None,
	test_frac: float = 0.2,
	seed: int = 0,
	min_games: int = MIN_GAMES,
	n_jobs: int = 1,
) -> tuple[pl.DataFrame, dict[tuple[str, int], FloatArray], TeamIndex]:
	"""Fit each model with ratings on the standard split, for each play kind.

	One row per (model, kind) with train and held-out log-lik per game; summing
	a model's rows over all kinds gives the likelihood of the whole
	play-by-play. Also returns each fitted ``z`` keyed by ``(model, kind)`` and
	the team index.
	"""
	train_ids, test_ids = split_games(data.games["game_id"], test_frac, seed)
	games = data.games.filter(pl.col("game_id").is_in(train_ids.implode()))
	index = TeamIndex.build(games, min_games)
	rhos = rho if isinstance(rho, dict) else dict.fromkeys(kinds, rho)
	rows, zs = [], {}
	for name, model in models.items():
		sh_tr = _shared(data, beta, model, train_ids, gaps)
		sh_te = _shared(data, beta, model, test_ids, gaps)
		jobs = [
			(
				sides(sh_tr, data.games, index, k),
				sides(sh_te, data.games, index, k),
				rhos[k],
			)
			for k in kinds
		]
		del sh_tr, sh_te
		for k, (z, ll_tr, ll_te) in zip(
			kinds, _map(_fit_kind, jobs, n_jobs), strict=True
		):
			zs[name, k] = z
			rows.append(
				{
					"model": name,
					"kind": KINDS[k],
					"rho": rhos[k],
					"train_ll": ll_tr,
					"test_ll": ll_te,
				}
			)
	return pl.DataFrame(rows), zs, index
