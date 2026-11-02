"""Baseline (no self-excitation) Poisson models for home/away scoring.

Each side scores at rate ``mu(t, m) = exp(a[bin(t)] + b1 * c + b2 * c**2)``
where ``c`` is the side's own lead, clipped and scaled. The rate is constant
between scores (the lead only changes at scores, and ``bin`` is piecewise
constant), so the integrated intensity is an exact sum over segments and the
log-likelihood is concave. These are the reference models that any Hawkes fit
has to beat on held-out games.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import polars as pl
from scipy.optimize import minimize

from hawkes_cbb.preprocess import REGULATION_SECONDS, Dataset

BIN_SECONDS = 120
N_REG_BINS = REGULATION_SECONDS // BIN_SECONDS
N_BINS = N_REG_BINS + 1  # last bin is all overtime
MARGIN_CLIP = 30.0
MARGIN_SCALE = 10.0

Side = Literal["home", "away"]
Model = Literal["constant", "time", "time+margin"]
MODELS: tuple[Model, ...] = ("constant", "time", "time+margin")

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class SideData:
	"""Events and exposure segments for one side, in model coordinates."""

	ev_bin: IntArray
	ev_lead: FloatArray
	seg_bin: IntArray
	seg_lead: FloatArray
	seg_len: FloatArray

	@property
	def n_events(self) -> int:
		return len(self.ev_bin)


def _bin(t: pl.Expr) -> pl.Expr:
	return (
		pl.when(t >= REGULATION_SECONDS)
		.then(N_REG_BINS)
		.otherwise((t // BIN_SECONDS).cast(pl.Int64))
	)


def _scaled_lead(margin: FloatArray, side: Side) -> FloatArray:
	lead = margin if side == "home" else -margin
	return np.clip(lead, -MARGIN_CLIP, MARGIN_CLIP) / MARGIN_SCALE


def segments(games: pl.DataFrame, events: pl.DataFrame) -> pl.DataFrame:
	"""Intervals on which the home-minus-away margin and time bin are constant.

	Columns: ``game_id, bin, margin, length, start, prev``. Within each game the
	lengths sum to the game's duration. ``start`` is the segment's start time and
	``prev`` the row index (in ``events`` sorted by ``game_id, t``) of the score
	that began the interval, or -1 for the opening segment of a game.
	"""
	events = events.sort("game_id", "t").with_row_index("ev_idx")
	signed = (
		pl.when(pl.col("side") == "home")
		.then(pl.col("points"))
		.otherwise(-pl.col("points"))
	)
	durations = games.select("game_id", "duration")
	# One row per segment start: tip-off (margin 0), then each score.
	seg = (
		pl.concat(
			[
				durations.select(
					"game_id",
					pl.lit(0.0).alias("t0"),
					pl.lit(0, dtype=pl.Int64).alias("margin"),
					pl.lit(-1, dtype=pl.Int64).alias("prev"),
				),
				events.join(durations, on="game_id").select(
					"game_id",
					pl.col("t").alias("t0"),
					(pl.col("margin") + signed).cast(pl.Int64).alias("margin"),
					pl.col("ev_idx").cast(pl.Int64).alias("prev"),
				),
			]
		)
		.sort("game_id", "t0")
		.join(durations, on="game_id")
		.with_columns(
			pl.col("t0")
			.shift(-1)
			.over("game_id")
			.fill_null(pl.col("duration"))
			.alias("t1")
		)
	)

	# Split each segment at the time-bin edges it crosses.
	first = _bin(pl.col("t0"))
	last = _bin(pl.col("t1") - 1e-9)
	lo = (
		pl.when(pl.col("bin") == N_REG_BINS)
		.then(float(REGULATION_SECONDS))
		.otherwise(pl.col("bin") * BIN_SECONDS)
	)
	hi = (
		pl.when(pl.col("bin") == N_REG_BINS)
		.then(float("inf"))
		.otherwise((pl.col("bin") + 1) * BIN_SECONDS)
	)
	return (
		seg.with_columns(pl.int_ranges(first, last + 1).alias("bin"))
		.explode("bin")
		.with_columns(pl.max_horizontal(pl.col("t0"), lo).alias("start"))
		.with_columns(
			(pl.min_horizontal(pl.col("t1"), hi) - pl.col("start")).alias("length")
		)
		.filter(pl.col("length") > 0)
		.select("game_id", "bin", "margin", "length", "start", "prev")
	)


def side_data(data: Dataset, side: Side, game_ids: pl.Series | None = None) -> SideData:
	"""Arrays for ``side``, optionally restricted to a subset of games."""
	games, events = data.games, data.events
	if game_ids is not None:
		games = games.filter(pl.col("game_id").is_in(game_ids.implode()))
		events = events.filter(pl.col("game_id").is_in(game_ids.implode()))
	seg = segments(games, events)
	ev = events.filter(pl.col("side") == side).with_columns(
		_bin(pl.col("t")).alias("bin")
	)
	return SideData(
		ev_bin=ev["bin"].to_numpy().astype(np.int64),
		ev_lead=_scaled_lead(ev["margin"].to_numpy().astype(np.float64), side),
		seg_bin=seg["bin"].to_numpy().astype(np.int64),
		seg_lead=_scaled_lead(seg["margin"].to_numpy().astype(np.float64), side),
		seg_len=seg["length"].to_numpy().astype(np.float64),
	)


def _n_params(model: Model) -> int:
	return {"constant": 1, "time": N_BINS, "time+margin": N_BINS + 2}[model]


def _log_rate(
	theta: FloatArray, model: Model, bin_: IntArray, lead: FloatArray
) -> FloatArray:
	if model == "constant":
		return np.full(len(bin_), theta[0])
	out = theta[:N_BINS][bin_]
	if model == "time+margin":
		out = out + theta[N_BINS] * lead + theta[N_BINS + 1] * lead**2
	return out


def loglik(theta: FloatArray, model: Model, d: SideData) -> float:
	"""Point-process log-likelihood: sum log mu at events minus integral of mu."""
	log_ev = _log_rate(theta, model, d.ev_bin, d.ev_lead)
	rate_seg = np.exp(_log_rate(theta, model, d.seg_bin, d.seg_lead))
	return float(log_ev.sum() - (d.seg_len * rate_seg).sum())


def fit(model: Model, d: SideData) -> FloatArray:
	"""Maximum-likelihood parameters (L-BFGS on the concave log-likelihood)."""
	total_time = float(d.seg_len.sum())
	theta0 = np.zeros(_n_params(model))
	theta0[: N_BINS if model != "constant" else 1] = np.log(d.n_events / total_time)

	def nll(theta: FloatArray) -> tuple[float, FloatArray]:
		w = d.seg_len * np.exp(_log_rate(theta, model, d.seg_bin, d.seg_lead))
		grad = np.zeros_like(theta)
		if model == "constant":
			grad[0] = w.sum() - d.n_events
		else:
			grad[:N_BINS] = np.bincount(
				d.seg_bin, weights=w, minlength=N_BINS
			) - np.bincount(d.ev_bin, minlength=N_BINS)
			if model == "time+margin":
				grad[N_BINS] = (w * d.seg_lead).sum() - d.ev_lead.sum()
				grad[N_BINS + 1] = (w * d.seg_lead**2).sum() - (d.ev_lead**2).sum()
		return -loglik(theta, model, d), grad

	res = minimize(nll, theta0, jac=True, method="L-BFGS-B")
	if not res.success:
		raise RuntimeError(f"{model} fit did not converge: {res.message}")
	return np.asarray(res.x, dtype=np.float64)


def split_games(
	game_ids: pl.Series, test_frac: float = 0.2, seed: int = 0
) -> tuple[pl.Series, pl.Series]:
	"""Random train/test partition of games (by game, never by event)."""
	ids = np.sort(game_ids.unique().to_numpy())
	mask = np.random.default_rng(seed).random(len(ids)) < test_frac
	name = game_ids.name
	return pl.Series(name, ids[~mask]), pl.Series(name, ids[mask])


def evaluate(data: Dataset, test_frac: float = 0.2, seed: int = 0) -> pl.DataFrame:
	"""Held-out log-likelihood per game for each baseline, summed over sides."""
	train_ids, test_ids = split_games(data.games["game_id"], test_frac, seed)
	rows: list[dict[str, float | str]] = []
	sides: tuple[Side, ...] = ("home", "away")
	train = {s: side_data(data, s, train_ids) for s in sides}
	test = {s: side_data(data, s, test_ids) for s in sides}
	for model in MODELS:
		fits = {s: fit(model, train[s]) for s in sides}
		ll = sum(loglik(fits[s], model, test[s]) for s in sides)
		rows.append(
			{
				"model": model,
				"test_ll_per_game": ll / len(test_ids),
				"test_ll_per_event": ll / sum(test[s].n_events for s in sides),
			}
		)
	return pl.DataFrame(rows)
