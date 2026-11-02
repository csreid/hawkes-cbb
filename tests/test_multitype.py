from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import approx_fprime

from hawkes_cbb import baseline, multitype
from hawkes_cbb.baseline import FloatArray
from hawkes_cbb.plays import PlayData
from hawkes_cbb.preprocess import Dataset
from helpers import synthetic_plays

SOURCES = (0, 1, 3, 4, 7)


def _params(n_alpha: int, seed: int) -> FloatArray:
	rng = np.random.default_rng(seed)
	x = rng.normal(-4.5, 0.1, multitype.N_THETA + n_alpha)
	x[baseline.N_BINS : multitype.N_THETA] = rng.normal(0, 0.1, 2)
	x[multitype.N_THETA :] = rng.normal(0, 0.4, n_alpha)
	return x


def test_excitation_recursion_matches_brute_force() -> None:
	data = synthetic_plays(n_games=3, seed=1)
	beta = 0.07
	sh = multitype.shared_data(data, beta, SOURCES)
	plays = data.plays.sort("game_id", "t")
	game = plays["game_id"].to_numpy()
	t = plays["t"].to_numpy()
	ty = plays["type"].to_numpy()
	for k in (0, 5, 40, len(t) - 1):
		past = (game == game[k]) & (t < t[k])
		for c, src in enumerate(SOURCES):
			expect = np.exp(-beta * (t[k] - t[past & (ty == src)])).sum()
			assert np.isclose(sh.ev_s[k, c], expect)


def test_piece_excitation_matches_brute_force() -> None:
	data = synthetic_plays(n_games=2, seed=2)
	beta = 0.05
	sh = multitype.shared_data(data, beta, SOURCES)
	g = 1
	plays = data.plays.filter(pl.col("game_id") == g).sort("t")
	t, ty = plays["t"].to_numpy(), plays["type"].to_numpy()
	idx = np.flatnonzero(sh.seg_game == g)
	starts = np.concatenate([[0.0], np.cumsum(sh.seg_len[idx])[:-1]])
	for i in idx[:: max(1, len(idx) // 10)]:
		start = starts[i - idx[0]]
		past = t <= start + 1e-9
		for c, src in enumerate(SOURCES):
			expect = np.exp(-beta * (start - t[past & (ty == src)])).sum()
			assert np.isclose(sh.seg_s[i, c], expect)


def test_gradient_matches_finite_differences() -> None:
	sh = multitype.shared_data(synthetic_plays(n_games=8, seed=3), 0.1, SOURCES)
	d = multitype.target(sh, 0)
	x = _params(len(SOURCES), 1)

	def value(v: FloatArray) -> float:
		return multitype.nll(v, d)[0]

	_, grad = multitype.nll(x, d)
	assert np.allclose(grad, approx_fprime(x, value, 1e-7), rtol=1e-4, atol=1e-6)


@dataclass(frozen=True)
class _Game:
	t: FloatArray
	kind: np.ndarray
	signed: FloatArray  # signed points of each play (home positive)


def _log_rate(
	q: FloatArray,
	g: _Game,
	params: tuple[FloatArray, FloatArray, float, bool],
	*,
	strict: bool,
) -> FloatArray:
	"""Target log-intensity at times ``q`` by direct summation over the game's plays."""
	theta, alpha, beta, home = params
	dt = q[:, None] - g.t[None, :]
	past = dt > 0 if strict else dt >= 0
	eta = np.zeros(len(q))
	for c, src in enumerate(SOURCES):
		decay = past * (g.kind == src)[None, :] * np.exp(-beta * np.maximum(dt, 0))
		eta += alpha[c] * decay.sum(1)
	m = (past * g.signed[None, :]).sum(1) * (1 if home else -1)
	lead = np.clip(m, -30, 30) / baseline.MARGIN_SCALE
	bins = np.minimum(q // baseline.BIN_SECONDS, baseline.N_REG_BINS).astype(int)
	base = theta[bins] + theta[baseline.N_BINS] * lead
	return np.asarray(base + theta[baseline.N_BINS + 1] * lead**2 + eta)


def _brute_force(data: PlayData, x: FloatArray, beta: float, ty: int) -> float:
	params = (x[: multitype.N_THETA], x[multitype.N_THETA :], beta, ty % 2 == 0)
	step = 0.01
	grid = np.arange(0.0, 2400.0, step) + step / 2
	total = 0.0
	for gid in data.games["game_id"].to_list():
		rows = data.plays.filter(pl.col("game_id") == gid).sort("t")
		kind = rows["type"].to_numpy()
		sign = np.where(kind % 2 == 0, 1, -1) * rows["points"].to_numpy()
		g = _Game(rows["t"].to_numpy(), kind, sign.astype(np.float64))
		at_events = _log_rate(g.t[kind == ty], g, params, strict=True).sum()
		total += (
			at_events - np.exp(_log_rate(grid, g, params, strict=False)).sum() * step
		)
	return float(total)


def test_likelihood_matches_numerical_integration() -> None:
	data = synthetic_plays(n_games=2, seed=4)
	beta = 0.2
	sh = multitype.shared_data(data, beta, SOURCES)
	for ty in (0, 1):
		d = multitype.target(sh, ty)
		x = _params(len(SOURCES), 5 + ty)
		ours = -multitype.nll(x, d)[0] * d.n_games
		assert np.isclose(ours, _brute_force(data, x, beta, ty), rtol=2e-3)


def test_zero_alpha_recovers_baseline() -> None:
	data = synthetic_plays(n_games=8, seed=6)
	sh = multitype.shared_data(data, 0.1, SOURCES)
	d = multitype.target(sh, 0)
	plays = data.plays
	scores = plays.filter(pl.col("type") < 2).with_columns(
		pl.when(pl.col("type") == 0)
		.then(pl.lit("home"))
		.otherwise(pl.lit("away"))
		.alias("side")
	)
	old = Dataset(
		games=data.games,
		events=scores.select(
			"game_id", "season", "side", "points", "period", "t", "margin"
		),
	)
	b = baseline.side_data(old, "home")
	theta = baseline.fit("time+margin", b)
	x = np.concatenate([theta, np.zeros(len(SOURCES))])
	assert np.isclose(
		-multitype.nll(x, d)[0] * d.n_games, baseline.loglik(theta, "time+margin", b)
	)
