import numpy as np
import polars as pl
import pytest
from scipy.optimize import approx_fprime

from hawkes_cbb import baseline, hawkes
from hawkes_cbb.baseline import FloatArray, segments
from hawkes_cbb.preprocess import Dataset
from helpers import synthetic as _synthetic
from helpers import with_timeouts as _with_timeouts


def test_recursion_matches_brute_force() -> None:
	d = _synthetic(n_games=3)
	events = d.events.sort("game_id", "t")
	beta = 0.07
	s = hawkes.excitation_at_events(events, beta)
	g = events.filter(pl.col("game_id") == 1)
	t = g["t"].to_numpy()
	away = (g["side"] == "away").to_numpy()
	n0 = events.filter(pl.col("game_id") == 0).height
	for k in (0, 5, len(t) - 1):
		past = np.arange(len(t)) < k
		for j, is_j in enumerate((~away, away)):
			expect = np.exp(-beta * (t[k] - t[past & is_j])).sum()
			assert np.isclose(s[n0 + k, j], expect)


def test_segment_excitation_matches_brute_force() -> None:
	d = _synthetic(n_games=2)
	beta = 0.05
	events = d.events.sort("game_id", "t")
	s_ev = hawkes.excitation_at_events(events, beta)
	seg = segments(d.games, events)
	s0 = hawkes.excitation_at_segments(events, s_ev, seg, beta)
	g = events.filter(pl.col("game_id") == 1)
	t = g["t"].to_numpy()
	away = (g["side"] == "away").to_numpy()
	rows = np.flatnonzero((seg["game_id"] == 1).to_numpy())
	for r in rows[:: max(1, len(rows) // 8)]:
		start = seg["start"][int(r)]
		past = t <= start  # a segment starting at a score includes that score
		for j, is_j in enumerate((~away, away)):
			expect = np.exp(-beta * (start - t[past & is_j])).sum()
			assert np.isclose(s0[r, j], expect)


def test_kernel_integral_matches_quadrature() -> None:
	rng = np.random.default_rng(3)
	c = np.concatenate([rng.uniform(-8, 8, 20), [0.0, 1e-9, -3.0, 3.0, 3.5]])
	length = rng.uniform(0.05, 60.0, len(c))
	beta = 0.2
	f, df = hawkes.kernel_integral(c, np.exp(-beta * length))
	for ci, li, fi, dfi in zip(c, length, f, df, strict=True):
		s = np.linspace(0.0, li, 200001)
		direct = np.trapezoid(np.exp(ci * np.exp(-beta * s)), s) * beta
		assert np.isclose(fi, direct, rtol=1e-5, atol=1e-8)
		x = np.exp(-beta * s)
		dc = np.trapezoid(x * np.exp(ci * x), s) * beta
		assert np.isclose(dfi, dc, rtol=1e-5, atol=1e-8)


def test_zero_alpha_recovers_baseline_loglik() -> None:
	d = _synthetic()
	train_ids, _ = baseline.split_games(d.games["game_id"])
	h = hawkes.hawkes_data(d, "home", 0.1)
	b = baseline.side_data(d, "home")
	theta = baseline.fit("time+margin", b)
	x = np.concatenate([theta, [0.0, 0.0]])
	assert np.isclose(
		hawkes.loglik_per_game(x, h) * h.n_games,
		baseline.loglik(theta, "time+margin", b),
	)
	assert len(train_ids) > 0


def test_gradient_matches_finite_differences() -> None:
	d = _synthetic()
	h = hawkes.hawkes_data(d, "home", 0.1)
	rng = np.random.default_rng(1)
	x = hawkes.baseline_start(h)
	x[hawkes.N_THETA :] = rng.uniform(-0.2, 0.2, size=2)
	_, grad = hawkes.nll(x, h)

	def value(v: FloatArray) -> float:
		return hawkes.nll(v, h)[0]

	num = approx_fprime(x, value, 1e-7)
	assert np.allclose(grad, num, rtol=1e-4, atol=1e-6)


def test_prox_matches_lbfgs_at_zero_penalty() -> None:
	d = _synthetic()
	h = hawkes.hawkes_data(d, "away", 0.1)
	x_ref = hawkes.fit_lbfgs(h)
	res = hawkes.fit_prox(h, rho=0.0, max_iter=20000)
	assert abs(res.objective - hawkes.nll(x_ref, h)[0]) < 1e-4


def test_l1_shrinks_alpha() -> None:
	d = _synthetic()
	h = hawkes.hawkes_data(d, "home", 0.1)
	small = hawkes.fit_prox(h, rho=0.0, max_iter=5000).x[hawkes.N_THETA :]
	big = hawkes.fit_prox(h, rho=10.0, max_iter=5000).x[hawkes.N_THETA :]
	assert np.abs(big).sum() <= np.abs(small).sum()
	assert np.allclose(big, 0.0)


def test_soft_threshold() -> None:
	out = hawkes.soft_threshold(np.array([-2.0, -0.5, 0.0, 0.5, 2.0]), 1.0)
	assert out.tolist() == [-1.0, 0.0, 0.0, 0.0, 1.0]


def _log_lambda(
	t: FloatArray,
	ev: pl.DataFrame,
	params: tuple[FloatArray, FloatArray, tuple[float, ...], FloatArray, bool],
	*,
	strict: bool,
) -> FloatArray:
	"""Home-side log-intensity at times ``t`` by direct summation over events."""
	theta, alpha, betas, breaks, fast_gapped = params  # breaks: rows of (time, gap)
	t_ev = ev["t"].to_numpy()
	is_away = (ev["side"] == "away").to_numpy()
	signed = np.where(is_away, -1, 1) * ev["points"].to_numpy()
	dt = t[:, None] - t_ev[None, :]
	past = dt > 0 if strict else dt >= 0

	def decay_time(x: FloatArray) -> FloatArray:
		return np.asarray(
			x + (breaks[None, :, 1] * (breaks[None, :, 0] <= x[:, None])).sum(1)
		)

	dtau = np.maximum(decay_time(t)[:, None] - decay_time(t_ev)[None, :], 0.0)
	eta = np.zeros(len(t))
	for k, beta in enumerate(betas):
		span = dtau if (k > 0 or fast_gapped) else np.maximum(dt, 0.0)
		decay = past * np.exp(-beta * span)
		for j, src in enumerate((~is_away, is_away)):
			eta += alpha[k, j] * (decay * src[None, :]).sum(axis=1)
	lead = (
		np.clip((past * signed[None, :]).sum(axis=1), -30, 30) / baseline.MARGIN_SCALE
	)
	bin_ = np.minimum(t // baseline.BIN_SECONDS, baseline.N_REG_BINS).astype(int)
	base = theta[bin_] + theta[baseline.N_BINS] * lead
	return np.asarray(base + theta[baseline.N_BINS + 1] * lead**2 + eta)


def _brute_force_loglik(
	d: Dataset,
	x: FloatArray,
	betas: tuple[float, ...],
	gaps: hawkes.ClockGaps | None = None,
) -> float:
	"""Home-side log-likelihood by direct summation and midpoint integration."""
	theta, alpha = x[: hawkes.N_THETA], x[hawkes.N_THETA :].reshape(len(betas), 2)
	step = 0.01
	grid = np.arange(0.0, 2400.0, step) + step / 2
	total = 0.0
	for g in d.games["game_id"].to_list():
		ev = d.events.filter(pl.col("game_id") == g).sort("t")
		brk = np.zeros((0, 2))
		if gaps is not None:
			stops = d.timeouts.filter(pl.col("game_id") == g)
			table = hawkes.build_breaks(
				d.games.filter(pl.col("game_id") == g), stops, gaps
			)
			brk = table.select("t", "gap").to_numpy()
		params = (theta, alpha, betas, brk, gaps is not None and gaps.apply_to_fast)
		lam = np.exp(_log_lambda(grid, ev, params, strict=False))
		home_t = ev.filter(pl.col("side") == "home")["t"].to_numpy()
		at_events = _log_lambda(home_t, ev, params, strict=True)
		total += at_events.sum() - lam.sum() * step
	return float(total)


def test_two_timescale_likelihood_matches_brute_force() -> None:
	d = _synthetic(n_games=2, seed=5)
	betas = (0.4, 0.03)
	rng = np.random.default_rng(2)
	x = np.concatenate([rng.normal(-4.5, 0.1, hawkes.N_THETA), rng.normal(0, 0.3, 4)])
	x[baseline.N_BINS : hawkes.N_THETA] = rng.normal(0, 0.1, 2)
	h = hawkes.hawkes_data(d, "home", betas, max_piece=2.0)
	ours = hawkes.loglik_per_game(x, h) * h.n_games
	assert np.isclose(ours, _brute_force_loglik(d, x, betas), rtol=2e-3)


def test_two_timescale_gradient() -> None:
	d = _synthetic()
	h = hawkes.hawkes_data(d, "away", (0.3, 0.02))
	rng = np.random.default_rng(4)
	x = hawkes.baseline_start(h)
	x[hawkes.N_THETA :] = rng.uniform(-0.3, 0.3, size=4)
	_, grad = hawkes.nll(x, h)

	def value(v: FloatArray) -> float:
		return hawkes.nll(v, h)[0]

	assert np.allclose(grad, approx_fprime(x, value, 1e-7), rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("apply_to_fast", [False, True])
def test_likelihood_with_gaps_matches_brute_force(apply_to_fast: bool) -> None:
	d = _with_timeouts(_synthetic(n_games=2, seed=8))
	betas = (0.4, 0.03)
	gaps = hawkes.ClockGaps(
		half=300.0, tv=90.0, short=20.0, regular=45.0, apply_to_fast=apply_to_fast
	)
	rng = np.random.default_rng(6)
	x = np.concatenate([rng.normal(-4.5, 0.1, hawkes.N_THETA), rng.normal(0, 0.3, 4)])
	h = hawkes.hawkes_data(d, "home", betas, max_piece=2.0, gaps=gaps)
	ours = hawkes.loglik_per_game(x, h) * h.n_games
	assert np.isclose(ours, _brute_force_loglik(d, x, betas, gaps), rtol=2e-3)
	# and the gaps matter: ignoring them changes the likelihood
	h0 = hawkes.hawkes_data(d, "home", betas, max_piece=2.0)
	assert not np.isclose(hawkes.loglik_per_game(x, h0) * h0.n_games, ours, rtol=1e-4)


def test_break_cut_preserves_length_and_splits() -> None:
	d = _with_timeouts(_synthetic(n_games=4, seed=9))
	gaps = hawkes.ClockGaps()
	index = hawkes.BreakIndex.build(
		d.games, hawkes.build_breaks(d.games, d.timeouts, gaps)
	)
	seg = segments(d.games, d.events)
	cut = index.cut(seg)
	assert cut.height > seg.height
	totals = cut.group_by("game_id").agg(pl.col("length").sum()).sort("game_id")
	assert np.allclose(totals["length"].to_numpy(), 2400.0)
	# no break lies strictly inside any piece
	for g, times in d.timeouts.group_by("game_id"):
		pieces = cut.filter(pl.col("game_id") == g[0])
		start, end = (
			pieces["start"].to_numpy(),
			(pieces["start"] + pieces["length"]).to_numpy(),
		)
		for b in [*times["t"].to_list(), 1200.0]:
			assert not ((start < b) & (b < end)).any()


def test_build_breaks_overtime_and_gap_lookup() -> None:
	games = pl.DataFrame(
		{"game_id": [1, 2], "duration": [3000.0, 2400.0], "n_periods": [4, 2]}
	)
	timeouts = pl.DataFrame({"game_id": [1], "kind": ["ShortTimeOut"], "t": [100.0]})
	gaps = hawkes.ClockGaps(half=900.0, overtime=120.0, short=30.0)
	b = hawkes.build_breaks(games, timeouts, gaps)
	assert b.filter(pl.col("game_id") == 1)["t"].to_list() == [
		100.0,
		1200.0,
		2400.0,
		2700.0,
	]
	assert b.filter(pl.col("game_id") == 2)["t"].to_list() == [1200.0]
	index = hawkes.BreakIndex.build(games, b)
	ids = np.array([1, 1, 1, 2, 2])
	t = np.array([50.0, 100.0, 1500.0, 1199.0, 1300.0])
	assert index.gap_through(ids, t).tolist() == [0.0, 30.0, 930.0, 0.0, 900.0]
