from __future__ import annotations

import numpy as np
import pytest
from scipy.special import expi

from hawkes_cbb import multitype, ratings
from hawkes_cbb.hawkes import kernel_integral
from helpers import synthetic_plays

jax = pytest.importorskip("jax")
jaxfit = pytest.importorskip("hawkes_cbb.jaxfit")

SOURCES = (0, 1, 3, 4, 7)


def _sides(n_games: int, seed: int) -> ratings.Sides:
	data = synthetic_plays(n_games=n_games, seed=seed)
	sh = multitype.shared_data(
		data,
		0.1,
		SOURCES,
		slow_betas=(0.01, 0.002),
		slow_sources=SOURCES,
	)
	return ratings.sides(sh, data.games, ratings.TeamIndex.build(data.games, 2))


def test_ei_matches_scipy() -> None:
	x = np.concatenate([-np.geomspace(1e-3, 600, 3000), np.geomspace(1e-3, 600, 3000)])
	got = np.asarray(jaxfit.ei(x))
	assert np.allclose(got, expi(x), rtol=1e-12, atol=0)
	grad = np.asarray(jax.vmap(jax.grad(jaxfit.ei))(x))
	assert np.allclose(grad, np.exp(x) / x, rtol=1e-12)


def test_kernel_integral_matches_numpy() -> None:
	rng = np.random.default_rng(0)
	c = np.concatenate([rng.normal(0, 2, 500), rng.normal(0, 8, 500), [0.0, 3.0, -3.0]])
	u = rng.uniform(0.05, 1.0, len(c))
	expect, _ = kernel_integral(c, u)
	got = np.asarray(jaxfit.kernel_integral(c, u))
	assert np.allclose(got, expect, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kappa", [0.0, 0.4])
def test_value_and_gradient_match_numpy(kappa: float) -> None:
	s = _sides(8, 3)
	rng = np.random.default_rng(4)
	z = ratings.start_point(s)
	z[: 2 * s.n_x] += rng.normal(0, 0.1, 2 * s.n_x)
	z[2 * s.n_x :] = rng.normal(0, 0.3, 2 * s.n_slots)
	expect, g_expect = ratings.joint_nll(z, s, 0.05, kappa)
	dev = jaxfit.put(s, jaxfit.put_shared(s.targets[0].shared))
	value, grad = jaxfit.objective(dev, 0.05, kappa)(z)
	assert np.isclose(value, expect, rtol=1e-12)
	assert np.allclose(grad, g_expect, rtol=1e-9, atol=1e-12)


def test_fit_follows_the_numpy_path() -> None:
	"""Same optimizer, same objective to round-off: the first iterations agree.
	(Later they drift apart along flat directions of this small problem, such
	as time bins without plays.)"""
	s = _sides(12, 5)
	z_np = ratings.fit(s, 0.05, kappa=0.1, maxiter=20)
	z_jx = jaxfit.fit(s, 0.05, kappa=0.1, maxiter=20)
	assert np.allclose(z_jx, z_np, atol=1e-9)
