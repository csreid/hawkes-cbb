"""The ratings objective (:func:`hawkes_cbb.ratings.joint_nll`) in JAX, for GPUs.

The objective is a few matrix-vector products, an ``exp`` and some sums over
every piece of every game, so a GPU evaluates it far faster than numpy on one
core. Features are computed by :mod:`hawkes_cbb.multitype` as usual; this
module moves them to the device (the shared per-piece arrays once, then each
kind's small arrays) and gives the value and gradient (by autodiff) to the
same preconditioned L-BFGS-B as :func:`hawkes_cbb.ratings.fit`, which runs on
the host on a vector of a few hundred numbers.

Needs the ``jax`` extra (``uv sync --extra jax``; on an NVIDIA machine install
``jax[cuda12]``). Runs in float64: on GPUs with slow float64 (most consumer
cards) it is still correct, just slower than on data-centre cards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from hawkes_cbb import multitype, ratings
from hawkes_cbb.baseline import N_BINS, FloatArray
from hawkes_cbb.hawkes import SERIES_MAX_C, SERIES_TERMS

jax.config.update("jax_enable_x64", True)

_COEF = tuple(1.0 / (k * math.factorial(k)) for k in range(SERIES_TERMS, 0, -1))


def _ein(z: jax.Array) -> jax.Array:
	"""``sum_{k>=1} z^k / (k k!)`` by Horner's rule (as in :mod:`hawkes_cbb.hawkes`)."""
	acc = jnp.full_like(z, _COEF[0])
	for a in _COEF[1:]:
		acc = acc * z + a
	return acc * z


_EULER = 0.5772156649015329
EI_SERIES_TERMS = 150  # enough for x <= 40, where the terms peak near k = x
EI_CF_TERMS = 40  # continued fraction for E1(x), x >= 3
EI_ASYMPTOTIC_TERMS = 40  # for x > 40, where k! / x^k is still shrinking


@jax.custom_jvp
def ei(x: jax.Array) -> jax.Array:
	"""The exponential integral ``Ei(x)`` for real ``x != 0``, with fixed work per
	element: a continued fraction for ``E1(-x)`` below -3, the power series up to
	40, and the asymptotic series above. (``jax.scipy.special.expi`` goes through
	the general ``expn(n, x)``, whose convergence loops and all-branches
	``piecewise`` make it thousands of times slower on large arrays.)"""
	neg, big = x < -3.0, x > 40.0
	mid = ~neg & ~big
	# continued fraction: E1(y) = e^-y / (y + 1 - 1/(y + 3 - 4/(y + 5 - ...)))
	y = jnp.where(neg, -x, 3.0)
	f = jnp.zeros_like(y)
	for k in range(EI_CF_TERMS, 0, -1):
		f = k * k / (y + 2 * k + 1 - f)
	e_neg = -jnp.exp(-y) / (y + 1 - f)
	# series: Ei(x) = gamma + log|x| + sum_k x^k / (k k!)
	xm = jnp.where(mid, x, 1.0)
	term, total = jnp.ones_like(xm), jnp.zeros_like(xm)
	for k in range(1, EI_SERIES_TERMS + 1):
		term = term * xm / k
		total = total + term / k
	e_mid = _EULER + jnp.log(jnp.abs(xm)) + total
	# asymptotic: Ei(x) ~ e^x / x * sum_k k! / x^k
	xb = jnp.where(big, x, 41.0)
	term, total = jnp.ones_like(xb), jnp.ones_like(xb)
	for k in range(1, EI_ASYMPTOTIC_TERMS):
		term = term * k / xb
		total = total + term
	e_big = jnp.exp(xb) / xb * total
	return jnp.where(neg, e_neg, jnp.where(big, e_big, e_mid))


@ei.defjvp
def _ei_jvp(primals: tuple[jax.Array], tangents: tuple[jax.Array]) -> Any:  # noqa: ANN401
	(x,), (dx,) = primals, tangents
	return ei(x), jnp.exp(x) / x * dx


def kernel_integral(c: jax.Array, u: jax.Array) -> jax.Array:
	"""``F(c, u) = int_u^1 e^{c x} / x dx``: the series for ``|c| <= 3``, the
	exponential integral otherwise. Each branch sees only safe inputs, so the
	unused one cannot put a NaN into the gradient."""
	small = jnp.abs(c) <= SERIES_MAX_C
	cs = jnp.where(small, c, 0.0)
	cb = jnp.where(small, 2.0 * SERIES_MAX_C, c)
	series = _ein(cs) - _ein(cs * u) - jnp.log(u)
	big = ei(cb) - ei(cb * u)
	return jnp.where(small, series, big)


@dataclass(frozen=True)
class Device:
	"""A kind's features on the device: ``shared`` (per piece, the same for
	every kind) and ``sides`` (per target)."""

	shared: dict[str, jax.Array]
	sides: tuple[dict[str, jax.Array], dict[str, jax.Array]]
	n_x: int
	n_fast: int
	n_slots: int
	n_games: int
	beta: float


def put_shared(sh: multitype.Shared) -> dict[str, jax.Array]:
	"""The per-piece features every kind uses; put them once and reuse them."""
	return {
		"seg_bin": jnp.asarray(sh.seg_bin),
		"seg_s": jnp.asarray(sh.seg_s),
		"seg_r": jnp.asarray(sh.seg_r),
		"seg_u": jnp.asarray(sh.seg_u),
	}


def put(s: ratings.Sides, shared: dict[str, jax.Array]) -> Device:
	sides = []
	for i, tg in enumerate(s.targets):
		sides.append(
			{
				"ev_bin": jnp.asarray(tg.ev_bin),
				"ev_lead": jnp.asarray(tg.ev_lead),
				"ev_s": jnp.asarray(tg.ev_s),
				"ev_r": jnp.asarray(tg.ev_r),
				"ev_team": jnp.asarray(s.ev_team[i]),
				"ev_opp": jnp.asarray(s.ev_opp[i]),
				"seg_lead": jnp.asarray(tg.seg_lead),
				"seg_team": jnp.asarray(s.seg_team[i]),
				"seg_opp": jnp.asarray(s.seg_opp[i]),
			}
		)
	tg = s.targets[0]
	return Device(
		shared=shared,
		sides=(sides[0], sides[1]),
		n_x=s.n_x,
		n_fast=tg.n_fast,
		n_slots=s.n_slots,
		n_games=s.n_games,
		beta=float(tg.shared.beta),
	)


def _side_nll(  # noqa: PLR0913, PLR0917
	x: jax.Array,
	o: jax.Array,
	d: jax.Array,
	sh: dict[str, Any],
	sd: dict[str, Any],
	dev: Device,
) -> jax.Array:
	n_t = multitype.N_THETA
	theta, alpha, gamma = x[:n_t], x[n_t : n_t + dev.n_fast], x[n_t + dev.n_fast :]
	b1, b2 = theta[N_BINS], theta[N_BINS + 1]
	eta = (
		theta[sd["ev_bin"]]
		+ b1 * sd["ev_lead"]
		+ b2 * sd["ev_lead"] ** 2
		+ sd["ev_s"] @ alpha
		+ sd["ev_r"] @ gamma
		+ o[sd["ev_team"]]
		+ d[sd["ev_opp"]]
	)
	a = (
		theta[sh["seg_bin"]]
		+ b1 * sd["seg_lead"]
		+ b2 * sd["seg_lead"] ** 2
		+ sh["seg_r"] @ gamma
		+ o[sd["seg_team"]]
		+ d[sd["seg_opp"]]
	)
	f = kernel_integral(sh["seg_s"] @ alpha, sh["seg_u"])
	return -eta.sum() + (jnp.exp(a) * f).sum() / dev.beta


def joint_nll(z: jax.Array, dev: Device, rho: float, kappa: float = 0.0) -> jax.Array:
	"""As :func:`hawkes_cbb.ratings.joint_nll` (value only; use ``jax.grad``)."""
	n, k = dev.n_x, dev.n_slots
	o, d = z[2 * n : 2 * n + k], z[2 * n + k :]
	total = sum(
		_side_nll(z[i * n : (i + 1) * n], o, d, dev.shared, dev.sides[i], dev)
		for i in (0, 1)
	)
	value = total / dev.n_games + rho * jnp.sum(z[2 * n :] ** 2)
	slow = multitype.N_THETA + dev.n_fast
	g = jnp.concatenate([z[slow:n], z[n + slow : 2 * n]])
	return value + kappa * jnp.sum(g**2)


def objective(dev: Device, rho: float, kappa: float = 0.0) -> Any:  # noqa: ANN401
	"""``z -> (value, gradient)`` as numpy float64, for scipy. The device arrays
	are passed to the compiled function as arguments, not baked in as
	constants (which XLA compiles and runs far more slowly)."""
	meta = {k: getattr(dev, k) for k in ("n_x", "n_fast", "n_slots", "n_games", "beta")}

	def value(z: jax.Array, shared: dict[str, Any], sides: Any) -> jax.Array:  # noqa: ANN401
		return joint_nll(z, Device(shared, sides, **meta), rho, kappa)

	vg = jax.jit(jax.value_and_grad(value))

	def f(z: FloatArray) -> tuple[float, FloatArray]:
		v, grad = vg(jnp.asarray(z), dev.shared, dev.sides)
		return float(v), np.asarray(grad, dtype=np.float64)

	return f


def fit(  # noqa: PLR0913
	s: ratings.Sides,
	rho: float,
	z0: FloatArray | None = None,
	*,
	kappa: float = 0.0,
	maxiter: int = 2000,
	shared: dict[str, jax.Array] | None = None,
) -> FloatArray:
	"""As :func:`hawkes_cbb.ratings.fit`, with the objective on the device. Pass
	``shared`` (from :func:`put_shared`) to reuse the per-piece arrays across
	kinds."""
	z0 = ratings.start_point(s) if z0 is None else z0
	dev = put(s, put_shared(s.targets[0].shared) if shared is None else shared)
	return multitype.preconditioned(
		objective(dev, rho, kappa),
		z0,
		ratings.hessian_diag(z0, s, rho, kappa),
		maxiter=maxiter,
	)
