# Copyright 2026 Reflective
# SPDX-License-Identifier: Apache-2.0
"""Species mass is conserved in the tangent-linear coagulation step.

Coagulation rebuilds extensive masses as ``particles * mean mass``. A nearly
empty mode holds its mean mass (mass / number) constant in the derivative, so
each such product is differentiated by ``_ad.apportion``: the share of the
mode's particles it carries times the mode's own mass derivative, plus the
product rule's redistribution of the counts. Products whose counts sum to the
mode's number then have derivatives that sum to the mode's mass derivative,
above and below the hold. The loss split of ``coagulation._split_loss`` obeys
the same law for the particle budget. These tests pin both, for jvp and vjp.
"""
import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from m7_jax import _ad, coagulation
from m7_jax.constants import (
    HOLD_LOSS_RATE)
from tests.m7_case_space import _loguniform

ZMIN = coagulation.ZMIN_COAG


@contextlib.contextmanager
def _x64(enabled):
    previous = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", enabled)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


@pytest.fixture(autouse=True)
def _x64_on():
    """Float64 for the tight comparisons; the float32 tests switch it off themselves."""
    with _x64(True):
        yield


# --- _ad.apportion ---------------------------------------------------------------

VALUE_GRID = (0.0, 1e-38, 1e-30, 1e-12, 1e-9, 1e-6, 1.0, 1e4)


def _native(count, numerator, denominator, scale):
    return count * scale * (numerator / jnp.where(denominator > 0, denominator, 1.0))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_apportion_value_is_the_native_product_bitwise(dtype):
    n = jnp.asarray(VALUE_GRID, dtype)
    m = jnp.full_like(n, 3.7e5)
    count = 0.4 * n
    native = count * 1e12 * (m / jnp.where(n > 0, n, 1.0))
    out = _ad.apportion(native, m, count, n, 1e-9, 1e12)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(native))
    out_jit = jax.jit(lambda *a: _ad.apportion(*a, 1e-9, 1e12))(native, m, count, n)
    np.testing.assert_array_equal(np.asarray(out_jit), np.asarray(native))


def _plain(count, numerator, denominator, scale):
    return scale * count * (numerator / denominator)


def test_apportion_above_hold_matches_plain_autodiff():
    rng = np.random.default_rng(0)
    n = jnp.asarray(_loguniform(rng, 2e-9, 1e4, 40))
    m = jnp.asarray(_loguniform(rng, 1e-3, 1e8, 40))
    count = n * jnp.asarray(rng.uniform(0.0, 1.0, 40))
    tangents = tuple(jnp.asarray(rng.normal(size=40)) * s for s in (1e3, 1.0, 1e-2))

    def mine(m_, c_, n_):
        return _ad.apportion(_plain(c_, m_, n_, 2.0), m_, c_, n_, 1e-9, 2.0)

    def ref(m_, c_, n_):
        return _plain(c_, m_, n_, 2.0)

    primals = (m, count, n)
    np.testing.assert_allclose(jax.jvp(mine, primals, tangents)[1], jax.jvp(ref, primals, tangents)[1],
                               rtol=1e-12)
    ct = jnp.asarray(rng.normal(size=40))
    for a, b in zip(jax.vjp(mine, *primals)[1](ct), jax.vjp(ref, *primals)[1](ct)):
        np.testing.assert_allclose(a, b, rtol=1e-12)


@pytest.mark.parametrize("n_value", [0.0, 1e-38, 1e-12, 1e-9, 5e-10])
def test_apportion_at_and_below_hold_keeps_only_the_mass_derivative(n_value):
    n, m, count = jnp.asarray(n_value), jnp.asarray(4e3), jnp.asarray(0.25 * n_value)
    hold = 1e-9
    f = lambda m_, c_, n_: _ad.apportion(_native(c_, m_, n_, 1.0), m_, c_, n_, hold)  # noqa: E731
    jac = jax.jacfwd(f, argnums=(0, 1, 2))(m, count, n)
    expected = 0.25 if n_value > 0 else 0.0
    np.testing.assert_allclose(jac[0], expected, rtol=1e-12)
    assert float(jac[1]) == 0.0 and float(jac[2]) == 0.0
    assert all(np.isfinite(np.asarray(j)) for j in jax.grad(f, argnums=(0, 1, 2))(m, count, n))


def test_apportion_float32_derivatives_finite_for_huge_mass_tangent():
    with _x64(False):
        n = jnp.asarray([1.1e-10, 5e-10, 2e-9, 1e-5, 1.0, 0.0], jnp.float32)
        m = jnp.asarray([3e3, 1e5, 4e7, 1e9, 1e15, 7.0], jnp.float32)
        count = 0.5 * n
        f = lambda m_, c_, n_: _ad.apportion(_native(c_, m_, n_, 1.0), m_, c_, n_, 1e-9)  # noqa: E731
        d = (jnp.full_like(m, 1e31), jnp.ones_like(n), jnp.ones_like(n))
        tangent = jax.jit(lambda p, t: jax.jvp(f, p, t)[1])((m, count, n), d)
        assert np.isfinite(np.asarray(tangent)).all()
        out, pullback = jax.vjp(f, m, count, n)
        for c in jax.jit(pullback)(jnp.ones_like(out)):
            assert np.isfinite(np.asarray(c)).all()


def test_apportion_vjp_is_nan_free_for_a_masked_empty_reservoir():
    n = jnp.zeros(3)
    m = jnp.asarray([0.0, 1.0, 1e30])
    mask = jnp.asarray([True, False, False])

    def f(m_, c_, n_):
        native = _native(c_, m_, n_, 1.0)
        return jnp.where(mask, 0.0, _ad.apportion(native, m_, c_, n_, 1e-9))

    for c in jax.grad(lambda *a: f(*a).sum(), argnums=(0, 1, 2))(m, n, n):
        assert np.isfinite(np.asarray(c)).all()


# --- Loss split ----------------------------------------------------------------------

def _loss_split_case(n, seed):
    rng = np.random.default_rng(seed)
    total = _loguniform(rng, 1e-9, 1e4, n)
    a = _loguniform(rng, 1e-14, 1e-5, n)
    b = np.where(rng.uniform(size=n) < 0.8, _loguniform(rng, 1e-14, 1e-3, n), 0.0)
    loss = total * rng.uniform(0.0, 1.0, n)
    return tuple(jnp.asarray(v) for v in (total, a, b, loss))


def test_split_loss_value_is_the_native_quotient_bitwise():
    total, a, b, loss = _loss_split_case(400, 0)
    intra, inter = coagulation._split_loss(total, a, b, b >= ZMIN, loss)
    intra_rate, inter_rate = total * total * a, total * b
    rate = intra_rate + inter_rate
    safe = jnp.where(rate != 0, rate, 1.0)
    np.testing.assert_array_equal(np.asarray(intra),
                                  np.asarray(jnp.where(b >= ZMIN, loss * intra_rate / safe, loss)))
    np.testing.assert_array_equal(np.asarray(inter),
                                  np.asarray(jnp.where(b >= ZMIN, loss * inter_rate / safe, 0.0)))


def test_split_loss_derivatives_sum_to_the_loss_derivative():
    total, a, b, loss = _loss_split_case(400, 1)
    rate = total * total * a + total * b
    assert (rate <= HOLD_LOSS_RATE).any() and (rate > HOLD_LOSS_RATE).any()
    rng = np.random.default_rng(2)

    def parts(*args):
        return jnp.stack(coagulation._split_loss(args[0], args[1], args[2], args[2] >= ZMIN, args[3]))

    for _ in range(4):
        tangents = tuple(jnp.asarray(rng.normal(size=400)) * v * 0.1 for v in (total, a, b, loss))
        d_parts = jax.jvp(parts, (total, a, b, loss), tangents)[1]
        np.testing.assert_allclose(d_parts.sum(axis=0), tangents[3], rtol=1e-10, atol=1e-300)
    # vjp: a unit cotangent on both parts returns the loss's unit cotangent.
    pullback = jax.vjp(parts, total, a, b, loss)[1]
    grads = pullback(jnp.ones((2, 400)))
    np.testing.assert_allclose(grads[3], 1.0, rtol=1e-10)
    assert all(np.isfinite(np.asarray(g)).all() for g in grads)


