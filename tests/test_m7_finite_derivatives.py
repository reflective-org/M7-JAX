# Copyright 2026 Reflective
# SPDX-License-Identifier: Apache-2.0
"""Derivatives of near-empty modes are finite in float32, values unchanged.

A mode that holds next to nothing has intensive properties (mean particle
mass, radius, density) whose derivative grows like 1/reservoir. The helpers in
``m7_jax._ad`` return the plain value and a derivative that is zero at and
below a physical hold; these tests pin both halves, for jvp and vjp under jit.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from m7_jax import _ad

# A volume/number/mass grid from exactly empty to ordinary.
EMPTY_GRID = (0.0, 1e-38, 1e-30, 1e-25, 1e-23, 1e-9, 1.0)


def _finite_derivatives(fn, *args):
    """All-ones jvp and vjp of ``fn`` in float32 under jit; both must be finite."""
    args = tuple(jnp.asarray(a, jnp.float32) for a in args)
    tangent = jax.jit(lambda *a: jax.jvp(fn, a, tuple(jnp.ones_like(x) for x in a))[1])(*args)
    out, pullback = jax.vjp(fn, *args)
    cotangent = jax.jit(pullback)(jnp.ones_like(out))
    return np.asarray(tangent), [np.asarray(c) for c in cotangent]


@pytest.mark.parametrize("hold", [None, 1e-20])
def test_cbrt_volume_value_and_derivative(hold):
    x = jnp.asarray(EMPTY_GRID + (-1.0,), jnp.float32)
    plain = jnp.where(x > 0, jnp.where(x > 0, x, 1.0) ** (1 / 3), jnp.where(x == 0, 0.0, jnp.nan))
    np.testing.assert_array_equal(_ad.cbrt_volume(x, hold), plain)
    xs = x[:-1]
    tangent, (cotangent,) = _finite_derivatives(lambda v: _ad.cbrt_volume(v, hold), xs)
    assert np.isfinite(tangent).all() and np.isfinite(cotangent).all()
    # Negative control: the plain cube root has an infinite derivative at 0.
    assert not np.isfinite(jax.jvp(lambda v: v ** (1 / 3), (xs[:1],), (jnp.ones(1),))[1]).all()
    if hold is not None:
        held = np.asarray(xs) <= hold
        assert (tangent[held] == 0).all() and (cotangent[held] == 0).all()
        assert (tangent[~held] > 0).all()


def test_cbrt_volume_matches_finite_difference_above_hold():
    x = jnp.asarray(2e-9, jnp.float32)
    g = jax.grad(lambda v: _ad.cbrt_volume(v, 1e-20))(x)
    h = 1e-3 * x
    fd = (_ad.cbrt_volume(x + h, 1e-20) - _ad.cbrt_volume(x - h, 1e-20)) / (2 * h)
    np.testing.assert_allclose(g, fd, rtol=2e-3)


@pytest.mark.parametrize("hold", [1e-6])
def test_div_value_and_derivative(hold):
    y = jnp.asarray(EMPTY_GRID, jnp.float32)
    safe = jnp.where(y > 0, y, 1.0)
    x = jnp.full_like(y, 3.0)
    np.testing.assert_array_equal(_ad.div(x, safe, hold), x / safe)
    tangent, (dx, dy) = _finite_derivatives(lambda a, b: _ad.div(a, b, hold), x, safe)
    assert np.isfinite(tangent).all() and np.isfinite(dx).all() and np.isfinite(dy).all()
    if hold is not None:
        held = np.asarray(safe) <= hold
        assert (tangent[held] == 0).all() and (dx[held] == 0).all() and (dy[held] == 0).all()


def test_div_hold_zero_denominator_has_finite_transpose():
    x = jnp.ones(3, jnp.float32)
    y = jnp.zeros(3, jnp.float32)
    _, (dx, dy) = _finite_derivatives(lambda a, b: _ad.div(a, b, 1e-6), x, y)
    assert (dx == 0).all() and (dy == 0).all()


@pytest.mark.parametrize("hold", [None, 1e-12])
def test_sqrt_value_and_derivative(hold):
    x = jnp.asarray(EMPTY_GRID, jnp.float32)
    # Subnormals are flushed to zero on CPU, so the value is compared on
    # normal numbers; the derivative check below covers the whole grid.
    normal = jnp.asarray([v for v in EMPTY_GRID if v == 0 or v >= 1e-30], jnp.float32)
    np.testing.assert_array_equal(_ad.sqrt(normal, hold), jnp.sqrt(normal))
    tangent, (cotangent,) = _finite_derivatives(lambda v: _ad.sqrt(v, hold), x)
    assert np.isfinite(tangent).all() and np.isfinite(cotangent).all()
    # Negative control: jnp.sqrt's derivative at 0 is infinite.
    assert not np.isfinite(jax.jvp(jnp.sqrt, (x[:1],), (jnp.ones(1),))[1]).all()


def test_hold_helpers_keep_value():
    x = jnp.asarray(EMPTY_GRID + (float("nan"),), jnp.float32)
    for held in (_ad.hold_below(x, 1e-20), _ad.hold_where(x, x <= 1e-20)):
        np.testing.assert_array_equal(held, x)
    tangent, (cotangent,) = _finite_derivatives(lambda v: _ad.hold_below(v, 1e-20), x[:-1])
    np.testing.assert_array_equal(tangent, (np.asarray(x[:-1]) > 1e-20).astype(np.float32))
    np.testing.assert_array_equal(cotangent, tangent)


# --- The whole step on near-empty modes ----------------------------------------

from m7_jax.model import FullState, step_all  # noqa: E402
from m7_jax.properties import default_kappa_table_path, load_kappa_table  # noqa: E402
from tests.m7_case_space import random_cases  # noqa: E402


@pytest.fixture(autouse=True)
def _x64_off():
    """The float32 production dtype, whatever another module left in the config."""
    previous = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", False)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


@pytest.fixture(scope="module")
def kappa_table():
    return load_kappa_table(default_kappa_table_path())


def _near_empty_cases(n=96, seed=3):
    """Random cells (a quarter of the modes empty, 7 % at 1e-11..1e-6 cm-3), plus
    cells whose mass and number are scaled together down to 1e-30 of ordinary."""
    cases = random_cases(n, seed)
    scale = np.ones(n)
    scale[: len(EMPTY_GRID)] = EMPTY_GRID
    cases["mass"] = cases["mass"] * scale[:, None]
    cases["number"] = cases["number"] * scale[:, None]
    return cases


def _step_outputs(table, cases):
    fixed = {k: jnp.asarray(cases[k], jnp.float32) for k in
             ("pressure", "timestep", "production", "cloud_fraction", "forest_fraction")}
    in_pbl = jnp.asarray(cases["in_pbl"])

    def run(mass, number, gas, temperature, humidity):
        result = step_all(FullState(mass, number, gas), temperature, fixed["pressure"], humidity,
                          fixed["timestep"], fixed["production"], fixed["cloud_fraction"], table,
                          fixed["forest_fraction"], in_pbl, nucleation_scheme=1, organic_scheme=1)
        return (*result.state, *result.properties)

    primals = tuple(jnp.asarray(cases[k], jnp.float32)
                    for k in ("mass", "number", "gas", "temperature", "relative_humidity"))
    return run, primals


# Native-unit size of a unit change in a host mixing ratio: the all-ones
# tangent of the host maps to tangents of this size on the native state.
_TANGENT_SCALE = (1e19, 1e-6, 1e19, 1.0, 1.0)


def _step_derivatives(table, cases):
    run, primals = _step_outputs(table, cases)
    tangents = tuple(jnp.full_like(p, s) for p, s in zip(primals, _TANGENT_SCALE))
    out, tangent_out = jax.jit(lambda p, t: jax.jvp(run, p, t))(primals, tangents)
    _, pullback = jax.vjp(run, *primals)
    cotangents = jax.jit(pullback)(tuple(jnp.ones_like(o) for o in out))
    return ([np.asarray(t) for t in tangent_out], [np.asarray(c) for c in cotangents],
            [np.asarray(o) for o in out])


def _count_nonfinite(arrays):
    return sum(int((~np.isfinite(a)).sum()) for a in arrays)


def test_step_all_float32_derivatives_finite_on_near_empty_modes(kappa_table):
    tangents, cotangents, values = _step_derivatives(kappa_table, _near_empty_cases())
    assert _count_nonfinite(values) == 0
    assert _count_nonfinite(tangents) == 0
    assert _count_nonfinite(cotangents) == 0


def test_step_all_negative_control_without_holds(kappa_table, monkeypatch):
    """With every hold switched off the same cells give non-finite derivatives."""
    original_div, original_cbrt, original_sqrt = _ad.div, _ad.cbrt_volume, _ad.sqrt
    monkeypatch.setattr(_ad, "div", lambda x, y, hold=None, keep_numerator=False: original_div(x, y))
    monkeypatch.setattr(_ad, "cbrt_volume", lambda x, hold=None: original_cbrt(x))
    monkeypatch.setattr(_ad, "sqrt", lambda x, hold=None: original_sqrt(x))
    monkeypatch.setattr(_ad, "hold_below", lambda x, threshold: x)
    monkeypatch.setattr(_ad, "hold_where", lambda x, held: x)
    jax.clear_caches()
    tangents, cotangents, _ = _step_derivatives(kappa_table, _near_empty_cases())
    assert _count_nonfinite(tangents) + _count_nonfinite(cotangents) > 0


def test_holds_leave_step_all_values_unchanged(kappa_table, monkeypatch):
    cases = _near_empty_cases()
    run, primals = _step_outputs(kappa_table, cases)
    held = jax.jit(run)(*primals)
    original_div, original_cbrt, original_sqrt = _ad.div, _ad.cbrt_volume, _ad.sqrt
    monkeypatch.setattr(_ad, "div", lambda x, y, hold=None, keep_numerator=False: original_div(x, y))
    monkeypatch.setattr(_ad, "cbrt_volume", lambda x, hold=None: original_cbrt(x))
    monkeypatch.setattr(_ad, "sqrt", lambda x, hold=None: original_sqrt(x))
    monkeypatch.setattr(_ad, "hold_below", lambda x, threshold: x)
    monkeypatch.setattr(_ad, "hold_where", lambda x, held: x)
    jax.clear_caches()
    run, primals = _step_outputs(kappa_table, cases)
    plain = jax.jit(run)(*primals)
    for a, b in zip(held, plain):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
