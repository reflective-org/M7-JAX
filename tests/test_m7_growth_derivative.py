# Copyright 2026 Reflective
# SPDX-License-Identifier: Apache-2.0
"""``interpolated_growth_derivative``: the kappa-table water uptake differentiated through its interpolant.

``m7_kappa`` reads the hygroscopic growth factor from the nearest node of a
table in temperature, relative humidity, dry radius and kappa, so the wet
radius it returns is piecewise constant in all four and its exact derivative
with respect to them is zero. Values must not change; the interpolated
derivative must follow the nearest-node values across bins.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from m7_jax.model import SoAState, step_all_soa
from m7_jax.properties import (_growth_interpolated, _growth_nearest, default_kappa_table_path,
                               load_kappa_table, prepare_kappa_table)

jax.config.update("jax_enable_x64", True)

# A January East Asian surface level of the T63 t63-echam-jam host (as in
# test_m7_resident_hold), with an ordinary nucleation mode.
MASS18 = [1.8463404558133334e-04 * 1e8, 226211520.0, 88490778624.0, 4319186432.0, 0.07686081528663635,
          5.498110771179199, 0.0010172468610107899, 2.7339487075805664, 0.29140064120292664,
          10.14453125, 0.0019643206615000963, 2.009627342224121, 0.01297165546566248,
          0.05516015738248825, 0.039797261357307434, 1.5833271741867065, 1.5456846085726283e-05,
          0.003641051473096013]
NUMBER7 = [4.068843281856971e-06 * 1e8, 2538.937744140625, 3613.19482421875, 0.6729853749275208,
           5149.1259765625, 2.284635957039427e-05, 0.0009123935597017407]
MET = dict(gas=23167104.0, temperature=266.027099609375, pressure=99941.3515625,
           production=379917.125, cloud=0.0, forest=0.38270288705825806)


@pytest.fixture(scope="module")
def table():
    return load_kappa_table(default_kappa_table_path())


def _wet_radius(dtype, table, flag, n=1):
    """Accumulation-mode wet radius as a function of (RH, accumulation sulfate scale)."""
    met = {k: jnp.full((n,), v, dtype) for k, v in MET.items()}
    prepared = prepare_kappa_table(table, dtype=dtype)

    def f(rh, so4_scale):
        mass = [jnp.full((n,), m, dtype) for m in MASS18]
        number = [jnp.full((n,), v, dtype) for v in NUMBER7]
        mass[2] = mass[2] * so4_scale
        r = step_all_soa(SoAState(tuple(mass), tuple(number), met["gas"]), met["temperature"], met["pressure"],
                         rh, jnp.asarray(720.0, dtype), met["production"], met["cloud"], prepared,
                         met["forest"], jnp.full((n,), True), nucleation_scheme=0, organic_scheme=1,
                         compute_valid=False, compute_water=False,
                         interpolated_growth_derivative=flag)
        return r.properties.wet_radius[2]
    return f


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_values_bitwise_unchanged(table, dtype):
    rh = jnp.asarray(np.linspace(0.05, 0.98, 64), dtype)
    scale = jnp.asarray(np.exp(np.linspace(-2.0, 2.0, 64)), dtype)
    a = jax.jit(_wet_radius(dtype, table, False, 64))(rh, scale)
    b = jax.jit(_wet_radius(dtype, table, True, 64))(rh, scale)
    assert a.dtype == dtype
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_exact_derivative_is_zero_and_interpolated_follows_the_lookup(table):
    """With respect to RH: zero exactly; interpolated, it integrates to the

    nearest-node change across a span of humidity.
    """
    dtype = jnp.float64
    n = 2001
    rh = jnp.asarray(np.linspace(0.70, 0.90, n), dtype)
    one = jnp.ones((n,), dtype)
    exact = jax.jvp(lambda h: _wet_radius(dtype, table, False, n)(h, one), (rh,), (jnp.ones_like(rh),))[1]
    np.testing.assert_array_equal(np.asarray(exact), 0.0)
    value, slope = jax.jvp(lambda h: _wet_radius(dtype, table, True, n)(h, one), (rh,), (jnp.ones_like(rh),))
    slope = np.asarray(slope)
    assert np.all(slope >= 0.0) and slope.mean() > 0.0
    integral = np.trapezoid(slope, np.asarray(rh))
    change = float(value[-1] - value[0])
    np.testing.assert_allclose(integral, change, rtol=0.1)


def test_composition_derivative_is_nonzero_only_when_interpolated(table):
    """More sulfate in the accumulation mode raises its kappa and its size:

    the wet radius's response through the growth factor is lost exactly and
    restored, with the finite-amplitude sign, by the interpolated derivative.
    """
    dtype = jnp.float64
    rh = jnp.asarray([0.85], dtype)
    one = jnp.asarray([1.0], dtype)
    f_exact = _wet_radius(dtype, table, False)
    f_interp = _wet_radius(dtype, table, True)
    d_exact = float(jax.jvp(lambda s: f_exact(rh, s), (one,), (one,))[1][0])
    d_interp = float(jax.jvp(lambda s: f_interp(rh, s), (one,), (one,))[1][0])
    h = 0.5
    secant = float((f_exact(rh, one * (1 + h)) - f_exact(rh, one * (1 - h)))[0]) / (2 * h)
    assert d_interp > d_exact
    assert np.sign(d_interp) == np.sign(secant)
    np.testing.assert_allclose(d_interp, secant, rtol=0.25)


def test_interpolant_passes_through_the_nodes(table):
    prepared = prepare_kappa_table(table, dtype=jnp.float64)
    t_axis = np.linspace(float(prepared.t_lo), float(prepared.t_hi), prepared.n_t)
    k_axis = np.linspace(float(prepared.k_lo), float(prepared.k_hi), prepared.n_k)
    r_axis = np.linspace(float(prepared.r_log_lo), float(prepared.r_log_hi), prepared.n_r)
    rng = np.random.default_rng(0)
    it, ir, ik = (rng.integers(0, n, 50) for n in (prepared.n_t, prepared.n_r, prepared.n_k))
    rh = jnp.full((50,), float(prepared.rh_0))
    args = (jnp.asarray(t_axis[it]), rh, jnp.asarray(r_axis[ir]), jnp.asarray(k_axis[ik]))
    np.testing.assert_allclose(np.asarray(_growth_interpolated(prepared, *args)),
                               np.asarray(_growth_nearest(prepared, *args)), rtol=1e-9)
