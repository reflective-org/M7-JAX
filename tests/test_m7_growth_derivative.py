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
from m7_jax.properties import (PreparedKappaTable, default_kappa_table_path,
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


def test_node_slopes_are_central_differences(table):
    """The derivative reads the table's slope at each node along each index axis."""
    prepared = prepare_kappa_table(table, dtype=jnp.float64, growth_slopes=True)
    sizes = (prepared.n_t, prepared.n_rh, prepared.n_r, prepared.n_k)
    g = np.asarray(prepared.growth_thrk_flat).reshape(sizes)
    slopes = np.asarray(prepared.growth_slopes_flat).reshape(sizes + (4,))
    rng = np.random.default_rng(0)
    for _ in range(20):
        node = [int(rng.integers(1, n - 1)) for n in sizes]
        for axis in range(4):
            up, down = list(node), list(node)
            up[axis] += 1
            down[axis] -= 1
            np.testing.assert_allclose(slopes[tuple(node) + (axis,)], 0.5 * (g[tuple(up)] - g[tuple(down)]),
                                       rtol=1e-12, atol=1e-15)
    edge = [0, 0, 0, 0]
    np.testing.assert_allclose(slopes[0, 0, 0, 0, 2], g[0, 0, 1, 0] - g[tuple(edge)], rtol=1e-12, atol=1e-15)


def _table_bytes(prepared):
    return sum(leaf.nbytes for leaf in jax.tree_util.tree_leaves(prepared) if hasattr(leaf, "nbytes"))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_slopes_are_prepared_only_when_asked_for(table, dtype):
    plain = prepare_kappa_table(table, dtype=dtype)
    with_slopes = prepare_kappa_table(table, dtype=dtype, growth_slopes=True)
    assert plain.growth_slopes_flat is None and with_slopes.growth_slopes_flat is not None
    assert with_slopes.growth_slopes_flat.shape == (plain.growth_thrk_flat.size, 4)
    assert _table_bytes(with_slopes) > 4 * _table_bytes(plain)
    np.testing.assert_array_equal(np.asarray(plain.growth_thrk_flat), np.asarray(with_slopes.growth_thrk_flat))
    # The slopes are the central differences of the (t, rh, r, k) growth array.
    thrk = np.asarray(plain.growth_thrk_flat).reshape(plain.n_t, plain.n_rh, plain.n_r, plain.n_k)
    expected = np.stack(np.gradient(thrk), axis=-1).reshape(-1, 4)
    np.testing.assert_allclose(np.asarray(with_slopes.growth_slopes_flat), expected,
                               rtol=1e-5 if dtype == jnp.float32 else 1e-12, atol=1e-7)


def test_preparing_a_prepared_table(table):
    plain = prepare_kappa_table(table, dtype=jnp.float32)
    with_slopes = prepare_kappa_table(table, dtype=jnp.float32, growth_slopes=True)
    assert prepare_kappa_table(plain, dtype=jnp.float32) is plain
    assert prepare_kappa_table(with_slopes, dtype=jnp.float32) is with_slopes
    assert prepare_kappa_table(with_slopes, dtype=jnp.float32, growth_slopes=True) is with_slopes
    # A table that has slopes keeps them when they are not asked for.
    assert prepare_kappa_table(with_slopes) is with_slopes
    # Slopes are added from the table's own growth array, bit for bit the raw path's.
    added = prepare_kappa_table(plain, growth_slopes=True)
    assert added.growth_thrk_flat is plain.growth_thrk_flat
    np.testing.assert_array_equal(np.asarray(added.growth_slopes_flat), np.asarray(with_slopes.growth_slopes_flat))
    # The dtype re-cast works with and without slopes.
    wide = prepare_kappa_table(with_slopes, dtype=jnp.float64)
    assert wide.growth_thrk_flat.dtype == wide.growth_slopes_flat.dtype == jnp.float64
    assert prepare_kappa_table(plain, dtype=jnp.float64).growth_slopes_flat is None
    assert prepare_kappa_table(plain, dtype=jnp.float64, growth_slopes=True).growth_slopes_flat.dtype == jnp.float64
    # A host that builds the table itself passes the slopes by keyword.
    fields = {k: v for k, v in plain._asdict().items() if k != "growth_slopes_flat"}
    rebuilt = PreparedKappaTable(**fields, growth_slopes_flat=with_slopes.growth_slopes_flat)
    assert rebuilt.growth_slopes_flat is with_slopes.growth_slopes_flat
    assert PreparedKappaTable(**fields).growth_slopes_flat is None


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_interpolated_growth_derivative_with_any_table_form(table, dtype):
    """Raw, prepared without slopes and prepared with slopes give identical values and derivatives."""
    n = 16
    rh = jnp.asarray(np.linspace(0.6, 0.95, n), dtype)
    scale = jnp.asarray(np.linspace(0.5, 2.0, n), dtype)
    met = {k: jnp.full((n,), v, dtype) for k, v in MET.items()}

    def wet_radius(table_form, flag):
        def f(h, s):
            mass = [jnp.full((n,), m, dtype) for m in MASS18]
            mass[2] = mass[2] * s
            number = [jnp.full((n,), v, dtype) for v in NUMBER7]
            return step_all_soa(SoAState(tuple(mass), tuple(number), met["gas"]), met["temperature"],
                                met["pressure"], h, jnp.asarray(720.0, dtype), met["production"], met["cloud"],
                                table_form, met["forest"], jnp.full((n,), True), nucleation_scheme=0,
                                organic_scheme=1, compute_valid=False, compute_water=False,
                                interpolated_growth_derivative=flag).properties.wet_radius[2]
        return lambda h, s: jax.jvp(f, (h, s), (jnp.ones_like(h), jnp.ones_like(s)))

    raw = type(table)(*(jnp.asarray(x, dtype) for x in table))   # the table's dtype is part of the working dtype
    forms = (raw, prepare_kappa_table(table, dtype=dtype), prepare_kappa_table(table, dtype=dtype, growth_slopes=True))
    results = [wet_radius(form, True)(rh, scale) for form in forms]
    for value, tangent in results[1:]:
        np.testing.assert_array_equal(np.asarray(value), np.asarray(results[0][0]))
        np.testing.assert_array_equal(np.asarray(tangent), np.asarray(results[0][1]))
    default_value = wet_radius(forms[1], False)(rh, scale)[0]
    np.testing.assert_array_equal(np.asarray(default_value), np.asarray(results[0][0]))
    assert float(jnp.abs(results[0][1]).max()) > 0.0


def test_lookup_without_slopes_names_the_remedy(table):
    from m7_jax.properties import _growth_lookup
    prepared = prepare_kappa_table(table, dtype=jnp.float64)
    with pytest.raises(ValueError, match=r"prepare_kappa_table\(table, growth_slopes=True\)"):
        _growth_lookup(prepared, jnp.asarray(0), jnp.asarray(280.0), jnp.asarray(0.5), jnp.asarray(-14.0),
                       jnp.asarray(0.3), True)
