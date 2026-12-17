# Copyright 2026 Reflective
# SPDX-License-Identifier: Apache-2.0
"""``resident_hold_share``: the nucleation mode's step-start radius held in the derivative.

The cell is a January East Asian surface level (T63 ``t63-echam-jam`` host,
2000-12-31 + 24 h): a trace of 4e-6 resident nucleation-mode particles cm-3
beside several hundred particles cm-3 nucleated in the step over a forest in
the boundary layer. The coagulation kernels of the step are evaluated at the
residents' radius, so the exact derivative of the surviving number with
respect to the trace is of order 1e6; held, it is the survival of the trace
itself (between 0 and 1). Values must not change.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import m7_jax.model as model
from m7_jax.model import SoAState, step_all_soa
from m7_jax.properties import default_kappa_table_path, load_kappa_table, prepare_kappa_table

jax.config.update("jax_enable_x64", True)

MASS18 = [1.8463404558133334e-04, 226211520.0, 88490778624.0, 4319186432.0, 0.07686081528663635,
          5.498110771179199, 0.0010172468610107899, 2.7339487075805664, 0.29140064120292664,
          10.14453125, 0.0019643206615000963, 2.009627342224121, 0.01297165546566248,
          0.05516015738248825, 0.039797261357307434, 1.5833271741867065, 1.5456846085726283e-05,
          0.003641051473096013]
NUMBER7 = [4.068843281856971e-06, 2538.937744140625, 3613.19482421875, 0.6729853749275208,
           5149.1259765625, 2.284635957039427e-05, 0.0009123935597017407]
MET = dict(gas=23167104.0, temperature=266.027099609375, pressure=99941.3515625, rh=0.7568711042404175,
           production=379917.125, cloud=0.0, forest=0.38270288705825806)
# The residents scaled (number and mass together, so at the same radius): a
# trace, a larger trace, and an ordinary mode.
SCALES = (1.0, 1e2, 1e8)


@pytest.fixture(scope="module")
def table():
    return load_kappa_table(default_kappa_table_path())


def _cell(dtype, resident_scale):
    mass = [jnp.asarray([m], dtype) for m in MASS18]
    number = [jnp.asarray([n], dtype) for n in NUMBER7]
    mass[0] = mass[0] * resident_scale
    number[0] = number[0] * resident_scale
    return mass, number


def _step(dtype, table, share, resident_scale=1.0, coagulation=True):
    met = {k: jnp.asarray([v], dtype) for k, v in MET.items()}
    table = prepare_kappa_table(table, dtype=dtype)

    def f(n0, m0):
        mass, number = _cell(dtype, resident_scale)
        mass[0], number[0] = m0, n0
        r = step_all_soa(SoAState(tuple(mass), tuple(number), met["gas"]), met["temperature"], met["pressure"],
                         met["rh"], jnp.asarray(720.0, dtype), met["production"], met["cloud"], table,
                         met["forest"], jnp.asarray([True]), nucleation_scheme=0, organic_scheme=1,
                         coagulation=coagulation, compute_valid=False, compute_water=False,
                         resident_hold_share=share)
        return jnp.stack([r.state.number[0], r.state.mass[0], r.state.number[1], r.state.mass[1]])
    mass, number = _cell(dtype, resident_scale)
    return f, number[0], mass[0]


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("scale", SCALES)
def test_values_bitwise_unchanged(table, dtype, scale):
    exact, n0, m0 = _step(dtype, table, 0.0, scale)
    held, _, _ = _step(dtype, table, 0.1, scale)
    a, b = jax.jit(exact)(n0, m0), jax.jit(held)(n0, m0)
    assert a.dtype == dtype
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_trace_residents_derivative_is_their_own_survival(table):
    exact, n0, m0 = _step(jnp.float32, table, 0.0)
    held, _, _ = _step(jnp.float32, table, 0.1)
    one = (jnp.ones_like(n0), jnp.zeros_like(m0))
    _, t_exact = jax.jit(lambda a, b: jax.jvp(exact, (a, b), one))(n0, m0)
    y, t_held = jax.jit(lambda a, b: jax.jvp(held, (a, b), one))(n0, m0)
    # Negative control: the exact slope is that of the residents' radius.
    assert abs(float(t_exact[0, 0])) > 1e5
    assert np.isfinite(np.asarray(t_held)).all()
    # Held: the residents survive the step at most as a whole, not by the
    # new particles' count over the trace.
    assert 0.0 <= float(t_held[0, 0]) <= 1.0
    # The step makes hundreds of particles; the trace is under the share.
    assert float(y[0, 0]) > 1.0 and float(n0[0]) <= 0.1 * float(y[0, 0])


def test_held_derivative_is_the_frozen_radius_derivative(table, monkeypatch):
    """Held = the derivative with the residents' radius and density frozen."""
    held, n0, m0 = _step(jnp.float32, table, 0.1)
    tangents = (jnp.ones_like(n0), jnp.ones_like(m0) * float(m0[0] / n0[0]))
    _, t_held = jax.jvp(held, (n0, m0), tangents)

    def frozen(wet7, density7, resident, nucleated, share):
        sg = jax.lax.stop_gradient
        return (sg(wet7[0]), *wet7[1:]), (sg(density7[0]), *density7[1:])
    monkeypatch.setattr(model, "_hold_resident_geometry", frozen)
    reference, _, _ = _step(jnp.float32, table, 0.1)
    _, t_ref = jax.jvp(reference, (n0, m0), tangents)
    np.testing.assert_array_equal(np.asarray(t_held), np.asarray(t_ref))


def test_ordinary_residents_keep_the_exact_derivative(table):
    """Residents above the share keep their exact derivative, bit for bit."""
    scale = SCALES[-1]
    exact, n0, m0 = _step(jnp.float32, table, 0.0, scale)
    held, _, _ = _step(jnp.float32, table, 0.1, scale)
    uncoagulated, _, _ = _step(jnp.float32, table, 0.0, scale, coagulation=False)
    assert float(n0[0]) > 0.1 * float(uncoagulated(n0, m0)[0, 0])
    one = (jnp.ones_like(n0), jnp.ones_like(m0))
    _, a = jax.jvp(exact, (n0, m0), one)
    _, b = jax.jvp(held, (n0, m0), one)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert np.isfinite(np.asarray(a)).all()
