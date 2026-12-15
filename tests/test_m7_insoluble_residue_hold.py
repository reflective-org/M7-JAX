# Copyright 2026 Reflective
# SPDX-License-Identifier: Apache-2.0
"""``insoluble_residue_hold``: the geometry of an insoluble mode emptied of its mass.

Insoluble modes are never repartitioned, so a coarse-insoluble mode can keep
its number after sedimentation and ageing have taken almost all its mass: a
"coarse" mode of nanometre particles. Its radius is then a ratio of two
residues, and the ageing number transfer of ``m7_concoag`` (the coating
threshold scales with the radius squared) has an exact derivative with
respect to the residual mass that holds only for perturbations far smaller
than the residue. The hold makes that radius a constant in the derivative;
values must not change, and an ordinary insoluble mode keeps its exact
derivative.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from m7_jax.model import SoAState, step_all_soa
from m7_jax.properties import default_kappa_table_path, load_kappa_table, prepare_kappa_table

jax.config.update("jax_enable_x64", True)

# A January East Asian surface level of the T63 t63-echam-jam host (as in
# test_m7_resident_hold and test_m7_growth_derivative).
MASS18 = [1.8463404558133334e-04 * 1e8, 226211520.0, 88490778624.0, 4319186432.0, 0.07686081528663635,
          5.498110771179199, 0.0010172468610107899, 2.7339487075805664, 0.29140064120292664,
          10.14453125, 0.0019643206615000963, 2.009627342224121, 0.01297165546566248,
          0.05516015738248825, 0.039797261357307434, 1.5833271741867065, 1.5456846085726283e-05,
          0.003641051473096013]
NUMBER7 = [4.068843281856971e-06 * 1e8, 2538.937744140625, 3613.19482421875, 0.6729853749275208,
           5149.1259765625, 2.284635957039427e-05, 0.0009123935597017407]
MET = dict(gas=23167104.0, temperature=266.027099609375, pressure=99941.3515625,
           production=379917.125, cloud=0.0, forest=0.38270288705825806)


HOLD = 0.1  # the jcm host's setting: a tenth of the mode's lower size bound (CI: 50 nm)
IDUCI, NCI = 17, 6


@pytest.fixture(scope="module")
def prepared():
    return prepare_kappa_table(load_kappa_table(default_kappa_table_path()), dtype=jnp.float64)


def _step(prepared, mass_ci, number_ci, hold):
    """Coarse-insoluble number and radius after one step, as a function of its dust mass."""
    dtype = jnp.float64
    met = {k: jnp.asarray(v, dtype) for k, v in MET.items()}
    mass = [jnp.asarray(m, dtype) for m in MASS18]
    number = [jnp.asarray(v, dtype) for v in NUMBER7]
    mass[IDUCI], number[NCI] = mass_ci, jnp.asarray(number_ci, dtype)
    r = step_all_soa(SoAState(tuple(mass), tuple(number), met["gas"]), met["temperature"], met["pressure"],
                     jnp.asarray(0.8, dtype), jnp.asarray(720.0, dtype), met["production"], met["cloud"],
                     prepared, met["forest"], jnp.asarray(True), nucleation_scheme=0, organic_scheme=1,
                     compute_valid=False, compute_water=False, insoluble_residue_hold=hold)
    return r.state.number[NCI], r.properties.wet_radius[NCI]


def _slope(prepared, mass_ci, number_ci, hold):
    """d(number out)/d(log mass): the response to a relative change of the dust mass."""
    m0 = jnp.asarray(mass_ci, jnp.float64)
    return float(jax.jvp(lambda m: _step(prepared, m, number_ci, hold)[0], (m0,), (m0,))[1])


@pytest.mark.parametrize("mass_ci,number_ci", [(1e-8, 2e-4), (1.6e-10, 2e-4), (MASS18[IDUCI], NUMBER7[NCI])])
def test_values_bitwise_unchanged(prepared, mass_ci, number_ci):
    exact = _step(prepared, jnp.asarray(mass_ci, jnp.float64), number_ci, 0.0)
    held = _step(prepared, jnp.asarray(mass_ci, jnp.float64), number_ci, HOLD)
    for a, b in zip(exact, held):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_residue_mode_derivative_follows_the_finite_amplitude_response(prepared):
    """An 8 nm "coarse" mode: the exact slope is right only infinitesimally.

    Raising the residual mass a hundredfold (a perturbation of the size the
    residue's own tangent reaches in a sensitivity run) moves the number by
    about 1 % of what the exact slope predicts, and the exact prediction
    exceeds the whole mode. The held derivative is far closer.
    """
    mass_ci, number_ci, h = 1e-8, 2e-4, 100.0
    n0, r0 = _step(prepared, jnp.asarray(mass_ci, jnp.float64), number_ci, 0.0)
    assert float(r0) <= HOLD * 0.5e-4  # the case is a residue: radius below a tenth of the CI bound
    secant = float(_step(prepared, jnp.asarray(mass_ci * (1 + h), jnp.float64), number_ci, 0.0)[0] - n0)
    exact = _slope(prepared, mass_ci, number_ci, 0.0)
    held = _slope(prepared, mass_ci, number_ci, HOLD)
    assert abs(exact * h) > float(n0)  # linear prediction larger than the mode itself
    assert abs(held * h - secant) < 0.05 * abs(exact * h - secant)
    # The exact derivative itself is right: it matches a tiny-step difference.
    tiny = 1e-6
    fd = float(_step(prepared, jnp.asarray(mass_ci * (1 + tiny), jnp.float64), number_ci, 0.0)[0] - n0) / tiny
    np.testing.assert_allclose(exact, fd, rtol=1e-3)


def test_ordinary_coarse_mode_keeps_its_exact_derivative(prepared):
    mass_ci, number_ci = MASS18[IDUCI], NUMBER7[NCI]
    r0 = _step(prepared, jnp.asarray(mass_ci, jnp.float64), number_ci, 0.0)[1]
    assert float(r0) > HOLD * 0.5e-4
    exact = _slope(prepared, mass_ci, number_ci, 0.0)
    assert exact != 0.0
    assert _slope(prepared, mass_ci, number_ci, HOLD) == exact
