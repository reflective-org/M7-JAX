# Copyright 2026 Reflective
# SPDX-License-Identifier: Apache-2.0
"""``sulfate_kappa`` and ``so4_coating_threshold``: defaults and direction.

Two AeroCom MMPPE parameters live in the M7 core. Their defaults must leave the
native result bit for bit unchanged (the oracle tests cover the native values;
here the explicit defaults must equal the omitted arguments), and moving each
must move the dependent quantity the right way.
"""
from pathlib import Path

import jax
import numpy as np
import pytest

from m7_jax.coagulation import SO4_COATING_THRESHOLD, _coat, dnum_all
from m7_jax.constants import SPECIES_KAPPA, SULFATE_KAPPA
from m7_jax.model import SoAState, step_all
from m7_jax.properties import average_properties, kappa_hydration, load_kappa_table

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[1]
NATIVE_SO4 = 98.08 / 6.022e23


@pytest.fixture(scope="module")
def table():
    path = ROOT / "reference/input/lut_kappa.nc"
    return load_kappa_table(path if path.exists() else ROOT / "lut_kappa.nc")


def _state():
    """One cell: sulfate in all soluble modes, BC/OC/DU in the insoluble modes."""
    number = np.array([[2e4, 300., 30., 0.2, 50., 5., 0.5]])
    mass = np.zeros((1, 18))
    radius = np.array([2e-7, 2e-6, 1e-5, 1e-4])
    for mode in range(4):
        mass[0, mode] = number[0, mode] * (4 * np.pi / 3) * radius[mode] ** 3 * 1.7 / NATIVE_SO4
    mass[0, 7] = number[0, 4] * 1.9e-15 * 1e12
    mass[0, 16] = number[0, 5] * 4.6e-15 * 1e12
    mass[0, 17] = number[0, 6] * 4.9e-15 * 1e12
    return mass, number


def _step(table, **kw):
    mass, number = _state()
    return step_all((mass, number, np.array([1e7])), np.array([285.]), np.array([9e4]),
                    np.array([0.8]), 600., production=1e3, table=table, **kw)


def test_defaults_are_the_native_constants():
    assert SPECIES_KAPPA[0] == SULFATE_KAPPA == 0.6
    assert SO4_COATING_THRESHOLD == 1.0


def test_explicit_defaults_are_bit_identical(table):
    base = _step(table)
    explicit = _step(table, sulfate_kappa=SULFATE_KAPPA, so4_coating_threshold=SO4_COATING_THRESHOLD)
    for a, b in zip(jax.tree_util.tree_leaves(base), jax.tree_util.tree_leaves(explicit)):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_higher_sulfate_kappa_takes_up_more_water(table):
    mass, number = _state()
    pttn = average_properties(mass, number)
    args = (pttn.pttn, number, np.array([285.]), np.array([0.9]), table)
    low = kappa_hydration(*args, previous=pttn, sulfate_kappa=0.3)
    mid = kappa_hydration(*args, previous=pttn)
    high = kappa_hydration(*args, previous=pttn, sulfate_kappa=0.8)
    assert np.array_equal(np.asarray(mid.water), np.asarray(kappa_hydration(*args, previous=pttn, sulfate_kappa=0.6).water))
    for mode in range(3):  # the populated soluble modes with a resolvable size
        assert low.water[0, mode] < mid.water[0, mode] < high.water[0, mode]
        assert low.wet_radius[0, mode] < mid.wet_radius[0, mode] < high.wet_radius[0, mode]


def test_sulfate_kappa_reaches_the_full_step(table):
    low = _step(table, sulfate_kappa=0.3)
    high = _step(table, sulfate_kappa=0.8)
    assert np.all(np.asarray(low.properties.wet_radius)[..., :4] <= np.asarray(high.properties.wet_radius)[..., :4])
    assert np.any(np.asarray(low.properties.wet_radius)[..., :4] < np.asarray(high.properties.wet_radius)[..., :4])
    assert np.all(np.asarray(low.properties.water) <= np.asarray(high.properties.water))
    assert np.any(np.asarray(low.properties.water) < np.asarray(high.properties.water))


def _ageing_inputs(monolayers_condensed=1.0):
    mass, number = _state()
    n = number.shape[0]
    radius = np.tile([2e-7, 2e-6, 1e-5, 1e-4, 3e-6, 2e-5, 1.5e-4], (n, 1))
    density = np.tile([1.841, 1.7, 1.4, 1.2, 1.8, 2.6, 2.6], (n, 1))
    crt = np.asarray(_coat(radius))
    # The same absolute amount of condensed sulfate in every call.
    insoluble_sulfate = crt * monolayers_condensed * number[:, [4, 5, 6]]
    return dict(mass=mass, number=number, temperature=np.full(n, 280.), pressure=np.full(n, 101325.),
                radius=radius, density=density, insoluble_sulfate=insoluble_sulfate,
                nucleated_number=np.zeros(n), mass_delta=np.zeros((n, 18)),
                mean_mass=np.where(mass > 0, mass / np.maximum(number[:, [0, 1, 2, 3, 1, 2, 3, 4, 1, 2, 3, 4, 2, 3, 2, 3, 5, 6]], 1e-30), 0.),
                timestep=600., coagulation=False)


def test_more_monolayers_age_less(table):
    data = _ageing_inputs(1.5)
    base_mass, base_number, _ = dnum_all(**data)
    same_mass, same_number, _ = dnum_all(**data, so4_coating_threshold=1.0)
    assert np.array_equal(np.asarray(base_number), np.asarray(same_number))
    assert np.array_equal(np.asarray(base_mass), np.asarray(same_mass))
    remaining = {}
    for layers in (0.3, 1.0, 2.0, 5.0):
        _, number, _ = dnum_all(**data, so4_coating_threshold=layers)
        remaining[layers] = np.asarray(number)[0, 4:]
    # Insoluble number left is non-decreasing in the layers required; with 1.5
    # layers' worth of sulfate on hand the 0.3/1.0 cases age everything and the
    # 2.0/5.0 cases do not.
    ordered = [remaining[k] for k in (0.3, 1.0, 2.0, 5.0)]
    for lo, hi in zip(ordered, ordered[1:]):
        assert np.all(lo <= hi + 1e-12)
    assert np.all(remaining[5.0] > remaining[0.3])


def test_critical_molecules_scale_with_layers():
    radius = np.tile([2e-7, 2e-6, 1e-5, 1e-4, 3e-6, 2e-5, 1.5e-4], (1, 1))
    np.testing.assert_allclose(np.asarray(_coat(radius, 3.0)), 3.0 * np.asarray(_coat(radius)), rtol=1e-14)
