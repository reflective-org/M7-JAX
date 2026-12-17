# Copyright 2026 Reflective
# SPDX-License-Identifier: Apache-2.0
"""Species mass is conserved in the tangent-linear step.

Coagulation rebuilds extensive masses as ``particles * mean mass``. A nearly
empty mode holds its mean mass (mass / number) constant in the derivative, so
each such product is differentiated by ``_ad.apportion``: the share of the
mode's particles it carries times the mode's own mass derivative, plus the
product rule's redistribution of the counts. Products whose counts sum to the
mode's number then have derivatives that sum to the mode's mass derivative,
above and below the hold. The loss split of ``coagulation._split_loss`` obeys
the same law for the particle budget. These tests pin both, for jvp and vjp,
and the species totals of the whole ``step_all``.
"""
import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from m7_jax import _ad, coagulation
from m7_jax.constants import (
    CMIN_AERML, CMIN_AERNL, COMPONENT_MODE, COMPONENT_SPECIES, HOLD_AERNL, HOLD_LOSS_RATE, HOLD_MEAN_AERNL)
from m7_jax.model import FullState, step_all
from m7_jax.properties import (
    _average_pttn_soa, _soluble_dry_radius_soa, default_kappa_table_path, load_kappa_table)
from m7_jax.redistribution import _repartition_all_soa
from tests.m7_case_space import _RADIUS, _loguniform, random_cases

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


# --- Species mass through coagulation ----------------------------------------------

NUMBER_CLASSES = {
    "ordinary": (1e-2, 1e4),
    "above_mean_hold": (2 * HOLD_MEAN_AERNL, 1e-3),
    "mean_hold_band": (2 * HOLD_AERNL, HOLD_MEAN_AERNL),     # held mean, live aerosol hold
    "aerosol_hold_band": (1.2 * CMIN_AERNL, HOLD_AERNL),     # below both holds, above the existence gate
}
_PER_PARTICLE_RADIUS = _RADIUS
_SPECIES_SCALE = {0: 1e9, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}     # tangent scale of a mass, native units

SPECIES_COMPONENTS = {
    "sulfate": (0, 1, 2, 3),
    "bc": (4, 5, 6, 7),
    "oc": (8, 9, 10, 11),
    "dust": (14, 15, 16, 17),
}


def _coagulation_state(n, seed, *, kinds=("ordinary", "above_mean_hold", "mean_hold_band", "aerosol_hold_band",
                                          "empty")):
    """``n`` random cells whose seven modes each draw a number class (some modes
    empty), with every component's mass set from a per-particle mean."""
    rng = np.random.default_rng(seed)
    number = np.zeros((7, n))
    radius = np.zeros((7, n))
    for mode in range(7):
        pick = rng.integers(0, len(kinds), n)
        value = np.zeros(n)
        for k, kind in enumerate(kinds):
            if kind != "empty":
                value = np.where(pick == k, _loguniform(rng, *NUMBER_CLASSES[kind], n), value)
        number[mode] = value
        radius[mode] = _loguniform(rng, *_PER_PARTICLE_RADIUS[mode], n)
    mass = np.zeros((18, n))
    for jn in range(18):
        mode = COMPONENT_MODE[jn]
        species = COMPONENT_SPECIES[jn]
        per_particle = _loguniform(rng, 1e-2, 1.0, n) * (4 * np.pi / 3) * radius[mode] ** 3 * 1.8
        if species == 0:
            mass[jn] = per_particle / (98.08 / 6.022e23) * number[mode]
        else:
            # Above ``CMIN_AERML`` wherever the mode exists: below it the native
            # step drops the mass (its mean particle is the zero fallback).
            mass[jn] = np.where(number[mode] > 0, np.maximum(per_particle * number[mode] * 1e12, 1e-13), 0.0)
    state = dict(
        mass=mass, number=number, radius=radius,
        density=rng.uniform(1.2, 2.6, (7, n)),
        temperature=rng.uniform(220.0, 300.0, n), pressure=rng.uniform(2e4, 1.0e5, n),
        nucleated=np.where(rng.uniform(size=n) < 0.5, _loguniform(rng, 1e-3, 3e4, n), 0.0),
        timestep=rng.uniform(300.0, 3600.0, n),
    )
    state["nucleated_so4"] = state["nucleated"] * rng.uniform(5.0, 500.0, n)
    state["insoluble_so4"] = np.where(rng.uniform(size=(3, n)) < 0.5, _loguniform(rng, 1e1, 1e7, (3, n)), 0.0)
    return state


def _run_soa(x, state, dtype, *, consistent=True, cancellation_free=None):
    """``_dnum_all_soa`` on the production path: the means come from
    ``_average_pttn_soa`` of the state the function receives."""
    mass, number, radius, density, nucleated, nucleated_so4, insoluble_so4 = x
    mass18 = tuple(mass[jn] for jn in range(18))
    number7 = tuple(number[m] for m in range(7))
    zero = jnp.zeros_like(number[0])
    delta18 = (nucleated_so4,) + (zero,) * 17
    pttn = _average_pttn_soa(mass18, number7)
    out_mass, out_number, out_delta = coagulation._dnum_all_soa(
        mass18, number7, jnp.asarray(state["temperature"], dtype), jnp.asarray(state["pressure"], dtype),
        tuple(radius[m] for m in range(7)), tuple(density[m] for m in range(7)),
        tuple(insoluble_so4[i] for i in range(3)), nucleated, delta18, pttn,
        jnp.asarray(state["timestep"], dtype), coagulation=True, cancellation_free=cancellation_free,
        consistent_mean_mass=consistent)
    return jnp.stack(out_mass), jnp.stack(out_number), jnp.stack(out_delta)


def _inputs(state, dtype):
    return tuple(jnp.asarray(state[k], dtype) for k in
                 ("mass", "number", "radius", "density", "nucleated", "nucleated_so4", "insoluble_so4"))


def _species_totals(mass, nucleated_so4, insoluble_so4):
    """Total of each species over all modes: sulfate includes its sources."""
    totals = {name: sum(mass[jn] for jn in members) for name, members in SPECIES_COMPONENTS.items()}
    totals["sulfate"] = totals["sulfate"] + nucleated_so4 + insoluble_so4.sum(axis=0)
    return totals


def _random_tangents(x, seed):
    rng = np.random.default_rng(seed)
    mass, number, radius, density, nucleated, nucleated_so4, insoluble_so4 = (np.asarray(v) for v in x)
    t_mass = np.stack([rng.normal(size=mass[jn].shape) * _SPECIES_SCALE[COMPONENT_SPECIES[jn]]
                       for jn in range(18)])
    t_number = rng.normal(size=number.shape) * (number + 1e-6)
    t_nucleated = rng.normal(size=nucleated.shape) * (nucleated + 1e-6)
    return tuple(jnp.asarray(v, x[0].dtype) for v in (
        t_mass, t_number, rng.normal(size=radius.shape) * radius * 0.1, rng.normal(size=density.shape) * 0.1,
        t_nucleated, rng.normal(size=nucleated_so4.shape) * _SPECIES_SCALE[0] * (nucleated_so4 > 0),   # sulfate is nucleated with its particles
        rng.normal(size=insoluble_so4.shape) * _SPECIES_SCALE[0]))


def _conservation_report(state, dtype, seed, **kwargs):
    """Per species: ``(forward, tangent)`` worst relative non-conservation over the cells.

    Forward: ``|out - in| / in`` of the species total. Tangent: the jvp of the
    output total minus the jvp of the input total, relative to the sum of the
    absolute tangent contributions of the outputs and inputs."""
    x = _inputs(state, dtype)
    tangents = _random_tangents(x, seed)
    out, d_out = jax.jvp(lambda *a: _run_soa(a, state, dtype, **kwargs)[0], x, tangents)
    in_total = _species_totals(x[0], x[5], x[6])
    d_in_total = jax.jvp(lambda *a: _species_totals(a[0], a[5], a[6]), x, tangents)[1]
    report = {}
    for name, members in SPECIES_COMPONENTS.items():
        with np.errstate(invalid="ignore"):      # a species absent from a cell: 0/0, excluded by nanmax
            forward = (np.abs(np.asarray(sum(out[jn] for jn in members) - in_total[name]))
                       / np.asarray(in_total[name]))
        mismatch = np.abs(np.asarray(sum(d_out[jn] for jn in members) - d_in_total[name]))
        size = (np.asarray(sum(jnp.abs(d_out[jn]) for jn in members))
                + np.abs(np.asarray(d_in_total[name])) + 1e-300)
        report[name] = (float(np.nanmax(forward)), float(np.max(mismatch / size)))
    return report


# Forward conservation of every species by the step itself, measured on these
# cases (float64, both expression forms) at 4e-16 relative: rounding of a few
# additions. The tangent-linear mismatch is held to the same arithmetic scaled by
# the tangent's own conditioning, 1e-11 of the contributions' magnitude.
FORWARD_TOLERANCE = 1e-13
TANGENT_TOLERANCE = 1e-11

REGIMES = {
    "mixed": ("ordinary", "above_mean_hold", "mean_hold_band", "aerosol_hold_band", "empty"),
    "ordinary": ("ordinary", "empty"),
    "above_mean_hold": ("above_mean_hold",),
    "mean_hold_band": ("mean_hold_band",),
    "aerosol_hold_band": ("aerosol_hold_band", "mean_hold_band"),
}


@pytest.mark.parametrize("cancellation_free", [None, True])
@pytest.mark.parametrize("regime", sorted(REGIMES))
def test_dnum_all_soa_conserves_every_species_in_the_tangent(regime, cancellation_free):
    for seed in range(2):
        state = _coagulation_state(48, seed, kinds=REGIMES[regime])
        report = _conservation_report(state, jnp.float64, seed + 10, cancellation_free=cancellation_free)
        for species, (forward, tangent) in report.items():
            assert forward < FORWARD_TOLERANCE, (species, forward)
            assert tangent < TANGENT_TOLERANCE, (species, tangent)


def test_dnum_all_soa_array_api_keeps_the_callers_mean():
    """With ``consistent_mean_mass`` False the mean is an independent input, so a
    product keeps its plain derivative (the means carry the caller's own)."""
    state = _coagulation_state(8, 4, kinds=REGIMES["ordinary"])
    x = _inputs(state, jnp.float64)
    x_t = _random_tangents(x, 1)
    mass18 = tuple(x[0][jn] for jn in range(18))
    number7 = tuple(x[1][m] for m in range(7))
    pttn = _average_pttn_soa(mass18, number7)

    def run(means):
        zero = jnp.zeros_like(x[1][0])
        return coagulation._dnum_all_soa(
            mass18, number7, jnp.asarray(state["temperature"]), jnp.asarray(state["pressure"]),
            tuple(x[2][m] for m in range(7)), tuple(x[3][m] for m in range(7)),
            tuple(x[6][i] for i in range(3)), x[4], (x[5],) + (zero,) * 17, means,
            jnp.asarray(state["timestep"]), consistent_mean_mass=False)[0]

    primal = jax.jit(run)(pttn)
    zero_tangent = jax.jvp(run, (pttn,), (tuple(jnp.zeros_like(p) for p in pttn),))[1]
    np.testing.assert_array_equal(np.asarray(primal), np.asarray(jax.jit(run)(pttn)))
    # No apportioned term: a zero tangent in the means gives a zero derivative.
    assert all(float(jnp.abs(t).max()) == 0.0 for t in zero_tangent)
    del x_t


def test_dnum_all_soa_float32_derivatives_are_finite():
    with _x64(False):
        for seed in range(2):
            state = _coagulation_state(64, seed)
            x = _inputs(state, jnp.float32)
            tangents = _random_tangents(x, seed)

            def run(*a):
                return _run_soa(a, state, jnp.float32)

            out, d_out = jax.jit(lambda p, t: jax.jvp(run, p, t))(x, tangents)
            assert all(np.isfinite(np.asarray(v)).all() for v in (*out, *d_out))
            _, pullback = jax.vjp(run, *x)
            cotangents = jax.jit(pullback)(tuple(jnp.ones_like(o) for o in out))
            assert all(np.isfinite(np.asarray(c)).all() for c in cotangents)


# --- Redistribution (conserves by multiplying masses and numbers by held fractions) ----

def test_redistribution_conserves_every_species_in_the_tangent():
    state = _coagulation_state(48, 5)
    x = _inputs(state, jnp.float64)
    tangents = _random_tangents(x, 3)

    def run(mass, number):
        mass18 = tuple(mass[jn] for jn in range(18))
        number7 = tuple(number[m] for m in range(7))
        out_mass, _ = _repartition_all_soa(mass18, number7, _soluble_dry_radius_soa(mass18, number7))
        return jnp.stack(out_mass)

    out, d_out = jax.jvp(run, x[:2], tangents[:2])
    for members in SPECIES_COMPONENTS.values():
        d_in = sum(tangents[0][jn] for jn in members)
        mismatch = np.abs(np.asarray(sum(d_out[jn] for jn in members) - d_in))
        size = np.asarray(sum(jnp.abs(d_out[jn]) for jn in members)) + np.abs(np.asarray(d_in)) + 1e-300
        assert (mismatch / size).max() < TANGENT_TOLERANCE


# --- The sulfate-only API (delcoa) ------------------------------------------------------

def _delcoa_case(n, seed):
    rng = np.random.default_rng(seed)
    number = np.zeros((n, 7))
    for mode in range(4):
        pick = rng.integers(0, 4, n)
        low = np.stack([_loguniform(rng, 1e-2, 1e4, n), _loguniform(rng, 2e-9, 1e-6, n),
                        _loguniform(rng, 1.2e-10, 1e-9, n), np.zeros(n)])
        number[:, mode] = low[pick, np.arange(n)]
    sulfate = number[:, :4] * _loguniform(rng, 1e2, 1e7, (n, 4))
    a = _loguniform(rng, 1e-12, 1e-5, (n, 4))
    b = np.where(rng.uniform(size=(n, 4)) < 0.8, _loguniform(rng, 1e-12, 1e-3, (n, 4)), 0.0)
    b[:, 2:] = 0.0      # AS and CS have no inter-modal sink: a loss there would leave the sulfate nowhere to go
    fraction1 = rng.dirichlet(np.ones(6), n)
    fraction2 = np.zeros((n, 6))
    fraction2[:, 1:] = rng.dirichlet(np.ones(5), n)
    nucleated = np.where(rng.uniform(size=n) < 0.5, _loguniform(rng, 1e-2, 3e4, n), 0.0)
    delta = np.zeros((n, 4))
    delta[:, 0] = nucleated * rng.uniform(5.0, 500.0, n)
    return dict(sulfate=sulfate, number=number, delta=delta, nucleated=nucleated, a=a, b=b,
                fraction1=fraction1, fraction2=fraction2, timestep=1800.0)


@pytest.mark.parametrize("cancellation_free", [None, True])
def test_delcoa_conserves_sulfate_in_the_tangent(cancellation_free):
    case = _delcoa_case(96, 0)
    keys = ("sulfate", "number", "delta", "nucleated", "a", "b", "fraction1", "fraction2")
    x = tuple(jnp.asarray(case[k]) for k in keys)

    def run(*args):
        return coagulation.delcoa(*args[:3], *args[3:4], *args[4:], case["timestep"],
                                  cancellation_free=cancellation_free)[0]

    rng = np.random.default_rng(1)
    tangents = (jnp.asarray(rng.normal(size=x[0].shape)) * 1e9,
                jnp.asarray(rng.normal(size=x[1].shape)) * (case["number"] + 1e-6),
                jnp.asarray(rng.normal(size=x[2].shape)) * 1e9 * (case["delta"] > 0),
                jnp.asarray(rng.normal(size=x[3].shape)) * (case["nucleated"] + 1e-6),
                jnp.asarray(rng.normal(size=x[4].shape)) * x[4] * 0.1,
                jnp.asarray(rng.normal(size=x[5].shape)) * x[5] * 0.1,
                jnp.zeros_like(x[6]), jnp.zeros_like(x[7]))
    out, d_out = jax.jvp(run, x, tangents)
    total_in = case["sulfate"].sum(axis=-1) + case["delta"][:, 0]
    forward = np.abs(np.asarray(out.sum(axis=-1)) - total_in) / total_in
    assert forward.max() < FORWARD_TOLERANCE
    d_in = tangents[0].sum(axis=-1) + tangents[2][:, 0]
    mismatch = np.abs(np.asarray(d_out.sum(axis=-1) - d_in))
    size = np.asarray(jnp.abs(d_out).sum(axis=-1) + jnp.abs(d_in)) + 1e-300
    assert (mismatch / size).max() < TANGENT_TOLERANCE


def test_delcoa_float32_derivatives_are_finite():
    with _x64(False):
        case = _delcoa_case(96, 1)
        keys = ("sulfate", "number", "delta", "nucleated", "a", "b", "fraction1", "fraction2")
        x = tuple(jnp.asarray(case[k], jnp.float32) for k in keys)

        def run(*args):
            return coagulation.delcoa(*args[:3], *args[3:4], *args[4:], 1800.0)[0]

        out, d_out = jax.jit(lambda p, t: jax.jvp(run, p, t))(x, tuple(jnp.ones_like(v) * 1e9 for v in x))
        assert np.isfinite(np.asarray(d_out)).all()
        _, pullback = jax.vjp(run, *x)
        assert all(np.isfinite(np.asarray(c)).all() for c in jax.jit(pullback)(jnp.ones_like(out)))


# --- the whole step ----------------------------------------------------------------

STEP_OPTIONS = {
    "default": {},
    "derivative_options": dict(resident_hold_share=0.2, interpolated_growth_derivative=True,
                               insoluble_residue_hold=0.5),
    "cancellation_free": dict(cancellation_free=True),
}
# Modes moved into a hold band, per cell (cell index modulo 4; 0 leaves the
# random population as drawn): between HOLD_AERNL and HOLD_MEAN_AERNL the
# per-particle means are held, between CMIN_AERNL and HOLD_AERNL every hold acts.
STEP_BANDS = ({}, {1: 3e-8, 4: 3e-8}, {0: 5e-10, 1: 5e-10, 4: 5e-10}, {2: 3e-8, 5: 3e-8, 6: 3e-8})
# Sulfur (the four sulfate modes and the gas), BC, OC, sea salt, dust.
STEP_SPECIES = ((0, 4), (4, 8), (8, 12), (12, 14), (14, 18))


def _step_cases(n, seed):
    """Random cells with the modes of ``STEP_BANDS`` scaled into the hold bands at fixed particle size."""
    cases = random_cases(n, seed)
    mass, number = cases["mass"].copy(), cases["number"].copy()
    for cell in range(n):
        for mode, target in STEP_BANDS[cell % len(STEP_BANDS)].items():
            if number[cell, mode] > 0:
                factor = target / number[cell, mode]
                number[cell, mode] *= factor
                members = [jn for jn in range(18) if COMPONENT_MODE[jn] == mode]
                mass[cell, members] *= factor
    cases.update(mass=mass, number=number)
    return cases


def _species_sums(mass, gas):
    return jnp.stack([mass[:, lo:hi].sum(-1) + (gas if lo == 0 else 0.0) for lo, hi in STEP_SPECIES], -1)


@pytest.mark.parametrize("options", sorted(STEP_OPTIONS))
@pytest.mark.parametrize("organic", [0, 1])
def test_step_all_conserves_every_species_in_the_tangent(options, organic):
    """The tangent of each species' total after ``step_all`` is the total of the input tangents.

    The forward step conserves sulfur (aerosol plus gas, production being a
    fixed source), BC, OC, sea salt and dust; so does its derivative, with
    modes in every hold band, for the default and the optional derivatives.
    On the step without ``_ad.apportion`` the BC and OC mismatch is of order one.
    """
    table = load_kappa_table(default_kappa_table_path())
    cases = _step_cases(48, seed=11)
    held = (cases["number"] > CMIN_AERNL) & (cases["number"] <= HOLD_MEAN_AERNL)
    assert held.any(axis=1).sum() >= 24  # the hold bands are populated

    def totals(mass, number, gas):
        result = step_all(FullState(mass, number, gas), cases["temperature"], cases["pressure"],
                          cases["relative_humidity"], cases["timestep"], cases["production"],
                          cases["cloud_fraction"], table, cases["forest_fraction"], cases["in_pbl"],
                          nucleation_scheme=1, organic_scheme=organic, **STEP_OPTIONS[options])
        return _species_sums(result.state.mass, result.state.gas)

    primals = tuple(jnp.asarray(cases[name]) for name in ("mass", "number", "gas"))
    # A BC, OC, sea-salt or dust mass at or below CMIN_AERML, or in a mode at
    # or below CMIN_AERNL, is not carried by the forward step (its mean is the
    # native zero), so it has no derivative to conserve and is not perturbed.
    carried = np.ones(cases["mass"].shape, bool)
    for jn in range(4, 18):
        carried[:, jn] = (cases["mass"][:, jn] > CMIN_AERML) & (cases["number"][:, COMPONENT_MODE[jn]] > CMIN_AERNL)
    assert (carried[:, 4:] & held[:, [COMPONENT_MODE[jn] for jn in range(4, 18)]]).sum() >= 24
    rng = np.random.default_rng(5)
    for _ in range(2):
        tangents = tuple(value * rng.uniform(-1.0, 1.0, value.shape) for value in primals)
        tangents = (tangents[0] * carried,) + tangents[1:]
        _, out = jax.jvp(totals, primals, tangents)
        expected = _species_sums(tangents[0], tangents[2])
        scale = _species_sums(jnp.abs(tangents[0]), jnp.abs(tangents[2]))
        assert bool(jnp.all(jnp.isfinite(out)))
        mismatch = jnp.where(scale > 0, jnp.abs(out - expected) / jnp.where(scale > 0, scale, 1.0), 0.0)
        assert float(mismatch.max()) < 1e-11, np.asarray(mismatch.max(0))
