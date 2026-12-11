# Copyright 2026 Reflective
# Portions derived from HAMMOZ M7, Copyright (c) 2021 hammoz;
# see NOTICE and LICENSES/BSD-3-Clause-HAMMOZ.txt.
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
"""Native M7 sulfuric-acid condensation, in cm-based aerosol units.

These formulas are specific to M7: gas/sulfate molecules/cm3, number particles/
cm3, radius cm, sink s-1 and production molecules/cm3/s. Insoluble condensate is
returned separately for the native coating stage; it is zero in sulfate-only
soluble experiments. Temperature and pressure are K and Pa.
"""
from typing import NamedTuple

import jax.numpy as jnp

from m7_jax import _ad, precision
from m7_jax.constants import HOLD_RADIUS, ACCOMMODATION, H2SO4_MOLAR_MASS, PI, RERG


class CondensationSink(NamedTuple):
    total: object
    modal: object


class CondensationResult(NamedTuple):
    gas: object
    sulfate: object
    insoluble_sulfate: object


def _condensation_sink_soa(number7, radius7, temperature_k, pressure_pa):
    """Tuple-of-arrays implementation of ``m7_h2so4_cs`` for seven modes."""
    dtype = jnp.result_type(number7[0], radius7[0], 1.0)
    cell_shape = number7[0].shape
    temperature = jnp.broadcast_to(jnp.asarray(temperature_k, dtype=dtype), cell_shape)
    pressure = jnp.broadcast_to(jnp.asarray(pressure_pa, dtype=dtype), cell_shape)
    diffusion = .073 * (1000. / (pressure / 100.)) * (temperature / 298.15)**1.5
    velocity = jnp.sqrt(8. * RERG * temperature / PI / H2SO4_MOLAR_MASS)
    mean_path = 8. * diffusion / PI / velocity
    mean_path_sq = mean_path * mean_path
    four_pi_diff = 4. * PI * diffusion
    four_diff = 4. * diffusion
    modal = []
    for m in range(7):
        r_m = radius7[m]
        # A radius at or below HOLD_RADIUS is a constant in the derivative.
        safe_r = _ad.hold_below(jnp.where(r_m > 0., r_m, 1.), HOLD_RADIUS)
        transition_distance = (_ad.div((safe_r + mean_path)**3 - (safe_r**2 + mean_path_sq)**1.5,
                                       3. * safe_r * mean_path) - safe_r)
        mod_m = _ad.div(four_pi_diff * safe_r,
            _ad.div(four_diff, velocity * safe_r * ACCOMMODATION[m])
            + _ad.div(safe_r, safe_r + transition_distance, hold=HOLD_RADIUS))
        modal.append(jnp.where(r_m > 0., mod_m * number7[m], 0.))
    total = modal[0]
    for m in range(1, 7):
        total = total + modal[m]
    return total, tuple(modal)


def condensation_sink(number_cm3, radius_cm, temperature_k, pressure_pa):
    """Port m7_h2so4_cs for seven modes, preserving its ordered reduction."""
    number, radius = jnp.asarray(number_cm3), jnp.asarray(radius_cm)
    if number.shape[-1:] != (7,) or radius.shape != number.shape:
        raise ValueError('number and radius must have matching (...,7) shape')
    dtype = jnp.result_type(number, radius, temperature_k, pressure_pa, 1.0)
    number7 = tuple(jnp.asarray(number[..., m], dtype=dtype) for m in range(7))
    radius7 = tuple(jnp.asarray(radius[..., m], dtype=dtype) for m in range(7))
    total, modal7 = _condensation_sink_soa(number7, radius7, temperature_k, pressure_pa)
    return CondensationSink(total, jnp.stack(modal7, axis=-1))


def _clear_sky_native(gas, production, safe_sink, cloud, timestep):
    """m7_prod_cond's cloud-free gas left and condensate, native expressions."""
    clear_final = jnp.maximum((gas - _ad.div(production, safe_sink))
        * jnp.exp(-safe_sink * timestep) + _ad.div(production, safe_sink), 0.)
    clear_condensed = (1. - cloud) * (gas - clear_final + production * timestep)
    return clear_final, clear_condensed


def _clear_sky_cancellation_free(gas, production, safe_sink, cloud, timestep):
    """The same two quantities in their cancellation-free forms (see
    :func:`produce_and_condense`)."""
    exposure = safe_sink * timestep
    growth = -jnp.expm1(-exposure)
    unclamped = gas * jnp.exp(-exposure) + _ad.div(production, safe_sink) * growth
    clear_final = jnp.maximum(unclamped, 0.)
    # Where the native MAX(.,0) clamps the gas left (only possible for a
    # negative production -- the host's H2SO4 tendency, which ECHAM passes
    # unsigned), the native condensate is gas + P*dt; elsewhere it is
    # gas*G + (P/k)*(x + expm1(-x)).
    clear_condensed = (1. - cloud) * jnp.where(
        unclamped < 0., gas + production * timestep,
        gas * growth + _ad.div(production, safe_sink) * (exposure + jnp.expm1(-exposure)))
    return clear_final, clear_condensed


def _produce_and_condense_soa(gas_cm3, production_cm3_s, sulfate4, sink, modal_sink7,
                              cloud_fraction, timestep, *, cancellation_free=None):
    """Tuple-of-arrays implementation of ``m7_prod_cond``."""
    # The clear-sky arithmetic runs in the promotion of all its operands, so
    # the precision rule and the casts below follow that dtype.
    dtype = jnp.result_type(gas_cm3, production_cm3_s, sink, *sulfate4, *modal_sink7, cloud_fraction,
                            timestep, 1.0)
    gas = jnp.asarray(gas_cm3, dtype=dtype)
    production = jnp.asarray(production_cm3_s, dtype=dtype)
    sink = jnp.asarray(sink, dtype=dtype)
    active = sink > 1e-10
    safe_sink = jnp.where(active, sink, 1.)
    cloud = jnp.clip(jnp.asarray(cloud_fraction, dtype=dtype), 0., 1.)
    timestep = jnp.asarray(timestep, dtype=dtype)
    clear_args = (gas, production, safe_sink, cloud, timestep)
    if precision.cancellation_free(dtype, cancellation_free):
        clear_final, clear_condensed = _clear_sky_cancellation_free(*clear_args)
    else:
        # The native expressions' partial derivatives are huge and cancel
        # (each carries P/k**2), and overflow in float32; they are
        # differentiated as the identical cancellation-free form.
        clear_final, clear_condensed = _ad.with_gradient_of(
            _clear_sky_native, _clear_sky_cancellation_free)(*clear_args)
    cloudy_condensed = cloud * (gas + production * timestep)
    deposits = [_ad.div(modal_sink7[m], safe_sink) * clear_condensed for m in range(7)]
    cell_shape = jnp.broadcast_shapes(sulfate4[0].shape, modal_sink7[0].shape, gas.shape, sink.shape)
    # Native precedence CS, AS, KS, NS, CI, AI, KI, including cloudy fallback.
    remaining = jnp.ones(cell_shape, dtype=bool)
    for index in (3, 2, 1, 0, 6, 5, 4):
        receives = remaining & (modal_sink7[index] > 0.)
        deposits[index] = deposits[index] + jnp.where(receives, cloudy_condensed, 0.)
        remaining = remaining & ~receives
    deposits = [jnp.where(active, d, 0.) for d in deposits]
    final_gas = jnp.where(active, (1. - cloud) * clear_final, gas + timestep * production)
    return (
        final_gas,
        tuple(sulfate4[m] + deposits[m] for m in range(4)),
        (deposits[4], deposits[5], deposits[6]),
    )


def produce_and_condense(gas_cm3, production_cm3_s, sulfate, sink, modal_sink,
                         cloud_fraction, timestep, *, cancellation_free=None):
    """Port m7_prod_cond; sulfate has four soluble modes on its last axis.

    For sink <=1e-10/s only gas production occurs, even in a full cloud. Above
    that threshold, cloud-free condensate follows modal sinks and cloudy
    condensate goes to the largest occupied soluble mode (then insoluble 7,6,5).
    In float64 the native expression and clipping are preserved, including
    their cancellation when the source/sink balance is large. Narrower
    dtypes (:func:`precision.cancellation_free`) evaluate the same two
    quantities in forms that are identical in real arithmetic but free of
    that cancellation. With ``x = sink*dt``, ``E = exp(-x)`` and
    ``G = 1 - E = -expm1(-x)``:

    - cloud-free gas left, native ``(gas - P/sink)*E + P/sink``, which
      cancels when ``P/sink`` dominates and ``E ~ 1``, is
      ``gas*E + (P/sink)*G``;
    - cloud-free condensate, native ``gas - clear_final + P*dt``, which
      subtracts two nearly equal totals whenever little condenses (a 1e8
      cm-3 reservoir in float32 gives deposits of either sign, -3e4
      molecules cm-3 on an insoluble mode), is
      ``gas*G + (P/sink)*(x + expm1(-x))``.

    For non-negative production both are sums of non-negative terms
    (``x + expm1(-x) >= 0`` holds in floating point because ``-x`` is
    representable and the true value lies above it), so the gas and every
    deposit are non-negative and accurate to a few roundings. A negative
    production (the coupled host's H2SO4 tendency, which ECHAM passes as
    ``zdgso4 = pxtte`` without a sign restriction) keeps the native
    ``MAX(., 0)`` on the gas, and where that clamp acts the condensate is the
    native ``gas + P*dt`` exactly; ``x + expm1(-x)`` keeps an absolute error of one
    rounding of ``x``, i.e. of the step's production ``P*dt``.
    ``cancellation_free`` (static ``None``/``True``/``False``) overrides that
    dtype rule; see :func:`precision.cancellation_free`.
    """
    sulfate, modal_sink = jnp.asarray(sulfate), jnp.asarray(modal_sink)
    if sulfate.shape[-1:] != (4,) or modal_sink.shape != sulfate.shape[:-1] + (7,):
        raise ValueError('sulfate (...,4) and modal_sink (...,7) must share leading dimensions')
    sulfate4 = tuple(sulfate[..., m] for m in range(4))
    modal_sink7 = tuple(modal_sink[..., m] for m in range(7))
    final_gas, new_sulfate4, insoluble3 = _produce_and_condense_soa(
        gas_cm3, production_cm3_s, sulfate4, sink, modal_sink7,
        cloud_fraction, timestep, cancellation_free=cancellation_free,
    )
    return CondensationResult(
        final_gas,
        jnp.stack(new_sulfate4, axis=-1),
        jnp.stack(insoluble3, axis=-1),
    )
