# Copyright 2026 Reflective
# SPDX-License-Identifier: Apache-2.0
"""Reverse-mode-safe elementary operations with bit-identical forward values.

M7's native expressions are evaluated in every cell and masked with
``jnp.where``, and its gates (``cmin_aernl``, ``cminvol``, ...) admit values
far below one. Two derivative rules then overflow even where the function
itself is perfectly well behaved:

- ``d(x/y)/dy = -x/y**2``: ``y**2`` underflows (to zero in float32 for
  ``|y| < 1e-19``), so a quotient with a small but valid denominator gets an
  infinite partial derivative;
- ``d(x**(1/3))/dx`` is infinite at ``x = 0``.

A masked branch's zero cotangent times such an infinity is NaN, and an
unmasked one is infinite, either way poisoning every input gradient. The
helpers below return exactly the same forward value as the plain operation
(bit for bit) and differentiate it without the overflowing intermediate.
"""
import functools

import jax
import jax.numpy as jnp


def hold_where(x, held):
    """``x`` unchanged, with a zero derivative wherever ``held`` is true.

    The intensive properties of a mode that holds next to nothing (mean
    particle mass, radius, density) have derivatives of order ``1/reservoir``
    that no consumer sees (each is weighted by the mode's mass or number) and
    that overflow float32 a few operations later. The value is untouched.
    """
    return jnp.where(held, jax.lax.stop_gradient(x), x)


def hold_below(x, threshold):
    """``x`` unchanged, with a zero derivative where ``x <= threshold`` (or NaN)."""
    return jnp.where(x > threshold, x, jax.lax.stop_gradient(x))


@functools.partial(jax.custom_jvp, nondiff_argnums=(2, 3))
def _div(x, y, hold, keep_numerator):
    return x / y


@_div.defjvp
def _div_jvp(hold, keep_numerator, primals, tangents):
    x, y = primals
    dx, dy = tangents
    quotient = x / y
    if hold is None:
        return quotient, jnp.broadcast_to((dx - quotient * dy) / y, quotient.shape)
    # Below ``hold`` the denominator is an empty reservoir. The safe
    # denominator keeps the discarded branch finite, so the transposed rule
    # never forms ``0 * inf``.
    live = y > hold
    safe_y = jnp.where(live, y, 1.0)
    safe_q = x / safe_y
    tangent = jnp.where(live, (dx - safe_q * dy) / safe_y, 0.0)
    if keep_numerator:
        # The quotient is a per-particle mean that the caller multiplies back
        # by the reservoir: its derivative with respect to the numerator is
        # what carries the extensive quantity's own derivative, so only the
        # denominator's part is held.
        positive_y = jnp.where(y > 0, y, 1.0)
        tangent = jnp.where(live, tangent, dx / positive_y)
    return quotient, jnp.broadcast_to(tangent, quotient.shape)


def div(x, y, hold=None, keep_numerator=False):
    """``x / y``, differentiated as ``(dx - (x/y)*dy)/y`` (no ``y**2``).

    With ``hold`` (a static float, the denominator below which the reservoir
    is empty) the derivative with respect to both arguments is exactly zero
    for ``y <= hold``; the value is ``x / y`` either way. With
    ``keep_numerator`` the derivative with respect to ``x`` stays ``dx / y``
    below ``hold``: for a mean per particle (``mass / number``) that is
    multiplied back by the number, the numerator's derivative is the
    extensive quantity's own and is not an intensive property to hold.
    """
    return _div(x, y, hold, keep_numerator)


@functools.partial(jax.custom_jvp, nondiff_argnums=(4, 5))
def _apportion(value, numerator, count, denominator, hold, scale):
    return value


@_apportion.defjvp
def _apportion_jvp(hold, scale, primals, tangents):
    value, numerator, count, denominator = primals
    _, d_numerator, d_count, d_denominator = tangents
    live = denominator > hold
    safe_denominator = jnp.where(denominator > 0, denominator, 1.0)
    share = count / safe_denominator
    # A masked cell can meet a zero or denormal denominator; its share only
    # has to stay finite so that a zero cotangent times it is zero.
    share = jnp.where(jnp.isfinite(share), share, 0.0)
    # ``mean`` is formed only where the reservoir is live (denominator above
    # ``hold``), so neither ``numerator/denominator`` nor ``1/denominator**2``
    # appears where the denominator is tiny and the numerator's tangent huge.
    mean = numerator / jnp.where(live, denominator, 1.0)
    own = share * d_numerator
    redistribution = jnp.where(live, mean * (d_count - share * d_denominator), 0.0)
    tangent = scale * (own + redistribution)
    return value, jnp.broadcast_to(tangent, jnp.shape(value)).astype(jnp.result_type(value))


def apportion(value, numerator, count, denominator, hold, scale=1.0):
    """``value = scale * count * (numerator / denominator)``: an extensive amount
    carved from a reservoir, differentiated so that the carving conserves it.

    ``numerator`` is a reservoir's extensive quantity (a species mass),
    ``denominator`` its particle count and ``count`` the particles of it that
    this product carries (survivors, a loss, a partition of a loss, aged
    particles). ``value`` is the caller's native expression for the product,
    returned bit for bit. Its derivative is the share ``s = count/denominator``
    times the reservoir's own derivative, plus the product rule's
    redistribution term::

        d(value)/scale = s*d(numerator) + mean*(d(count) - s*d(denominator)),
        mean = numerator/denominator,

    which is the exact derivative of ``count*numerator/denominator`` arranged
    so that ``numerator/denominator`` and ``1/denominator**2`` are never
    formed with a tiny denominator: in native units ``d(numerator)`` reaches
    1e31 and ``1/denominator`` 1e10, which overflows float32.

    For ``denominator <= hold`` (a static float: the reservoir is empty) the
    share is a constant and only ``s*d(numerator)`` remains. For any set of
    products whose counts sum to ``denominator`` the derivatives then sum to
    ``d(numerator)``, above and below ``hold``: the carving conserves the
    reservoir in the tangent-linear model as it does in the forward step.

    ``value`` is detached before entering the rule, so the transposed rule
    never sends a cotangent back through the native quotient, whose partial
    derivatives can be infinite (a zero cotangent times one is NaN). The rule
    is linear in the tangents. ``scale`` (a static float) is the unit factor
    of the native expression.
    """
    return _apportion(jax.lax.stop_gradient(value), numerator, count, denominator, hold, scale)


def cbrt_volume(x, hold=None):
    """``x**(1/3)`` for a non-negative volume, with a zero derivative at 0.

    The value is ``x**(1/3)`` bit for bit: 0 at 0, NaN for a negative or NaN
    argument. Only the masked zero's derivative changes, from infinity to 0.
    ``hold`` (a static float, same unit as ``x``) extends the zero derivative
    to every ``x <= hold``: the radius of a particle smaller than ``hold`` is
    a constant, because its derivative ``r/(3x)`` grows without bound as the
    mode empties.
    """
    live = x > (0 if hold is None else hold)
    root = jnp.where(live, x, 1.0) ** (1 / 3)
    plain = jnp.where(x > 0, jnp.where(x > 0, x, 1.0) ** (1 / 3), jnp.where(x == 0, 0.0, jnp.nan))
    return jnp.where(live, root, jax.lax.stop_gradient(plain))


def sqrt(x, hold=None):
    """``sqrt(x)`` with a finite reverse-mode derivative at ``x = 0``.

    The forward value is ``jnp.sqrt(x)`` bit for bit: zero (of either sign)
    returns itself, and every other value, NaN and negatives included, goes
    through ``jnp.sqrt`` unchanged. The derivative ``1/(2 sqrt(x))`` is
    infinite at 0. Masked branches meet exactly 0, for example the analytical
    decay's nucleating radicals without a source, or the coagulation jump
    distance of two empty modes, and their zero cotangent times that infinity
    is NaN. The double ``where`` gives the zero a zero derivative instead.
    ``hold`` (a static float, same unit as ``x``) extends the zero derivative
    to every ``x <= hold``; the value is ``jnp.sqrt(x)`` either way.
    """
    if hold is not None:
        live = x > hold
        return jnp.where(live, jnp.sqrt(jnp.where(live, x, 1.0)), jax.lax.stop_gradient(jnp.sqrt(x)))
    zero = x == 0
    return jnp.where(zero, x, jnp.sqrt(jnp.where(zero, 1.0, x)))


def with_gradient_of(value_fn, gradient_fn):
    """``value_fn``'s value, differentiated as ``gradient_fn``.

    For two forms of the same function in real arithmetic -- a native
    expression whose partial derivatives are huge and cancelling (and
    overflow in float32), and an algebraically identical form whose are not
    -- this returns ``value_fn``'s value bit for bit and ``gradient_fn``'s
    derivative, which is the derivative of the same function.
    """
    @jax.custom_jvp
    def f(*args):
        return value_fn(*args)

    @f.defjvp
    def _jvp(primals, tangents):
        return value_fn(*primals), jax.jvp(gradient_fn, primals, tangents)[1]

    return f


def frozen(x, dtype=None):
    """A lookup-table constant: ``x`` as an array of ``dtype`` with no gradient.

    Tables are data, never differentiated; detaching them up front keeps
    reverse mode from building scatter-add cotangents for their gathers.
    """
    return jax.lax.stop_gradient(jnp.asarray(x, dtype=dtype))
