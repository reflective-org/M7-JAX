# Copyright 2026 Reflective
# Portions derived from HAMMOZ M7, Copyright (c) 2021 hammoz;
# see NOTICE and LICENSES/BSD-3-Clause-HAMMOZ.txt.
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
"""Native pure-sulfate mean particle properties and both M7 water options."""
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import _ad
from scipy.io import netcdf_file

from .constants import (PI, AVOGADRO, SO4_MOLAR_MASS, H2SO4_MOLAR_MASS,
    SULFATE_DENSITY, SULFATE_KAPPA, CMIN_AERNL, CMIN_AERML, CMINVOL, CMINRAD,
    CRITICAL_MOLECULES, RAM2CMR, CMR2RAM, WVB, GMB, HOLD_MEAN_AERNL, HOLD_RADIUS, HOLD_VOL, HOLD_VOLFRAC,
    MODE_RADIUS_BOUNDS,
    COMPONENT_SPECIES, COMPONENT_MODE, SPECIES_DENSITY, SPECIES_KAPPA,
    FAC_UG, FAC_MOLEC, CDCONV, CEPSSEC)

_METER_PER_CM = float(np.float32(1e-2))  # Native default-real 1.E-2 promoted to dp.
_COMPONENTS_BY_MODE = tuple(tuple(jn for jn in range(18) if COMPONENT_MODE[jn] == mode) for mode in range(7))


class KappaTable(NamedTuple):
    growth: object
    radius: object
    temperature: object
    humidity: object
    kappa: object


class PreparedKappaTable(NamedTuple):
    """Pre-transposed, stop-gradient kappa lookup table for 1-D cache-coherent gathers.

    ``growth_thrk_flat`` flattens ``growth`` after transposing ``(ir, it, ih, ik)``
    to ``(it, ih, ir, ik)`` so all four modes of a cell share one ``(it, ih)``
    21.5 KB block in cache and avoid 4-D gather/scatter overhead under AD.
    """
    growth_thrk_flat: object
    n_r: int
    n_t: int
    n_rh: int
    n_k: int
    r_log_lo: object
    r_log_hi: object
    t_lo: object
    t_hi: object
    k_lo: object
    k_hi: object
    rh_0: object
    rh_1: object
    rh_2: object
    # (n_t*n_rh*n_r*n_k, 4): slopes of the growth factor at each node along the
    # (it, ih, ir, ik) index axes (central differences, one-sided at the edges),
    # in the same flat order; the derivative of the interpolated-growth lookup.
    # None unless ``prepare_kappa_table(..., growth_slopes=True)``: the four
    # slope arrays are four times the table.
    growth_slopes_flat: object = None


def _growth_slopes_flat(thrk):
    """``(n_t*n_rh*n_r*n_k, 4)`` central-difference slopes of the ``(t, rh, r, k)`` growth array."""
    return jax.lax.stop_gradient(jnp.stack(jnp.gradient(thrk), axis=-1).reshape(-1, 4))


def prepare_kappa_table(table, *, dtype=None, growth_slopes=False):
    """Prepare a :class:`KappaTable` for fast 1-D gather without AD scatter bloat.

    Idempotent: a :class:`PreparedKappaTable` is returned as is, or re-cast
    when ``dtype`` differs. Prepare once outside ``jit`` when the table would
    otherwise be a traced argument, so the transpose is not repeated per call.

    ``growth_slopes`` (static, default False) also builds the node slopes of
    the growth factor that ``interpolated_growth_derivative`` reads
    (``growth_slopes_flat``). They are four times the size of the table (108 MiB
    against 22 MiB in float32), so they exist only when asked for; a prepared
    table that lacks them gets them from its own ``growth_thrk_flat``, and one
    that has them keeps them whether or not they are asked for.
    """
    if isinstance(table, PreparedKappaTable):
        if dtype is not None and table.growth_thrk_flat.dtype != jnp.dtype(dtype):
            table = table._replace(**{name: _ad.frozen(getattr(table, name), dtype)
                                      for name in _PREPARED_KAPPA_ARRAYS if getattr(table, name) is not None})
        if growth_slopes and table.growth_slopes_flat is None:
            thrk = table.growth_thrk_flat.reshape(table.n_t, table.n_rh, table.n_r, table.n_k)
            table = table._replace(growth_slopes_flat=_growth_slopes_flat(thrk))
        return table
    growth, radius, temperature, humidity, kappa = (_ad.frozen(x, dtype) for x in table)
    n_r, n_t, n_rh, n_k = growth.shape
    log_r = jnp.log(radius)
    thrk = jnp.transpose(growth, (1, 2, 0, 3))
    return PreparedKappaTable(
        growth_thrk_flat=thrk.reshape(-1),
        growth_slopes_flat=_growth_slopes_flat(thrk) if growth_slopes else None,
        n_r=n_r, n_t=n_t, n_rh=n_rh, n_k=n_k,
        r_log_lo=log_r[0], r_log_hi=log_r[-1],
        t_lo=temperature[0], t_hi=temperature[-1],
        k_lo=kappa[0], k_hi=kappa[-1],
        rh_0=humidity[0], rh_1=humidity[1], rh_2=humidity[2],
    )


_PREPARED_KAPPA_ARRAYS = tuple(f for f in PreparedKappaTable._fields if not f.startswith('n_'))


def default_kappa_table_path():
    """Path of the authentic kappa table shipped as package data.

    In a source checkout ``m7_jax/data/lut_kappa.nc`` is a symlink to
    ``reference/input/lut_kappa.nc``. ``setup.py`` refuses to build without
    it, but a source tree used without installing (``PYTHONPATH=src``) or a
    copy of ``src/`` alone can still leave it dangling (or, where symlinks are
    not supported, a short text file holding the link target); this raises a
    ``FileNotFoundError`` naming the package data instead of a NetCDF error.
    """
    path = Path(__file__).resolve().parent / 'data' / 'lut_kappa.nc'
    try:
        with open(path, 'rb') as data:
            is_netcdf = data.read(3) == b'CDF'
    except FileNotFoundError:
        is_netcdf = False
    if not is_netcdf:
        raise FileNotFoundError(
            f'M7-JAX package data m7_jax/data/lut_kappa.nc is missing or not a NetCDF file ({path}). '
            'In a source checkout it links to reference/input/lut_kappa.nc; build or install from a '
            'checkout that contains that file, or pass load_kappa_table an explicit path.')
    return path


def load_kappa_table(path):
    """Read the authentic version-2 NetCDF table outside JIT; retain native axes."""
    with netcdf_file(Path(path), mmap=False) as data:
        if data._attributes.get('Version') != b'2.0':
            raise ValueError('This port requires the native version-2 kappa lookup table')
        names = ('GF', 'DryRadius', 'Temperature', 'RelativeHumidity', 'kappa')
        values = [np.array(data.variables[name].data, dtype=np.float64, copy=True) for name in names]
    if values[0].shape != tuple(len(x) for x in values[1:]):
        raise ValueError('Unexpected kappa table axis ordering')
    if not all(np.isfinite(x).all() for x in values) or any(np.any(np.diff(x) <= 0) for x in values[1:]):
        raise ValueError('Nonfinite lookup or unordered coordinate axis')
    return KappaTable(*(jnp.asarray(x) for x in values))


class Properties(NamedTuple):
    dry_radius: object  # cm; four soluble count-median radii
    wet_radius: object  # cm; seven modes, insoluble entries zero
    density: object     # g/cm3
    water: object       # kg/m3 air
    mean_sulfate: object  # molecules/particle; includes virtual first-mode cluster


def average_sulfate(sulfate, number):
    sulfate = jnp.asarray(sulfate)
    number = jnp.asarray(number, dtype=sulfate.dtype)[..., :4]
    active = (number > CMIN_AERNL) & (sulfate > CMIN_AERML)
    fallback = jnp.array((CRITICAL_MOLECULES, 0., 0., 0.), dtype=sulfate.dtype)
    mean = _ad.div(sulfate, jnp.where(active, number, 1.), hold=HOLD_MEAN_AERNL)
    return jnp.maximum(jnp.where(active, mean, fallback), 0.)


def _pad(values):
    return jnp.concatenate((values, jnp.zeros(values.shape[:-1]+(3,), dtype=values.dtype)), axis=-1)


def _nearest_index_bounds(value, n, lo, hi):
    """NINT-style (round-half-away-from-zero, here always nonnegative) nearest
    lookup index into an ``n``-point evenly spaced axis from ``lo`` to ``hi``
    (0-based; the native ``1+NINT(...)`` is 1-based into a Fortran array of the
    same length). Shared by the sulfate-only and multi-species kappa lookups.
    """
    position = (n - 1) * (jnp.clip(value, lo, hi) - lo) / (hi - lo)
    return jnp.floor(position + .5).astype(jnp.int32)


def _relative_humidity_index_bounds(rh, n_rh, rh_0, rh_1, rh_2):
    """Kappa-table RH index (redmine #260): the native compressed-geometric
    spacing ``ix_rh = CEILING(LOG(...)/log_rh_step_compress)`` clamped to
    [1, N_rh], from the axis' first three points.
    """
    first_step = rh_1 - rh_0
    compression = (rh_2 - rh_1) / first_step
    index = jnp.ceil(jnp.log(1 - (1 - compression) * (rh - rh_0) / first_step) / jnp.log(compression))
    return jnp.clip(index, 1, n_rh).astype(jnp.int32) - 1


def _kappa_th_offset(temperature, relative_humidity, prepared):
    """Cell-invariant ``(it * n_rh + ih) * (n_r * n_k)`` offset into ``growth_thrk_flat``."""
    it = _nearest_index_bounds(temperature, prepared.n_t, prepared.t_lo, prepared.t_hi)
    ih = _relative_humidity_index_bounds(
        relative_humidity, prepared.n_rh, prepared.rh_0, prepared.rh_1, prepared.rh_2
    )
    return (it * prepared.n_rh + ih) * (prepared.n_r * prepared.n_k)


def _growth_index_positions(t, rh, log_r, kappa, prepared):
    """Continuous ``(it, ih, ir, ik)`` positions on the kappa table's axes.

    The native lookup takes ``NINT`` of the T, radius and kappa positions and
    ``CEILING`` of the compressed-geometric RH one (see
    :func:`_nearest_index_bounds`, :func:`_relative_humidity_index_bounds`);
    these are the same positions before rounding, clipped to the table, with
    node ``k`` of every axis at position ``k``.
    """
    def uniform(value, n, lo, hi):
        return (n - 1) * (jnp.clip(value, lo, hi) - lo) / (hi - lo)

    first_step = prepared.rh_1 - prepared.rh_0
    compression = (prepared.rh_2 - prepared.rh_1) / first_step
    arg = 1 - (1 - compression) * (rh - prepared.rh_0) / first_step
    tiny = jnp.finfo(jnp.result_type(arg)).tiny
    ih = jnp.log(jnp.maximum(arg, tiny)) / jnp.log(compression)
    return (uniform(t, prepared.n_t, prepared.t_lo, prepared.t_hi),
            jnp.clip(ih, 0.0, prepared.n_rh - 1),
            uniform(log_r, prepared.n_r, prepared.r_log_lo, prepared.r_log_hi),
            uniform(kappa, prepared.n_k, prepared.k_lo, prepared.k_hi))


def _growth_lookup(prepared, th_offset, t, rh, log_r, kappa, interpolated):
    """Kappa-table growth factor: native nearest-node value; derivative per ``interpolated``.

    The value is always the native lookup, which is piecewise constant in
    temperature, RH, dry radius and kappa, so its exact derivative with
    respect to all four is zero. With ``interpolated`` (static) the value is
    unchanged bit for bit and the derivative is the slope of the table at the
    node the value came from (``growth_slopes_flat``: central differences
    along each index axis) times the derivative of the continuous index
    positions (:func:`_growth_index_positions`). That is the slope of the
    table's multilinear interpolant averaged over the two cells around the
    node, read with one gather at the lookup's own index.
    """
    ik = _nearest_index_bounds(kappa, prepared.n_k, prepared.k_lo, prepared.k_hi)
    ir = _nearest_index_bounds(log_r, prepared.n_r, prepared.r_log_lo, prepared.r_log_hi)
    flat = th_offset + ir * prepared.n_k + ik
    if not interpolated:
        return prepared.growth_thrk_flat[flat]
    if prepared.growth_slopes_flat is None:
        raise ValueError('interpolated_growth_derivative needs the table slopes (growth_slopes_flat): '
                         'prepare the table with prepare_kappa_table(table, growth_slopes=True)')
    arrays = {name: getattr(prepared, name) for name in _PREPARED_KAPPA_ARRAYS}
    ints = {name: getattr(prepared, name) for name in PreparedKappaTable._fields if name.startswith('n_')}

    @jax.custom_jvp
    def lookup(a, flat, t, rh, log_r, kappa):
        return a['growth_thrk_flat'][flat]

    @lookup.defjvp
    def lookup_jvp(primals, tangents):
        a, flat, *x = primals
        _, _, *dx = tangents
        frozen = PreparedKappaTable(**jax.tree_util.tree_map(jax.lax.stop_gradient, a), **ints)
        _, dpos = jax.jvp(lambda *v: _growth_index_positions(*v, frozen), tuple(x), tuple(dx))
        node = frozen.growth_slopes_flat[flat]
        tangent = sum(node[..., axis] * dpos[axis] for axis in range(4))
        primal_out = lookup(*primals)
        return primal_out, tangent.astype(primal_out.dtype)

    shape = jnp.broadcast_shapes(jnp.shape(t), jnp.shape(rh), jnp.shape(log_r), jnp.shape(kappa), jnp.shape(flat))
    t, rh, log_r, kappa, flat = (jnp.broadcast_to(v, shape) for v in (t, rh, log_r, kappa, flat))
    return lookup(arrays, flat, t, rh, log_r, kappa)


def _pure_sulfate_dry_radius(sulfate, number):
    """Four soluble dry count-median radii [cm] for the pure-sulfate ``water_scheme=1`` path."""
    mean = average_sulfate(sulfate, number)
    ram = jnp.asarray(RAM2CMR[:4], dtype=mean.dtype)
    dry_mass = SO4_MOLAR_MASS/AVOGADRO*mean
    volume = dry_mass/SULFATE_DENSITY
    return ram*_ad.cbrt_volume(volume/(4*PI/3), hold=(HOLD_RADIUS/ram)**3)


def properties(sulfate, number, temperature, humidity, table=None, *, water_scheme=1, pressure=101325., previous=None,
               sulfate_kappa=SULFATE_KAPPA):
    """Pure sulfate reduction of original averageproperties + kappa/equil chain.

    Registry SO4 molecular weight is used for kappa, native H2SO4 weight for
    Jacobson. This inherited distinction is deliberate. Empty first modes have
    a virtual critical cluster radius without adding physical sulfate.
    """
    mean = average_sulfate(sulfate, number)
    dtype = mean.dtype
    t = jnp.asarray(temperature, dtype=dtype)[..., None]
    rh = jnp.asarray(humidity, dtype=dtype)[..., None]
    ram = jnp.asarray(RAM2CMR[:4], dtype=dtype)
    if water_scheme == 1:
        if table is None:
            raise ValueError('water_scheme=1 requires the authentic kappa table')
        prepared = prepare_kappa_table(table, dtype=dtype)
        dry_mass = SO4_MOLAR_MASS/AVOGADRO*mean
        volume = dry_mass/SULFATE_DENSITY
        dry = ram*_ad.cbrt_volume(volume/(4*PI/3), hold=(HOLD_RADIUS/ram)**3)
        active = dry > CMINRAD
        safe = jnp.where(active, dry, CMINRAD)
        kap = SO4_MOLAR_MASS/AVOGADRO*sulfate_kappa*(mean/SULFATE_DENSITY)/(volume+CEPSSEC)
        th_offset = _kappa_th_offset(t, rh, prepared)
        ik = _nearest_index_bounds(kap, prepared.n_k, prepared.k_lo, prepared.k_hi)
        ir = _nearest_index_bounds(jnp.log(_METER_PER_CM*safe), prepared.n_r, prepared.r_log_lo, prepared.r_log_hi)
        growth = prepared.growth_thrk_flat[th_offset + ir * prepared.n_k + ik]
        wet = safe*growth
        cmr = jnp.asarray(CMR2RAM[:4], dtype=dtype)
        dry_volume = 4*PI/3*(cmr*safe)**3
        wet_volume = 4*PI/3*(cmr*wet)**3
        water_mass = wet_volume-dry_volume
        density = (dry_mass+water_mass)/wet_volume
        water = 1e3*jnp.asarray(number, dtype=dtype)[..., :4]*water_mass
        return Properties(dry, _pad(jnp.where(active, wet, dry)),
                          _pad(jnp.where(active, density, 1.)),
                          _pad(jnp.where(active, water, 0.)), mean)
    if water_scheme != 0:
        raise ValueError('water_scheme must be 0 (Jacobson) or 1 (native kappa lookup)')
    active = mean > 0
    safe = jnp.where(active, mean, 1.)
    t = jnp.maximum(t, 240.)
    rh = jnp.clip(rh, .05, .90)
    lm = jnp.log(safe); lm2 = lm*lm; rh2 = rh*rh; t2 = t*t; lm3 = lm/3; lm32 = lm3*lm3
    w = WVB
    fraction = (w[0]+w[1]*lm+w[2]*rh*lm+w[3]*t*lm+w[4]*rh/t+w[5]*lm2*rh+
        w[6]*lm2*t+w[7]*lm*rh2+w[8]*lm*t2+w[9]*lm2*rh2+w[10]*lm2*t2+
        w[11]*rh2/t2+w[12]*lm2+w[13]*lm2*lm+w[14]*lm2*lm2+w[15]*rh2*rh/(t2*t)+
        w[16]*jnp.log(rh*t/jnp.asarray(pressure, dtype=dtype)[..., None]))
    dry_mass = safe*H2SO4_MOLAR_MASS/AVOGADRO
    total_mass = dry_mass/(fraction/100.)
    g = GMB
    density = jnp.clip(g[0]+g[1]*fraction+g[2]*lm3+g[3]*rh+g[4]*t+g[5]*lm32+
        g[6]*lm3/rh+g[7]*lm3/t+g[8]*t2, 1., SULFATE_DENSITY)
    dry = (dry_mass/SULFATE_DENSITY*.75/PI)**(1/3)*ram
    wet = (total_mass/density*.75/PI)**(1/3)*ram
    water = (total_mass-dry_mass)*jnp.asarray(number, dtype=dtype)[..., :4]*1e3
    old = previous if previous is not None else Properties(jnp.zeros_like(mean), _pad(jnp.zeros_like(mean)),
        _pad(jnp.zeros_like(mean)), _pad(jnp.zeros_like(mean)), mean)
    return Properties(jnp.where(active, dry, old.dry_radius),
        _pad(jnp.where(active, wet, old.wet_radius[..., :4])),
        _pad(jnp.where(active, density, old.density[..., :4])),
        _pad(jnp.where(active, water, old.water[..., :4])), mean)


def require_sulfate_only_for_jacobson(mass, water_scheme):
    """Guard against the unported Jacobson multi-species path.

    `water_scheme=0` native hydration (m7_equiz/m7_equimix/m7_equil,
    mo_ham_m7.F90) is out of scope for this port: it is only ever exercised
    through the pure-sulfate `properties()` above, which keeps its own
    sulfate-only Jacobson branch. If a caller is about to combine
    `water_scheme=0` with the full 18-component state, that would silently
    ignore every non-sulfate component rather than raising, so call this
    first (host-side, like `model.validate_state`; not meant to run under
    `jit`) and it raises loudly instead.
    """
    if water_scheme == 0 and bool(np.any(np.asarray(mass)[..., 4:] != 0)):
        raise NotImplementedError(
            'water_scheme=0 (m7_equiz/m7_equimix/m7_equil, mo_ham_m7.F90) is not '
            'ported for non-sulfate species; use water_scheme=1 (kappa_hydration) '
            'or restrict to the pure-sulfate properties() path')


class AverageProperties(NamedTuple):
    pttn: object               # (...,18); molecules/particle (SO4, idx 0-3), g/particle (others)
    insoluble_radius: object   # (...,7) cm; meaningful only for insoluble modes (KI,AI,CI = idx 4,5,6)
    insoluble_density: object  # (...,7) g/cm3; meaningful only for insoluble modes


def _average_pttn_soa(mass18, number7, *, soluble_only=False):
    """Compute per-component mean particle mass ``pttn`` as an 18-tuple of cell arrays."""
    pttn = []
    for jn in range(18):
        mode = COMPONENT_MODE[jn]
        if soluble_only and mode >= 4:
            pttn.append(None)
            continue
        unitfac = FAC_MOLEC if COMPONENT_SPECIES[jn] == 0 else FAC_UG
        n_m = number7[mode]
        m_j = mass18[jn]
        active = (n_m > CMIN_AERNL) & (m_j > CMIN_AERML)
        safe_number = jnp.where(active, n_m, 1.)
        # The mean particle of a mode with fewer than HOLD_MEAN_AERNL particles is
        # a constant in the derivative (the value is unchanged): its
        # derivative is 1/number times a tangent of the mass, which overflows
        # float32 just above the existence gate. Above HOLD_MEAN_AERNL the mean is
        # differentiated exactly, so that number * mean keeps the identity as
        # its derivative with respect to the mass.
        value = _ad.div(unitfac * m_j, safe_number, hold=HOLD_MEAN_AERNL)
        fallback = CRITICAL_MOLECULES if jn == 0 else 0.
        pttn.append(jnp.maximum(jnp.where(active, value, fallback), 0.))
    return tuple(pttn)


def _empty_mode(number, particle_volume):
    """True where the mode's particles fill less than ``HOLD_VOLFRAC`` of the air.

    ``number`` [cm-3] times the mean particle volume [cm3]. A mode this empty
    has radius and density that no consumer reads (each is weighted by the
    mode's number), while their derivatives with respect to its mass and
    number grow like 1 over the mode's volume: they are constants in the
    derivative, never in the value.
    """
    return number * particle_volume <= HOLD_VOLFRAC


def _insoluble_geometry_soa(pttn18, number7, prev_r_insol3, prev_d_insol3, residue_hold_fraction=0.0):
    """Compute insoluble-mode ``(KI, AI, CI)`` count-median radii [cm] and densities [g/cm3].

    ``residue_hold_fraction`` (static float, default 0: the exact derivative)
    changes the derivative only, never a value. Where an insoluble mode's
    count-median radius is at or below that fraction of the mode's own lower
    size bound (``MODE_RADIUS_BOUNDS``: KI 5 nm, AI 50 nm, CI 0.5 um), its
    radius and density are constants in the derivative. Insoluble modes are
    never repartitioned, so a mode can keep its number after removal
    processes that act on the mass moments faster (sedimentation, ageing of
    the mass with the number) have taken almost all its mass: a coarse mode of
    nanometre "particles" whose mass is a residue. Its radius is then a ratio
    of residues, and the derivative of anything that reads it (the coating
    threshold of ``m7_concoag``, settling) is exact only for perturbations far
    below the residue: at 1e-19 kg/kg of CI dust the ageing slope is 1e4x the
    secant at any perturbation a sensitivity study applies.
    """
    radii = []
    densities = []
    for idx, mode in enumerate(range(4, 7)):
        members = _COMPONENTS_BY_MODE[mode]
        component_density = [CDCONV * SPECIES_DENSITY[COMPONENT_SPECIES[jn]] for jn in members]
        mass_sum = pttn18[members[0]]
        volume_sum = pttn18[members[0]] / component_density[0]
        for jn, den in zip(members[1:], component_density[1:]):
            mass_sum = mass_sum + pttn18[jn]
            volume_sum = volume_sum + pttn18[jn] / den
        active = (number7[mode] > CMIN_AERNL) & (volume_sum > CMINVOL)
        safe_volume = jnp.where(active, volume_sum, 1.)
        new_density = _ad.div(mass_sum, safe_volume, hold=HOLD_VOL)
        new_radius = RAM2CMR[mode] * _ad.cbrt_volume(safe_volume / (4 * PI / 3), hold=HOLD_VOL / (4 * PI / 3))
        empty = _empty_mode(number7[mode], volume_sum)
        if residue_hold_fraction:
            # MODE_RADIUS_BOUNDS holds the lower bounds of NS, KS, AS, CS; insoluble mode KI/AI/CI
            # (idx 0/1/2) shares the bounds of KS/AS/CS.
            empty = empty | (new_radius <= residue_hold_fraction * MODE_RADIUS_BOUNDS[idx + 1])
        radii.append(jnp.where(active, _ad.hold_where(new_radius, empty), prev_r_insol3[idx]))
        densities.append(jnp.where(active, _ad.hold_where(new_density, empty), prev_d_insol3[idx]))
    return tuple(radii), tuple(densities)


def _soluble_mode_sums(pttn18, mode, sulfate_kappa=SULFATE_KAPPA):
    """``m7_kappa``'s per-mode ``(dry mass, dry volume, kappa-weighted volume)``
    of one soluble mode's mean particle, summed in component order.

    The optimization barrier on each component's ``unitfac*pttn`` is
    load-bearing. Without it XLA rearranges and fuses this chain differently:
    outputs change at the rounding level (amplified to ~1e-8 relative where
    the float64 native forms cancel) and the float32 step ran ~30% slower on
    an A100. Re-benchmark before removing it.
    """
    dry_mass = dry_vol = kappa_vol = None
    for jn in _COMPONENTS_BY_MODE[mode]:
        species = COMPONENT_SPECIES[jn]
        unitfac = SO4_MOLAR_MASS / AVOGADRO if species == 0 else 1.
        mass_j = jax.lax.optimization_barrier(unitfac * pttn18[jn])
        volume_j = mass_j / (CDCONV * SPECIES_DENSITY[species])
        kvol_j = (sulfate_kappa if species == 0 else SPECIES_KAPPA[species]) * volume_j
        if dry_mass is None:
            dry_mass, dry_vol, kappa_vol = mass_j, volume_j, kvol_j
        else:
            dry_mass, dry_vol, kappa_vol = dry_mass + mass_j, dry_vol + volume_j, kappa_vol + kvol_j
    return dry_mass, dry_vol, kappa_vol


def _dry_radius(mode, dry_vol, number):
    # A dry count-median radius at or below HOLD_RADIUS, or of a mode that
    # fills less than HOLD_VOLFRAC of the air, is a constant in the derivative.
    hold_x = (HOLD_RADIUS / RAM2CMR[mode])**3
    radius = RAM2CMR[mode] * _ad.cbrt_volume(dry_vol / (4 * PI / 3), hold=hold_x)
    return _ad.hold_where(radius, _empty_mode(number, dry_vol))


def _soluble_dry_radius_soa(mass18, number7):
    """The four soluble dry count-median radii [cm] that ``m7_dconc`` reads.

    The same ``average_properties`` -> ``kappa_hydration`` dry-radius chain,
    without the growth-factor lookup and wet/insoluble geometry it does not need.
    """
    pttn = _average_pttn_soa(mass18, number7, soluble_only=True)
    return tuple(_dry_radius(mode, _soluble_mode_sums(pttn, mode)[1], number7[mode]) for mode in range(4))


def average_properties(mass, number, *, previous=None):
    """Port of m7_averageproperties (mo_ham_m7.F90:782-917), r7492 semantics.

    `mass` is the full 18-component state in HAM aerocomp order (native
    units: molecules cm-3 for the four sulfate components, ug m-3 for
    everything else; see constants.COMPONENT_SPECIES/COMPONENT_MODE for the
    component -> species/mode table). `number` is the 7-mode number
    concentration (cm-3).

    Returns the mean per-particle component mass `pttn` for every component
    (the empty SO4-NS mode gets the virtual critical-cluster mass `critn`,
    every other empty/negligible component gets 0 - mo_ham_m7.F90:869-874),
    and the insoluble modes' count-median radius [cm] / density [g cm-3],
    computed from the mean particle VOLUME. That volume-based radius is the
    r7492 correction the oracle applies at build time (see
    tools/m7_oracle.py's SOURCE_CORRECTIONS and
    test_insoluble_radius_follows_mean_particle_volume): this checkout's
    reference/fortran/mo_ham_m7.F90 (an uncorrected SALSA-box copy) instead
    takes the insoluble radius from the cube root of the particle DENSITY,
    which is dimensionally wrong; this port follows the corrected ECHAM6.3-
    HAM2.3 r7492 formula, not the file as it reads in this checkout.

    `previous` (an `AverageProperties`, or `None` for an all-zero start) is
    the geometry to keep wherever the native INOUT arguments are left
    untouched: soluble-mode entries (0-3) always, and insoluble entries when
    that mode's number or volume is negligible.
    """
    mass = jnp.asarray(mass)
    dtype = mass.dtype
    number = jnp.asarray(number, dtype=dtype)
    cell_shape = number.shape[:-1]
    zero_cell = jnp.zeros(cell_shape, dtype=dtype)
    if previous is None:
        prev_r_sol4 = (zero_cell, zero_cell, zero_cell, zero_cell)
        prev_d_sol4 = (zero_cell, zero_cell, zero_cell, zero_cell)
        prev_r_insol3 = (zero_cell, zero_cell, zero_cell)
        prev_d_insol3 = (zero_cell, zero_cell, zero_cell)
    else:
        prev_r = jnp.asarray(previous.insoluble_radius, dtype=dtype)
        prev_d = jnp.asarray(previous.insoluble_density, dtype=dtype)
        prev_r_sol4 = tuple(prev_r[..., m] for m in range(4))
        prev_d_sol4 = tuple(prev_d[..., m] for m in range(4))
        prev_r_insol3 = tuple(prev_r[..., m] for m in range(4, 7))
        prev_d_insol3 = tuple(prev_d[..., m] for m in range(4, 7))

    mass18 = tuple(mass[..., jn] for jn in range(18))
    number7 = tuple(number[..., m] for m in range(7))
    pttn18 = _average_pttn_soa(mass18, number7)
    r_insol3, d_insol3 = _insoluble_geometry_soa(pttn18, number7, prev_r_insol3, prev_d_insol3)
    pttn = jnp.stack(pttn18, axis=-1)
    radius = jnp.stack((*prev_r_sol4, *r_insol3), axis=-1)
    density = jnp.stack((*prev_d_sol4, *d_insol3), axis=-1)
    return AverageProperties(pttn, radius, density)


class KappaHydration(NamedTuple):
    dry_radius: object  # (...,4) cm; soluble modes NS,KS,AS,CS
    wet_radius: object  # (...,7) cm; soluble modes hydrated, insoluble = previous dry radius
    density: object      # (...,7) g/cm3; soluble modes hydrated, insoluble = previous density
    water: object         # (...,4) kg/m3 air; soluble modes only


def _kappa_hydration_soa(pttn18, number7, r_insol3, d_insol3, prepared, th_offset, *, compute_water=True,
                         sulfate_kappa=SULFATE_KAPPA, temperature=None, humidity=None,
                         interpolated_growth_derivative=False):
    """Tuple-of-arrays implementation of ``m7_kappa`` for the four soluble modes.

    Returns ``(dry4, wet7, density7, water4)``; the insoluble entries of
    ``wet7``/``density7`` pass ``r_insol3``/``d_insol3`` through, and ``water4``
    is empty when ``compute_water`` is False. ``interpolated_growth_derivative``
    (static; needs ``temperature`` and ``humidity``) differentiates the growth
    lookup through the table's slope at the node read (:func:`_growth_lookup`); values
    are unchanged.
    """
    dry_list, wet_list, density_list, water_list = [], [], [], []
    four_pi_over_3 = 4 * PI / 3
    for mode in range(4):
        dry_mass, dry_vol, kappa_vol = _soluble_mode_sums(pttn18, mode, sulfate_kappa)
        dry_m = _dry_radius(mode, dry_vol, number7[mode])
        empty_m = _empty_mode(number7[mode], dry_vol)
        kappa_m = _ad.div(kappa_vol, dry_vol + CEPSSEC)
        active_m = dry_m > CMINRAD
        safe_m = jnp.where(active_m, dry_m, CMINRAD)
        growth_m = _growth_lookup(prepared, th_offset, temperature, humidity,
                                  jnp.log(_METER_PER_CM * safe_m), kappa_m,
                                  interpolated_growth_derivative)
        wet_m = safe_m * growth_m

        cmr_m = CMR2RAM[mode]
        dry_pvol = four_pi_over_3 * (cmr_m * safe_m) ** 3
        wet_pvol = four_pi_over_3 * (cmr_m * wet_m) ** 3
        water_mass = wet_pvol - dry_pvol
        dens_m = _ad.hold_where(_ad.div(dry_mass + water_mass, wet_pvol, hold=HOLD_VOL), empty_m)

        dry_list.append(dry_m)
        wet_list.append(jnp.where(active_m, _ad.hold_where(wet_m, empty_m), dry_m))
        density_list.append(jnp.where(active_m, dens_m, 1.))
        if compute_water:
            water_list.append(jnp.where(active_m, 1e3 * number7[mode] * water_mass, 0.))

    return tuple(dry_list), (*wet_list, *r_insol3), (*density_list, *d_insol3), tuple(water_list)


def kappa_hydration(pttn, number, temperature, relative_humidity, table, *, previous=None,
                    sulfate_kappa=SULFATE_KAPPA):
    """Port of m7_kappa (mo_ham_m7.F90:920-1185): hygroscopic growth for ALL
    species of the four soluble modes (water_scheme=1 / native kappa lookup).

    The dry volume and the volume-weighted kappa of a soluble mode sum over
    every component whose mode is soluble, regardless of species (mo_ham_m7.
    F90:1065-1091: the loop keys on `aerocomp(jn)%iclass`, not species) - so
    e.g. a nucleation/Aitken mode is pure SO4, but the accumulation/coarse
    modes' dry volume and kappa also include whatever BC/OC/SS/DU mass is
    internally mixed into that same soluble mode. `pttn` is
    `average_properties`'s 18-component mean particle mass.

    `previous` (an `AverageProperties`, matching `average_properties`'s
    return value and typically the one that produced `pttn`) supplies the
    insoluble-mode radius/density to pass straight through: m7_kappa only
    ever updates the soluble classes (mo_ham_m7.F90:1172-1174 MERGE on
    `lsoluble`), leaving the three insoluble entries exactly as given.
    `previous=None` passes through zeros, matching average_properties.

    Water scheme 0 (Jacobson) is a different, unported routine - see
    `require_sulfate_only_for_jacobson`; this function always implements the
    native kappa lookup (water_scheme=1).
    """
    pttn = jnp.asarray(pttn)
    dtype = pttn.dtype
    number = jnp.asarray(number, dtype=dtype)
    t = jnp.asarray(temperature, dtype=dtype)
    rh = jnp.asarray(relative_humidity, dtype=dtype)
    cell_shape = number.shape[:-1]
    if previous is None:
        zero_cell = jnp.zeros(cell_shape, dtype=dtype)
        r_insol3 = (zero_cell, zero_cell, zero_cell)
        d_insol3 = (zero_cell, zero_cell, zero_cell)
    else:
        prev_r = jnp.asarray(previous.insoluble_radius, dtype=dtype)
        prev_d = jnp.asarray(previous.insoluble_density, dtype=dtype)
        r_insol3 = tuple(prev_r[..., m] for m in range(4, 7))
        d_insol3 = tuple(prev_d[..., m] for m in range(4, 7))

    prepared = prepare_kappa_table(table, dtype=dtype)
    th_offset = _kappa_th_offset(t, rh, prepared)
    pttn18 = tuple(pttn[..., jn] for jn in range(18))
    number7 = tuple(number[..., m] for m in range(7))
    dry4, wet7, density7, water4 = _kappa_hydration_soa(
        pttn18, number7, r_insol3, d_insol3, prepared, th_offset, compute_water=True,
        sulfate_kappa=sulfate_kappa,
    )
    return KappaHydration(
        jnp.stack(dry4, axis=-1),
        jnp.stack(wet7, axis=-1),
        jnp.stack(density7, axis=-1),
        jnp.stack(water4, axis=-1),
    )
