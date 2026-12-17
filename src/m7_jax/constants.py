# Copyright 2026 Reflective
# Portions derived from HAMMOZ M7, Copyright (c) 2021 hammoz;
# see NOTICE and LICENSES/BSD-3-Clause-HAMMOZ.txt.
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
"""Pinned native M7 constants; keep legacy values and CGS units for parity."""
import math
import numpy as np

PI = 3.14159265358979323846
AVOGADRO = 6.02214179e23
BK = 1.38e-16  # erg/K, mo_ham_m7ctl
RERG = 8.314e7  # erg/(mol K)
H2SO4_MOLAR_MASS = 98.0734  # g/mol, microphysics
SO4_MOLAR_MASS = 96.0631  # g/mol, species registry used by kappa hydration
SULFATE_DENSITY = 1.841  # g/cm3
SULFATE_KAPPA = .60
CMIN_AERNL = 1e-10  # cm-3
CMIN_AERML = 1e-15
CMINVOL = 1e-23  # cm3
CMINRAD = 1e-8  # cm
CMINRHO = 1e-10  # g/cm3
ZMIN_COAG = float(np.float32(1e-15))  # native unsuffixed literal
ACCOMMODATION = (1., 1., 1., 1., .3, .3, .3)
SIGMA = (1.59, 1.59, 1.59, 2., 1.59, 1.59, 2.)
SIGMA_LOG = tuple(math.log(x) for x in SIGMA)
CMR2RAM = tuple(math.exp(1.5*math.log(x)**2) for x in SIGMA)
RAM2CMR = tuple(1/x for x in CMR2RAM)
MODE_RADIUS_BOUNDS = (.0005e-4, .005e-4, .05e-4, .5e-4)  # cm

# Derivative holds. Below these an intensive property of a mode (mean particle
# mass, radius, density) is a constant in the derivative, never in the value:
# its derivative grows like 1/reservoir and overflows float32 downstream. A
# consumer that weights the mean by a particle count to rebuild an extensive
# mass (coagulation's survivors, losses and aged particles) does not read the
# held mean: it differentiates ``count * mass / number`` as the count's share of
# the mode times the mode's own mass derivative (``_ad.apportion``), so the
# species mass is conserved in the derivative above and below the hold.
HOLD_AERNL = 1e-9  # cm-3 (1 particle per 1000 m3, 10x CMIN_AERNL): a mode this empty has no particle to have a mean
HOLD_RADIUS = MODE_RADIUS_BOUNDS[0]  # cm: radii at or below the lowest mode bound (0.5 nm) are constants
HOLD_MOLEC = 1.0  # molecules per particle: a mean particle lighter than one molecule is a constant
HOLD_FRACTION = 1e-6  # -: a partition fraction summing to less than a millionth is a constant
HOLD_RATE = 1e-12  # s-1: an inter-modal loss rate with a timescale beyond 3e4 years is a constant
HOLD_MEAN_AERNL = 1e-6  # cm-3 (1 particle per m3): per-particle means (mass/number) of a mode this empty; the tangent of the
# mass in native units reaches 1e31, so 1/number must stay below 1e7 for the quotient's derivative to fit in float32
HOLD_LOSS_RATE = HOLD_AERNL / 1e3  # cm-3 s-1: below one empty-mode particle count per 1000 s
HOLD_VOL = 4.0 / 3.0 * PI * MODE_RADIUS_BOUNDS[0]**3  # cm3: mean particle smaller than the lowest mode bound (0.5 nm)
HOLD_VOLFRAC = HOLD_AERNL * HOLD_VOL  # cm3 cm-3 (and ~g cm-3): HOLD_AERNL particles of HOLD_VOL
CRITICAL_MOLECULES = MODE_RADIUS_BOUNDS[0]**3*PI*AVOGADRO*SULFATE_DENSITY/H2SO4_MOLAR_MASS/.75
COAG_MODE_PAIRS = ((0,0),(0,1),(0,2),(0,3),(0,4),(0,5),(0,6),
                   (1,1),(1,2),(1,3),(1,4),(1,5),(1,6),(2,2),(2,4),(4,4))
WVB = (95.80188,-28.5257,-1.082153,.1466501,-20627.51,.0461242,-.003935,
       -3.36115,-.00024137,.067938345,.00000649899,8616124.373,1.168155578,
       -.021317481,.000270358,-1353332314.,-.002403805)
GMB = (1.036391467,.00728531,-.011013887,-.068887407,.001047842,
       .001049607,.000740534,-1.081202685,-.0000029113)

# --- Multi-species registry and 18-component table (#1017) -----------------
# Species order SO4,BC,OC,SS,DU,WAT fixed by mo_ham_species.F90's AEROSOL
# species blocks: SO4 (lines 289-309), BC (lines 338-352), OC in the HAM_M7
# branch (lines 356-372), SS (lines 380-395), DU (lines 399-413), WAT
# (lines 417-432). mo_ham_species.F90 stores density in kg m-3 (native SI);
# CDCONV below converts to the g cm-3 the M7 core computes with internally.
# Mirrored verbatim by tools/m7_oracle.py's DRIVER speclist assignment
# (m7_oracle.py:142-145), which this harness's reference executable reads.
SPECIES = ('SO4', 'BC', 'OC', 'SS', 'DU', 'WAT')
SPECIES_MOLAR_MASS = (SO4_MOLAR_MASS, 12.010, 180., 58.443, 250., 18.0)  # g/mol
SPECIES_DENSITY = (1841., 2000., 2000., 2165., 2650., 1000.)  # kg/m3
SPECIES_KAPPA = (SULFATE_KAPPA, 0.0, 0.06, 1.0, 0.0, 0.0)
SPECIES_ELECTROLYTE = (True, False, False, True, False, False)

# The 18-entry `aerocomp` table (naerocomp=18): species and size-class (mode)
# each component belongs to, in HAM aerocomp order. Real HAM assembles this at
# runtime from the active species/mode configuration rather than as a literal
# table; the fixed numbering here is set by the #1017 lead's state layout
# (TASK.md) and mirrored by the oracle's `sid`/`mid` arrays
# (tools/m7_oracle.py:125-126), converted from Fortran's 1-based indices.
MODES = ('NS', 'KS', 'AS', 'CS', 'KI', 'AI', 'CI')  # 0..6; first 4 are soluble (nsol=4)
COMPONENT_SPECIES = (0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3, 4,4,4,4)  # index into SPECIES
COMPONENT_MODE =    (0,1,2,3, 1,2,3,4, 1,2,3,4, 2,3, 2,3,5,6)  # index into MODES
NSOL = 4  # number of soluble modes (mo_ham_m7ctl.F90 nsol), i.e. MODES[:NSOL]

# Unit/density conversion factors used by m7_averageproperties, m7_kappa and
# m7_dconc (mo_ham_m7.F90), kept as named constants instead of the inline
# literals the Fortran repeats under several local names (fac_ug/zfac2cgs are
# the same 1e-12 value under two names).
FAC_UG = 1e-12     # ug m-3 -> g cm-3 (mo_ham_m7.F90:825 fac_ug, :2953 zfac2cgs)
FAC_MOLEC = 1.0    # sulphate mass/number need no unit change here (mo_ham_m7.F90:826 fac_molec)
CDCONV = 1e-3      # density kg m-3 -> g cm-3 (mo_ham_m7ctl.F90:202)
CEPSSEC = 1e-25    # divide-by-zero guard in m7_kappa's volume-weighted kappa (mo_ham_m7.F90:986)
ZFACSO4M = H2SO4_MOLAR_MASS/AVOGADRO     # sulphate molec cm-3 -> g cm-3 (mo_ham_m7.F90:2951)
ZFACSO4V = ZFACSO4M/SULFATE_DENSITY      # sulphate molec cm-3 -> cm3 cm-3 (mo_ham_m7.F90:2952)

# Host (mo_ham_subm.f90::ham_subm_interface) tracer <-> native unit factor.
# mo_ham_subm.f90 is a BSD-3 HAM module that does not ship in this checkout;
# this literal (and the 1e9/1e-6 factors used directly in interface.py) is
# specified by the #1017 lead (TASK.md), not read from a Fortran file here.
# It is deliberately NOT jcm's full-precision AVOGADRO (6.02214179e23): the
# host interface uses this truncated constant, and the M7 core above uses
# AVOGADRO; porting both exactly, inconsistency included, is the faithful
# choice (see docs/model.md's other documented native unit distinctions).
HAM_SUBM_AVOGADRO = 6.022e20

# Native EPSILON(1._dp) (mo_ham_m7.F90: m7_cumulative_normal:233/240,
# m7_nuck:2335, m7_dconc:2955, m7_coaset:3408, m7_concoag:3649,
# m7_delcoa:4015 -- five independent `zeps`/`eps`/`zmin` locals, each
# EPSILON(1._dp) with no further scaling except m7_cumulative_normal's own
# local `eps = EPSILON(1._dp)*0.5`, applied at its call site instead of here).
# This is a FIXED reference-algorithm THRESHOLD, not "the working dtype's
# machine epsilon" -- so for the float32-forward path (#1017 W1 task 3) it
# stays this literal float64 value regardless of whether the surrounding
# arithmetic runs in float32 or float64, exactly as the compiled Fortran
# always compares against the double EPSILON no matter what. A bare Python
# float (not `jnp.finfo(jnp.float64).eps`, a numpy float64 scalar) so it
# weak-type-promotes to whichever array it is compared against, instead of
# forcing that comparison to float64.
EPS_DP = 2.220446049250313e-16
