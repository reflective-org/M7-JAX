# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
 - `sulfate_kappa` (default `SULFATE_KAPPA`, 0.6) on `step_all`, `step_all_soa`,
   `properties` and `kappa_hydration`: the sulfate hygroscopicity of the
   kappa-table water uptake.
 - `so4_coating_threshold` (default 1.0) on `step_all`, `step_all_soa` and
   `dnum_all`: the number of sulfate monolayers an insoluble particle needs to
   age into the soluble mode (`m7_coat`). Both defaults reproduce the previous
   results bit for bit.
 - Three derivative settings on `step_all` and `step_all_soa`, off by default
   and never changing a value: `resident_hold_share` (hold the nucleation
   mode's step-start radius in the derivative where its residents are a trace
   beside what nucleates in the step), `interpolated_growth_derivative`
   (differentiate the nearest-node kappa-table water uptake through the
   table's central-difference slope at the node read, `growth_slopes_flat`)
   and `insoluble_residue_hold` (hold the radius and density of an insoluble
   mode whose count-median radius is a residue below this fraction of its
   lower size bound).

### Changed
 - Species mass is conserved in the tangent-linear step. Coagulation rebuilds
   each extensive mass as `particles * mean mass` (survivors, losses, the
   partition of a loss, aged particles); the mean of a near-empty mode is a
   constant in the derivative, so such a product is differentiated by
   `_ad.apportion`: the share of the mode's particles it carries times the
   mode's own mass derivative, plus the product rule's redistribution of the
   counts above the hold (`HOLD_AERNL` for sulfate, `HOLD_MEAN_AERNL` for
   BC/OC/dust). Products whose counts sum to the mode's number have
   derivatives that sum to the mode's mass derivative, and the mass tangent
   never forms `d(mass)/number`, which overflows float32. The intra/inter-modal
   split of a mode's particle loss is the same law with the loss as the
   reservoir: its two derivatives sum to the loss's derivative whether the
   total rate is above or below `HOLD_LOSS_RATE`. Values are bit for bit
   unchanged.
 - `prepare_kappa_table(table, *, dtype=None, growth_slopes=False)` builds the
   node slopes (`growth_slopes_flat`, four times the size of the table) only
   when asked for, and adds them to an already prepared table that lacks them;
   `step_all` and `step_all_soa` request them exactly when
   `interpolated_growth_derivative` is True. `resident_hold_share` is a static
   option of `step_all` (`FULL_STATIC_OPTIONS`) and `step_all_soa`.
 - Forward and reverse derivatives are finite, in float32, in near-empty modes.
   The per-particle quotients, mean radii and densities, condensation-sink and
   coagulation-kernel geometry now differentiate as a constant below a named
   physical `HOLD_*` threshold (`constants.py`) and exactly above it, via
   `_ad.div(..., hold=)`, `_ad.cbrt_volume(..., hold=)`, `_ad.sqrt(..., hold=)`,
   `_ad.hold_where` and `_ad.hold_below`. Values are bit for bit unchanged.

## [0.2.0] - 2026-11-24

The first release on PyPI (`pip install m7-jax`).

### Added
 - The full 18-component ECHAM-HAM M7 state: `step_all`, the complete native
   `m7` call with BC, OC, sea salt and dust, insoluble-to-soluble ageing,
   organic nucleation and Kazil-Lovejoy ion-mediated nucleation.
 - Float32 support through cancellation-free expression forms, and finite,
   finite-difference-checked float64 reverse-mode gradients.
 - A cell-minor structure-of-arrays path for GPUs and TPUs: `step_all_soa`
   with `SoAState`, the `m7_jax.interface.*_soa` converters, and
   `chunk_size`/`remat_chunks` scan chunking (`step_all` routes through it).
 - Host tracer conversions (`m7_jax.interface`) and the kappa lookup table as
   package data (the wheel is about 42 MB).
 - A GitHub Actions workflow that publishes to PyPI by trusted publishing when
   a GitHub release is published.

### Changed
 - The JAX floor is `jax>=0.10.2`, the oldest version tested; `requirements-dev.txt` pins the 0.11.2
   reference environment.

## [0.1.0] - 2026-10-13

Repository documentation and licensing; not published to PyPI.

### Added
 - CHANGELOG.md
 - CITATION.cff
 - CODE_OF_CONDUCT.md
 - CONTRIBUTING.md
 - CODEOWNERS
 - PULL_REQUEST_TEMPLATE.md

### Changed

- Updated the README to capture the updated license
- Updated the LICENSE to Apache 2.0

### Removed

- N/A
