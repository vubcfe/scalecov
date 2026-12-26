# Changelog

All notable changes are documented here. The project follows [Semantic Versioning](https://semver.org).

## [0.3.0] - 2026-12-26

- **Fix: finite-sample correction of the pixel quantile.** `conformal_quantile` with groups now implements hierarchical conformal prediction (Lee, Barber and Willett, 2026, Eq. 6): the test point receives the mass of a whole calibration unit, not of one pixel. The earlier correction was too small for correlated pixels (8 units of identical pixels gave a finite 90 % interval with 8/9 coverage). Pixel quantiles, `kappa` and the pixel-based unit constructions `independent` and `full` change; `direct` is unchanged.
- `conformal_quantile(scores, alpha, *, groups=None, warn=True)`: `groups` replaces `weights` and is keyword-only, so that v0.2 calls with positional weights fail instead of silently changing meaning.
- `hierarchical_weights`: weights for nested identifiers, the coarsest level being the independent sampling unit; refuses non-nested identifiers.
- `PixelConformal.fit(..., sampling_units=None)`: independent sampling unit coarser than the finest unit.
- `min_calibration_units` and `InsufficientCalibrationWarning`: infinite quantiles are announced instead of passing silently.
- `k_dense_coverage` uses the hierarchical quantile, so fewer than `min_calibration_units(alpha)` dense units give infinite intervals.
- **Sampling level.** `UnitIntervals(..., sampling_level=)` and `cross_calibrate(..., sampling_level=)`: the independent sampling unit (one of the levels or another column holding whole finest units). Pixel and `direct` intervals then use hierarchical conformal prediction over sampling units, and folds must hold whole sampling units. Default: the finest units are independent, as before.
- **Target of coverage.** Coverage gives every sampling unit the same weight and its units equal shares (a random unit of a random sampling unit). Pixel coverage is reported per unit (`pixel_units` in the result of `cross_calibrate`), with `coverage_pixel_weighted` as a separate, area-weighted figure.
- **Infinite intervals** are counted (`n_infinite`), excluded from coverage, width and score, and announced by one `InsufficientCalibrationWarning` per call; `covered` is missing (not True) for them.
- **Interval score** (`interval_score`, Winkler 1972) for every unit, and its mean in summaries.
- **Uncertainty of coverage.** `coverage_by_sampling_unit` gives the results of every test sampling unit. `summarise` reports a percentile bootstrap over test sampling units (`boot_lo`, `boot_hi`, 2000 resamples, at least 10 sampling units) and a `verdict` ("under-coverage detected", "over-coverage detected", "no departure detected", "not assessed"). The binomial interval and range are kept as `binomial_lo`, `binomial_hi` and `binomial_consistent`. Breaking: `coverage_lo`, `coverage_hi` and `consistent` are replaced by these columns.
- `pooled_cdf_quantile`: the pooled within-unit distribution (Dunn, Wasserman and Ramdas 2023), never infinite. Breaking: `k_dense_coverage` reports both methods (`hcp_*` and `pooled_*` columns), the share of infinite hierarchical quantiles and the lower bound of the pooled one.
- **Pixel weights.** `weight=` in `UnitIntervals` and `cross_calibrate`; `score_weights=` in `conformal_quantile` and `hierarchical_weights`; `weights=` in `PixelConformal.fit`, `mean_error_variance` and `pixel_coverage_by_unit`. Unit means, effective pixel numbers, variances of unit means and the pixel quantile use them. Equal weights reproduce the unweighted results.
- **Input checks** with specific error messages: missing columns, missing identifiers, levels not nested or not finest first, sampling level cutting through units, non-finite residuals or coordinates, duplicate pixels, invalid weights, fewer than two folds, units or sampling units spanning folds, alpha outside (0, 1).
- `kappa` raises an error when the unit-mean quantile is zero or infinite; `coverage_vs_kappa(..., test_units=)` weights test units equally.
- `UnitIntervals(..., pair_budget=3200)` and `cross_calibrate(..., pair_budget=)`: pixels per unit for the variance of unit means.
- `mean_error_variance`: default `max_pixels` raised from 400 to 3200 (relative error of the variance of unit means below 1 % instead of up to 6 % for units of 6400 pixels); the pair sum is computed in blocks of rows.
- Fix: `rho_within` failed with scipy 1.8, the declared minimum version.
- `fit_within_unit_covariance(..., estimator="semivariogram")`: semivariogram of pixel differences inside units, with a free sill; unaffected by errors shared by whole units and by the demeaning bias. **It is the new default**, chosen by a simulation fixed in advance (median absolute error of the variance of unit means 6-15 % instead of 66-92 % at ranges of at least 60 m); `estimator="demean"` (through `covariance_kwargs`) reproduces version 0.2. `variogram` and `variogram_re` intervals change.
- `UnitIntervals(..., bias="separate")`: systematic bias estimated separately from the unit variance; `variogram_re` and `nested_re` intervals are centred on it (new `center` column in intervals). Default `"include"`, as before.
- **Nested cross-validation.** `cross_calibrate(..., calibration_residual="error_cal_{fold}")`: calibration residuals for each test fold from models that never saw it. The BARC example (`model.py --nested`, now the default) builds them; its earlier calibration residuals came from models trained on the test fold.
- BARC example: `model.py --fold-level year` (leave-one-year-out) and `prepare.py --min-points` (harvester points per pixel).
- Documentation: deployment protocol for new maps (what is guaranteed, fixed split versus cross-fold assessment), test inventory.
- **Warnings**: `SamplingLevelWarning` when coarser levels are given without a sampling level; `CovarianceWarning` when the within-unit covariance is poorly determined (fewer than three distance bins, or a range at the upper end of the search grid).
- **Offline example** (`examples/offline`): the BARC coverage tables of the paper from residuals stored in the repository (U.S. public domain), checked against reference output by `check.py`.
- Continuous integration: Linux, macOS and Windows, each with Python 3.9 and the lowest supported numpy, pandas and scipy, and with Python 3.12 and the newest; the offline example is checked on every run.
- Fix (canopy example): forests are assigned to folds in random order, so that seeds 0-2 change the folds; before, forests were sorted by size and every seed gave the same folds.
- Examples: the BARC and canopy scripts use farms and forests as sampling units, nested calibration residuals (BARC) and the nominal levels 80, 90, 95 and 99 %.
- Optional constructions (`EXTRA_METHODS`): `nested_re`, nested random effects at every level, estimated by the method of moments; `direct_studentized`, conformal calibration of mean errors divided by the `variogram_re` standard deviation, whose width adapts to unit size and geometry.

## [0.2.0] - 2026-11-25

- `coverage_interval`, `nominal_range`: Clopper-Pearson interval of an observed coverage and the range of observed coverage consistent with the nominal level for a given number of units.
- `summarise` reports `coverage_lo`, `coverage_hi` and `consistent` for every unit level.
- New example `examples/canopy_fr`: a published global canopy height map checked against public airborne LiDAR in the public forests of Hauts-de-France (compartments within forests), including the map's own per-pixel uncertainty.
- Documentation: minimum number of calibration units for `direct`; reading coverage with few units.
- CI: Ubuntu runner pinned to 24.04 (Python 3.9 is not available on newer images).

## [0.1.0] - 2026-11-12

First public release.

- `PixelConformal`: pixel intervals by hierarchical (grouped) conformal prediction, every calibration unit with equal weight.
- `UnitIntervals`: intervals for unit and group means with five constructions (`independent`, `full`, `variogram`, `variogram_re`, `direct`).
- `fit_within_unit_covariance`, `mean_error_variance`: within-unit exponential covariance with nugget and the variance of unit means it implies.
- `cross_calibrate`, `summarise`, `pixel_coverage_by_unit`: cross-fold calibration on out-of-fold residuals and coverage by scale.
- `kappa`, `unit_quantile`, `coverage_vs_kappa`, `k_dense_coverage`: pixel intervals when only aggregates or a few dense units are available.
- `r2_within`, `rho_within`, `r2_unit_means`, `block_bootstrap_r2_within`: skill inside units with block-bootstrap intervals.
- `simulate.nested_field`: simulated maps with group, unit, spatial and nugget error components.
