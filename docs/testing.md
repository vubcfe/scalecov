# Tests

Run `pytest` from the repository root (91 tests, about 10 s). The continuous-integration workflow runs them on Linux, macOS and Windows with the lowest and the newest supported versions of the dependencies, and then checks the offline example against stored reference output (see the end of this page).

## Expected values computed by hand or in closed form

| Test | What is checked |
|---|---|
| `test_conformal.py::test_matches_lee_barber_willett_eq6` | Pixel quantile equals Eq. 6 of Lee, Barber and Willett (2026), computed separately |
| `test_conformal.py::test_reviewer_counterexample_eight_correlated_units_is_infinite` | 8 units of 100 identical pixels: the 90 % quantile is infinite (the v0.2 correction gave a finite one with 8/9 coverage) |
| `test_conformal.py::test_one_score_per_group_reduces_to_split_conformal` | One score per unit: the ordinary split-conformal order statistic |
| `test_conformal.py::test_nested_weights_by_hand`, `test_unit_weights_sum_to_one_per_unit` | Hierarchical weights against hand-computed values |
| `test_conformal.py::test_pooled_cdf_equals_hcp_at_adjusted_level` | Pooled distribution at α equals the hierarchical quantile at α′ with 1−α′ = K(1−α)/(K+1) (Proposition 1) |
| `test_conformal.py::test_min_calibration_units` | ⌈(1−α)/α⌉ = 4, 9, 19, 99 for α = 0.2, 0.1, 0.05, 0.01 |
| `test_variogram.py::test_weighted_mean_variance_by_hand` | Variance of a weighted mean on an irregular three-pixel unit against the explicit double sum; zero weights and invalid weights |
| `test_variogram.py::test_single_pixel` | One pixel: the variance of its mean is the point variance |
| `test_diagnostics.py::test_interval_score_by_hand` | Interval score of covered and missed units |
| `test_units.py::test_estimand_coverage_weights_sampling_units` | Coverage 0.75 (sampling units equal) against 2/3 (units equal), by hand |
| `test_units.py::test_pixel_weights_in_unit_means` | Weighted unit means, areas and effective pixel numbers against direct computation; equal weights reproduce unweighted results |
| `test_aggregate_only.py::test_kappa_is_ratio_of_quantiles` | κ equals the ratio of the two quantiles computed separately |
| `test_simulate.py::test_unit_mean_error_variance_matches_components` | Simulator: variance of unit means equals the sum of its components |
| `test_metrics.py` | Within-unit R² and rank correlation: perfect, flat and shifted predictions |

## Statistical behaviour (Monte Carlo)

| Test | What is checked |
|---|---|
| `test_conformal.py::test_split_conformal_coverage_is_valid_and_tight` | Coverage between 1−α and 1−α+1/(n+1) |
| `test_conformal.py::test_hcp_coverage_for_a_pixel_of_a_new_unit` | Coverage of a pixel of a new unit with correlated pixels |
| `test_units.py::test_shared_unit_error_breaks_independent_and_variogram`, `test_random_effect_valid_for_units_not_groups`, `test_direct_valid_at_every_level`, `test_variogram_close_to_nominal_without_shared_error` | Each construction covers where its assumptions hold and under-covers where they fail |
| `test_units.py::test_bias_separate_centres_intervals_on_the_systematic_error`, `test_nested_random_effects_repair_group_means`, `test_direct_studentized_equals_direct_for_identical_units_and_adapts_otherwise` | Optional settings and constructions |
| `test_variogram.py::test_fit_recovers_parameters_when_range_is_short_relative_to_units`, `test_fit_is_biased_when_range_is_long_relative_to_units`, `test_semivariogram_*`, `test_mean_variance_matches_monte_carlo` | Covariance estimators: recovery, the demeaning bias and its removal |
| `test_diagnostics.py::test_summarise_bootstrap_and_verdicts`, `test_summarise_detects_independence_failure` | Cluster bootstrap and verdicts |

## Properties (invariance and equivariance)

| Test | What is checked |
|---|---|
| `test_properties.py::test_row_permutation` | Shuffling rows changes nothing (relative tolerance 1e-9), for units below the subsampling budgets |
| `test_properties.py::test_translation_of_coordinates` | Shifting all coordinates changes nothing |
| `test_properties.py::test_scaling_of_residuals` | Multiplying residuals by c > 0 multiplies widths and interval scores by c and leaves coverage unchanged, for every construction |
| `test_properties.py::test_hcp_is_split_conformal_with_one_score_per_unit` | With one score per unit, the hierarchical quantile is the split-conformal order statistic ⌈(n+1)(1−α)⌉, or infinite |
| `test_conformal.py::test_equal_unit_weight_resists_one_large_unit`, `test_units.py::test_sampling_level_equal_to_a_level_changes_nothing_at_that_level` | Weighting properties |

## Failure cases and warnings

| Test | Input |
|---|---|
| `test_validate.py` | Missing column, levels not nested or in the wrong order, missing identifiers, non-finite residuals or coordinates, duplicate pixels, invalid weights, sampling level cutting through units, α outside (0, 1), fewer than two folds, units split across folds, empty data |
| `test_conformal.py::test_non_nested_identifiers_raise`, `test_invalid_inputs` | Invalid identifiers and quantile inputs |
| `test_diagnostics.py::test_units_split_across_folds_are_rejected`, `test_calibration_residual_for_nested_cv` | Fold design; nested-CV residual columns missing or non-finite |
| `test_aggregate_only.py::test_kappa_guards` | κ undefined: zero unit-mean quantile, too few dense units |
| `test_conformal.py::test_too_few_scores_warn_and_give_infinite_quantile`, `test_diagnostics.py::test_infinite_intervals_warn_once_and_are_excluded` | `InsufficientCalibrationWarning`; infinite intervals never counted as covered |
| `test_units.py::test_sampling_level_warning` | `SamplingLevelWarning` |
| `test_variogram.py::test_covariance_warnings` | `CovarianceWarning` |

## Offline example and reference output

`examples/offline/run.py` reproduces two tables of the paper's Supplementary material from residual files shipped with the repository (no network access). `examples/offline/check.py` compares its output with `examples/offline/reference/*.csv` at a relative tolerance of 1e-9; continuous integration runs both on every platform.
