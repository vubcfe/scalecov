# Methods

Notation: pixel residual $e_i = y_i - \hat y_i$ with optional weight $w_i \ge 0$ (1 by default); unit $u$ with $n_u$ pixels and area $A_u = \sum_{i\in u} w_i$; group $g$; independent sampling unit $s$; nominal miscoverage $\alpha$.

## Sampling level and target of coverage

Conformal guarantees rest on exchangeability, so they hold for units that were sampled independently of each other. When whole farms, forests or flight blocks were sampled and their fields or compartments share errors, the farm, forest or block is the **sampling level** (`sampling_level=`). It may be one of the nested levels or another column that contains whole units of the finest level. By default the finest units are taken as independent, as in versions up to 0.2.0.

Coverage refers to a target population, and ScaleCov reports it for the population of the hierarchical guarantee: a random unit of a random sampling unit, and for pixels a random pixel of that unit (drawn in proportion to $w_i$). In summaries every sampling unit has the same weight, shared equally by its units (`estimand_weights`). For pixels, `coverage_pixel_weighted` gives every pixel (or unit of area) the same weight instead; it answers a different question (what share of the mapped area is covered) and carries no guarantee when units differ in size and error.

## Conformal quantile

Without groups, the half-width is the $\lceil (n+1)(1-\alpha) \rceil$-th smallest of the $n$ absolute calibration scores (split conformal). It is infinite if this exceeds $n$.

With groups, ScaleCov uses hierarchical conformal prediction (Lee, Barber and Willett, 2026, Eq. 6). With $K$ independent calibration units, score $i$ of unit $k$ ($N_k$ scores) receives mass $1/((K+1)N_k)$ and the test point receives the mass of one whole unit, $1/(K+1)$, at $+\infty$:

$$\hat q = \inf\Big\{t:\ \sum_{k=1}^{K}\sum_{i=1}^{N_k}\frac{\mathbb 1\{|e_{ki}|\le t\}}{(K+1)N_k} \ge 1-\alpha\Big\}.$$

If calibration and test units are hierarchically exchangeable, the interval covers a score drawn at random from a new unit with probability at least $1-\alpha$, and at most $1-\alpha+2/(K+1)$ when scores are distinct (Lee et al., Theorem 1). The quantile is infinite when $K < (1-\alpha)/\alpha$ (`min_calibration_units`: 4 units for 80 %, 9 for 90 %, 19 for 95 %, 99 for 99 %), and ScaleCov then issues an `InsufficientCalibrationWarning`.

With nested identifiers, finest first (for example `[field, farm]`), the coarsest level is the independent sampling unit: each sampling unit has total mass $1/(K+1)$, shared equally by its sub-units and then by their scores (`hierarchical_weights`), and the guarantee refers to a score drawn from a random sub-unit of a new sampling unit. With pixel weights (`score_weights`), the mass of a unit is shared in proportion to $w_i$ instead of equally, and the guarantee refers to a point drawn in proportion to $w_i$.

Versions up to 0.2.0 gave the test point the mass of a single calibration pixel instead of a whole unit. That correction is too small when pixels of a unit are correlated: with 8 calibration units of perfectly correlated pixels it returns a finite 90 % interval whose coverage is 8/9.

**Pooling distributions.** `pooled_cdf_quantile` returns the $1-\alpha$ quantile of the average of the within-unit empirical distributions, without the test mass (Dunn, Wasserman and Ramdas, 2023, "pooling CDFs"). It is never infinite. It equals the hierarchical quantile at the miscoverage $\alpha'$ with $1-\alpha' = K(1-\alpha)/(K+1)$, so its coverage for a new unit is at least $1-\alpha-(1-\alpha)/(K+1)$ (Lee et al., Proposition 1). It is reported for comparison, not as a guaranteed interval.

`PixelConformal` applies the hierarchical quantile to pixel residuals. With cross-fold calibration (`cross_calibrate`), each fold is calibrated on the other folds. When the residuals do not depend on the fold assignment (a map made by others, or simulated errors), every fold is a split-conformal evaluation and the guarantee applies. When the prediction model is refitted in every fold, calibration residuals of one fold come from models that saw other folds; the scheme is then a cross-validation scheme with a weaker guarantee, and coverage should be checked empirically, which this package does. Folds must hold whole sampling units (`check_folds`).

## Intervals for unit and group means

The error of a unit mean is $\bar e_u = A_u^{-1}\sum_{i\in u} w_i e_i$, and its effective number of pixels is $n_{\mathrm{eff},u} = A_u^2 / \sum_{i\in u} w_i^2$ ($= n_u$ with equal weights). With $q$ the pixel conformal quantile and $z = \Phi^{-1}(1-\alpha/2)$:

| Method | Half-width for unit $u$ |
|---|---|
| `independent` | $q / \sqrt{n_{\mathrm{eff},u}}$ |
| `full` | $q$ |
| `variogram` | $z\,\sqrt{V_u}$, with $V_u$ from the within-unit covariance |
| `variogram_re` | $z\,\sqrt{V_u + \sigma^2_U}$ |
| `direct` | conformal quantile of $\lvert\bar e_u\rvert$ over calibration units |
| `nested_re` (optional) | $z\,\sqrt{M_u}$, with nested random effects (below) |
| `direct_studentized` (optional) | $\hat q_s\,\sqrt{V_u + \sigma^2_U}$, with $\hat q_s$ the conformal quantile of $\lvert\bar e_u\rvert / \sqrt{V_u+\sigma^2_U}$ |

`independent` rescales a quantile, not a variance, so it is exact only for Gaussian errors. `variogram` and `variogram_re` assume an approximately Gaussian mean error; with skewed or heavy-tailed unit effects their coverage can differ from the nominal level, which `cross_calibrate` shows. When the sampling level is coarser than the level of `direct`, the quantile of unit means is hierarchical, with the units of one sampling unit sharing its mass.

**Within-unit covariance.** $C(h) = s\,e^{-h/a}$ for $h>0$, and $C(0) = s + \tau^2$. Two estimators use pairs of pixels in the same unit (`fit_within_unit_covariance(estimator=)`):

- `demean` (the estimator of version 0.2): least squares on binned products of residuals centred on their unit means, with $s + \tau^2$ equal to the within-unit residual variance. Centring removes the part of the field that varies at the scale of the unit, so the range and $V_u$ are biased low when the range is not small relative to the unit;
- `semivariogram` (default): least squares of $\tau^2 + s\,(1-e^{-h/a})$ on binned half squared differences $(e_i-e_j)^2/2$, with $\tau^2$ and $s$ free and non-negative. A constant shared by the pixels of a unit cancels in the differences, so nothing is removed, but the sill is extrapolated from lags inside units.

In simulation the semivariogram estimator cut the median absolute error of $V_u$ from 66–92 % to 6–15 % when the range was at least 60 m (units of 12 × 12 and 24 × 24 pixels of 10 m) and left the coverage of `variogram_re` within 2 points of that obtained by demeaning in every cell; it is therefore the default.

**Variance of a unit mean.** With $W = A_u$,

$$V_u = \frac{C(0)\sum_i w_i^2 + \big(W^2 - \sum_i w_i^2\big)\,\bar C_u}{W^2},$$

where $\bar C_u$ is the mean covariance over distinct pixel pairs of $u$, weighted by $w_i w_j$. With equal weights this is $\bar C_u + (C(0) - \bar C_u)/n_u$. For large units, $\bar C_u$ is estimated on a random subsample.

**Unit random effect.** With `bias="include"` (default), $\sigma^2_U = \max\{0,\ \overline{\bar e_u^2} - \overline{V_u}\}$, a single truncation of the difference of two unweighted means over calibration units; a systematic map bias is then counted as variance and intervals are centred on zero. With `bias="separate"`, the bias $\hat b = \overline{\bar e_u}$ is estimated, $\sigma^2_U = \max\{0,\ \widehat{\mathrm{var}}(\bar e_u) - \overline{V_u}\}$, and `variogram_re` and `nested_re` intervals are centred on $\hat b$.

**Nested random effects** (`nested_re`). For a unit $x$ of level $\ell$ with children $c$ and area weights $v_c$, $M_\ell(x) = \sum_c v_c^2 M_{\ell-1}(c) + (1-\sum_c v_c^2)\,S_\ell$, with $M_0(u) = V_u + \sigma^2_U$. $S_\ell$ is the covariance of two children of the same unit, estimated on calibration units of level $\ell$ by the method of moments, $\hat S_\ell = [\overline{\bar e_x^2} - \overline{\sum_c v_c^2 M_{\ell-1}(c)}] / \overline{(1-\sum_c v_c^2)}$, truncated to $[0, \hat S_{\ell-1}]$ with $\hat S_0 = \sigma^2_U$. It includes covariance between units of a group, whether from a shared effect or from spatial correlation across unit borders. At the finest level `nested_re` equals `variogram_re`.

**Groups.** For a group, $\bar e_g = \sum_u v_u \bar e_u$ with area weights $v_u = A_u / \sum_{u\in g} A_u$. `variogram` and `variogram_re` use $\sum_u v_u^2 V_u$ and $\sum_u v_u^2 (V_u + \sigma^2_U)$, so they treat units of a group as independent. `direct` calibrates on group means.

## Calibration residuals in cross-fold checks

Conformal guarantees need calibration and test scores that are exchangeable. In a $K$-fold check where test fold $k$ is calibrated on the out-of-fold residuals of the other folds, the residual of a pixel in fold $j$ comes from the model trained on every fold except $j$, which includes fold $k$: the calibration residuals were produced with the test data in the training set, and the test residuals were not. Nested cross-validation removes this: for test fold $k$ and every $j \neq k$, a model trained on the folds other than $j$ and $k$ predicts fold $j$, and these residuals calibrate fold $k$; the test residuals stay those of the model trained on every fold except $k$. `cross_calibrate(..., calibration_residual="error_cal_{fold}")` takes them from one column per test fold. The deployed setting, in which the calibration residuals come from a held-out part of the data that the final model never saw, needs no nesting.

## Reading coverage

`summarise` pools the test units of all folds.

- **Infinite intervals** (too few calibration units, see above) are counted in `n_infinite` and excluded from coverage, mean width and interval score. They are never counted as covered.
- **Interval score.** For the symmetric interval $[-h, h]$ around a zero error, $\mathrm{IS} = 2h + (2/\alpha)\,(\lvert\bar e\rvert - h)_+$ (Winkler, 1972; Gneiting and Raftery, 2007). Lower is better; it rewards narrow intervals and penalises misses in proportion to their size, so two constructions with the same coverage can be ranked.
- **Uncertainty of coverage.** `boot_lo` and `boot_hi` are a 95 % percentile interval from a bootstrap that resamples test sampling units with replacement ($B = 2000$). It is reported only with at least 10 sampling units; otherwise, look at the results of each sampling unit (`coverage_by_sampling_unit`). `binomial_lo` and `binomial_hi` (Clopper-Pearson, `coverage_interval`) and `binomial_consistent` (`nominal_range`) treat units as independent trials and are too narrow when units of a sampling unit, or of one fold, share errors; they are kept as a reference.
- **Verdict.** "under-coverage detected" when the bootstrap interval lies below $1-\alpha$, "over-coverage detected" when it lies above, and "no departure detected" otherwise. The last reading is not evidence of correct calibration: with few sampling units the interval is wide.

## Calibration from aggregates

With aggregates only, $\bar e_u$ is observable, so $q_U$, the conformal quantile of $\lvert\bar e_u\rvert$, can be calibrated, but the pixel quantile $q$ cannot. $\kappa = q / q_U$ is estimated where dense data exist (`kappa`); it is undefined, and `kappa` raises an error, when $q_U$ is zero relative to the residual scale or when there are too few dense units for a finite quantile. The coverage that a borrowed $\kappa$ gives in a target region is read from `coverage_vs_kappa`, with every pixel or (with `test_units`) every test unit given the same weight.

`k_dense_coverage` calibrates $q$ on $k$ randomly drawn dense units, repeatedly, with two quantiles: the hierarchical one, which is infinite when $k < (1-\alpha)/\alpha$ (the share of such draws is reported), and the pooled distribution, which is finite for every $k$ and comes with the lower bound $1-\alpha-(1-\alpha)/(k+1)$.

## Input checks

Before fitting, ScaleCov raises a `ValueError` with a specific message if: a column is missing; an identifier, fold or level has missing values; levels are not nested or not given finest first; the sampling level cuts through units of the finest level; residuals (or, for the variogram constructions, coordinates) are missing or not finite; two pixels of one unit share coordinates; weights are negative, not finite or sum to zero in a unit; there are fewer than two folds; a unit or sampling unit spans several folds; or $\alpha \notin (0, 1)$.

## Warnings

- `InsufficientCalibrationWarning`: an interval is infinite because there are fewer than $(1-\alpha)/\alpha$ independent calibration units; such intervals are counted, never treated as covered.
- `SamplingLevelWarning`: `sampling_level` is not set although coarser levels are given, so every finest unit is taken as an independent sampling unit. If units of the same coarser unit share errors, coverage is overstated.
- `CovarianceWarning`: the within-unit covariance is poorly determined (fewer than three distance bins with enough pairs, or a fitted range at the upper end of the search grid, meaning the covariance does not decay at the lags inside units). Constructions (c), (d) and (d2) then rest on extrapolation.

ScaleCov cannot detect from the data whether calibration and test units are exchangeable: the residuals must come from a model that did not see the units (see the section on calibration residuals), and calibration units must be drawn like the units the intervals are used for.

## Skill inside units

$R^2_w = 1 - \sum_i [(y_i-\bar y_u)-(\hat y_i-\bar{\hat y}_u)]^2 / \sum_i (y_i-\bar y_u)^2$. It is unchanged when predictions are shifted per unit, for example to match a known aggregate. $\rho_w$ is the median over units of the within-unit Spearman correlation. `block_bootstrap_r2_within` resamples blocks of units with replacement and recomputes the pooled $R^2_w$.

## References

- Dunn, R., Wasserman, L. and Ramdas, A. (2023). Distribution-free prediction sets for two-layer hierarchical models. *Journal of the American Statistical Association*, 118(544), 2491–2502. doi:10.1080/01621459.2022.2060112
- Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477), 359–378. doi:10.1198/016214506000001437
- Lee, Y., Barber, R. F. and Willett, R. (2026). Distribution-free inference with hierarchical data. *ACM Journal of Data Science*. doi:10.1145/3786352
- Winkler, R. L. (1972). A decision-theoretic approach to interval estimation. *Journal of the American Statistical Association*, 67(337), 187–191. doi:10.1080/01621459.1972.10481224
