# Deployment protocol for a new map

`cross_calibrate` answers "which construction covers, at which level, with these data". Delivering intervals with a new map is a different step, with its own guarantee. This page separates the two.

## What is guaranteed, and when

- **Fixed split (guarantee).** Calibration units are set aside before the final model is trained, the model never sees them, and the quantiles are computed once from their residuals. If calibration and new units are exchangeable at the sampling level (for example, farms drawn at random from the same population), the pixel interval covers a random pixel of a random unit of a random new sampling unit, and construction (e) the mean of a random unit of a random new sampling unit, with probability at least $1-\alpha$ (hierarchical conformal prediction; Lee, Barber and Willett, 2026, Theorem 1). Nothing else in ScaleCov carries a guarantee.
- **Cross-fold assessment (empirical).** `cross_calibrate` pools folds that were calibrated on one another. Its coverage is an estimate of how the procedure behaves, with the cluster-bootstrap interval of `summarise` as its uncertainty; it is not a finite-sample guarantee (cross-conformal schemes guarantee less than split conformal prediction). Residuals of the calibration folds must come from models that never saw the test fold (`calibration_residual=`; see the methods page).
- **Constructions (a)–(d), (d2) and (e2)** rest on models of the error (independence, a covariance model, random effects, approximate normality of unit means). Their coverage is whatever the check shows; they are not bounds.

## Steps

1. **Name the sampling unit and the estimand.** The sampling unit is the coarsest unit drawn independently (the farm, the forest). Coverage refers to a random pixel of a random unit of a random sampling unit (pixel intervals) and to a random unit of a random sampling unit (unit means). If the intervals will be used for the total of a region, or for area-weighted pixels, say so: that is a different target.
2. **Check the calibration size.** Construction (e) and the pixel interval need at least $\lceil(1-\alpha)/\alpha\rceil$ independent calibration units at the sampling level (`min_calibration_units`: 4, 9, 19 and 99 for 80, 90, 95 and 99 % intervals). With fewer, the interval is infinite: choose a larger $\alpha$, collect more units, or (for pixels only) use `pooled_cdf_quantile`, whose coverage is only bounded below by $1-\alpha-(1-\alpha)/(K+1)$.
3. **Assess with `cross_calibrate`** on folds of whole sampling units, with nested calibration residuals and `sampling_level` set. Read `summarise`: verdict, bootstrap interval, `n_infinite`, interval score. Use (e) at every level of use with at least $\lceil(1-\alpha)/\alpha\rceil$ calibration sampling units. Choose a model-based construction only where (e) is infinite, or where its assumptions have been checked, and report which construction was chosen and why. Choosing the narrowest construction without detected under-coverage would favour constructions that under-cover by a few points, which the bootstrap verdict cannot detect.
4. **Calibrate the delivered intervals once**, on residuals of calibration sampling units that the delivered model never saw:
   ```python
   ui = sc.UnitIntervals(["field", "farm"], methods=["direct"], sampling_level="farm").fit(calibration_pixels)
   iv = ui.intervals(new_map_pixels, alpha=0.1)      # no residual column needed for a new map
   ```
   If the final model is refitted on all data, including the calibration units, its residuals are no longer out of sample and the guarantee of step 1 no longer holds; report the cross-fold assessment of step 3 as empirical, and recalibrate on fresh units when they become available.
5. **Report** the level, construction, $\alpha$, sampling unit, number of calibration units and the assessment of step 3 next to the intervals. Re-run steps 3 and 4 when the map is applied to another region, year or sensor: exchangeability with the calibration units is an assumption that ScaleCov cannot test.

## Warnings to act on

`InsufficientCalibrationWarning` (step 2), `SamplingLevelWarning` (step 1) and `CovarianceWarning` (constructions (c), (d), (d2) unreliable) are described on the methods page.
