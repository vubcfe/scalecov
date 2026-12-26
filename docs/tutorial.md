# Tutorial

The full script is [`examples/quickstart.py`](https://github.com/vubcfe/scalecov/blob/main/examples/quickstart.py); it runs in a few seconds.

## 1. Input

One row per pixel with:
- an **out-of-fold residual** (`error = observation - prediction`): the model that produced the prediction must not have seen the pixel's unit;
- for cross-fold checks, **nested calibration residuals** (recommended): ordinary out-of-fold residuals of a calibration fold come from a model that was trained on the test fold, so calibration and test are not exchangeable. With columns `error_cal_<k>` holding, for every test fold `k`, residuals of models that saw neither `k` nor the pixel's own fold, `cross_calibrate(..., calibration_residual="error_cal_{fold}")` uses them (the BARC example builds them with `model.py --nested`, at the cost of K(K-1) extra models);
- one column per **nested level**, finest first (for example `field`, then `farm`);
- pixel **coordinates** in a metric unit (needed only for the variogram constructions);
- a **fold** column that keeps dependent units together, for example all fields of a farm;
- optionally, the **independent sampling unit** (`sampling_level=`), for example the farm when whole farms were sampled, and a pixel **weight** (`weight=`), for example the area fraction of boundary pixels.

Inputs are checked before fitting; a `ValueError` names the problem.

```python
import scalecov as sc

d = sc.simulate.nested_field(n_groups=200, units_per_group=3, unit_shape=(12, 12), sigma_group=0.4,
                             sigma_unit=0.6, sigma_spatial=0.6, range_m=30.0, nugget=0.4, random_state=0)
d["fold"] = d.group % 5
```

## 2. Coverage by scale

```python
res = sc.cross_calibrate(d, fold="fold", levels=["unit", "group"], alphas=(0.1,), sampling_level="group")
print(sc.summarise(res))
```

For each fold, everything is calibrated on the other folds and evaluated on the fold itself. The summary gives, for the pixel level and for every unit level and construction, the coverage of nominal 90 % intervals, their mean width and their interval score (lower is better). Coverage gives every group the same weight and its units equal shares of it, the population of the conformal guarantee; `coverage_pixel_weighted` gives every pixel the same weight. In this example, independent pixel errors give about 13 % coverage for unit means and a within-unit variogram about 27 %, while direct calibration reaches about 90 %.

`boot_lo` and `boot_hi` are a bootstrap interval of the coverage over groups, and `verdict` reads "under-coverage detected", "over-coverage detected" or "no departure detected". The last is not proof of calibration: with few sampling units the interval is wide, and with fewer than 10 the verdict is "not assessed". Intervals that are infinite because there are too few calibration units (fewer than 9 for 90 %) are counted in `n_infinite`, excluded from coverage, and announced by an `InsufficientCalibrationWarning`. The binomial columns treat units as independent and are kept only as a reference.

## 3. Only aggregates in the target region

```python
cal, test = d[d.fold != 0], d[d.fold == 0]
k = sc.kappa(cal.error, cal.unit, alpha=0.1)             # where dense data exist
q_unit = sc.unit_quantile(cal.error, cal.unit, alpha=0.1)  # needs aggregates only
sc.coverage_vs_kappa(test.error, q_unit, [k["kappa"]])    # coverage with a borrowed kappa
sc.k_dense_coverage(cal.error, cal.unit, test.error, alpha=0.1, ks=(1, 5, 20))
```

`k_dense_coverage` reports two calibrations on `k` dense units: hierarchical conformal prediction, which is infinite for fewer than 9 units at 90 % (`hcp_frac_infinite`), and the pooled within-unit distribution, which is always finite and covers at least $1-\alpha-(1-\alpha)/(k+1)$ (`pooled_lower_bound`).

## 4. Skill inside units

```python
r = sc.block_bootstrap_r2_within(d.truth, d.pred, d.unit, d.group)
```
