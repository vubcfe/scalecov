# ScaleCov

[![tests](https://github.com/vubcfe/scalecov/actions/workflows/tests.yml/badge.svg)](https://github.com/vubcfe/scalecov/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/scalecov.svg)](https://pypi.org/project/scalecov/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24520162.svg)](https://doi.org/10.5281/zenodo.24520162)
[![Documentation](https://readthedocs.org/projects/scalecov/badge/?version=latest)](https://scalecov.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE.txt)

**ScaleCov** (coverage across scales) calibrates and checks prediction intervals of spatial maps across nested scales: pixels, units (for example fields or plots) and groups of units (for example farms or districts).

A map with valid pixel intervals does not automatically give valid intervals for the means of fields or farms, because pixel errors inside a unit share a common component. `scalecov` makes this checkable. It takes predictions, observations and the identifiers of nested units, and works with any model.

## Features

- **Pixel intervals:** hierarchical conformal prediction, in which every calibration unit has the same total weight.
- **Intervals for unit and group means**, with seven constructions, five by default (`METHODS`) and two on request
  (`EXTRA_METHODS`):
  - `independent`: pixel errors treated as independent;
  - `full`: pixel errors treated as fully correlated;
  - `variogram`: a within-unit exponential covariance;
  - `variogram_re`: the same plus a unit random effect;
  - `direct`: conformal calibration at the scale of use;
  - `nested_re` (on request): random effects at every coarser level;
  - `direct_studentized` (on request): direct calibration of unit means scaled by their model standard deviation.
- **Coverage diagnostics by scale**, with cross-fold calibration on out-of-fold residuals.
- **Calibration from aggregates only:**
  - the ratio κ of pixel to unit-mean quantiles;
  - the pixel coverage reached with a borrowed κ;
  - calibration on a few densely measured units.
- **Skill inside units:** within-unit R² and Spearman correlation, with block-bootstrap intervals.
- **Simulated maps** with a known nested error structure, for testing and teaching.

`scalecov` depends only on numpy, pandas and scipy.

## Installation

```bash
pip install scalecov
pip install -e ".[dev]"         # from a clone, with test tools
```

## Quick start

```python
import scalecov as sc

d = sc.simulate.nested_field(n_groups=200, units_per_group=3, sigma_group=0.4, sigma_unit=0.6, random_state=0)
d["fold"] = d.group % 5

res = sc.cross_calibrate(d, fold="fold", levels=["unit", "group"], alphas=(0.1,), sampling_level="group")
print(sc.summarise(res))
```

The input is one row per pixel, with these columns:
- the residual `error = observation - prediction`, out of fold;
- one column per nested level, finest first (here `unit`, then `group`);
- pixel coordinates `x` and `y`, needed only for the variogram constructions;
- the fold;
- optionally, the independent sampling unit (`sampling_level`, here the group) and a pixel weight (`weight`, for example the area fraction of boundary pixels).

Folds must hold whole sampling units: for example, all fields of a farm, or farms that share land. Inputs are checked before fitting, and errors name the problem (units not nested, duplicate pixels, missing residuals, too few folds).

In the simulated example, nominal 90 % intervals for unit means cover 13 % of units when pixel errors are treated as independent, 27 % with a within-unit variogram, and 90 % with direct calibration. For group means, adding a unit random effect is not enough (81 %), because units of a group share errors too. See [examples/quickstart.py](examples/quickstart.py).

## Examples with public data

- [examples/barc](examples/barc): harvester yield maps of the USDA Beltsville Agricultural Research Center, predicted from Sentinel-2 cubes built with [S2Cube](https://github.com/vubcfe/s2cube). Levels: 10 m pixels, field-seasons, section-years and farm-years.
- [examples/canopy_fr](examples/canopy_fr): a published global canopy height map, checked against airborne LiDAR in the public forests of Hauts-de-France. Levels: 10 m pixels, forest compartments and forests. The map's own per-pixel uncertainty is checked as well.

## Notes on the constructions

- **`direct`** is the only construction that adapts to error shared at every level, because it is calibrated at that level. It needs only the unit aggregates (mean residuals of calibration units).
- **`variogram`** fits the covariance to residuals centred on their unit means. It cannot see an error shared by all pixels of a unit. When the correlation range is not small relative to the unit size, it is also biased low.
- **`variogram_re`** adds the unit-level variance that the within-unit covariance does not explain. It treats units of the same group as independent.
- **Conformal guarantees are marginal** over exchangeable sampling units, and refer to a random unit of a random sampling unit. They hold for every fold of `cross_calibrate` when the residuals do not depend on the folds (a map made by others); when the model is refitted in every fold, the scheme is a cross-validation scheme without that guarantee. With fewer than $(1-\alpha)/\alpha$ calibration units the intervals are infinite, and ScaleCov warns. Always check coverage empirically, which is what this package is for: `summarise` reports coverage with a bootstrap interval over sampling units and the interval score.

## Citation

If you use ScaleCov, please cite the software: Bui, C. V., Nguyen, H.-A.-V., Nguyen, V.-N. ScaleCov (Zenodo), doi:[10.5281/zenodo.24520162](https://doi.org/10.5281/zenodo.24520162) (all versions; v0.1.0: [10.5281/zenodo.24520163](https://doi.org/10.5281/zenodo.24520163)). See also `CITATION.cff`.

## License

MIT
