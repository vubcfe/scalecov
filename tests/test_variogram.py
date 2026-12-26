# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Cao Vu Bui and the scalecov contributors
import numpy as np
import pytest

from scalecov import ExpCovariance, fit_within_unit_covariance, mean_error_variance
from scalecov.simulate import nested_field


def test_fit_recovers_parameters_when_range_is_short_relative_to_units():
    d = nested_field(n_groups=40, units_per_group=2, unit_shape=(30, 30), sigma_group=0.0, sigma_unit=0.0,
                     sigma_spatial=0.8, range_m=20.0, nugget=0.4, random_state=3)
    c = fit_within_unit_covariance(d.error, d.unit, d.x, d.y)
    assert c.nugget == pytest.approx(0.4 ** 2, abs=0.05)
    assert c.sill == pytest.approx(0.8 ** 2, abs=0.1)
    assert 14 < c.range_ < 28


def test_fit_is_biased_when_range_is_long_relative_to_units():
    # documented limitation: demeaning inside small units shortens the apparent range
    d = nested_field(n_groups=60, units_per_group=2, unit_shape=(12, 12), sigma_group=0.0, sigma_unit=0.0,
                     sigma_spatial=0.8, range_m=60.0, nugget=0.4, random_state=4)
    c = fit_within_unit_covariance(d.error, d.unit, d.x, d.y, estimator="demean")
    assert c.range_ < 60.0
    assert c.nugget + c.sill == pytest.approx(d.error.sub(d.groupby("unit").error.transform("mean")).var())


def test_mean_variance_matches_monte_carlo():
    cov = ExpCovariance(nugget=0.1, sill=0.5, range_=30.0)
    yy, xx = np.meshgrid(np.arange(8) * 10.0, np.arange(8) * 10.0, indexing="ij")
    x, y = xx.ravel(), yy.ravel()
    h = np.hypot(x[:, None] - x[None], y[:, None] - y[None])
    full = cov(h)
    exact = full.sum() / len(x) ** 2
    assert mean_error_variance(x, y, cov) == pytest.approx(exact, rel=1e-9)
    # subsampled estimate stays close
    yy, xx = np.meshgrid(np.arange(30) * 10.0, np.arange(30) * 10.0, indexing="ij")
    x2, y2 = xx.ravel(), yy.ravel()
    h2 = np.hypot(x2[:, None] - x2[None], y2[:, None] - y2[None])
    exact2 = cov(h2).sum() / len(x2) ** 2
    assert mean_error_variance(x2, y2, cov, max_pixels=400) == pytest.approx(exact2, rel=0.1)


def test_single_pixel():
    cov = ExpCovariance(0.2, 0.3, 10.0)
    assert mean_error_variance([0.0], [0.0], cov) == pytest.approx(0.5)


def test_weighted_mean_variance_by_hand():
    cov = ExpCovariance(nugget=0.1, sill=0.5, range_=10.0)
    x, y, w = np.array([0.0, 10.0, 0.0]), np.array([0.0, 0.0, 20.0]), np.array([1.0, 0.5, 0.25])
    h = np.hypot(x[:, None] - x[None], y[:, None] - y[None])
    exact = w @ cov(h) @ w / w.sum() ** 2
    assert mean_error_variance(x, y, cov, weights=w) == pytest.approx(exact, rel=1e-12)
    assert mean_error_variance(x, y, cov, weights=np.full(3, 7.0)) == pytest.approx(mean_error_variance(x, y, cov))
    assert mean_error_variance(x, y, cov, weights=[1.0, 0.0, 0.0]) == pytest.approx(0.6)   # one pixel
    with pytest.raises(ValueError):
        mean_error_variance(x, y, cov, weights=[1.0, -1.0, 1.0])


def test_semivariogram_estimator_ignores_unit_effects_and_recovers_short_range():
    kw = {"n_groups": 40, "units_per_group": 2, "unit_shape": (30, 30), "sigma_spatial": 0.8, "range_m": 20.0,
          "nugget": 0.4, "random_state": 3}
    d0 = nested_field(sigma_group=0.0, sigma_unit=0.0, **kw)
    d1 = nested_field(sigma_group=0.5, sigma_unit=0.6, **kw)     # same draws plus constants per unit
    a = fit_within_unit_covariance(d0.error, d0.unit, d0.x, d0.y, estimator="semivariogram")
    b = fit_within_unit_covariance(d1.error, d1.unit, d1.x, d1.y, estimator="semivariogram")
    assert (a.nugget, a.sill, a.range_) == pytest.approx((b.nugget, b.sill, b.range_), rel=1e-9)
    assert a.nugget == pytest.approx(0.4 ** 2, abs=0.05)
    assert a.sill == pytest.approx(0.8 ** 2, abs=0.1)
    assert 14 < a.range_ < 28
    with pytest.raises(ValueError, match="estimator"):
        fit_within_unit_covariance(d0.error, d0.unit, d0.x, d0.y, estimator="nope")


def test_semivariogram_estimator_reduces_demeaning_bias_for_long_ranges():
    true = ExpCovariance(0.4 ** 2, 0.8 ** 2, 60.0)
    ratios = {"demean": [], "semivariogram": []}
    for s in range(4):
        d = nested_field(n_groups=60, units_per_group=2, unit_shape=(12, 12), sigma_group=0.0, sigma_unit=0.0,
                         sigma_spatial=0.8, range_m=60.0, nugget=0.4, random_state=s)
        u = d[d.unit == 0]
        for est, r in ratios.items():
            c = fit_within_unit_covariance(d.error, d.unit, d.x, d.y, estimator=est)
            r.append(mean_error_variance(u.x, u.y, c) / mean_error_variance(u.x, u.y, true))
    assert np.median(ratios["demean"]) < 0.3                       # documented demeaning bias
    assert abs(np.median(ratios["semivariogram"]) - 1) < abs(np.median(ratios["demean"]) - 1) / 2


def test_covariance_warnings():
    from scalecov import CovarianceWarning
    rng = np.random.default_rng(0)
    # a linear trend inside every unit: the semivariogram grows like h^2 and never levels off
    x, y = np.meshgrid(np.arange(12) * 10.0, np.arange(12) * 10.0)
    units = np.repeat(np.arange(30), 144)
    xx, yy = np.tile(x.ravel(), 30), np.tile(y.ravel(), 30)
    e = np.concatenate([rng.normal() * (x.ravel() - 55) / 10 for _ in range(30)]) + 0.01 * rng.normal(size=units.size)
    with pytest.warns(CovarianceWarning, match="upper end"):
        fit_within_unit_covariance(e, units, xx, yy, max_lag=60.0, bin_width=10.0, estimator="semivariogram")
    with pytest.warns(CovarianceWarning, match="distance bin"):
        fit_within_unit_covariance(rng.normal(size=units.size), units, xx, yy, max_lag=25.0, bin_width=10.0,
                                   min_pairs_per_bin=1)
