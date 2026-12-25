# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Cao Vu Bui and the scalecov contributors
import numpy as np
import pytest

from scalecov import PixelConformal, coverage_vs_kappa, k_dense_coverage, kappa, unit_quantile
from scalecov.simulate import nested_field

ALPHA = 0.1


@pytest.fixture(scope="module")
def data():
    d = nested_field(n_groups=200, units_per_group=2, unit_shape=(10, 10), sigma_group=0.3, sigma_unit=0.5,
                     sigma_spatial=0.5, range_m=15.0, nugget=0.5, random_state=21)
    return d[d.group % 2 == 0], d[d.group % 2 == 1]


def test_kappa_is_ratio_of_quantiles(data):
    cal, _ = data
    k = kappa(cal.error, cal.unit, ALPHA)
    assert k["kappa"] == pytest.approx(k["q_px"] / k["q_unit"])
    assert k["q_unit"] == pytest.approx(unit_quantile(cal.error, cal.unit, ALPHA))
    assert k["kappa"] > 1   # pixel errors exceed unit-mean errors


def test_coverage_vs_kappa_is_monotone_and_own_kappa_is_nominal(data):
    cal, test = data
    k = kappa(cal.error, cal.unit, ALPHA)
    curve = coverage_vs_kappa(test.error, k["q_unit"], np.geomspace(0.1, 10, 50))
    assert np.all(np.diff(curve.to_numpy()) >= 0)
    own = coverage_vs_kappa(test.error, k["q_unit"], [k["kappa"]]).iloc[0]
    assert abs(own - (1 - ALPHA)) < 0.03


def test_k_dense_reports_hierarchical_and_pooled(data):
    cal, test = data
    r = k_dense_coverage(cal.error, cal.unit, test.error, ALPHA, ks=(1, 5, 20, 50), n_draws=100,
                         test_units=test.unit).set_index("k")
    full = np.mean(np.abs(test.error) <= PixelConformal().fit(cal.error, cal.unit).quantile(ALPHA))
    # fewer than (1 - alpha) / alpha = 9 dense units: the hierarchical interval is infinite in every draw
    assert r.hcp_frac_infinite.loc[1] == 1.0 and r.hcp_frac_infinite.loc[5] == 1.0
    assert np.isnan(r.hcp_coverage_mean.loc[5])
    assert r.hcp_frac_infinite.loc[20] == 0.0
    # with k units the finite-sample correction makes intervals conservative, up to 2 / (k + 1)
    assert full - 0.03 <= r.hcp_coverage_mean.loc[20] <= 1 - ALPHA + 2 / 21 + 0.03
    assert r.hcp_coverage_mean.loc[50] <= r.hcp_coverage_mean.loc[20] + 0.005  # correction shrinks with k
    # pooling CDFs is never infinite, never wider than HCP, and stays above its finite-sample bound
    assert r.pooled_coverage_mean.notna().all()
    for k in (20, 50):
        assert r.pooled_coverage_mean.loc[k] <= r.hcp_coverage_mean.loc[k] + 1e-12
    for k in (1, 5, 20, 50):
        assert r.pooled_lower_bound.loc[k] == pytest.approx(1 - ALPHA - (1 - ALPHA) / (k + 1))
        assert r.pooled_coverage_mean.loc[k] >= r.pooled_lower_bound.loc[k] - 0.03
    assert {"hcp_unit_p10_mean", "pooled_unit_p10_mean"} <= set(r.columns)
    assert set(r.index) == {1, 5, 20, 50}


def test_kappa_guards():
    with pytest.raises(ValueError, match="zero"):
        kappa(np.zeros(200), np.repeat(np.arange(20), 10), ALPHA)
    with pytest.raises(ValueError, match="too few"):
        kappa(np.random.default_rng(0).normal(size=50), np.repeat(np.arange(5), 10), ALPHA)
    with pytest.raises(ValueError, match="alpha"):
        kappa(np.random.default_rng(0).normal(size=200), np.repeat(np.arange(20), 10), 1.5)


def test_coverage_vs_kappa_unit_weights():
    e = [0.1, 2.0, 0.1]
    assert coverage_vs_kappa(e, 1.0, [1.0]).iloc[0] == pytest.approx(2 / 3)
    assert coverage_vs_kappa(e, 1.0, [1.0], test_units=["a", "a", "b"]).iloc[0] == pytest.approx(0.75)
