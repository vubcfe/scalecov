# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Cao Vu Bui and the scalecov contributors
import warnings

import numpy as np
import pandas as pd
import pytest

from scalecov import (
    InsufficientCalibrationWarning,
    check_folds,
    cross_calibrate,
    interval_score,
    pixel_coverage_by_unit,
    summarise,
)
from scalecov.simulate import nested_field


def test_cross_calibrate_uses_other_folds_and_pools():
    d = nested_field(n_groups=60, units_per_group=2, unit_shape=(8, 8), random_state=31)
    d["fold"] = d.group % 3
    res = cross_calibrate(d, "fold", ["unit", "group"], alphas=(0.1, 0.2), methods=["independent", "direct"])
    u = res["units"]
    # every test unit appears once per fold, alpha and method
    assert len(u[(u.level == "unit") & (u.alpha == 0.1) & (u.method == "direct")]) == d.unit.nunique()
    assert set(res["pixels"].fold) == {0, 1, 2}
    pu = res["pixel_units"]
    assert len(pu[pu.alpha == 0.1]) == d.unit.nunique()
    assert {"sampling_unit", "area", "coverage", "interval_score", "half_width"} <= set(pu.columns)
    s = summarise(res)
    assert {"pixel", "unit", "group"} <= set(s.level)
    direct_unit = s[(s.level == "unit") & (s.method == "direct") & (s.alpha == 0.1)].coverage.iloc[0]
    assert 0.8 < direct_unit <= 1.0
    px = s[(s.level == "pixel") & (s.alpha == 0.1)].iloc[0]
    # units are of equal size, so unit-weighted and pixel-weighted coverage agree
    assert px.coverage == pytest.approx(px.coverage_pixel_weighted)


def test_sampling_level_in_cross_calibrate():
    d = nested_field(n_groups=60, units_per_group=3, unit_shape=(6, 6), random_state=8)
    d["fold"] = d.group % 3
    res = cross_calibrate(d, "fold", ["unit"], methods=["direct"], sampling_level="group")
    u = res["units"]
    assert (u.sampling_unit.to_numpy() == d.groupby("unit").group.first().reindex(u.unit).to_numpy()).all()
    assert (res["fits"].n_sampling_units == 40).all()
    s = summarise(res)
    assert (s.n_sampling_units == 60).all()


def test_pixel_coverage_by_unit():
    cov = pixel_coverage_by_unit([0.1, 2.0, 0.1, 0.1], ["a", "a", "b", "b"], 1.0)
    assert cov["a"] == 0.5 and cov["b"] == 1.0
    assert np.isclose(cov.mean(), 0.75)
    cov = pixel_coverage_by_unit([0.1, 2.0], ["a", "a"], 1.0, weights=[3.0, 1.0])
    assert cov["a"] == 0.75


def test_units_split_across_folds_are_rejected():
    d = nested_field(n_groups=6, units_per_group=2, unit_shape=(4, 4), random_state=0)
    d["fold"] = d.unit % 3                     # groups are split across folds
    check_folds(d, "fold", ["unit"])           # units themselves are whole: fine
    with pytest.raises(ValueError, match="group"):
        cross_calibrate(d, "fold", ["unit", "group"], methods=["direct"])
    with pytest.raises(ValueError, match="group"):    # also when the group is only the sampling level
        cross_calibrate(d, "fold", ["unit"], methods=["direct"], sampling_level="group")


def test_coverage_interval_and_nominal_range():
    from scipy.stats import binomtest

    from scalecov import coverage_interval, nominal_range

    lo, hi = coverage_interval(45, 50)
    ci = binomtest(45, 50).proportion_ci(0.95, method="exact")
    assert np.isclose(lo, ci.low) and np.isclose(hi, ci.high)
    assert coverage_interval(0, 10)[0] == 0.0 and coverage_interval(10, 10)[1] == 1.0
    lo, hi = nominal_range(18, 0.1)
    assert lo < 0.8 and hi == 1.0              # few units: wide range
    lo, hi = nominal_range(10000, 0.1)
    assert 0.89 < lo < 0.9 < hi < 0.91       # many units: narrow range


def test_interval_score_by_hand():
    s = interval_score([0.5, -2.0, 3.0], [1.0, 1.0, np.inf], 0.1)
    assert s[0] == pytest.approx(2.0)                   # covered: 2h
    assert s[1] == pytest.approx(2.0 + 20 * 1.0)        # missed by 1: 2h + (2 / 0.1) * 1
    assert np.isnan(s[2])                               # infinite interval: no score


def _units_table(covered, clusters, alpha=0.1, half_width=None):
    n = len(covered)
    h = np.ones(n) if half_width is None else np.asarray(half_width, float)
    cov = pd.array(covered, dtype="boolean")
    err = np.array([0.5 if c is True or c is np.True_ else 2.0 for c in covered])
    return {"units": pd.DataFrame({"alpha": alpha, "level": "unit", "method": "direct", "unit": np.arange(n),
                                   "sampling_unit": clusters, "half_width": h, "covered": cov,
                                   "interval_score": interval_score(err, h, alpha)})}


def test_summarise_estimand_weights_and_infinite_intervals():
    # sampling unit A: two units, one covered; B: one unit, covered; C: one unit with an infinite interval
    r = _units_table([True, False, True, pd.NA], ["A", "A", "B", "C"], half_width=[1, 1, 1, np.inf])
    s = summarise(r).iloc[0]
    assert s.coverage == pytest.approx((0.5 + 1.0) / 2)       # every sampling unit weighs the same
    assert s.coverage_unweighted == pytest.approx(2 / 3)
    assert s.n_units == 4 and s.n_infinite == 1 and s.n_sampling_units == 2
    assert s.mean_width == pytest.approx(2.0)
    assert s.interval_score == pytest.approx(0.25 * 2 + 0.25 * 22 + 0.5 * 2)
    assert s.verdict.startswith("not assessed") and np.isnan(s.boot_lo)


def test_summarise_bootstrap_and_verdicts():
    clusters = np.repeat(np.arange(20), 3)
    over = summarise(_units_table([True] * 60, clusters)).iloc[0]
    assert over.boot_lo == over.boot_hi == 1.0 and over.verdict == "over-coverage detected"
    under = summarise(_units_table([True, False, False] * 20, clusters)).iloc[0]
    assert under.boot_hi < 0.9 and under.verdict == "under-coverage detected"
    rng = np.random.default_rng(0)
    near = summarise(_units_table(list(rng.random(60) < 0.9), clusters)).iloc[0]
    assert near.boot_lo <= 0.9 <= near.boot_hi and near.verdict == "no departure detected"
    # bootstrap over clusters is wider than one over units when coverage is shared within clusters
    shared = np.repeat(rng.random(20) < 0.8, 3)
    s = summarise(_units_table(list(shared), clusters)).iloc[0]
    lo, hi = s.binomial_lo, s.binomial_hi
    assert s.boot_hi - s.boot_lo > 0.8 * (hi - lo)
    # fewer than min_clusters sampling units: not assessed
    few = summarise(_units_table([True] * 9, np.arange(9))).iloc[0]
    assert few.verdict.startswith("not assessed")
    assert summarise(_units_table([True] * 9, np.arange(9)), min_clusters=5).iloc[0].verdict == \
        "over-coverage detected"


def test_summarise_detects_independence_failure():
    d = nested_field(n_groups=60, units_per_group=2, unit_shape=(8, 8), random_state=5)
    d["fold"] = d.group % 3
    s = summarise(cross_calibrate(d, "fold", ["unit", "group"], methods=["independent", "direct"]))
    ind = s[(s.level == "unit") & (s.method == "independent")].iloc[0]
    assert ind.verdict == "under-coverage detected"
    assert not ind.binomial_consistent


def test_infinite_intervals_warn_once_and_are_excluded():
    d = nested_field(n_groups=12, units_per_group=2, unit_shape=(4, 4), random_state=2)
    d["fold"] = d.group % 2
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = cross_calibrate(d, "fold", ["unit", "group"], alphas=(0.1,), methods=["direct"])
    msgs = [str(x.message) for x in w if issubclass(x.category, InsufficientCalibrationWarning)]
    # 6 calibration groups per fold < 9 needed for 90 %; 12 calibration units suffice
    assert len(msgs) == 1 and "'group'" in msgs[0] and "pixel" not in msgs[0]
    s = summarise(res).set_index("level")
    assert s.loc["group", "n_infinite"] == 12 and np.isnan(s.loc["group", "coverage"])
    assert s.loc["unit", "n_infinite"] == 0 and s.loc["pixel", "n_infinite"] == 0


def test_coverage_by_sampling_unit():
    from scalecov import coverage_by_sampling_unit

    r = _units_table([True, False, True, pd.NA], ["A", "A", "B", "C"], half_width=[1, 1, 1, np.inf])
    t = coverage_by_sampling_unit(r).set_index("sampling_unit")
    assert t.loc["A", "coverage"] == 0.5 and t.loc["B", "coverage"] == 1.0
    assert np.isnan(t.loc["C", "coverage"]) and t.loc["C", "n_infinite"] == 1
    assert t.loc["A", "interval_score"] == pytest.approx((2 + 22) / 2)
    d = nested_field(n_groups=24, units_per_group=2, unit_shape=(4, 4), random_state=3)
    d["fold"] = d.group % 2
    res = cross_calibrate(d, "fold", ["unit"], methods=["direct"], sampling_level="group")
    t = coverage_by_sampling_unit(res)
    assert set(t.level) == {"pixel", "unit"} and (t.groupby("level").size() == 24).all()
    assert (t.n_infinite == 0).all() and t.coverage.between(0, 1).all()


def test_calibration_residual_for_nested_cv():
    d = nested_field(n_groups=45, units_per_group=2, unit_shape=(6, 6), random_state=5)
    d["fold"] = d.group % 3
    kw = {"alphas": (0.1,), "methods": ["independent", "direct"], "sampling_level": "group"}
    base = cross_calibrate(d, "fold", ["unit", "group"], **kw)
    for k in range(3):
        d[f"error_cal_{k}"] = np.where(d.fold == k, np.nan, d.error)
    same = cross_calibrate(d, "fold", ["unit", "group"], calibration_residual="error_cal_{fold}", **kw)
    pd.testing.assert_frame_equal(base["units"], same["units"])
    # doubled calibration residuals double every half-width; test errors are unchanged
    for k in range(3):
        d[f"error_cal_{k}"] = np.where(d.fold == k, np.nan, 2 * d.error)
    dbl = cross_calibrate(d, "fold", ["unit", "group"], calibration_residual="error_cal_{fold}", **kw)
    assert np.allclose(dbl["units"].half_width, 2 * base["units"].half_width)
    assert np.allclose(dbl["units"].error, base["units"].error)
    assert np.allclose(dbl["pixels"].q_px, 2 * base["pixels"].q_px)
    with pytest.raises(ValueError, match="fold"):
        cross_calibrate(d, "fold", ["unit"], calibration_residual="error_cal", **kw)
    with pytest.raises(ValueError, match="not found"):
        cross_calibrate(d, "fold", ["unit"], calibration_residual="nope_{fold}", **kw)
    d.loc[d.fold == 1, "error_cal_0"] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        cross_calibrate(d, "fold", ["unit"], calibration_residual="error_cal_{fold}", **kw)
