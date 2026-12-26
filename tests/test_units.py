# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Cao Vu Bui and the scalecov contributors
import numpy as np
import pytest

from scalecov import UnitIntervals
from scalecov.simulate import nested_field

ALPHA = 0.1


def split(d):
    cal = d[d.group % 2 == 0]
    test = d[d.group % 2 == 1]
    return cal, test


def coverage(d, **kw):
    cal, test = split(d)
    ui = UnitIntervals(["unit", "group"], **kw).fit(cal)
    rep = ui.coverage(test, ALPHA)
    return {(r.level, r.method): r.coverage for r in rep.itertuples()}


@pytest.fixture(scope="module")
def nested():
    # shared errors at unit and group level
    return nested_field(n_groups=240, units_per_group=3, unit_shape=(12, 12), sigma_group=0.5, sigma_unit=0.6,
                        sigma_spatial=0.6, range_m=40.0, nugget=0.4, random_state=11)


@pytest.fixture(scope="module")
def no_shared():
    # no shared error and a range short relative to units: the within-unit covariance describes everything
    return nested_field(n_groups=240, units_per_group=3, unit_shape=(12, 12), sigma_group=0.0, sigma_unit=0.0,
                        sigma_spatial=0.6, range_m=8.0, nugget=0.4, random_state=12)


def test_shared_unit_error_breaks_independent_and_variogram(nested):
    c = coverage(nested)
    assert c[("unit", "independent")] < 0.4
    assert c[("unit", "variogram")] < 0.75
    assert c[("unit", "full")] > 0.9


def test_random_effect_valid_for_units_not_groups(nested):
    c = coverage(nested)
    assert abs(c[("unit", "variogram_re")] - (1 - ALPHA)) < 0.05
    assert c[("group", "variogram_re")] < 1 - ALPHA - 0.1   # group effect ignored


def test_direct_valid_at_every_level():
    # conformal validity holds on average over calibration sets, so average over simulations
    cov = {"unit": [], "group": []}
    for s in range(12):
        d = nested_field(n_groups=120, units_per_group=3, unit_shape=(6, 6), sigma_group=0.5, sigma_unit=0.6,
                         sigma_spatial=0.3, range_m=20.0, nugget=0.4, random_state=100 + s)
        c = coverage(d, methods=["direct"])
        for lv, vals in cov.items():
            vals.append(c[(lv, "direct")])
    assert np.mean(cov["unit"]) >= 1 - ALPHA - 0.02
    assert np.mean(cov["group"]) >= 1 - ALPHA - 0.04
    assert np.mean(cov["unit"]) <= 1 - ALPHA + 0.05


def test_variogram_close_to_nominal_without_shared_error(no_shared):
    c = coverage(no_shared)
    assert abs(c[("unit", "variogram")] - (1 - ALPHA)) < 0.07
    assert abs(c[("unit", "variogram_re")] - (1 - ALPHA)) < 0.05


def test_output_columns_and_unknown_method(nested):
    cal, test = split(nested)
    iv = UnitIntervals(["unit", "group"], methods=["direct"]).fit(cal).intervals(test, ALPHA)
    assert set(iv.columns) >= {"level", "unit", "n", "method", "half_width", "error", "covered"}
    with pytest.raises(ValueError):
        UnitIntervals(["unit"], methods=["nope"])


def test_sampling_level_gives_hierarchical_direct_quantile():
    from scalecov import conformal_quantile

    d = nested_field(n_groups=40, units_per_group=3, unit_shape=(5, 5), sigma_group=0.5, random_state=4)
    ui = UnitIntervals(["unit"], methods=["direct", "full"], sampling_level="group").fit(d)
    m = d.groupby("unit", sort=False).agg(e=("error", "mean"), g=("group", "first"))
    q = conformal_quantile(m.e, ALPHA, groups=[np.arange(len(m)), m.g.to_numpy()])
    assert ui.direct_quantile("unit", ALPHA) == q
    assert ui.n_calibration_units("unit") == 40 and ui.pixel_.n_sampling_units_ == 40
    # without the sampling level the 120 units are taken as independent: a smaller quantile
    assert UnitIntervals(["unit"], methods=["direct"]).fit(d).direct_quantile("unit", ALPHA) < q
    iv = ui.intervals(d, ALPHA)
    assert (iv.sampling_unit.to_numpy() == m.g.reindex(iv.unit).to_numpy()).all()


def test_sampling_level_equal_to_a_level_changes_nothing_at_that_level(nested):
    cal, _ = split(nested)
    a = UnitIntervals(["unit", "group"], methods=["direct"]).fit(cal)
    b = UnitIntervals(["unit", "group"], methods=["direct"], sampling_level="group").fit(cal)
    assert a.direct_quantile("group", ALPHA) == b.direct_quantile("group", ALPHA)
    assert b.n_calibration_units("unit") == cal.group.nunique()


def test_estimand_coverage_weights_sampling_units():
    import pandas as pd

    # group 0 holds two units (one covered), group 1 one covered unit: (0.5 + 1) / 2, not 2 / 3
    cal = nested_field(n_groups=30, units_per_group=1, unit_shape=(3, 3), sigma_group=0.0, sigma_unit=0.0,
                       sigma_spatial=0.0, nugget=1.0, random_state=0)
    ui = UnitIntervals(["unit"], methods=["full"], sampling_level="group").fit(cal)
    q = ui.pixel_.quantile(ALPHA)
    test = pd.DataFrame({"unit": [100, 100, 101, 101, 102, 102], "group": [50, 50, 50, 50, 51, 51],
                         "error": [0.0, 0.0, 2 * q, 2 * q, 0.0, 0.0], "x": [0, 1] * 3, "y": 0.0})
    rep = ui.coverage(test, ALPHA).iloc[0]
    assert rep.coverage == pytest.approx(0.75)


def test_pixel_weights_in_unit_means():
    import pandas as pd

    d = nested_field(n_groups=30, units_per_group=2, unit_shape=(6, 6), random_state=6)
    rng = np.random.default_rng(0)
    d["w"] = rng.uniform(0.1, 1.0, len(d))
    ui = UnitIntervals(["unit", "group"], methods=["independent", "variogram", "direct"], weight="w").fit(d)
    iv = ui.intervals(d, ALPHA).query("level == 'unit' and method == 'independent'").set_index("unit")
    g = d.groupby("unit")
    mean_w = (d.error * d.w).groupby(d.unit).sum() / g.w.sum()
    n_eff = g.w.sum() ** 2 / g.w.apply(lambda s: (s ** 2).sum())
    assert np.allclose(iv.error, mean_w.reindex(iv.index))
    assert np.allclose(iv.area, g.w.sum().reindex(iv.index))
    assert np.allclose(iv.half_width, ui.pixel_.quantile(ALPHA) / np.sqrt(n_eff.reindex(iv.index)))
    # equal weights reproduce the unweighted results
    a = UnitIntervals(["unit", "group"], methods=["variogram", "direct"]).fit(d).intervals(d, ALPHA)
    b = UnitIntervals(["unit", "group"], methods=["variogram", "direct"], weight="c").fit(d.assign(c=2.0)) \
        .intervals(d.assign(c=2.0), ALPHA)
    pd.testing.assert_series_equal(a.half_width, b.half_width)
    pd.testing.assert_series_equal(a.error, b.error)


def test_bias_separate_centres_intervals_on_the_systematic_error():
    d = nested_field(n_groups=120, units_per_group=3, unit_shape=(8, 8), sigma_group=0.0, sigma_unit=0.6,
                     sigma_spatial=0.4, range_m=20.0, nugget=0.3, random_state=1)
    shifted = d.assign(error=d.error + 0.5)
    inc = UnitIntervals(["unit"], methods=["variogram_re"]).fit(shifted)
    sep = UnitIntervals(["unit"], methods=["variogram_re"], bias="separate").fit(shifted)
    base = UnitIntervals(["unit"], methods=["variogram_re"], bias="separate").fit(d)
    assert inc.bias_ == 0.0 and sep.bias_ == pytest.approx(base.bias_ + 0.5)
    assert sep.unit_var_ == pytest.approx(base.unit_var_, rel=1e-6)        # a shift changes no variance
    assert inc.unit_var_ > sep.unit_var_ + 0.2                             # 'include' counts the bias as variance
    iv = sep.intervals(shifted, ALPHA)
    assert np.allclose(iv.center, sep.bias_)
    assert (iv.covered.to_numpy(bool) == (np.abs(iv.error - iv.center) <= iv.half_width).to_numpy()).all()
    with pytest.raises(ValueError, match="bias"):
        UnitIntervals(["unit"], bias="maybe")


def test_nested_random_effects_repair_group_means():
    d = nested_field(n_groups=200, units_per_group=3, unit_shape=(8, 8), sigma_group=0.5, sigma_unit=0.6,
                     sigma_spatial=0.4, range_m=20.0, nugget=0.3, random_state=2)
    cal, test = split(d)
    ui = UnitIntervals(["unit", "group"], methods=["variogram_re", "nested_re"]).fit(cal)
    assert 0.1 < ui.shared_var_["group"] <= ui.unit_var_
    iv = ui.intervals(test, ALPHA)
    u = iv[iv.level == "unit"]
    assert np.allclose(u[u.method == "nested_re"].half_width, u[u.method == "variogram_re"].half_width)
    c = ui.coverage(test, ALPHA).set_index(["level", "method"]).coverage
    assert c[("group", "nested_re")] > c[("group", "variogram_re")] + 0.05
    # no shared group error: the shared variance is small and the group intervals barely change
    d0 = nested_field(n_groups=200, units_per_group=3, unit_shape=(8, 8), sigma_group=0.0, sigma_unit=0.6,
                      sigma_spatial=0.4, range_m=20.0, nugget=0.3, random_state=2)
    assert UnitIntervals(["unit", "group"], methods=["nested_re"]).fit(d0).shared_var_["group"] < 0.08


def test_direct_studentized_equals_direct_for_identical_units_and_adapts_otherwise():
    d = nested_field(n_groups=60, units_per_group=2, unit_shape=(8, 8), random_state=9)
    cal, test = split(d)
    iv = UnitIntervals(["unit", "group"], methods=["direct", "direct_studentized"]).fit(cal).intervals(test, ALPHA)
    for lv in ("unit", "group"):
        a = iv[(iv.level == lv) & (iv.method == "direct")].half_width.to_numpy()
        b = iv[(iv.level == lv) & (iv.method == "direct_studentized")].half_width.to_numpy()
        assert np.allclose(a, b)
    # units of different sizes: smaller units (fewer pixels) get wider studentized intervals
    test2 = test[(test.unit % 2 == 0) | ((test.x < 40) & (test.y < 40))]
    h = UnitIntervals(["unit"], methods=["direct_studentized"]).fit(cal).intervals(test2, ALPHA) \
        .set_index("unit").half_width
    assert h[h.index % 2 == 1].min() > h[h.index % 2 == 0].max()


def test_sampling_level_warning():
    import warnings as _w

    from scalecov import SamplingLevelWarning
    from scalecov.simulate import nested_field
    d = nested_field(n_groups=20, units_per_group=2, unit_shape=(6, 6), random_state=2)
    with pytest.warns(SamplingLevelWarning, match="sampling_level is not set"):
        UnitIntervals(["unit", "group"], methods=["direct"]).fit(d)
    with _w.catch_warnings():
        _w.simplefilter("error", SamplingLevelWarning)
        UnitIntervals(["unit", "group"], methods=["direct"], sampling_level="group").fit(d)
        UnitIntervals(["unit"], methods=["direct"]).fit(d)
