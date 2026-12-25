# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Cao Vu Bui and the scalecov contributors
import numpy as np
import pytest

from scalecov import UnitIntervals, cross_calibrate
from scalecov.simulate import nested_field


@pytest.fixture()
def d():
    d = nested_field(n_groups=20, units_per_group=2, unit_shape=(6, 6), random_state=1)
    d["fold"] = d.group % 2
    d["w"] = 1.0
    return d


def fit(d, **kw):
    return UnitIntervals(["unit", "group"], methods=["variogram", "direct"], **kw).fit(d)


def test_valid_input_passes(d):
    fit(d, weight="w")


def test_missing_column(d):
    with pytest.raises(ValueError, match="missing column"):
        fit(d.drop(columns="x"))


def test_levels_not_nested(d):
    d = d.copy()
    d.loc[d.index[0], "group"] = d.group.max() + 1      # one pixel of a unit moved to another group
    with pytest.raises(ValueError, match="not nested"):
        fit(d)


def test_levels_in_wrong_order(d):
    with pytest.raises(ValueError, match="finest first"):
        UnitIntervals(["group", "unit"], methods=["direct"]).fit(d)


def test_missing_identifier(d):
    d = d.astype({"unit": float})
    d.loc[d.index[3], "unit"] = np.nan
    with pytest.raises(ValueError, match="missing value"):
        fit(d)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_residual(d, bad):
    d.loc[d.index[5], "error"] = bad
    with pytest.raises(ValueError, match="non-finite"):
        fit(d)


def test_non_finite_coordinates(d):
    d.loc[d.index[5], "x"] = np.nan
    with pytest.raises(ValueError, match="coordinate"):
        fit(d)
    # coordinates are not needed without the variogram methods
    UnitIntervals(["unit", "group"], methods=["direct"]).fit(d)


def test_duplicate_pixels(d):
    d = d.copy()
    d.loc[d.index[1], ["x", "y"]] = d.loc[d.index[0], ["x", "y"]].to_numpy()
    with pytest.raises(ValueError, match="duplicate"):
        fit(d)


def test_bad_weights(d):
    d.loc[d.index[0], "w"] = -1.0
    with pytest.raises(ValueError, match="non-negative"):
        fit(d, weight="w")
    d["w"] = 1.0
    d.loc[d.unit == d.unit.iloc[0], "w"] = 0.0
    with pytest.raises(ValueError, match="positive total"):
        fit(d, weight="w")


def test_sampling_level_must_contain_whole_units(d):
    d["block"] = np.arange(len(d)) % 3                    # cuts through units
    with pytest.raises(ValueError, match="whole units"):
        UnitIntervals(["unit"], methods=["direct"], sampling_level="block").fit(d)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 2.0])
def test_alpha_out_of_range(d, alpha):
    ui = UnitIntervals(["unit", "group"], methods=["direct"]).fit(d)
    with pytest.raises(ValueError, match="alpha"):
        ui.intervals(d, alpha)
    with pytest.raises(ValueError, match="alpha"):
        cross_calibrate(d, "fold", ["unit", "group"], alphas=(alpha,), methods=["direct"])


def test_folds(d):
    d1 = d.assign(fold=0)
    with pytest.raises(ValueError, match="two folds"):
        cross_calibrate(d1, "fold", ["unit", "group"], methods=["direct"])
    d2 = d.astype({"fold": float})
    d2.loc[d2.index[0], "fold"] = np.nan
    with pytest.raises(ValueError, match="missing value"):
        cross_calibrate(d2, "fold", ["unit", "group"], methods=["direct"])


def test_empty_data(d):
    with pytest.raises(ValueError, match="no rows"):
        fit(d.iloc[:0])
