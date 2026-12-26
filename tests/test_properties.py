# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Cao Vu Bui and the scalecov contributors
"""Property tests: results that must not change, or must change in a known way, under transformations of the input."""
import warnings

import numpy as np
import pandas as pd
import pytest

from scalecov import EXTRA_METHODS, METHODS, conformal_quantile, cross_calibrate, summarise
from scalecov.simulate import nested_field

ALL = list(METHODS) + list(EXTRA_METHODS)
COLS = ["coverage", "mean_width", "interval_score", "n_units", "n_infinite"]


def _data(seed=3):
    d = nested_field(n_groups=40, units_per_group=2, unit_shape=(7, 7), random_state=seed)
    d["fold"] = d.group % 4
    return d


def _run(d, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = cross_calibrate(d, "fold", ["unit", "group"], alphas=(0.2, 0.1), methods=ALL, sampling_level="group",
                              covariance_kwargs={"max_lag": 40.0, "bin_width": 5.0}, **kw)
        return summarise(res, n_boot=200).sort_values(["alpha", "level", "method"], na_position="first") \
            .reset_index(drop=True)


@pytest.fixture(scope="module")
def base():
    d = _data()
    return d, _run(d)


def test_row_permutation(base):
    d, s0 = base
    s1 = _run(d.sample(frac=1.0, random_state=11).reset_index(drop=True))
    pd.testing.assert_frame_equal(s0[COLS], s1[COLS], rtol=1e-9, atol=1e-12)


def test_translation_of_coordinates(base):
    d, s0 = base
    s1 = _run(d.assign(x=d.x + 512_345.0, y=d.y - 7_654_321.0))
    pd.testing.assert_frame_equal(s0[COLS], s1[COLS], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("c", [0.01, 3.0, 1e4])
def test_scaling_of_residuals(base, c):
    d, s0 = base
    s1 = _run(d.assign(error=c * d.error))
    pd.testing.assert_frame_equal(s0[["coverage", "n_units", "n_infinite"]], s1[["coverage", "n_units", "n_infinite"]],
                                  rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(s1.mean_width, c * s0.mean_width, rtol=1e-9)
    np.testing.assert_allclose(s1.interval_score, c * s0.interval_score, rtol=1e-9)


@pytest.mark.parametrize("alpha", [0.3, 0.2, 0.1, 0.05, 0.01])
def test_hcp_is_split_conformal_with_one_score_per_unit(alpha):
    rng = np.random.default_rng(int(alpha * 1000))
    for n in (5, 19, 20, 99, 250):
        s = rng.gamma(2.0, size=n)
        k = int(np.ceil((n + 1) * (1 - alpha)))
        expected = np.inf if k > n else np.sort(s)[k - 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got = conformal_quantile(s, alpha, groups=np.arange(n))
            ungrouped = conformal_quantile(s, alpha)
        assert got == expected
        assert ungrouped == expected
