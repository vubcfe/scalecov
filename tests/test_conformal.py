# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Cao Vu Bui and the scalecov contributors
import warnings

import numpy as np
import pytest

from scalecov import (
    InsufficientCalibrationWarning,
    PixelConformal,
    conformal_quantile,
    hierarchical_weights,
    min_calibration_units,
    unit_weights,
)


def hcp_reference(scores, groups, alpha):
    """Literal transcription of Lee, Barber and Willett (2026), Eq. (6): atoms 1/((K+1) N_k) at every
    calibration score and 1/(K+1) at +inf; the 1 - alpha quantile of this distribution."""
    scores = np.abs(np.asarray(scores, float))
    groups = np.asarray(groups)
    ks = np.unique(groups)
    K = len(ks)
    atoms = [(s, 1.0 / ((K + 1) * np.sum(groups == g))) for s, g in zip(scores, groups)]
    atoms.append((np.inf, 1.0 / (K + 1)))
    atoms.sort(key=lambda a: a[0])
    total = 0.0
    for value, mass in atoms:
        total += mass
        if total >= 1 - alpha - 1e-12:
            return value
    return np.inf


def test_split_conformal_coverage_is_valid_and_tight():
    rng = np.random.default_rng(1)
    n, alpha, trials = 49, 0.1, 20000
    cal = rng.standard_normal((trials, n))
    test = rng.standard_normal(trials)
    q = np.array([conformal_quantile(c, alpha) for c in cal])
    cov = np.mean(np.abs(test) <= q)
    # exchangeable data: 1 - alpha <= coverage <= 1 - alpha + 1 / (n + 1), up to Monte Carlo error
    assert 1 - alpha - 0.006 <= cov <= 1 - alpha + 1 / (n + 1) + 0.006


def test_one_score_per_group_reduces_to_split_conformal():
    rng = np.random.default_rng(2)
    for n in (9, 10, 19, 37, 100):
        r = rng.standard_normal(n)
        for alpha in (0.05, 0.1, 0.2, 0.5):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", InsufficientCalibrationWarning)
                assert conformal_quantile(r, alpha, groups=np.arange(n)) == conformal_quantile(r, alpha)


def test_matches_lee_barber_willett_eq6():
    rng = np.random.default_rng(3)
    for _ in range(1000):
        K = int(rng.integers(1, 30))
        sizes = rng.integers(1, 15, K)
        groups = np.repeat(np.arange(K), sizes)
        scores = rng.standard_normal(groups.size)
        if rng.random() < 0.3:                      # ties within and between units
            scores = np.round(scores, 1)
        alpha = float(rng.choice([0.01, 0.05, 0.1, 0.2, 0.3, 0.5]))
        q = conformal_quantile(scores, alpha, groups=groups, warn=False)
        ref = hcp_reference(scores, groups, alpha)
        assert q == ref or abs(q - ref) <= 1e-12


def test_reviewer_counterexample_eight_correlated_units_is_infinite():
    # 8 units of 100 identical (perfectly correlated) scores: no finite 90 % interval is valid
    rng = np.random.default_rng(4)
    s = rng.random(8)
    with pytest.warns(InsufficientCalibrationWarning):
        q = conformal_quantile(np.repeat(s, 100), 0.1, groups=np.repeat(np.arange(8), 100))
    assert q == float("inf")
    # with 9 units the quantile is the largest unit score
    s = rng.random(9)
    q = conformal_quantile(np.repeat(s, 100), 0.1, groups=np.repeat(np.arange(9), 100))
    assert q == pytest.approx(s.max())


@pytest.mark.parametrize("rho", [0.5, 1.0])
def test_hcp_coverage_for_a_pixel_of_a_new_unit(rho):
    # correlated pixels inside units of unequal (exchangeable) size; test = one pixel of a new unit
    rng = np.random.default_rng(5 + int(10 * rho))
    K, alpha, trials = 19, 0.1, 4000
    cov = np.empty(trials, bool)
    for t in range(trials):
        sizes = rng.integers(1, 51, K + 1)
        a = rng.standard_normal(K + 1)
        g = np.repeat(np.arange(K + 1), sizes)
        e = np.abs(np.sqrt(rho) * a[g] + np.sqrt(1 - rho) * rng.standard_normal(g.size))
        cal = g < K
        q = conformal_quantile(e[cal], alpha, groups=g[cal])
        test_pixel = rng.choice(np.flatnonzero(~cal))
        cov[t] = e[test_pixel] <= q
    mcse = np.sqrt(alpha * (1 - alpha) / trials)
    assert cov.mean() >= 1 - alpha - 3 * mcse
    if rho < 1:                                      # distinct scores: upper bound of Lee et al., Theorem 1
        assert cov.mean() <= 1 - alpha + 2 / (K + 1) + 3 * mcse


def test_min_calibration_units():
    assert [min_calibration_units(a) for a in (0.2, 0.1, 0.05, 0.01)] == [4, 9, 19, 99]
    for alpha in (0.2, 0.1, 0.05, 0.01):
        k = min_calibration_units(alpha)
        r = np.arange(1, k + 1, dtype=float)
        assert np.isfinite(conformal_quantile(r, alpha))
        with pytest.warns(InsufficientCalibrationWarning):
            assert conformal_quantile(r[:-1], alpha) == float("inf")


def test_too_few_scores_warn_and_give_infinite_quantile():
    with pytest.warns(InsufficientCalibrationWarning):
        assert conformal_quantile([0.1, 0.2, 0.3], 0.1) == float("inf")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert conformal_quantile([0.1, 0.2, 0.3], 0.1, warn=False) == float("inf")


def test_invalid_inputs():
    with pytest.raises(ValueError):
        conformal_quantile([1.0], 1.5)
    with pytest.raises(ValueError):
        conformal_quantile([1.0, 2.0], 0.0)
    with pytest.raises(ValueError):
        conformal_quantile(np.arange(20.0), 0.1, groups=np.arange(19))
    with pytest.raises(ValueError):
        conformal_quantile([1.0, np.nan] * 10, 0.1)
    with pytest.raises(TypeError):                   # v0.2 positional weights are no longer accepted
        conformal_quantile(np.arange(20.0), 0.1, np.ones(20))


def test_unit_weights_sum_to_one_per_unit():
    u = np.array(["a"] * 3 + ["b"] * 7 + ["c"])
    w = unit_weights(u)
    for k in "abc":
        assert w[u == k].sum() == pytest.approx(1.0)


def test_nested_weights_by_hand():
    # farm A: field a1 (3 pixels), a2 (7 pixels); farm B: field b1 (5 pixels)
    field = np.array(["a1"] * 3 + ["a2"] * 7 + ["b1"] * 5)
    farm = np.array(["A"] * 10 + ["B"] * 5)
    w = hierarchical_weights([field, farm])
    assert np.allclose(w[field == "a1"], 0.5 / 3)
    assert np.allclose(w[field == "a2"], 0.5 / 7)
    assert np.allclose(w[field == "b1"], 1 / 5)
    assert w.sum() == pytest.approx(2.0)


def test_nested_quantile_counts_sampling_units():
    # 30 farms x 3 fields: K is the number of farms, so 8 farms are too few for 90 %
    rng = np.random.default_rng(6)
    farm = np.repeat(np.arange(8), 300)
    field = np.repeat(np.arange(24), 100)
    with pytest.warns(InsufficientCalibrationWarning):
        assert conformal_quantile(rng.random(2400), 0.1, groups=[field, farm]) == float("inf")
    farm = np.repeat(np.arange(30), 300)
    field = np.repeat(np.arange(90), 100)
    assert np.isfinite(conformal_quantile(rng.random(9000), 0.1, groups=[field, farm]))


def test_non_nested_identifiers_raise():
    field = np.array(["f1", "f1", "f2", "f2"])
    farm = np.array(["A", "B", "B", "B"])
    with pytest.raises(ValueError, match="not nested"):
        hierarchical_weights([field, farm])


def test_pixel_conformal_subsample_and_interval():
    rng = np.random.default_rng(7)
    units = np.repeat(np.arange(30), 50)
    pc = PixelConformal(max_per_unit=20).fit(rng.standard_normal(len(units)), units)
    assert len(pc.residuals_) == 30 * 20
    lo, hi = pc.interval([0.0, 1.0], 0.1)
    assert np.allclose(hi - lo, 2 * pc.quantile(0.1))


def test_pixel_conformal_sampling_units():
    rng = np.random.default_rng(8)
    field = np.repeat(np.arange(24), 50)
    farm = field // 3                                 # 8 farms of 3 fields
    pc = PixelConformal(max_per_unit=None).fit(rng.standard_normal(field.size), field, sampling_units=farm)
    assert pc.n_sampling_units_ == 8
    with pytest.warns(InsufficientCalibrationWarning):
        assert pc.quantile(0.1) == float("inf")
    assert np.isfinite(pc.quantile(0.2))


def test_equal_unit_weight_resists_one_large_unit():
    # one huge unit with tiny residuals must not shrink the interval for the other units
    rng = np.random.default_rng(9)
    big = rng.normal(0, 0.01, 100000)
    small = rng.normal(0, 1.0, (40, 50)).ravel()
    units = np.r_[np.zeros(100000), np.repeat(np.arange(1, 41), 50)]
    res = np.r_[big, small]
    q_eq = PixelConformal(max_per_unit=None).fit(res, units).quantile(0.1)
    q_px = PixelConformal(max_per_unit=None, equal_unit_weight=False).fit(res, units).quantile(0.1)
    assert q_eq > 1.0 > q_px


def test_pooled_cdf_equals_hcp_at_adjusted_level():
    """Lee, Barber and Willett (2026), Proposition 1: pooling CDFs at alpha is HCP at alpha' with
    1 - alpha' = K (1 - alpha) / (K + 1)."""
    from scalecov import pooled_cdf_quantile

    rng = np.random.default_rng(7)
    for _ in range(200):
        k = int(rng.integers(2, 30))
        sizes = rng.integers(1, 15, k)
        units = np.repeat(np.arange(k), sizes)
        r = rng.normal(size=units.size) + rng.normal(size=k)[units]
        for a in (0.2, 0.1, 0.05):
            a2 = 1 - k * (1 - a) / (k + 1)
            assert pooled_cdf_quantile(r, a, groups=units) == conformal_quantile(r, a2, groups=units, warn=False)


def test_pooled_cdf_ungrouped_and_never_infinite():
    from scalecov import pooled_cdf_quantile

    r = np.arange(1.0, 11.0)
    assert pooled_cdf_quantile(r, 0.1) == 9.0            # ceil(10 * 0.9) = 9th smallest
    assert pooled_cdf_quantile(r, 0.25) == 8.0           # ceil(7.5) = 8th
    assert np.isfinite(pooled_cdf_quantile(r[:3], 0.01, groups=np.arange(3)))
    assert conformal_quantile(r[:3], 0.01, groups=np.arange(3), warn=False) == np.inf


def test_score_weights_shift_quantile_within_unit():
    # 20 units of two pixels: a small error with weight w and a large one with weight 1 - w
    units = np.repeat(np.arange(20), 2)
    r = np.tile([0.1, 1.0], 20) * (1 + np.arange(40) / 1000)
    q_eq = conformal_quantile(r, 0.1, groups=units)
    q_small = conformal_quantile(r, 0.1, groups=units, score_weights=np.tile([0.99, 0.01], 20))
    assert q_small < 0.2 and q_eq > 0.9
    # weights equal within units reproduce the unweighted quantile
    assert conformal_quantile(r, 0.1, groups=units, score_weights=np.full(40, 3.0)) == q_eq
    with pytest.raises(ValueError):
        conformal_quantile(r, 0.1, groups=units, score_weights=-np.ones(40))
