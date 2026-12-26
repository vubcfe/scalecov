# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Cao Vu Bui and the scalecov contributors
"""Within-unit covariance of residuals and the variance of unit means it implies.

The covariance is fitted only to pairs of pixels inside the same unit, with one of two estimators:

``demean``
    products of residuals centred on their unit means, with the sill fixed to the within-unit residual
    variance. By construction it cannot see an error component shared by all pixels of a unit; that
    component is estimated separately from unit means (see :class:`scalecov.UnitIntervals`). Removing
    unit means also removes the part of a spatial field that varies on scales comparable to the unit:
    when the correlation range is not small relative to the unit size, the fitted range and the
    implied variance of unit means are biased low;
``semivariogram`` (default since version 0.3)
    half squared differences of residuals of pixel pairs, ``(e_i - e_j)^2 / 2``, with a free sill. An
    error shared by all pixels of a unit cancels in the differences, so no unit mean is removed and the
    demeaning bias does not arise; the sill is extrapolated from lags inside units, so it is uncertain
    when the range is long relative to the unit.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["CovarianceWarning", "ExpCovariance", "fit_within_unit_covariance", "mean_error_variance"]


class CovarianceWarning(UserWarning):
    """The within-unit covariance is poorly determined: intervals (c), (d) and (d2) may be unreliable."""


@dataclass
class ExpCovariance:
    """Exponential covariance with nugget: ``C(0) = nugget + sill``, ``C(h) = sill * exp(-h / range_)``
    for ``h > 0``. ``3 * range_`` is the practical range."""

    nugget: float
    sill: float
    range_: float

    def __call__(self, h):
        h = np.asarray(h, dtype=float)
        return np.where(h > 0, self.sill * np.exp(-h / self.range_), self.nugget + self.sill)


def fit_within_unit_covariance(residuals, units, x, y, max_lag: float | None = None, bin_width: float | None = None,
                               max_pixels_per_unit: int = 300, min_pixels: int = 30, min_pairs_per_bin: int = 50,
                               random_state: int = 0, estimator: str = "semivariogram") -> ExpCovariance:
    """Fit an exponential covariance with nugget to pairs of pixels inside the same unit.

    Parameters
    ----------
    residuals, units, x, y : array-like
        Pixel residuals, unit identifiers and coordinates (any metric unit, consistent within units).
    max_lag : float, optional
        Largest distance used; default half the largest within-unit extent.
    bin_width : float, optional
        Width of the distance bins of the empirical covariance; default ``max_lag / 20``.
    max_pixels_per_unit : int
        Random subsample of pixels per unit for the pair computations.
    min_pixels : int
        Units with fewer pixels are ignored.
    min_pairs_per_bin : int
        Bins with fewer pairs are ignored.
    estimator : {"semivariogram", "demean"}
        Default ``semivariogram``; ``demean`` was the only estimator of version 0.2. ``demean``: least squares fit of ``sill * exp(-h / range)`` to binned products of residuals
        centred on their unit means, with ``nugget + sill`` equal to their variance. ``semivariogram``:
        least squares fit of ``nugget + sill * (1 - exp(-h / range))`` to binned half squared
        differences of residuals, with nugget and sill free and non-negative.

    Returns
    -------
    ExpCovariance
        With ``demean``, ``nugget + sill`` equals the within-unit residual variance.
    """
    if estimator not in ("demean", "semivariogram"):
        raise ValueError("estimator must be 'demean' or 'semivariogram'")
    rng = np.random.default_rng(random_state)
    d = pd.DataFrame({"e": np.asarray(residuals, float), "u": np.asarray(units), "x": np.asarray(x, float),
                      "y": np.asarray(y, float)})
    d["ec"] = d.e - d.groupby("u").e.transform("mean")
    var = float(d.ec.var())
    if max_lag is None:
        ext = d.groupby("u").agg(dx=("x", np.ptp), dy=("y", np.ptp))
        max_lag = float(np.hypot(ext.dx, ext.dy).max() / 2)
    if bin_width is None:
        bin_width = max_lag / 20
    nb = int(np.floor(max_lag / bin_width)) + 1
    sum_h, sum_p, cnt = np.zeros(nb), np.zeros(nb), np.zeros(nb)   # bin sums accumulated unit by unit
    used = 0
    for _, g in d.groupby("u"):
        if len(g) < min_pixels:
            continue
        if len(g) > max_pixels_per_unit:
            g = g.sample(max_pixels_per_unit, random_state=int(rng.integers(1 << 30)))
        used += 1
        i, j = np.triu_indices(len(g), 1)
        h = np.hypot(g.x.values[i] - g.x.values[j], g.y.values[i] - g.y.values[j])
        m = (h > 0) & (h <= max_lag)
        h = h[m]
        if estimator == "demean":
            p = g.ec.values[i[m]] * g.ec.values[j[m]]
        else:
            p = 0.5 * (g.e.values[i[m]] - g.e.values[j[m]]) ** 2
        b = np.minimum(np.floor(h / bin_width).astype(int), nb - 1)
        sum_h += np.bincount(b, weights=h, minlength=nb)
        sum_p += np.bincount(b, weights=p, minlength=nb)
        cnt += np.bincount(b, minlength=nb)
    if not used:
        raise ValueError("no unit has enough pixels to fit a covariance")
    keep = cnt >= min_pairs_per_bin
    hc, cc = sum_h[keep] / cnt[keep], sum_p[keep] / cnt[keep]
    if len(hc) == 0:
        raise ValueError("no distance bin has enough pixel pairs; lower min_pairs_per_bin or widen bin_width")
    grid = np.geomspace(bin_width / 4, max_lag * 20, 80)
    best = None
    if estimator == "demean":
        for a in grid:
            g = np.exp(-hc / a)
            s = min(max(float(g @ cc / (g @ g)), 0.0), var)
            sse = float(np.sum((cc - s * g) ** 2))
            if best is None or sse < best[0]:
                best = (sse, var - s, s, a)
    else:
        for a in grid:
            g = 1.0 - np.exp(-hc / a)
            X = np.column_stack([np.ones_like(g), g])
            coef = np.linalg.lstsq(X, cc, rcond=None)[0]
            if coef[0] < 0:                       # nugget at its bound
                coef = np.array([0.0, max(float(g @ cc / (g @ g)), 0.0)])
            elif coef[1] < 0:                     # pure nugget
                coef = np.array([max(float(cc.mean()), 0.0), 0.0])
            sse = float(np.sum((cc - X @ coef) ** 2))
            if best is None or sse < best[0]:
                best = (sse, float(coef[0]), float(coef[1]), a)
    _, nug, s, a = best
    if len(hc) < 3:
        warnings.warn(f"only {len(hc)} distance bin(s) with at least {min_pairs_per_bin} pixel pairs: the "
                      "within-unit covariance is poorly determined", CovarianceWarning, stacklevel=2)
    if s > 0 and a >= grid[-1] * (1 - 1e-9):
        warnings.warn(f"the fitted range is at the upper end of the search grid ({a:g}, max_lag = {max_lag:g}): the "
                      "covariance does not decay at the lags inside units, so the variance of unit means rests on "
                      "extrapolation", CovarianceWarning, stacklevel=2)
    return ExpCovariance(nugget=nug, sill=s, range_=float(a))


def mean_error_variance(x, y, cov: ExpCovariance, max_pixels: int = 3200, random_state: int = 0,
                        weights=None) -> float:
    """Variance of the (weighted) mean of within-unit errors over the pixels of one unit.

    With pixel weights ``w`` (equal by default) and ``W = sum(w)``, the variance is
    ``[C(0) sum(w^2) + (W^2 - sum(w^2)) c_bar] / W^2``, where ``c_bar`` is the weighted mean covariance
    over distinct pixel pairs (weights ``w_i w_j``). For more than ``max_pixels`` pixels, ``c_bar`` is
    estimated on a random subsample of pixels; the other terms use all pixels. The default of 3200 kept the
    95th percentile of the relative error of the variance below 1 % in tests on irregular units of up to
    6400 pixels (it was 400 in v0.2, with errors up to 6 %).
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    n_all = len(x)
    if n_all == 0:
        return float("nan")
    w = np.ones(n_all) if weights is None else np.asarray(weights, float)
    if w.shape != (n_all,) or np.any(~np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be finite, non-negative, one per pixel and not all zero")
    big_w, sum_w2 = float(w.sum()), float(np.sum(w ** 2))
    c0 = cov.nugget + cov.sill
    if big_w ** 2 - sum_w2 <= 1e-12 * big_w ** 2:          # a single pixel carries all the weight
        return float(c0)
    if n_all > max_pixels:
        k = np.random.default_rng(random_state).choice(n_all, max_pixels, replace=False)
        x, y, ws = x[k], y[k], w[k]
    else:
        ws = w
    num = den = 0.0
    for i in range(0, len(x), 512):                       # blocks of rows keep memory at 512 x n
        h = np.hypot(x[i:i + 512, None] - x[None], y[i:i + 512, None] - y[None])
        ww = ws[i:i + 512, None] * ws[None]
        r = np.arange(i, min(i + 512, len(x)))
        ww[r - i, r] = 0.0                                 # distinct pairs only
        num += float((ww * (cov.sill * np.exp(-h / cov.range_))).sum())
        den += float(ww.sum())
    off = num / den if den > 0 else float(cov.sill)
    return float((c0 * sum_w2 + (big_w ** 2 - sum_w2) * off) / big_w ** 2)
