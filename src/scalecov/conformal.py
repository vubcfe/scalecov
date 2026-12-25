# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Cao Vu Bui and the scalecov contributors
"""Conformal quantiles and pixel-level intervals calibrated with grouped (nested) data.

The pixel-level procedure is hierarchical conformal prediction (HCP; Lee, Barber and Willett, ACM Journal
of Data Science, 2026, Eq. 6). With ``K`` independent calibration units, calibration score ``i`` of unit
``k`` with ``N_k`` scores receives mass ``1 / ((K + 1) N_k)``, and the test point receives the mass of a
whole unit, ``1 / (K + 1)``, placed at ``+inf``. If calibration and test units are hierarchically
exchangeable, the interval covers a score drawn at random from a new unit with probability at least
``1 - alpha``, and at most ``1 - alpha + 2 / (K + 1)`` when scores are distinct. With fewer than
``(1 - alpha) / alpha`` calibration units the quantile is infinite.

With nested identifiers (for example fields within farms, the farm being the independent sampling unit),
every sampling unit has total mass ``1 / (K + 1)``, shared equally by its sub-units and then by their
scores; the guarantee then refers to a score drawn from a random sub-unit of a new sampling unit.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

__all__ = [
    "InsufficientCalibrationWarning",
    "PixelConformal",
    "conformal_quantile",
    "hierarchical_weights",
    "min_calibration_units",
    "pooled_cdf_quantile",
    "unit_weights",
]

_TOL = 1e-10


class InsufficientCalibrationWarning(UserWarning):
    """There are too few calibration units for the requested level: the interval is infinite."""


def min_calibration_units(alpha: float) -> int:
    """Smallest number ``K`` of exchangeable calibration units for which the conformal ``1 - alpha``
    quantile is finite: ``K >= (1 - alpha) / alpha`` (9 for 90 %, 19 for 95 %, 99 for 99 %)."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    return math.ceil((1 - alpha) / alpha - _TOL)


def _as_levels(groups) -> list[np.ndarray]:
    """Identifiers as a list of 1-D arrays, finest first.

    A list or tuple whose elements are all array-like is a sequence of levels; anything else (an
    array, a Series, a list of scalars) is a single level.
    """
    if isinstance(groups, pd.DataFrame):
        return [groups[c].to_numpy() for c in groups.columns]
    if isinstance(groups, (list, tuple)) and len(groups) > 0 and all(
            isinstance(g, (np.ndarray, pd.Series, pd.Index, list, tuple)) for g in groups):
        return [np.asarray(g) for g in groups]
    return [np.asarray(groups)]


def hierarchical_weights(groups, score_weights=None) -> np.ndarray:
    """Weights that give every independent sampling unit a total weight of 1.

    Parameters
    ----------
    groups : array-like or sequence of array-like
        Identifiers of the unit of every score. A single array: every unit is an independent sampling
        unit and each of its scores gets ``1 / N_unit``. A sequence of arrays, finest first (for
        example ``[field, farm]``): the last level is the independent sampling unit; its weight 1 is
        shared equally by its sub-units at each finer level, and the weight of a finest unit by its
        scores. Every finer unit must lie in exactly one coarser unit.
    score_weights : array-like, optional
        Non-negative weights of the scores inside their finest unit, for example the area fraction of
        boundary pixels. The weight of a finest unit is then shared in proportion to them instead of
        equally. Every finest unit needs a positive total.

    Returns
    -------
    numpy.ndarray
        One weight per score; the weights of each sampling unit sum to 1, so they sum to the number of
        sampling units.
    """
    levels = _as_levels(groups)
    n = len(levels[0])
    if any(len(lv) != n for lv in levels):
        raise ValueError("all identifier arrays must have the same length")
    keys = [pd.Series(lv) for lv in levels]
    for fine, coarse in zip(keys[:-1], keys[1:]):
        parents = pd.DataFrame({"f": fine, "c": coarse}).drop_duplicates().groupby("f").c.nunique()
        if (parents > 1).any():
            raise ValueError(f"identifiers are not nested: {int((parents > 1).sum())} unit(s), for example "
                             f"{parents[parents > 1].index[0]!r}, lie in several coarser units")
    w = np.ones(n)
    for li in range(len(keys) - 1, 0, -1):
        fine, coarse = keys[li - 1], keys[li]
        n_children = pd.DataFrame({"f": fine, "c": coarse}).groupby("c").f.transform("nunique").to_numpy()
        w /= n_children
    if score_weights is None:
        w /= keys[0].map(keys[0].value_counts()).to_numpy(dtype=float)
    else:
        sw = np.asarray(score_weights, dtype=float)
        if sw.shape != (n,) or np.any(~np.isfinite(sw)) or np.any(sw < 0):
            raise ValueError("score_weights must be finite, non-negative and one per score")
        tot = pd.Series(sw).groupby(keys[0].to_numpy()).transform("sum").to_numpy()
        if np.any(tot <= 0):
            raise ValueError("every unit needs a positive total of score_weights")
        w *= sw / tot
    return w


def unit_weights(units) -> np.ndarray:
    """Weights that give every unit the same total weight: ``1 / n_scores(unit)``."""
    return hierarchical_weights(np.asarray(units))


def _prepare(scores, alpha, groups, score_weights):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    r = np.abs(np.asarray(scores, dtype=float))
    if np.any(~np.isfinite(r)):
        raise ValueError("scores must be finite")
    if groups is None:
        if score_weights is not None:
            raise ValueError("score_weights require groups")
        return r, None, r.size
    w = hierarchical_weights(groups, score_weights)
    if w.shape != r.shape:
        raise ValueError("groups must have one identifier per score")
    return r, w, (len(np.unique(_as_levels(groups)[-1])) if r.size else 0)


def conformal_quantile(scores, alpha: float, *, groups=None, score_weights=None, warn: bool = True) -> float:
    """Conformal ``1 - alpha`` quantile of absolute scores.

    Parameters
    ----------
    scores : array-like
        Calibration nonconformity scores; absolute values are taken.
    alpha : float
        Miscoverage level in (0, 1).
    groups : array-like or sequence of array-like, optional
        Unit identifiers of the scores (see :func:`hierarchical_weights`). Without ``groups`` the scores
        are treated as exchangeable and the ``ceil((n + 1)(1 - alpha))``-th smallest score is returned
        (split conformal). With ``groups`` the hierarchical conformal quantile is returned: each
        independent sampling unit has mass ``1 / (K + 1)`` and the test point the mass of one whole
        unit, ``1 / (K + 1)``, at ``+inf``.
    score_weights : array-like, optional
        Weights of the scores inside their finest unit (see :func:`hierarchical_weights`).
    warn : bool
        Issue an :class:`InsufficientCalibrationWarning` when the quantile is infinite.

    Returns
    -------
    float
        The quantile, or ``inf`` when there are too few calibration units for the level.
    """
    r, w, n_units = _prepare(scores, alpha, groups, score_weights)
    if n_units < min_calibration_units(alpha):
        if warn:
            warnings.warn(f"{n_units} calibration unit(s) are too few for a {1 - alpha:.0%} interval "
                          f"(at least {min_calibration_units(alpha)} needed); the interval is infinite",
                          InsufficientCalibrationWarning, stacklevel=2)
        return float("inf")
    o = np.argsort(r, kind="stable")
    if w is None:
        k = min(math.ceil((n_units + 1) * (1 - alpha) - _TOL), n_units)
        return float(r[o][k - 1])
    cw = np.cumsum(w[o]) / (n_units + 1)
    i = int(np.searchsorted(cw, (1 - alpha) - _TOL, side="left"))
    return float(r[o][min(i, r.size - 1)])


def pooled_cdf_quantile(scores, alpha: float, *, groups=None, score_weights=None) -> float:
    """``1 - alpha`` quantile of the pooled within-unit distributions, without finite-sample correction.

    This is the "pooling CDFs" method of Dunn, Wasserman and Ramdas (2023): the average of the
    within-unit empirical distributions (with the weights of :func:`hierarchical_weights`). It is never
    infinite. Lee, Barber and Willett (2026, Proposition 1) show that it equals the hierarchical
    conformal quantile at a slightly larger miscoverage, so that its coverage for a new unit is at least
    ``1 - alpha - (1 - alpha) / (K + 1)`` with ``K`` calibration units. Without ``groups`` it is the
    ``ceil(n (1 - alpha))``-th smallest score.
    """
    r, w, n_units = _prepare(scores, alpha, groups, score_weights)
    if r.size == 0:
        return float("inf")
    o = np.argsort(r, kind="stable")
    if w is None:
        k = min(max(math.ceil(n_units * (1 - alpha) - _TOL), 1), n_units)
        return float(r[o][k - 1])
    cw = np.cumsum(w[o]) / n_units
    i = int(np.searchsorted(cw, (1 - alpha) - _TOL, side="left"))
    return float(r[o][min(i, r.size - 1)])


class PixelConformal:
    """Pixel prediction intervals calibrated on residuals of calibration units (hierarchical conformal).

    Parameters
    ----------
    max_per_unit : int or None
        At most this many pixels per calibration unit are used (random subsample), which bounds
        memory for large maps. ``None`` uses all pixels.
    equal_unit_weight : bool
        Hierarchical conformal prediction: every independent calibration unit has the same total
        weight and the test point the weight of one unit. If False, all pixels are treated as
        exchangeable (ordinary split conformal), which is valid only if pixel errors are independent.
    random_state : int
        Seed of the subsample.
    """

    def __init__(self, max_per_unit: int | None = 1000, equal_unit_weight: bool = True,
                 random_state: int = 0):
        self.max_per_unit = max_per_unit
        self.equal_unit_weight = equal_unit_weight
        self.random_state = random_state

    def fit(self, residuals, units, sampling_units=None, weights=None) -> PixelConformal:
        """Store calibration residuals ``y - prediction`` and their unit identifiers.

        Parameters
        ----------
        residuals : array-like
            Out-of-sample residuals of calibration pixels.
        units : array-like
            Identifier of the finest unit of every pixel (for example the field).
        sampling_units : array-like, optional
            Identifier of the independent sampling unit (for example the farm), if coarser than
            ``units``. The guarantee then refers to a pixel of a random unit of a new sampling unit.
        weights : array-like, optional
            Pixel weights inside units, for example area fractions of boundary pixels; the guarantee
            then refers to a point drawn in proportion to these weights.
        """
        cols = {"e": np.asarray(residuals, dtype=float), "u": np.asarray(units)}
        if sampling_units is not None:
            cols["s"] = np.asarray(sampling_units)
        if weights is not None:
            cols["w"] = np.asarray(weights, dtype=float)
        d = pd.DataFrame(cols)
        if self.max_per_unit is not None:
            d = d.sample(frac=1.0, random_state=self.random_state)
            d = d[d.groupby("u").cumcount().to_numpy() < self.max_per_unit]
        self.residuals_ = d.e.to_numpy()
        self.units_ = d.u.to_numpy()
        self.sampling_units_ = d.s.to_numpy() if "s" in d else None
        self.pixel_weights_ = d.w.to_numpy() if "w" in d else None
        self.groups_ = [self.units_] if self.sampling_units_ is None else [self.units_, self.sampling_units_]
        self.weights_ = (hierarchical_weights(self.groups_, self.pixel_weights_) if self.equal_unit_weight
                         else None)
        self.n_sampling_units_ = len(np.unique(self.groups_[-1]))
        return self

    def quantile(self, alpha: float, warn: bool = True) -> float:
        """Half-width of the ``1 - alpha`` pixel interval."""
        if not self.equal_unit_weight:
            return conformal_quantile(self.residuals_, alpha, warn=warn)
        return conformal_quantile(self.residuals_, alpha, groups=self.groups_, score_weights=self.pixel_weights_,
                                  warn=warn)

    def interval(self, prediction, alpha: float):
        """Lower and upper bounds ``prediction -/+ quantile(alpha)``."""
        q = self.quantile(alpha)
        p = np.asarray(prediction, dtype=float)
        return p - q, p + q
