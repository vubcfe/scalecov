# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Cao Vu Bui and the scalecov contributors
"""Intervals for the mean error of units and groups of units, from pixel-level information.

The error of a unit mean is the (weighted) mean of its pixel errors. Five constructions are provided
(:data:`METHODS`), and two optional ones (:data:`EXTRA_METHODS`):

``independent``
    pixel errors independent: half-width ``q_px / sqrt(n_eff)``, with ``n_eff`` the number of pixels
    (or ``W^2 / sum(w^2)`` with pixel weights). This rescales a quantile, not a variance, so it is exact
    only for Gaussian errors;
``full``
    pixel errors fully correlated: half-width ``q_px``;
``variogram``
    a within-unit exponential covariance (see :mod:`scalecov.variogram`) gives the variance of the
    unit mean from the unit's pixel geometry; Gaussian interval. For a group, unit means are combined
    with area weights and treated as independent;
``variogram_re``
    ``variogram`` plus a unit random effect, the variance of calibration unit-mean errors that the
    within-unit covariance does not explain; unit effects are independent within a group;
``direct``
    conformal calibration on the mean residuals of calibration units at the same level. If an
    independent sampling level coarser than that level is given, the hierarchical conformal quantile
    is used, with every sampling unit weighted equally (see :func:`scalecov.conformal_quantile`);
``nested_re`` (optional)
    ``variogram_re`` plus a variance shared by the units of every coarser unit (field, farm, region),
    estimated level by level from calibration means by the method of moments; it therefore includes
    covariance between units of a group;
``direct_studentized`` (optional)
    conformal calibration of ``|mean error| / sd``, with ``sd`` the standard deviation of
    ``variogram_re`` at that level; the half-width is the calibrated quantile times ``sd``, so that it
    adapts to the size and geometry of each unit.

Only ``direct`` and ``direct_studentized`` adapt to error shared at every level, because they are
calibrated at that level. With ``bias="separate"``, the mean error of calibration units is estimated
as a systematic bias, and ``variogram_re`` and ``nested_re`` intervals are centred on it.
"""
from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

from ._validate import check_alpha, estimand_weights, sampling_map, validate
from .conformal import (
    InsufficientCalibrationWarning,
    PixelConformal,
    conformal_quantile,
    min_calibration_units,
)
from .variogram import ExpCovariance, fit_within_unit_covariance, mean_error_variance


class SamplingLevelWarning(UserWarning):
    """No sampling level is set although coarser levels exist: units are taken as independent."""


def warn_sampling_level(levels, sampling_level, stacklevel=3):
    if sampling_level is None and len(levels) > 1:
        warnings.warn(f"sampling_level is not set: every unit of '{levels[0]}' is taken as an independent sampling "
                      f"unit. If units of the same '{levels[-1]}' (or of another coarser unit) share errors, "
                      "coverage can be overstated; set sampling_level to the coarsest unit that was sampled "
                      "independently", SamplingLevelWarning, stacklevel=stacklevel)

__all__ = ["EXTRA_METHODS", "METHODS", "UnitIntervals", "interval_score"]

METHODS = ("independent", "full", "variogram", "variogram_re", "direct")
EXTRA_METHODS = ("nested_re", "direct_studentized")
_COV_METHODS = ("variogram", "variogram_re", "nested_re", "direct_studentized")
_CENTRED = ("variogram_re", "nested_re")


def interval_score(error, half_width, alpha: float):
    """Interval score (Winkler 1972; Gneiting and Raftery 2007) of the symmetric interval
    ``[-half_width, half_width]`` for ``error``: ``2 h + (2 / alpha) max(|error| - h, 0)``. Lower is
    better; it rewards narrow intervals and penalises misses in proportion to their size."""
    h = np.asarray(half_width, float)
    e = np.abs(np.asarray(error, float))
    with np.errstate(invalid="ignore"):
        s = 2 * h + (2 / alpha) * np.maximum(e - h, 0.0)
    return np.where(np.isfinite(h), s, np.nan)


class UnitIntervals:
    """Calibrate and evaluate intervals for unit and group means.

    Parameters
    ----------
    levels : sequence of str
        Column names of the nested units, finest first, for example ``["field", "farm"]``. Every finer
        unit must lie in exactly one coarser unit.
    x, y : str
        Columns with pixel coordinates (needed for the variogram methods only).
    residual : str
        Column with residuals ``observation - prediction``.
    methods : sequence of str
        Subset of :data:`METHODS` and :data:`EXTRA_METHODS`.
    max_per_unit : int or None
        Pixel subsample per unit for the pixel quantile.
    random_state : int
        Seed for subsampling.
    covariance_kwargs : dict, optional
        Options passed to :func:`scalecov.variogram.fit_within_unit_covariance`.
    sampling_level : str, optional
        Column with the independent sampling unit, for example the farm or the forest from which whole
        units were drawn; it may be one of ``levels`` or another column that contains whole units of the
        finest level. Pixel and ``direct`` intervals then use hierarchical conformal prediction over
        sampling units, and coverage refers to a random unit of a random sampling unit. By default the
        finest units are taken as independent.
    weight : str, optional
        Column with pixel weights inside units, for example the area fraction of boundary pixels. Unit
        means, ``n_eff``, the variance of unit means and the pixel quantile then use these weights.
    bias : {"include", "separate"}
        Treatment of a systematic map bias in the unit random effect. ``include``: the unit variance is
        ``max(0, mean(e_U^2) - mean(V_U))`` over calibration units, so a bias is counted as variance and
        intervals are centred on zero. ``separate``: the bias ``b = mean(e_U)`` is estimated, the unit
        variance is ``max(0, var(e_U) - mean(V_U))``, and ``variogram_re`` and ``nested_re`` intervals are
        centred on ``b``.
    pair_budget : int
        Largest number of pixels of a unit whose pairs are summed for the variance of its mean
        (:func:`scalecov.mean_error_variance`); larger units use a random subsample of this size.
    """

    def __init__(self, levels: Sequence[str], x: str = "x", y: str = "y", residual: str = "error",
                 methods: Sequence[str] = METHODS, max_per_unit: int | None = 1000, random_state: int = 0,
                 covariance_kwargs: dict | None = None, sampling_level: str | None = None,
                 weight: str | None = None, bias: str = "include", pair_budget: int = 3200):
        unknown = set(methods) - set(METHODS) - set(EXTRA_METHODS)
        if unknown:
            raise ValueError(f"unknown methods: {sorted(unknown)}")
        if bias not in ("include", "separate"):
            raise ValueError("bias must be 'include' or 'separate'")
        self.levels = list(levels)
        self.x, self.y, self.residual = x, y, residual
        self.methods = list(methods)
        self.max_per_unit = max_per_unit
        self.random_state = random_state
        self.covariance_kwargs = dict(covariance_kwargs or {})
        if int(pair_budget) < 2:
            raise ValueError("pair_budget must be at least 2")
        self.pair_budget = int(pair_budget)
        self.sampling_level = sampling_level
        self.weight = weight
        self.bias = bias

    # ------------------------------------------------------------------ helpers
    def _needs_cov(self) -> bool:
        return any(m in self.methods for m in _COV_METHODS)

    def _validate(self, d: pd.DataFrame, with_residual: bool = True, fold: str | None = None) -> None:
        validate(d, self.levels, self.residual if with_residual else None,
                 coords=(self.x, self.y) if self._needs_cov() else None, weight=self.weight,
                 sampling_level=self.sampling_level, fold=fold)

    def _w(self, d: pd.DataFrame) -> np.ndarray:
        return d[self.weight].to_numpy(float) if self.weight else np.ones(len(d))

    def _unit_table(self, d: pd.DataFrame) -> pd.DataFrame:
        """One row per finest unit: weighted mean error, pixel count, area (sum of weights), effective
        number of pixels, variance of the within-unit mean error, and the coarser identifiers."""
        u = self.levels[0]
        w = self._w(d)
        extra = [lv for lv in self.levels[1:]]
        if self.sampling_level is not None and self.sampling_level not in self.levels:
            extra.append(self.sampling_level)
        tmp = pd.DataFrame({u: d[u].to_numpy(), "ew": d[self.residual].to_numpy(float) * w, "w": w, "w2": w ** 2})
        for c in extra:
            tmp[c] = d[c].to_numpy()
        t = tmp.groupby(u, sort=False).agg(ew=("ew", "sum"), area=("w", "sum"), w2=("w2", "sum"),
                                           n=("w", "size"), **{c: (c, "first") for c in extra})
        t["error"] = t.ew / t.area
        t["n_eff"] = t.area ** 2 / t.w2
        if self._needs_cov():
            v = {}
            for k, g in d.groupby(u, sort=False):
                v[k] = mean_error_variance(g[self.x], g[self.y], self.cov_, max_pixels=self.pair_budget,
                                           random_state=self.random_state,
                                           weights=g[self.weight] if self.weight else None)
            t["v_within"] = pd.Series(v)
        return t.drop(columns=["ew"])

    def _level_table(self, t: pd.DataFrame, li: int) -> pd.DataFrame:
        """Units of level ``li``: area-weighted mean error, pixels, area, n_eff and (for the variogram
        methods) the variance terms of a mean of independent unit means."""
        if li == 0:
            g = t.copy()
            if self._needs_cov():
                g["v_vario"] = t.v_within
                g["v_re"] = t.v_within + self.unit_var_
            return g
        lv = self.levels[li]
        wu = t.area / t.groupby(lv).area.transform("sum")
        g = t.groupby(lv, sort=False).agg(n=("n", "sum"), area=("area", "sum"), w2=("w2", "sum"))
        g["error"] = (wu * t.error).groupby(t[lv]).sum(min_count=1)
        g["n_eff"] = g.area ** 2 / g.w2
        if self._needs_cov():
            g["v_vario"] = (wu ** 2 * t.v_within).groupby(t[lv]).sum()
            g["v_re"] = (wu ** 2 * (t.v_within + self.unit_var_)).groupby(t[lv]).sum()
        return g

    def _nested(self, t: pd.DataFrame, estimate: bool) -> dict:
        """Variance of the mean error of every unit at every level under nested random effects.

        ``M_0 = V_u + sigma_u^2`` for finest units; for a unit ``x`` of level ``l`` with children ``c``
        (area weights ``v_c``), ``M_l(x) = sum v_c^2 M_{l-1}(c) + (1 - sum v_c^2) S_l``, where ``S_l``, the
        covariance of two children of the same unit, is estimated on calibration units by the method of
        moments, truncated to ``[0, S_{l-1}]`` (``S_0 = sigma_u^2``). Returns ``{level: Series}``.
        """
        lv0 = self.levels[0]
        cur = pd.DataFrame({"error": t.error - self.bias_, "area": t.area, "m": t.v_within + self.unit_var_})
        out = {lv0: cur.m}
        s_prev = self.unit_var_
        if estimate:
            self.shared_var_ = {}
        for li in range(1, len(self.levels)):
            lv = self.levels[li]
            par = t[lv] if li == 1 else t.groupby(self.levels[li - 1])[lv].first().reindex(cur.index)
            par = pd.Series(np.asarray(par), index=cur.index)
            v = cur.area / cur.area.groupby(par).transform("sum")
            a = (v ** 2 * cur.m).groupby(par).sum()
            dd = 1.0 - (v ** 2).groupby(par).sum()
            e = (v * cur.error).groupby(par).sum()
            if estimate:
                den = float(dd.mean())
                s_l = max((float(np.mean(e ** 2)) - float(a.mean())) / den, 0.0) if den > 1e-12 else 0.0
                self.shared_var_[lv] = min(s_l, s_prev)
            s_l = self.shared_var_[lv]
            cur = pd.DataFrame({"error": e, "area": cur.area.groupby(par).sum(), "m": a + dd * s_l})
            out[lv] = cur.m
            s_prev = s_l
        return out

    def _sd_re(self, g: pd.DataFrame) -> np.ndarray:
        sd = np.sqrt(g.v_re.to_numpy(float))
        return np.maximum(sd, 1e-12 * max(float(np.max(sd)), 1e-300))

    def _sampling_of(self, d: pd.DataFrame, lv: str, units: pd.Index) -> np.ndarray:
        """Independent sampling unit of each unit of level ``lv`` (the unit itself when it is independent)."""
        m = sampling_map(d, lv, self.sampling_level)
        return units.to_numpy() if m is None else m.reindex(units).to_numpy()

    # ------------------------------------------------------------------ API
    def fit(self, data: pd.DataFrame, validate: bool = True) -> UnitIntervals:
        """Calibrate on pixels of calibration units (residuals must be out-of-sample)."""
        d = data
        if validate:
            self._validate(d)
            warn_sampling_level(self.levels, self.sampling_level)
        u = self.levels[0]
        smap = sampling_map(d, u, self.sampling_level)
        self.pixel_ = PixelConformal(self.max_per_unit, random_state=self.random_state).fit(
            d[self.residual], d[u], sampling_units=None if smap is None else d[self.sampling_level],
            weights=d[self.weight] if self.weight else None)
        if self._needs_cov():
            self.cov_: ExpCovariance = fit_within_unit_covariance(d[self.residual], d[u], d[self.x], d[self.y],
                                                                  random_state=self.random_state,
                                                                  **self.covariance_kwargs)
        self.unit_var_, self.bias_ = 0.0, 0.0
        t = self._unit_table(d)
        if self._needs_cov():
            if self.bias == "separate":
                self.bias_ = float(np.mean(t.error))
                var_e = float(np.var(t.error, ddof=1)) if len(t) > 1 else 0.0
                self.unit_var_ = max(var_e - float(t.v_within.mean()), 0.0)
            else:
                self.unit_var_ = max(float(np.mean(t.error ** 2) - t.v_within.mean()), 0.0)
        if "nested_re" in self.methods:
            self._nested(t, estimate=True)
        # mean residuals (and studentized scores) of calibration units at every level, and their sampling
        # units, for ``direct`` and ``direct_studentized``
        self.cal_means_, self.cal_sampling_, self.cal_scores_ = {}, {}, {}
        for li, lv in enumerate(self.levels):
            g = self._level_table(t, li)
            self.cal_means_[lv] = g.error.to_numpy()
            if "direct_studentized" in self.methods:
                self.cal_scores_[lv] = np.abs(g.error.to_numpy()) / self._sd_re(g)
            m = sampling_map(d, lv, self.sampling_level)
            self.cal_sampling_[lv] = None if m is None else m.reindex(g.index).to_numpy()
        return self

    def direct_quantile(self, level: str, alpha: float, warn: bool = True, studentized: bool = False) -> float:
        """Half-width of the ``direct`` interval at ``level`` (with ``studentized``, the calibrated
        quantile of studentized scores of ``direct_studentized``)."""
        scores = self.cal_scores_[level] if studentized else self.cal_means_[level]
        s = self.cal_sampling_[level]
        if s is None:
            return conformal_quantile(scores, alpha, warn=warn)
        units = np.arange(len(s))
        return conformal_quantile(scores, alpha, groups=[units, s], warn=warn)

    def n_calibration_units(self, level: str) -> int:
        """Number of independent calibration units behind the ``direct`` quantile at ``level``."""
        s = self.cal_sampling_[level]
        return len(self.cal_means_[level]) if s is None else len(pd.unique(s))

    def intervals(self, data: pd.DataFrame, alpha: float = 0.1, warn: bool = True,
                  validate: bool = True) -> pd.DataFrame:
        """Half-widths for every unit at every level and method.

        Returns
        -------
        pandas.DataFrame
            Columns ``level``, ``unit``, ``sampling_unit`` (the independent unit that contains it), ``n``
            (pixels), ``area`` (sum of pixel weights), ``method``, ``center`` and ``half_width`` (the interval
            for the mean error is ``center +/- half_width``) and, when the residual column is present,
            ``error`` (weighted mean residual of the unit), ``covered`` (missing when the interval is
            infinite) and ``interval_score``.
        """
        alpha = check_alpha(alpha)
        has_err = self.residual in data
        if validate:
            self._validate(data, with_residual=has_err)
        return self._intervals(data, (alpha,), warn=warn).drop(columns="alpha")

    def _intervals(self, data: pd.DataFrame, alphas, warn: bool = True) -> pd.DataFrame:
        """Intervals for several alphas; the unit tables of ``data`` are computed once."""
        has_err = self.residual in data
        d = data if has_err else data.assign(**{self.residual: np.nan})
        t = self._unit_table(d)
        nested = self._nested(t, estimate=False) if "nested_re" in self.methods else None
        tables = [self._level_table(t, li) for li in range(len(self.levels))]
        samps = [self._sampling_of(d, lv, g.index) for lv, g in zip(self.levels, tables)]
        out = []
        for alpha in alphas:
            z = norm.ppf(1 - alpha / 2)
            q_px = self.pixel_.quantile(alpha, warn=False)
            for li, lv in enumerate(self.levels):
                g, samp = tables[li], samps[li]
                hw = {}
                if "independent" in self.methods:
                    hw["independent"] = q_px / np.sqrt(g.n_eff.to_numpy())
                if "full" in self.methods:
                    hw["full"] = np.full(len(g), q_px)
                if "variogram" in self.methods:
                    hw["variogram"] = z * np.sqrt(g.v_vario.to_numpy())
                if "variogram_re" in self.methods:
                    hw["variogram_re"] = z * np.sqrt(g.v_re.to_numpy())
                if "direct" in self.methods:
                    hw["direct"] = np.full(len(g), self.direct_quantile(lv, alpha, warn=False))
                if "nested_re" in self.methods:
                    hw["nested_re"] = z * np.sqrt(nested[lv].reindex(g.index).to_numpy(float))
                if "direct_studentized" in self.methods:
                    hw["direct_studentized"] = self.direct_quantile(lv, alpha, warn=False, studentized=True) * \
                        self._sd_re(g)
                for m, h in hw.items():
                    if warn and np.isinf(h).any():
                        k = self.n_calibration_units(lv) if m.startswith("direct") else self.pixel_.n_sampling_units_
                        warnings.warn(f"'{m}' intervals at level '{lv}' are infinite: {k} independent calibration "
                                      f"unit(s), at least {min_calibration_units(alpha)} needed for "
                                      f"{1 - alpha:.0%}", InsufficientCalibrationWarning, stacklevel=3)
                    c = self.bias_ if m in _CENTRED else 0.0
                    r = pd.DataFrame({"alpha": alpha, "level": lv, "unit": g.index.to_numpy(), "sampling_unit": samp,
                                      "n": g.n.to_numpy(), "area": g.area.to_numpy(), "method": m, "center": c,
                                      "half_width": h})
                    if has_err:
                        r["error"] = g.error.to_numpy()
                        dev = r.error.to_numpy() - c
                        cov = pd.array(np.abs(dev) <= h, dtype="boolean")
                        cov[~np.isfinite(h)] = pd.NA
                        r["covered"] = cov
                        r["interval_score"] = interval_score(dev, h, alpha)
                    out.append(r)
        return pd.concat(out, ignore_index=True)

    def coverage(self, data: pd.DataFrame, alpha: float = 0.1) -> pd.DataFrame:
        """Coverage, mean width and interval score by level and method (requires the residual column).

        Coverage, width and score are averaged over units with finite intervals, every independent
        sampling unit having the same weight; ``n_infinite`` counts units with infinite intervals.
        """
        iv = self.intervals(data, alpha)
        rows = []
        for (lv, m), g in iv.groupby(["level", "method"], sort=False):
            f = g[np.isfinite(g.half_width)]
            w = estimand_weights(f.sampling_unit)
            rows.append({"level": lv, "method": m,
                         "coverage": float(np.sum(w * f.covered.astype(float))) if len(f) else np.nan,
                         "mean_width": float(np.sum(w * 2 * f.half_width)) if len(f) else np.nan,
                         "interval_score": float(np.sum(w * f.interval_score)) if len(f) else np.nan,
                         "n_units": len(g), "n_infinite": int(len(g) - len(f))})
        return pd.DataFrame(rows)
