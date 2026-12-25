# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Cao Vu Bui and the scalecov contributors
"""Pixel intervals when only aggregates, or only a few dense units, are available.

With unit aggregates only, the errors of unit means are observable (prediction mean against the
reported aggregate), so a unit-scale quantile ``q_unit`` can be calibrated, but the pixel-scale
quantile ``q_px`` cannot. A pixel interval then needs ``kappa = q_px / q_unit`` from elsewhere,
for example from another region or crop with dense data. This module estimates ``kappa`` where
dense data exist, gives the pixel coverage a transferred ``kappa`` would reach, and evaluates the
alternative of calibrating pixel intervals on a few densely measured units.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._validate import check_alpha
from .conformal import PixelConformal, conformal_quantile, pooled_cdf_quantile

__all__ = ["coverage_vs_kappa", "k_dense_coverage", "kappa", "unit_quantile"]


def unit_quantile(residuals, units, alpha: float, warn: bool = True) -> float:
    """Conformal quantile of the mean residuals of units: the unit-scale quantile that aggregates
    alone can calibrate."""
    m = pd.Series(np.asarray(residuals, float)).groupby(np.asarray(units)).mean()
    return conformal_quantile(m.to_numpy(), alpha, warn=warn)


def kappa(residuals, units, alpha: float, max_per_unit: int | None = 1000, random_state: int = 0) -> dict:
    """Ratio of the pixel to the unit-mean conformal quantile on dense calibration data.

    Returns
    -------
    dict
        ``kappa``, ``q_px`` and ``q_unit``.
    """
    alpha = check_alpha(alpha)
    e = np.asarray(residuals, float)
    q_px = PixelConformal(max_per_unit, random_state=random_state).fit(e, units).quantile(alpha, warn=False)
    q_u = unit_quantile(e, units, alpha, warn=False)
    scale = float(np.max(np.abs(e))) if e.size else 0.0
    if not np.isfinite(q_u) or not np.isfinite(q_px):
        raise ValueError("too few dense units for a finite quantile at this alpha; kappa is undefined")
    if q_u <= 1e-12 * scale or q_u == 0:
        raise ValueError("the unit-mean quantile is zero (relative to the residual scale); kappa is undefined")
    return {"kappa": q_px / q_u, "q_px": q_px, "q_unit": q_u}


def coverage_vs_kappa(test_residuals, q_unit: float, kappas, test_units=None) -> pd.Series:
    """Pixel coverage of the interval ``+/- kappa * q_unit`` on test pixels, for each ``kappa``.

    ``q_unit`` is calibrated from aggregates of the target; reading the returned curve at a
    ``kappa`` borrowed from elsewhere gives the coverage that the transfer would achieve. With
    ``test_units`` every test unit has the same weight (the target of :class:`scalecov.PixelConformal`);
    otherwise every pixel has the same weight.
    """
    e = np.abs(np.asarray(test_residuals, float))
    k = np.asarray(kappas, float)
    if test_units is None:
        w = np.full(e.size, 1.0 / e.size)
    else:
        u = pd.Series(np.asarray(test_units))
        w = 1.0 / u.map(u.value_counts()).to_numpy(float) / u.nunique()
    return pd.Series([float(np.sum(w * (e <= g * q_unit))) for g in k], index=pd.Index(k, name="kappa"),
                     name="coverage")


def k_dense_coverage(cal_residuals, cal_units, test_residuals, alpha: float, ks=(1, 2, 5, 10, 20),
                     n_draws: int = 200, test_units=None, random_state: int = 0) -> pd.DataFrame:
    """Pixel coverage when the pixel quantile is calibrated on ``k`` randomly drawn dense units.

    For every ``k`` (not larger than the number of calibration units), ``n_draws`` random sets of ``k``
    units are drawn and two quantiles are computed on each: the hierarchical conformal quantile
    (``hcp``; valid for a new unit, infinite when ``k < (1 - alpha) / alpha``) and the pooled within-unit
    distribution (``pooled``; Dunn, Wasserman and Ramdas 2023, never infinite, coverage at least
    ``1 - alpha - (1 - alpha) / (k + 1)`` by Lee, Barber and Willett 2026, Proposition 1). Coverage gives
    every test unit the same weight when ``test_units`` is given, every pixel otherwise.

    Returns
    -------
    pandas.DataFrame
        One row per ``k`` with, for each method, the mean, 5th and 95th percentile of test coverage over
        draws with a finite quantile (``hcp_coverage_mean``, ..., ``pooled_coverage_p95``), the share of
        draws whose HCP quantile is infinite (``hcp_frac_infinite``), the lower bound of the pooled method
        (``pooled_lower_bound``) and, with ``test_units``, the mean over draws of the 10th percentile of
        per-unit coverage (``hcp_unit_p10_mean``, ``pooled_unit_p10_mean``).
    """
    alpha = check_alpha(alpha)
    rng = np.random.default_rng(random_state)
    e = np.asarray(cal_residuals, float)
    u = np.asarray(cal_units)
    t = np.abs(np.asarray(test_residuals, float))
    if test_units is None:
        tw = np.full(t.size, 1.0 / t.size)
    else:
        tu = pd.Series(np.asarray(test_units))
        tw = 1.0 / tu.map(tu.value_counts()).to_numpy(float) / tu.nunique()
    uniq = np.unique(u)
    idx = {k: np.flatnonzero(u == k) for k in uniq}

    def _cov(q):
        inside = t <= q
        c = float(np.sum(tw * inside))
        p10 = (float(pd.Series(inside).groupby(np.asarray(test_units)).mean().quantile(0.1))
               if test_units is not None else np.nan)
        return c, p10

    rows = []
    for k in ks:
        if k > len(uniq):
            continue
        res = {"hcp": ([], []), "pooled": ([], [])}
        n_inf = 0
        for _ in range(n_draws):
            pick = rng.choice(uniq, k, replace=False)
            sel = np.concatenate([idx[p] for p in pick])
            for m, f in (("hcp", conformal_quantile), ("pooled", pooled_cdf_quantile)):
                kw = {"warn": False} if m == "hcp" else {}
                q = f(e[sel], alpha, groups=u[sel], **kw)
                if not np.isfinite(q):
                    n_inf += 1
                    continue
                c, p10 = _cov(q)
                res[m][0].append(c)
                res[m][1].append(p10)
        r = {"k": k}
        for m, (covs, lows) in res.items():
            r[f"{m}_coverage_mean"] = float(np.mean(covs)) if covs else np.nan
            r[f"{m}_coverage_p05"] = float(np.quantile(covs, 0.05)) if covs else np.nan
            r[f"{m}_coverage_p95"] = float(np.quantile(covs, 0.95)) if covs else np.nan
            if test_units is not None:
                r[f"{m}_unit_p10_mean"] = float(np.mean(lows)) if lows else np.nan
        r["hcp_frac_infinite"] = n_inf / n_draws
        r["pooled_lower_bound"] = 1 - alpha - (1 - alpha) / (k + 1)
        rows.append(r)
    return pd.DataFrame(rows)
