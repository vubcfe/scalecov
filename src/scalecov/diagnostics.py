# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Cao Vu Bui and the scalecov contributors
"""Coverage diagnostics across scales and cross-fold calibration.

:func:`cross_calibrate` evaluates every fold with intervals calibrated on the residuals of the other
folds, so that no test residual is used for calibration. When the residuals do not depend on the fold
assignment (a map made by others, simulated errors), each fold is a split-conformal evaluation. When the
prediction model is refitted in every fold, the calibration residuals of one fold come from models that
saw the others, and the scheme is a cross-validation scheme with a weaker guarantee.

Folds must be formed from whole independent sampling units (for example farms or forests).
:func:`summarise` reports coverage for the target population of the hierarchical guarantee (a random
unit of a random sampling unit), its uncertainty by a bootstrap over sampling units, and a verdict worded
so that the absence of a detected departure is not read as proof of calibration.
"""
from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import beta, binom

from ._validate import check_alpha, estimand_weights, sampling_map
from .conformal import InsufficientCalibrationWarning
from .units import METHODS, UnitIntervals, warn_sampling_level

__all__ = ["check_folds", "coverage_by_sampling_unit", "coverage_interval", "cross_calibrate", "nominal_range",
           "pixel_coverage_by_unit", "summarise"]

VERDICTS = ("under-coverage detected", "over-coverage detected", "no departure detected",
            "not assessed (fewer sampling units than min_clusters)")


def pixel_coverage_by_unit(residuals, units, half_width: float, weights=None) -> pd.Series:
    """Share of each unit's pixels (or of its pixel weight) whose absolute residual is within ``half_width``."""
    inside = (np.abs(np.asarray(residuals, float)) <= half_width).astype(float)
    w = np.ones(len(inside)) if weights is None else np.asarray(weights, float)
    u = np.asarray(units)
    return pd.Series(inside * w).groupby(u).sum() / pd.Series(w).groupby(u).sum()


def check_folds(data: pd.DataFrame, fold: str, levels: Sequence[str]) -> None:
    """Raise ``ValueError`` if a unit of any level has pixels in more than one fold.

    A unit split across folds would be evaluated as several partial units, and its calibration and
    test parts would not be independent. Folds must therefore be formed from whole units of the
    coarsest level that is evaluated and of the independent sampling level (for example whole farms).
    The check concerns nesting, not distance: neighbouring units in different folds can still share
    errors, so folds should also be built from spatial blocks when units are adjacent.
    """
    if data[fold].isna().any():
        raise ValueError(f"fold column '{fold}' has missing values")
    for lv in levels:
        n = data.groupby(lv)[fold].nunique()
        bad = n[n > 1]
        if len(bad):
            raise ValueError(f"{len(bad)} unit(s) of level '{lv}' span several folds (for example "
                             f"{bad.index[0]!r}); build folds from whole units of the coarsest level")


def _check_calibration_residual(data, fold, folds, template):
    if "{fold}" not in template:
        raise ValueError("calibration_residual must contain '{fold}', for example 'error_cal_{fold}'")
    missing = [template.format(fold=k) for k in folds if template.format(fold=k) not in data.columns]
    if missing:
        raise ValueError(f"calibration residual column(s) not found: {missing}")
    for k in folds:
        v = data.loc[data[fold] != k, template.format(fold=k)].to_numpy(float)
        if not np.all(np.isfinite(v)):
            raise ValueError(f"column {template.format(fold=k)!r} has non-finite values on calibration pixels "
                             f"(folds other than {k!r})")


def cross_calibrate(data: pd.DataFrame, fold: str, levels: Sequence[str], alphas=(0.1,), residual: str = "error",
                    x: str = "x", y: str = "y", methods: Sequence[str] = METHODS, max_per_unit: int | None = 1000,
                    random_state: int = 0, covariance_kwargs: dict | None = None,
                    sampling_level: str | None = None, weight: str | None = None, bias: str = "include",
                    calibration_residual: str | None = None, pair_budget: int = 3200) -> dict:
    """Cross-fold calibration and evaluation of pixel and unit intervals.

    Parameters
    ----------
    data : pandas.DataFrame
        One row per pixel with out-of-fold residuals, the nested unit columns ``levels`` (finest first),
        coordinates and the fold column.
    fold : str
        Column with the fold of each pixel; folds hold whole sampling units.
    alphas : sequence of float
        Miscoverage levels, each in (0, 1).
    sampling_level : str, optional
        Column with the independent sampling unit (see :class:`scalecov.UnitIntervals`).
    weight : str, optional
        Column with pixel weights inside units.
    bias : {"include", "separate"}
        Treatment of a systematic bias in the unit random effect (see :class:`scalecov.UnitIntervals`).
    calibration_residual : str, optional
        Column-name template with ``{fold}`` (for example ``"error_cal_{fold}"``) for nested cross-validation.
        When test fold ``k`` is evaluated, calibration pixels take their residual from column
        ``calibration_residual.format(fold=k)``, which must hold residuals of a model that never saw fold ``k``
        (nor the pixel's own fold); test pixels keep ``residual``. Without it, the residuals in ``residual`` are
        used for calibration too, which is valid only if no calibration residual comes from a model trained on
        the test fold (ordinary out-of-fold predictions do not meet this; see the methods page).

    pair_budget : int
        Pixels per unit for the variance of unit means (see :class:`scalecov.UnitIntervals`).

    Returns
    -------
    dict
        ``units``: one row per test unit, level, method and alpha (see
        :meth:`scalecov.UnitIntervals.intervals`, plus ``fold`` and ``alpha``); ``pixel_units``: one row
        per test unit of the finest level, fold and alpha with the pixel half-width, the unit's pixel
        coverage and mean interval score; ``pixels``: one row per fold and alpha; ``fits``: fitted
        covariance, unit variance, bias, shared variances (``nested_re``) and number of independent
        calibration units per fold.
    """
    alphas = tuple(check_alpha(a) for a in alphas)
    ui0 = UnitIntervals(levels, x=x, y=y, residual=residual, methods=methods, sampling_level=sampling_level,
                        weight=weight, bias=bias)
    ui0._validate(data, fold=fold)
    extra = [sampling_level] if sampling_level is not None and sampling_level not in levels else []
    check_folds(data, fold, list(levels) + extra)
    u = levels[0]
    smap = sampling_map(data, u, sampling_level)
    warn_sampling_level(levels, sampling_level)
    folds = sorted(data[fold].unique())
    if calibration_residual is not None:
        _check_calibration_residual(data, fold, folds, calibration_residual)
    unit_rows, pu_rows, px_rows, fits = [], [], [], []
    for k in folds:
        cal, test = data[data[fold] != k], data[data[fold] == k]
        if calibration_residual is not None:
            cal = cal.assign(**{residual: cal[calibration_residual.format(fold=k)].to_numpy(float)})
        ui = UnitIntervals(levels, x=x, y=y, residual=residual, methods=methods, max_per_unit=max_per_unit,
                           random_state=random_state, covariance_kwargs=covariance_kwargs,
                           sampling_level=sampling_level, weight=weight, bias=bias,
                           pair_budget=pair_budget).fit(cal, validate=False)
        f = {"fold": k, "unit_var": ui.unit_var_, "bias": ui.bias_, "n_sampling_units": ui.pixel_.n_sampling_units_}
        for lv, v in getattr(ui, "shared_var_", {}).items():
            f[f"shared_var_{lv}"] = v
        if hasattr(ui, "cov_"):
            f.update(nugget=ui.cov_.nugget, sill=ui.cov_.sill, range=ui.cov_.range_)
        fits.append(f)
        w = test[weight].to_numpy(float) if weight else np.ones(len(test))
        e = np.abs(test[residual].to_numpy(float))
        tu = test[u].to_numpy()
        iv = ui._intervals(test, alphas, warn=False)
        iv["fold"] = k
        unit_rows.append(iv)
        for a in alphas:
            q = ui.pixel_.quantile(a, warn=False)
            inside = (e <= q).astype(float)
            score = np.where(np.isfinite(q), 2 * q + (2 / a) * np.maximum(e - q, 0.0), np.nan)
            g = pd.DataFrame({"unit": tu, "w": w, "wi": w * inside, "ws": w * score}).groupby("unit", sort=False)
            pu = g.agg(area=("w", "sum"), n=("w", "size"), wi=("wi", "sum"), ws=("ws", "sum"))
            pu["coverage"] = np.where(np.isfinite(q), pu.wi / pu.area, np.nan)
            pu["interval_score"] = pu.ws / pu.area
            pu = pu.drop(columns=["wi", "ws"]).reset_index()
            pu["sampling_unit"] = pu.unit.to_numpy() if smap is None else smap.reindex(pu.unit).to_numpy()
            pu["fold"], pu["alpha"], pu["half_width"] = k, a, q
            pu_rows.append(pu)
            ew = estimand_weights(pu.sampling_unit)
            px_rows.append({"fold": k, "alpha": a, "q_px": q, "n_pixels": len(test),
                            "coverage": float(np.sum(ew * pu.coverage)),
                            "coverage_pixel_weighted": float(np.sum(w * inside) / np.sum(w)) if np.isfinite(q)
                            else np.nan,
                            "unit_p10_coverage": float(pu.coverage.quantile(0.1))})
    units = pd.concat(unit_rows, ignore_index=True)
    pixel_units = pd.concat(pu_rows, ignore_index=True)
    inf = units[np.isinf(units.half_width)].groupby(["alpha", "level", "method"]).fold.nunique()
    n_px_inf = pixel_units[np.isinf(pixel_units.half_width)].groupby("alpha").fold.nunique()
    if len(inf) or len(n_px_inf):
        parts = [f"pixel at {1 - a:.0%} ({n} fold(s))" for a, n in n_px_inf.items()]
        parts += [f"{m} at level '{lv}', {1 - a:.0%} ({n} fold(s))" for (a, lv, m), n in inf.items()]
        warnings.warn("infinite intervals (too few independent calibration units): " + "; ".join(parts),
                      InsufficientCalibrationWarning, stacklevel=2)
    return {"units": units, "pixel_units": pixel_units, "pixels": pd.DataFrame(px_rows), "fits": pd.DataFrame(fits)}


def coverage_by_sampling_unit(result: dict) -> pd.DataFrame:
    """Coverage of the test units of every sampling unit, by alpha, level and method.

    Useful when there are too few sampling units for the bootstrap of :func:`summarise`. Units with
    infinite intervals are counted in ``n_infinite`` and excluded; the units of a sampling unit have equal
    weights. Pixel rows (``level == "pixel"``) average the pixel coverage of the sampling unit's units.
    """
    parts = []
    pu = result.get("pixel_units")
    if pu is not None:
        parts.append(pu.assign(level="pixel", method="conformal", cov=pu.coverage, width=2 * pu.half_width))
    u = result["units"]
    parts.append(u.assign(cov=u.covered.astype("Float64").astype(float), width=2 * u.half_width))
    rows = []
    for t in parts:
        t = t.assign(finite=np.isfinite(t.half_width.to_numpy(float)))
        for (a, lv, m, s), g in t.groupby(["alpha", "level", "method", "sampling_unit"], sort=False):
            f = g[g.finite]
            rows.append({"alpha": a, "level": lv, "method": m, "sampling_unit": s,
                         "coverage": float(f["cov"].mean()) if len(f) else np.nan,
                         "mean_width": float(f.width.mean()) if len(f) else np.nan,
                         "interval_score": float(f.interval_score.mean()) if len(f) else np.nan,
                         "n_units": len(g), "n_infinite": int(len(g) - len(f))})
    return pd.DataFrame(rows)


def coverage_interval(n_covered, n, conf: float = 0.95):
    """Clopper-Pearson interval for a coverage estimated from ``n_covered`` of ``n`` test units.

    Units are treated as independent trials with a common coverage. Units of one sampling unit, and units
    of one fold that share their calibration, are not independent, so this interval is too narrow; use
    the bootstrap over sampling units of :func:`summarise` instead. Kept as a reference.

    Returns
    -------
    tuple of float
        Lower and upper bound (``nan`` when ``n`` is 0).
    """
    k, n = np.asarray(n_covered, float), np.asarray(n, float)
    a = (1 - conf) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        lo = np.where(k > 0, beta.ppf(a, k, n - k + 1), 0.0)
        hi = np.where(k < n, beta.ppf(1 - a, k + 1, n - k), 1.0)
    lo, hi = np.where(n > 0, lo, np.nan), np.where(n > 0, hi, np.nan)
    return (float(lo), float(hi)) if lo.ndim == 0 else (lo, hi)


def nominal_range(n, alpha: float, conf: float = 0.95):
    """Range of observed coverage expected under the nominal level ``1 - alpha`` for ``n`` independent
    test units: the central ``conf`` interval of Binomial(n, 1 - alpha) / n. It ignores dependence between
    units (see :func:`coverage_interval`) and is kept as a reference."""
    n = np.asarray(n, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        lo = binom.ppf((1 - conf) / 2, n, 1 - alpha) / n
        hi = binom.ppf(1 - (1 - conf) / 2, n, 1 - alpha) / n
    return (float(lo), float(hi)) if lo.ndim == 0 else (lo, hi)


def _verdict(lo, hi, target):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return VERDICTS[3]
    if hi < target:
        return VERDICTS[0]
    if lo > target:
        return VERDICTS[1]
    return VERDICTS[2]


def _summary_row(values, clusters, widths, scores, n_units, n_infinite, target, conf, n_boot, min_clusters, rng):
    """Estimand-weighted coverage, width and score, and a bootstrap over clusters (sampling units)."""
    row = {"coverage": np.nan, "coverage_unweighted": np.nan, "mean_width": np.nan, "interval_score": np.nan,
           "n_units": int(n_units), "n_infinite": int(n_infinite), "n_sampling_units": 0,
           "boot_lo": np.nan, "boot_hi": np.nan}
    if len(values):
        w = estimand_weights(clusters)
        row.update(coverage=float(np.sum(w * values)), coverage_unweighted=float(np.mean(values)),
                   mean_width=float(np.sum(w * widths)), interval_score=float(np.sum(w * scores)))
        cm = pd.Series(values).groupby(np.asarray(clusters, dtype=object)).mean().to_numpy()
        row["n_sampling_units"] = len(cm)
        if len(cm) >= min_clusters:
            b = cm[rng.integers(0, len(cm), (n_boot, len(cm)))].mean(axis=1)
            row["boot_lo"], row["boot_hi"] = (float(v) for v in np.quantile(b, [(1 - conf) / 2, (1 + conf) / 2]))
    row["verdict"] = _verdict(row["boot_lo"], row["boot_hi"], target)
    return row


def summarise(result: dict, conf: float = 0.95, n_boot: int = 2000, min_clusters: int = 10,
              random_state: int = 0) -> pd.DataFrame:
    """Coverage, width and interval score pooled over folds, by alpha, level and method.

    Coverage is averaged over test units with finite intervals, every independent sampling unit having
    the same weight and its units sharing that weight equally (the target population of the hierarchical
    guarantee); ``coverage_unweighted`` is the plain share of units covered. For pixels, ``coverage`` gives
    every unit the same weight and ``coverage_pixel_weighted`` every pixel (by area). ``n_infinite`` counts
    units whose interval was infinite; they are excluded from coverage, width and score.

    ``boot_lo`` and ``boot_hi`` are a percentile interval of the coverage from a bootstrap over test
    sampling units (``n_boot`` resamples), reported when there are at least ``min_clusters`` of them.
    ``verdict`` reads: "under-coverage detected" if the interval lies below ``1 - alpha``, "over-coverage
    detected" if above, and otherwise "no departure detected", which is not evidence of correct
    calibration. ``binomial_lo``, ``binomial_hi`` and ``binomial_consistent`` treat units as independent
    trials (:func:`coverage_interval`, :func:`nominal_range`); they are too narrow under dependence and kept
    only as a reference.
    """
    rng = np.random.default_rng(random_state)
    rows = []
    pu = result.get("pixel_units")
    if pu is not None:
        for a, g in pu.groupby("alpha", sort=False):
            f = g[np.isfinite(g.half_width)]
            r = _summary_row(f.coverage.to_numpy(float), f.sampling_unit, 2 * f.half_width.to_numpy(float),
                             f.interval_score.to_numpy(float), len(g), len(g) - len(f), 1 - a, conf, n_boot,
                             min_clusters, rng)
            r["coverage_pixel_weighted"] = (float(np.sum(f.area * f.coverage) / np.sum(f.area)) if len(f)
                                            else np.nan)
            rows.append({"alpha": a, "level": "pixel", "method": "conformal", **r})
    u = result["units"]
    for (a, lv, m), g in u.groupby(["alpha", "level", "method"], sort=False):
        f = g[np.isfinite(g.half_width)]
        cov = f.covered.astype(float).to_numpy()
        r = _summary_row(cov, f.sampling_unit, 2 * f.half_width.to_numpy(float), f.interval_score.to_numpy(float),
                         len(g), len(g) - len(f), 1 - a, conf, n_boot, min_clusters, rng)
        k = int(np.sum(cov))
        r["binomial_lo"], r["binomial_hi"] = coverage_interval(k, len(f), conf) if len(f) else (np.nan, np.nan)
        if len(f):
            lo, hi = nominal_range(len(f), a, conf)
            r["binomial_consistent"] = bool(lo - 1e-12 <= r["coverage_unweighted"] <= hi + 1e-12)
        else:
            r["binomial_consistent"] = np.nan
        rows.append({"alpha": a, "level": lv, "method": m, **r})
    cols = ["alpha", "level", "method", "coverage", "coverage_unweighted", "coverage_pixel_weighted", "mean_width",
            "interval_score", "n_units", "n_infinite", "n_sampling_units", "boot_lo", "boot_hi", "verdict",
            "binomial_lo", "binomial_hi", "binomial_consistent"]
    out = pd.DataFrame(rows)
    for c in cols:
        if c not in out:
            out[c] = np.nan
    return out[cols]
