# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Cao Vu Bui and the scalecov contributors
"""Input checks and the sampling structure shared by :mod:`scalecov.units` and :mod:`scalecov.diagnostics`."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def check_alpha(alpha) -> float:
    """Return ``alpha`` as a float, or raise if it is not in (0, 1)."""
    a = float(alpha)
    if not 0 < a < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    return a


def is_nested(data: pd.DataFrame, fine: str, coarse: str) -> bool:
    """True if every unit of ``fine`` lies in exactly one unit of ``coarse``."""
    if fine == coarse:
        return True
    return bool((data.groupby(fine, sort=False)[coarse].nunique() <= 1).all())


def sampling_map(data: pd.DataFrame, level: str, sampling_level: str | None) -> pd.Series | None:
    """Independent sampling unit of every unit of ``level``.

    Returns ``None`` when the units of ``level`` are themselves the independent units (no sampling level,
    the sampling level equals ``level`` or is finer than it), else a Series indexed by the units of
    ``level`` with the identifier of the sampling unit that contains each.
    """
    if sampling_level is None or sampling_level == level:
        return None
    if is_nested(data, level, sampling_level):
        m = data.groupby(level, sort=False)[sampling_level].first()
        return None if m.nunique() == len(m) else m
    if is_nested(data, sampling_level, level):
        return None
    raise ValueError(f"units of '{level}' and of the sampling level '{sampling_level}' are not nested")


def estimand_weights(clusters) -> np.ndarray:
    """Weights of rows such that every cluster has the same total weight, shared equally by its rows;
    the weights sum to 1. This is the target population of the hierarchical guarantee: a random row of a
    random independent sampling unit."""
    s = pd.Series(np.asarray(clusters, dtype=object))
    if len(s) == 0:
        return np.zeros(0)
    return 1.0 / s.map(s.value_counts()).to_numpy(float) / s.nunique()


def validate(data: pd.DataFrame, levels: Sequence[str], residual: str | None, *, coords: tuple[str, str] | None = None,
             weight: str | None = None, sampling_level: str | None = None, fold: str | None = None) -> None:
    """Raise ``ValueError`` with a precise message if the pixel table cannot be used.

    Checks: required columns exist; identifiers have no missing values; levels are nested, finest first;
    the sampling level contains whole units of the finest level; residuals, coordinates and weights are
    finite (weights non-negative with a positive total per unit); no two pixels of a unit share
    coordinates; folds have no missing values and there are at least two.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame with one row per pixel")
    if len(data) == 0:
        raise ValueError("data has no rows")
    levels = list(levels)
    if not levels:
        raise ValueError("at least one level is needed")
    cols = list(levels) + [c for c in (residual, weight, sampling_level, fold) if c is not None]
    if coords is not None:
        cols += list(coords)
    missing = [c for c in dict.fromkeys(cols) if c not in data.columns]
    if missing:
        raise ValueError(f"missing column(s): {missing}")
    for c in dict.fromkeys(levels + [c for c in (sampling_level, fold) if c is not None]):
        if data[c].isna().any():
            raise ValueError(f"identifier column '{c}' has {int(data[c].isna().sum())} missing value(s)")
    for fine, coarse in zip(levels[:-1], levels[1:]):
        if not is_nested(data, fine, coarse):
            n_bad = int((data.groupby(fine)[coarse].nunique() > 1).sum())
            raise ValueError(f"levels are not nested: {n_bad} unit(s) of '{fine}' lie in several units of "
                             f"'{coarse}' (levels must be given finest first)")
    if sampling_level is not None and not is_nested(data, levels[0], sampling_level):
        raise ValueError(f"the sampling level '{sampling_level}' must contain whole units of the finest level "
                         f"'{levels[0]}'")
    if residual is not None:
        e = pd.to_numeric(data[residual], errors="coerce").to_numpy(float)
        if np.any(~np.isfinite(e)):
            raise ValueError(f"residual column '{residual}' has {int(np.sum(~np.isfinite(e)))} missing or "
                             f"non-finite value(s); drop those pixels first")
    if coords is not None:
        for c in coords:
            v = pd.to_numeric(data[c], errors="coerce").to_numpy(float)
            if np.any(~np.isfinite(v)):
                raise ValueError(f"coordinate column '{c}' has missing or non-finite values")
        dup = data.duplicated([levels[0], *coords])
        if dup.any():
            raise ValueError(f"{int(dup.sum())} pixel(s) duplicate the coordinates of another pixel of the same "
                             f"unit of '{levels[0]}'")
    if weight is not None:
        w = pd.to_numeric(data[weight], errors="coerce").to_numpy(float)
        if np.any(~np.isfinite(w)) or np.any(w < 0):
            raise ValueError(f"weight column '{weight}' must be finite and non-negative")
        if (pd.Series(w).groupby(data[levels[0]].to_numpy()).sum() <= 0).any():
            raise ValueError(f"every unit of '{levels[0]}' needs a positive total weight")
    if fold is not None and data[fold].nunique() < 2:
        raise ValueError("cross-fold calibration needs at least two folds")
