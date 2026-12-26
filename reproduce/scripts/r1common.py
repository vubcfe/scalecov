# SPDX-License-Identifier: MIT
"""Shared helpers of the revision experiments (PREREG_R1): provenance and the factorial map simulator.

The simulator extends ``scalecov.simulate.nested_field`` with the factors of E2: unequal unit sizes, a third
level (regions), heavy-tailed effects, anisotropy, non-stationarity and a systematic bias. The prediction
error of pixel i in unit u of group g (of region r) is

    e_i = f_g * (c_r + a_g + b_u + s_i + n_i) + bias,

with c_r ~ N(0, sigma_region^2); a_g, b_u and n_i drawn from the standardised tail distribution times
sigma_group, sigma_unit and nugget; s a Gaussian field inside each unit with exponential covariance
sigma_spatial^2 exp(-h / range) (h scaled per axis when anisotropic); and f_g = 1, or lognormal(0, nonstat)
per group. Spatial fields of different units are independent.
"""
from __future__ import annotations

import hashlib
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

PIXEL = 10.0
_CHOL: dict = {}


def git_state(path):
    """Commit, dirty flag and hash of the uncommitted diff; None where git is not available."""
    if path is None or shutil.which("git") is None or not (pathlib.Path(path) / ".git").exists():
        return None

    def run(*args):
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, check=False).stdout.strip()
    diff = run("diff", "HEAD")
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain")),
            "diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None}


def provenance(args) -> dict:
    """Package and paper commits (from git or from the command line), versions and host."""
    import scalecov
    src = pathlib.Path(scalecov.__file__).parent
    digest = hashlib.sha256()
    for f in sorted(src.glob("*.py")):
        digest.update(f.read_bytes())
    return {"scalecov_version": scalecov.__version__, "scalecov_src_sha256": digest.hexdigest(),
            "package_git": git_state(getattr(args, "package_repo", None)) or {"commit": args.package_commit},
            "paper_git": git_state(getattr(args, "paper_repo", None)) or {"commit": args.paper_commit},
            "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "host": os.uname().nodename}


def add_provenance_args(ap):
    ap.add_argument("--package-repo", default=None, help="git checkout of scalecov, for provenance")
    ap.add_argument("--package-commit", default=None, help="commit of scalecov when git is unavailable")
    ap.add_argument("--paper-repo", default=str(pathlib.Path(__file__).resolve().parents[1]))
    ap.add_argument("--paper-commit", default=None, help="commit of the paper repo when git is unavailable")


def std_draw(rng, tail: str, size):
    """Draws with mean 0 and variance 1: Gaussian, Student t3 or centred lognormal(0, 0.75)."""
    if tail == "gauss":
        return rng.standard_normal(size)
    if tail == "t3":
        return rng.standard_t(3, size) / np.sqrt(3.0)
    if tail == "lognormal":
        s = 0.75
        m, v = np.exp(s ** 2 / 2), (np.exp(s ** 2) - 1) * np.exp(s ** 2)
        return (np.exp(s * rng.standard_normal(size)) - m) / np.sqrt(v)
    raise ValueError(tail)


def grid(ny: int, nx: int):
    yy, xx = np.meshgrid(np.arange(ny) * PIXEL, np.arange(nx) * PIXEL, indexing="ij")
    return xx.ravel(), yy.ravel()


def spatial_cov(x, y, sigma: float, range_m: float, aniso=None):
    """Exponential covariance matrix; ``aniso = (major_range, minor_range, angle_deg)`` overrides range_m."""
    dx, dy = x[:, None] - x[None], y[:, None] - y[None]
    if aniso is None:
        h = np.hypot(dx, dy) / range_m
    else:
        a1, a2, ang = aniso
        t = np.deg2rad(ang)
        u, v = dx * np.cos(t) + dy * np.sin(t), -dx * np.sin(t) + dy * np.cos(t)
        h = np.hypot(u / a1, v / a2)
    return sigma ** 2 * np.exp(-h)


def _chol(ny, nx, sigma, range_m, aniso):
    key = (ny, nx, sigma, range_m, aniso)
    if key not in _CHOL:
        x, y = grid(ny, nx)
        c = spatial_cov(x, y, sigma, range_m, aniso) + 1e-10 * np.eye(len(x))
        _CHOL[key] = np.linalg.cholesky(c)
    return _CHOL[key]


def simulate_map(rng, n_groups=100, units_per_group=3, shape="equal", side=12, side_range=(6, 20),
                 sigma_group=0.4, sigma_unit=0.6, sigma_spatial=0.6, range_m=30.0, nugget=0.3, tail="gauss",
                 groups_per_region=None, sigma_region=0.0, aniso=None, nonstat=0.0, bias=0.0,
                 means_only=False):
    """One simulated map (one row per pixel), or with ``means_only`` the mean error of every unit.

    Returns columns region (if regions are used), group, unit, x, y, error (pixels) or region, group, unit,
    n, error (``means_only``).
    """
    rows = []
    n_regions = 0 if groups_per_region is None else int(np.ceil(n_groups / groups_per_region))
    c = rng.normal(0, sigma_region, max(n_regions, 1)) if n_regions else np.zeros(1)
    a = sigma_group * std_draw(rng, tail, n_groups)
    f = np.exp(nonstat * rng.standard_normal(n_groups)) if nonstat > 0 else np.ones(n_groups)
    uid = 0
    for g in range(n_groups):
        r = g // groups_per_region if n_regions else 0
        for _ in range(units_per_group):
            if shape == "equal":
                ny = nx = side
            else:
                ny, nx = rng.integers(side_range[0], side_range[1] + 1, 2)
            n = ny * nx
            b = sigma_unit * std_draw(rng, tail, 1)[0]
            s = _chol(ny, nx, sigma_spatial, range_m, aniso) @ rng.standard_normal(n) if sigma_spatial > 0 else 0.0
            nug = nugget * std_draw(rng, tail, n)
            e = f[g] * (c[r] + a[g] + b + s + nug) + bias
            if means_only:
                rows.append((r, g, uid, n, float(np.mean(e))))
            else:
                x, y = grid(ny, nx)
                rows.append(pd.DataFrame({"region": r, "group": g, "unit": uid, "x": x, "y": y, "error": e}))
            uid += 1
    if means_only:
        return pd.DataFrame(rows, columns=["region", "group", "unit", "n", "error"])
    d = pd.concat(rows, ignore_index=True)
    return d if n_regions else d.drop(columns="region")


def assign_folds(rng, ids, k=5):
    """Random balanced assignment of the distinct values of ``ids`` to k folds."""
    u = np.unique(ids)
    fold = dict(zip(rng.permutation(u), np.arange(len(u)) % k, strict=True))
    return pd.Series(ids).map(fold).to_numpy()


def cluster_boot_se(values, clusters, n_boot=2000, rng=None):
    """Standard error of the estimand-weighted mean by a bootstrap over clusters."""
    rng = np.random.default_rng(0) if rng is None else rng
    cm = pd.Series(np.asarray(values, float)).groupby(np.asarray(clusters, dtype=object)).mean().to_numpy()
    b = cm[rng.integers(0, len(cm), (n_boot, len(cm)))].mean(axis=1)
    return float(np.std(b, ddof=1))
