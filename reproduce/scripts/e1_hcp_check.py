# SPDX-License-Identifier: MIT
"""E1 of PREREG_R1: coverage of the corrected Eq. (1) (hierarchical conformal prediction, HCP).

Design (PREREG_R1, section 3, E1): K in {5, 8, 9, 19, 49} calibration units; alpha in {0.2, 0.1, 0.05};
unit sizes equal (100) or uniform on {1, ..., 400}; within-unit dependence rho in {0, 0.5, 1}, with score
|sqrt(rho) a_k + sqrt(1 - rho) eps_i| times a unit scale; distributions: Gaussian, t3 (unit variance),
Gaussian with a lognormal(0, 0.5) scale per unit. 20 000 repetitions per cell; the test point is one random
pixel of unit K + 1. Methods: HCP (scalecov.conformal_quantile with groups), the v0.2.0 rule (test mass =
largest pixel weight), and unweighted split conformal over pixels.

Criteria H1a-H1c are evaluated here; H1d (agreement with a literal transcription of Lee et al. Eq. 6) is
repeated here on 1000 random data sets.

Usage: python e1_hcp_check.py --out results/e1_hcp --procs 40
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import pathlib
import subprocess
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

import scalecov
from scalecov import conformal_quantile, min_calibration_units
from scalecov.conformal import InsufficientCalibrationWarning

KS = (5, 8, 9, 19, 49)
ALPHAS = (0.2, 0.1, 0.05)
SIZES = ("equal", "uniform")
RHOS = (0.0, 0.5, 1.0)
DISTS = ("gauss", "t3", "scaled")
REPS = 20000
BLOCK = 2000
EXPERIMENT = 1


def old_rule_quantile(scores, groups, alpha):
    """scalecov v0.2.0 Eq. (1): weights 1/N_k, test mass = largest pixel weight."""
    r = np.abs(scores)
    w = 1.0 / pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy(float)
    o = np.argsort(r)
    cw = np.cumsum(w[o]) / (w.sum() + w.max())
    i = int(np.searchsorted(cw, 1 - alpha))
    return float("inf") if i >= r.size else float(r[o][i])


def draw(rng, K, size, rho, dist):
    n = np.full(K + 1, 100) if size == "equal" else rng.integers(1, 401, K + 1)
    g = np.repeat(np.arange(K + 1), n)
    if dist == "t3":
        a = rng.standard_t(3, K + 1) / np.sqrt(3.0)
        eps = rng.standard_t(3, g.size) / np.sqrt(3.0)
    else:
        a = rng.standard_normal(K + 1)
        eps = rng.standard_normal(g.size)
    scale = rng.lognormal(0.0, 0.5, K + 1) if dist == "scaled" else np.ones(K + 1)
    e = np.abs((np.sqrt(rho) * a[g] + np.sqrt(1 - rho) * eps) * scale[g])
    return e, g


def run_block(task):
    cell, (K, size, rho, dist), block = task
    rng = np.random.default_rng(np.random.SeedSequence((EXPERIMENT, cell, block)))
    hits = {(m, a): 0 for m in ("hcp", "old", "pixel_split") for a in ALPHAS}
    infs = dict.fromkeys(hits, 0)
    for _ in range(BLOCK):
        e, g = draw(rng, K, size, rho, dist)
        cal = g < K
        test = e[rng.choice(np.flatnonzero(~cal))]
        for a in ALPHAS:
            qs = {"hcp": conformal_quantile(e[cal], a, groups=g[cal], warn=False),
                  "old": old_rule_quantile(e[cal], g[cal], a),
                  "pixel_split": conformal_quantile(e[cal], a, warn=False)}
            for m, q in qs.items():
                hits[(m, a)] += test <= q
                infs[(m, a)] += np.isinf(q)
    return cell, hits, infs


def hcp_reference(scores, groups, alpha):
    scores, groups = np.abs(np.asarray(scores, float)), np.asarray(groups)
    K = len(np.unique(groups))
    atoms = sorted([(s, 1.0 / ((K + 1) * np.sum(groups == gg))) for s, gg in zip(scores, groups, strict=True)]
                   + [(np.inf, 1.0 / (K + 1))], key=lambda t: t[0])
    tot = 0.0
    for v, m in atoms:
        tot += m
        if tot >= 1 - alpha - 1e-12:
            return v
    return np.inf


def check_h1d(n_sets=1000, seed=20261225):
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n_sets):
        K = int(rng.integers(1, 30))
        g = np.repeat(np.arange(K), rng.integers(1, 15, K))
        s = rng.standard_normal(g.size)
        if rng.random() < 0.3:
            s = np.round(s, 1)
        a = float(rng.choice([0.01, 0.05, 0.1, 0.2, 0.3, 0.5]))
        q, ref = conformal_quantile(s, a, groups=g, warn=False), hcp_reference(s, g, a)
        d = 0.0 if q == ref else abs(q - ref)
        worst = max(worst, d)
    return worst


def git_state(path):
    """Commit, dirty flag and hash of the uncommitted diff; None where git is not installed."""
    import shutil
    if shutil.which("git") is None or not (pathlib.Path(path) / ".git").exists():
        return None

    def run(*args):
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True).stdout.strip()
    diff = run("diff", "HEAD")
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain")),
            "diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None}


def main():
    global REPS, BLOCK
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/e1_hcp")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--package-repo", default=None, help="git checkout of scalecov, for provenance")
    ap.add_argument("--package-commit", default=None, help="commit of scalecov when git is unavailable")
    ap.add_argument("--paper-commit", default=None, help="commit of the paper repo when git is unavailable")
    ap.add_argument("--reps", type=int, default=REPS, help="repetitions per cell (smoke tests only)")
    ap.add_argument("--paper-repo", default=str(pathlib.Path(__file__).resolve().parents[1]))
    a = ap.parse_args()
    REPS, BLOCK = a.reps, min(BLOCK, a.reps)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", InsufficientCalibrationWarning)

    cells = list(itertools.product(KS, SIZES, RHOS, DISTS))
    tasks = [(c, spec, b) for c, spec in enumerate(cells) for b in range(REPS // BLOCK)]
    t0 = time.time()
    agg = {c: None for c in range(len(cells))}
    with Pool(a.procs) as pool:
        for c, hits, infs in pool.imap_unordered(run_block, tasks, chunksize=1):
            if agg[c] is None:
                agg[c] = ({k: 0 for k in hits}, {k: 0 for k in infs})
            for k in hits:
                agg[c][0][k] += hits[k]
                agg[c][1][k] += infs[k]
    rows = []
    for c, (K, size, rho, dist) in enumerate(cells):
        hits, infs = agg[c]
        for (m, alpha), h in hits.items():
            cov = h / REPS
            mcse = np.sqrt(alpha * (1 - alpha) / REPS)
            rows.append({"cell": c, "K": K, "size": size, "rho": rho, "dist": dist, "alpha": alpha, "method": m,
                         "coverage": cov, "mcse_nominal": mcse, "frac_inf": infs[(m, alpha)] / REPS,
                         "enough_units": K >= min_calibration_units(alpha)})
    t = pd.DataFrame(rows)
    h = t[t.method == "hcp"].copy()
    h["H1a_ok"] = ~h.enough_units | (h.coverage >= 1 - h.alpha - 3 * h.mcse_nominal)
    upper = 1 - h.alpha + 2 / (h.K + 1) + 3 * h.mcse_nominal
    h["H1b_ok"] = ~h.enough_units | (h.rho >= 1) | (h.coverage <= upper)
    h["H1c_ok"] = h.enough_units | (h.frac_inf == 1.0)
    worst_h1d = check_h1d()
    t = t.merge(h[["cell", "alpha", "method", "H1a_ok", "H1b_ok", "H1c_ok"]], how="left",
                on=["cell", "alpha", "method"])
    t.to_csv(out / "e1_coverage.csv", index=False)
    summary = {
        "experiment": "E1 (PREREG_R1)", "reps_per_cell": REPS, "n_cells": len(cells),
        "H1a_pass": bool(h.H1a_ok.all()), "H1b_pass": bool(h.H1b_ok.all()), "H1c_pass": bool(h.H1c_ok.all()),
        "H1d_pass": bool(worst_h1d <= 1e-12), "H1d_worst_abs_diff": worst_h1d,
        "H1a_failures": h.loc[~h.H1a_ok, ["K", "size", "rho", "dist", "alpha", "coverage"]].to_dict("records"),
        "H1b_failures": h.loc[~h.H1b_ok, ["K", "size", "rho", "dist", "alpha", "coverage"]].to_dict("records"),
        "reviewer_example_old_rule": t.query("method == 'old' and K == 8 and size == 'equal' and rho == 1.0 "
                                             "and dist == 'gauss' and alpha == 0.1").coverage.item(),
        "scalecov_version": scalecov.__version__, "scalecov_file": scalecov.__file__,
        "conformal_py_sha256": hashlib.sha256(pathlib.Path(scalecov.conformal.__file__).read_bytes()).hexdigest(),
        "package_git": (git_state(a.package_repo) if a.package_repo else None) or {"commit": a.package_commit},
        "paper_git": git_state(a.paper_repo) or {"commit": a.paper_commit}, "python": sys.version.split()[0],
        "numpy": np.__version__, "pandas": pd.__version__, "seconds": round(time.time() - t0, 1),
        "host": os.uname().nodename,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith("failures")}, indent=1, default=float))


if __name__ == "__main__":
    main()
