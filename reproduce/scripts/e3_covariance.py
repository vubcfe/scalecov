# SPDX-License-Identifier: MIT
"""E3 (i) and (ii) of PREREG_R1: subsampled V_U against the exact sum, and the demeaning bias (DM) against the
semivariogram estimator (SV).

(i) ``subsample``: irregular units (rasterised random ellipses with holes, 10 m pixels) of about
{100, 400, 1600, 6400} pixels; exponential covariance (nugget 0.09, sill 0.36) with range {10, 30, 100, 300} m;
pair budgets {100, 200, 400, 800}; seeds 0-9 (shape and subsample). Relative error of
``mean_error_variance(max_pixels=budget)`` against the exact double sum over all pixels. H3a.

(ii) ``estimator``: ranges {8, 30, 60, 120} m; units 12 x 12 and 24 x 24; shared effects none, unit only
(sigma_unit = 0.6) or unit and group (sigma_group = 0.4, sigma_unit = 0.6); 100 groups of 3 units, sigma_spatial
0.6, nugget 0.3; 100 repetitions per cell, five folds of groups, sampling level = group. For each estimator:
relative error of V_U implied by every fold's fit against the true V_U of the same geometry; the estimated unit
variance against its target sigma_group^2 + sigma_unit^2; coverage of (c) variogram and (d) variogram_re at the
unit level for alpha in {0.2, 0.1, 0.05}. H3b. Seeds SeedSequence((3, cell, repetition)).

Usage: python e3_covariance.py subsample --out results/e3_subsample --procs 2
       python e3_covariance.py estimator --out results/e3_estimator --procs 8
       python e3_covariance.py summarise --out results/e3_estimator
"""
from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from r1common import add_provenance_args, assign_folds, provenance, simulate_map

import scalecov as sc
from scalecov.conformal import InsufficientCalibrationWarning

ALPHAS = (0.2, 0.1, 0.05)
PIXEL = 10.0


# ----------------------------------------------------------------------------------------------- (i)
def irregular_unit(rng, n_target: int):
    """Pixel centres (m) of a rasterised random ellipse with up to three circular holes, about n_target pixels."""
    ratio, theta = rng.uniform(1, 3), rng.uniform(0, np.pi)
    holes = [(rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(0.05, 0.15)) for _ in range(rng.integers(0, 4))]

    def raster(scale):
        a, b = scale * np.sqrt(ratio), scale / np.sqrt(ratio)
        r = int(np.ceil(a / PIXEL)) + 1
        g = np.arange(-r, r + 1) * PIXEL
        xx, yy = np.meshgrid(g, g)
        u = xx * np.cos(theta) + yy * np.sin(theta)
        v = -xx * np.sin(theta) + yy * np.cos(theta)
        inside = (u / a) ** 2 + (v / b) ** 2 <= 1
        for hx, hy, hr in holes:
            inside &= np.hypot(u - hx * a, v - hy * b) > hr * a
        return xx[inside], yy[inside]

    scale = PIXEL * np.sqrt(n_target / np.pi)
    for _ in range(30):
        x, y = raster(scale)
        if abs(len(x) - n_target) <= 0.03 * n_target:
            break
        scale *= np.sqrt(n_target / max(len(x), 1))
    return x, y


def exact_v(x, y, cov):
    tot = 0.0
    for i in range(0, len(x), 500):
        h = np.hypot(x[i:i + 500, None] - x[None], y[i:i + 500, None] - y[None])
        tot += float(cov(h).sum())
    return tot / len(x) ** 2


BUDGETS = (100, 200, 400, 800)


def subsample_task(t):
    n, rng_m, seed, budgets = t
    rng = np.random.default_rng(seed)
    x, y = irregular_unit(rng, n)
    cov = sc.ExpCovariance(nugget=0.09, sill=0.36, range_=rng_m)
    ex = exact_v(x, y, cov)
    rows = []
    for b in budgets:
        v = sc.mean_error_variance(x, y, cov, max_pixels=b, random_state=seed)
        rows.append({"n_target": n, "n_pixels": len(x), "range": rng_m, "seed": seed, "budget": b,
                     "exact": ex, "subsampled": v, "rel_err": v / ex - 1})
    return rows


def run_subsample(a):
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    budgets = tuple(a.budgets) if a.budgets else BUDGETS
    tasks = [(*t, budgets) for t in itertools.product((100, 400, 1600, 6400), (10.0, 30.0, 100.0, 300.0), range(10))]
    t0 = time.time()
    with Pool(a.procs) as pool:
        rows = [r for rr in pool.map(subsample_task, tasks) for r in rr]
    t = pd.DataFrame(rows)
    t.to_csv(out / "e3_subsample.csv", index=False)
    q = t.assign(abs_err=t.rel_err.abs()).groupby(["budget", "n_target", "range"]).abs_err.quantile(0.95)
    worst = q.groupby("budget").max()
    ok = worst[worst <= 0.02]
    chosen = 400 if 400 in worst.index and worst.loc[400] <= 0.02 else (int(ok.index.min()) if len(ok) else None)
    summ = {"experiment": "E3 (i) (PREREG_R1)" + ("" if budgets == BUDGETS else ", post hoc budgets (PREREG 9)"),
            "budgets": budgets, "p95_abs_rel_err_worst_by_budget": worst.to_dict(),
            "H3a_keep_400": bool(400 in worst.index and worst.loc[400] <= 0.02), "budget_chosen": chosen,
            "p95_table": q.reset_index().to_dict("records"), **provenance(a), "seconds": round(time.time() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps({k: v for k, v in summ.items() if k != "p95_table"}, indent=1, default=float))


# ----------------------------------------------------------------------------------------------- (ii)
def est_cells():
    out = []
    for r, side, shared in itertools.product((8.0, 30.0, 60.0, 120.0), (12, 24), ("none", "unit", "unit_group")):
        out.append({"name": f"r{int(r)}_s{side}_{shared}", "range_m": r, "side": side, "shared": shared})
    return out


def est_task(t):
    ci, c, rep = t
    rng = np.random.default_rng(np.random.SeedSequence((3, ci, rep)))
    sg = 0.4 if c["shared"] == "unit_group" else 0.0
    su = 0.6 if c["shared"] in ("unit", "unit_group") else 0.0
    d = simulate_map(rng, n_groups=100, units_per_group=3, shape="equal", side=c["side"], sigma_group=sg,
                     sigma_unit=su, sigma_spatial=0.6, range_m=c["range_m"], nugget=0.3)
    d["fold"] = assign_folds(rng, d.group.to_numpy())
    x0, y0 = d.loc[d.unit == 0, "x"].to_numpy(), d.loc[d.unit == 0, "y"].to_numpy()
    true = sc.ExpCovariance(nugget=0.3 ** 2, sill=0.6 ** 2, range_=c["range_m"])
    v_true = sc.mean_error_variance(x0, y0, true, max_pixels=10 ** 6)
    warnings.simplefilter("ignore", InsufficientCalibrationWarning)
    rows = []
    for est in ("demean", "semivariogram"):
        res = sc.cross_calibrate(d, "fold", ["unit", "group"], alphas=ALPHAS, methods=["variogram", "variogram_re"],
                                 sampling_level="group", random_state=rep, covariance_kwargs={"estimator": est})
        f = res["fits"]
        v = [sc.mean_error_variance(x0, y0, sc.ExpCovariance(r.nugget, r.sill, r.range), max_pixels=10 ** 6)
             for r in f.itertuples()]
        s = sc.summarise(res, n_boot=200).query("level == 'unit'")
        for r in s.itertuples():
            rows.append({"cell": c["name"], "rep": rep, "estimator": est, "alpha": r.alpha, "method": r.method,
                         "coverage": r.coverage, "width": r.mean_width,
                         "vu_rel_err": float(np.mean(v)) / v_true - 1, "unit_var": float(f.unit_var.mean()),
                         "unit_var_target": sg ** 2 + su ** 2, "range_fit": float(f.range.mean()),
                         "sill_fit": float(f.sill.mean()), "nugget_fit": float(f.nugget.mean())})
    return rows


def run_estimator(a):
    out = pathlib.Path(a.out)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    cl = est_cells()
    tasks = [(ci, c, r) for ci, c in enumerate(cl) for r in range(a.reps)
             if not (out / "parts" / f"{c['name']}_{r:03d}.csv").exists()]
    t0 = time.time()
    with Pool(a.procs) as pool:
        for i, rows in enumerate(pool.imap_unordered(est_task, tasks, chunksize=1)):
            pd.DataFrame(rows).to_csv(out / "parts" / f"{rows[0]['cell']}_{rows[0]['rep']:03d}.csv", index=False)
            if i % 100 == 0:
                print(f"{i + 1}/{len(tasks)}, {time.time() - t0:.0f} s", flush=True)
    (out / "run_meta.json").write_text(json.dumps({"experiment": "E3 (ii) (PREREG_R1)", "reps": a.reps,
                                                   **provenance(a), "seconds": round(time.time() - t0, 1)},
                                                  indent=1))


def summarise_estimator(a):
    out = pathlib.Path(a.out)
    t = pd.concat([pd.read_csv(p) for p in sorted((out / "parts").glob("*.csv"))], ignore_index=True)
    cl = {c["name"]: c for c in est_cells()}
    t["range_m"] = t.cell.map(lambda c: cl[c]["range_m"])
    vu = t[(t.method == "variogram") & (t.alpha == 0.1)].groupby(["cell", "estimator"]).agg(
        range_m=("range_m", "first"), vu_med_abs=("vu_rel_err", lambda v: float(np.median(np.abs(v)))),
        vu_med=("vu_rel_err", "median"), unit_var=("unit_var", "mean"), unit_var_target=("unit_var_target", "first"),
        range_fit=("range_fit", "median")).reset_index()
    vu.to_csv(out / "e3_vu.csv", index=False)
    cov = t.groupby(["cell", "estimator", "alpha", "method"]).agg(
        range_m=("range_m", "first"), coverage=("coverage", "mean"), sd=("coverage", "std"),
        n=("coverage", "count"), width=("width", "mean")).reset_index()
    cov["gap"] = (cov.coverage - (1 - cov.alpha)).abs()
    cov.to_csv(out / "e3_coverage.csv", index=False)
    long = vu[vu.range_m >= 60].pivot(index="cell", columns="estimator", values="vu_med_abs")
    halves = bool((long.semivariogram <= 0.5 * long.demean).all())
    d = cov[cov.method == "variogram_re"].pivot_table(index=["cell", "alpha"], columns="estimator", values="gap")
    worse = d[d.semivariogram - d.demean > 0.02]
    summ = {"experiment": "E3 (ii) (PREREG_R1)", "H3b_halves_vu_error_long_ranges": halves,
            "H3b_no_cell_worse_by_2pts": bool(worse.empty), "H3b_pass": bool(halves and worse.empty),
            "long_range_vu_med_abs": long.reset_index().to_dict("records"),
            "cells_worse": worse.reset_index().to_dict("records"), "n_rows": len(t)}
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("subsample", "estimator", "summarise"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--budgets", type=int, nargs="+", help="E3 (i) pair budgets (default: the registered 100-800)")
    add_provenance_args(ap)
    a = ap.parse_args()
    {"subsample": run_subsample, "estimator": run_estimator, "summarise": summarise_estimator}[a.what](a)


if __name__ == "__main__":
    main()
