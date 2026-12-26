# SPDX-License-Identifier: MIT
"""E2 of PREREG_R1 (factorial simulation), with E3 (iii) systematic bias and E3 (iv) nested random effects.

Core design: 2 x 2 x 2 x 2 x 3 = 48 cells (groups {30, 100}; units equal 12 x 12 or with sides uniform on
{6, ..., 20}; shared effects none or sigma_group = 0.4 and sigma_unit = 0.6; range {8, 60} m; tails Gaussian,
t3 or lognormal), three units per group, sigma_spatial = 0.6, nugget 0.3. One-factor cells around the base
cell (100 groups, equal units, shared effects, range 30 m, Gaussian, two levels): three levels (regions of
4 groups, sigma_region = 0.3, folds by region), anisotropy (ranges 60 and 15 m, major axis at 45 degrees),
non-stationarity (group factor lognormal(0, 0.5)), bias +0.5, one and eight units per group.

Each cell: 200 independent repetitions; five folds of whole top-level units; alpha in {0.2, 0.1, 0.05}.
Runs per repetition:
  A  sampling level = top level (group, or region), all constructions including nested_re and
     direct_studentized (the configuration of H2a, H2c, H2d, H2e and H3d);
  B  sampling level = unit (v0.2.0 behaviour of direct and of the pixel quantile; H2b);
  C  (base and bias cells only) bias = "separate" for variogram_re and nested_re (H3c).
Oracle: 1 - alpha quantile of |mean error| at every level from 5000 independent groups (or regions)
simulated with the same parameters.

Seeds: numpy SeedSequence((2, cell, repetition)); oracle SeedSequence((2, cell, 10**6)).

Usage: python e2_factorial.py --out results/e2_factorial --procs 8 [--reps 200] [--cells 0,1]
       python e2_factorial.py --out results/e2_factorial --summarise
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
import scalecov as sc
from r1common import (
    add_provenance_args,
    assign_folds,
    cluster_boot_se,
    provenance,
    simulate_map,
)
from scalecov._validate import estimand_weights
from scalecov.conformal import InsufficientCalibrationWarning

EXPERIMENT = 2
ALPHAS = (0.2, 0.1, 0.05)
ALL_METHODS = list(sc.METHODS) + list(sc.EXTRA_METHODS)
BASE = {"n_groups": 100, "shape": "equal", "shared": True, "range_m": 30.0, "tail": "gauss"}


def cells():
    out = []
    for g, shape, shared, rng_m, tail in itertools.product((30, 100), ("equal", "unequal"), (False, True),
                                                           (8.0, 60.0), ("gauss", "t3", "lognormal")):
        out.append({"name": f"core_g{g}_{shape}_{'shared' if shared else 'noshared'}_r{int(rng_m)}_{tail}",
                    "core": True, "n_groups": g, "shape": shape, "shared": shared, "range_m": rng_m, "tail": tail})
    for name, extra in (("base", {}), ("three_level", {"three_level": True}),
                        ("anisotropic", {"aniso": (60.0, 15.0, 45.0)}), ("nonstationary", {"nonstat": 0.5}),
                        ("bias", {"bias": 0.5}), ("one_unit_per_group", {"units_per_group": 1}),
                        ("eight_units_per_group", {"units_per_group": 8})):
        out.append({"name": name, "core": False, **BASE, **extra})
    return out


def sim_kwargs(c):
    kw = {"n_groups": c["n_groups"], "units_per_group": c.get("units_per_group", 3), "shape": c["shape"],
          "sigma_group": 0.4 if c["shared"] else 0.0, "sigma_unit": 0.6 if c["shared"] else 0.0,
          "sigma_spatial": 0.6, "range_m": c["range_m"], "nugget": 0.3, "tail": c["tail"],
          "aniso": c.get("aniso"), "nonstat": c.get("nonstat", 0.0), "bias": c.get("bias", 0.0)}
    if c.get("three_level"):
        kw.update(groups_per_region=4, sigma_region=0.3)
    return kw


def levels_of(c):
    return (["unit", "group", "region"], "region") if c.get("three_level") else (["unit", "group"], "group")


def summary_rows(res, run, rng):
    s = sc.summarise(res, n_boot=2000, random_state=int(rng.integers(1 << 31)))
    return s.assign(run=run)


def one_rep(task):
    ci, c, rep = task
    rng = np.random.default_rng(np.random.SeedSequence((EXPERIMENT, ci, rep)))
    d = simulate_map(rng, **sim_kwargs(c))
    levels, top = levels_of(c)
    d["fold"] = assign_folds(rng, d[top].to_numpy())
    warnings.simplefilter("ignore", InsufficientCalibrationWarning)
    t0 = time.time()
    out, fits = [], []
    ra = sc.cross_calibrate(d, "fold", levels, alphas=ALPHAS, methods=ALL_METHODS, sampling_level=top,
                            random_state=rep)
    out.append(summary_rows(ra, "A", rng))
    fits.append(ra["fits"].assign(run="A"))
    # H2d: cluster-bootstrap SE of unit-level direct coverage (alpha = 0.1) and the binomial SE
    u = ra["units"].query("level == 'unit' and method == 'direct' and alpha == 0.1")
    u = u[np.isfinite(u.half_width)]
    cov = u.covered.astype(float).to_numpy()
    se_boot = cluster_boot_se(cov, u.sampling_unit, 2000, rng) if len(u) else np.nan
    w = estimand_weights(u.sampling_unit)
    p = float(np.sum(w * cov)) if len(u) else np.nan
    se_binom = float(np.sqrt(p * (1 - p) / len(u))) if len(u) else np.nan
    rb = sc.cross_calibrate(d, "fold", levels, alphas=ALPHAS, methods=["independent", "full", "direct"],
                            sampling_level=None, random_state=rep)
    out.append(summary_rows(rb, "B", rng))
    if c["name"] in ("base", "bias"):
        rc = sc.cross_calibrate(d, "fold", levels, alphas=ALPHAS, methods=["variogram_re", "nested_re"],
                                sampling_level=top, random_state=rep, bias="separate")
        out.append(summary_rows(rc, "C", rng))
        fits.append(rc["fits"].assign(run="C"))
    t = pd.concat(out, ignore_index=True).assign(cell=c["name"], rep=rep)
    f = pd.concat(fits, ignore_index=True).assign(cell=c["name"], rep=rep)
    extra = {"cell": c["name"], "rep": rep, "se_boot": se_boot, "se_binom": se_binom, "cov_direct_unit_01": p,
             "n_pixels": len(d), "n_units": d.unit.nunique(), "seconds": time.time() - t0}
    return t, f, extra


def oracle(ci, c, n_top=5000):
    """1 - alpha quantiles of |mean error| per level from n_top independent top-level units."""
    rng = np.random.default_rng(np.random.SeedSequence((EXPERIMENT, ci, 10 ** 6)))
    kw = sim_kwargs(c)
    levels, top = levels_of(c)
    kw["n_groups"] = n_top * (4 if top == "region" else 1)
    m = simulate_map(rng, means_only=True, **kw)
    out = {}
    cur = m.set_index("unit")
    tabs = {"unit": cur}
    g = cur.groupby("group").apply(lambda t: pd.Series({"error": np.average(t.error, weights=t.n), "n": t.n.sum(),
                                                         "region": t.region.iloc[0]}), include_groups=False)
    tabs["group"] = g
    if top == "region":
        tabs["region"] = g.groupby("region").apply(lambda t: pd.Series({"error": np.average(t.error, weights=t.n)}),
                                                   include_groups=False)
    for lv in levels:
        e = np.abs(tabs[lv].error.to_numpy(float))
        for a in ALPHAS:
            out[f"{lv}|{a}"] = float(np.quantile(e, 1 - a))
    return c["name"], out


def run(a):
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cl = cells()
    sel = range(len(cl)) if a.cells is None else [int(i) for i in a.cells.split(",")]
    tasks = [(ci, cl[ci], r) for ci in sel for r in range(a.reps)
             if not (out / "parts" / f"{cl[ci]['name']}_{r:03d}.parquet").exists()]
    (out / "parts").mkdir(exist_ok=True)
    t0 = time.time()
    with Pool(a.procs) as pool:
        for i, (t, f, extra) in enumerate(pool.imap_unordered(one_rep, tasks, chunksize=1)):
            stem = f"{extra['cell']}_{extra['rep']:03d}"
            t.to_parquet(out / "parts" / f"{stem}.parquet", index=False)
            f.to_parquet(out / "parts" / f"{stem}_fits.parquet", index=False)
            (out / "parts" / f"{stem}_extra.json").write_text(json.dumps(extra, default=float))
            if i % 50 == 0:
                print(f"{i + 1}/{len(tasks)} done, {time.time() - t0:.0f} s", flush=True)
        orc = dict(pool.starmap(oracle, [(ci, cl[ci]) for ci in sel]))
    old = json.loads((out / "oracle.json").read_text()) if (out / "oracle.json").exists() else {}
    old.update(orc)
    (out / "oracle.json").write_text(json.dumps(old, indent=1))
    meta = {"experiment": "E2 (PREREG_R1)", "reps": a.reps, "cells": [c["name"] for c in cl], **provenance(a),
            "seconds": round(time.time() - t0, 1)}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1, default=float))


def summarise_results(a):
    out = pathlib.Path(a.out)
    parts = sorted((out / "parts").glob("*_[0-9][0-9][0-9].parquet"))
    t = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    ex = pd.DataFrame([json.loads(p.read_text()) for p in sorted((out / "parts").glob("*_extra.json"))])
    orc = json.loads((out / "oracle.json").read_text())
    cl = {c["name"]: c for c in cells()}
    g = t.groupby(["cell", "run", "alpha", "level", "method"])
    s = g.agg(cov_mean=("coverage", "mean"), cov_sd=("coverage", "std"), n_reps=("coverage", "count"),
              reps=("rep", "nunique"), frac_inf_units=("n_infinite", "sum"), units=("n_units", "sum"),
              width=("mean_width", "mean"), iscore=("interval_score", "mean"),
              boot_cover=("verdict", lambda v: float(np.mean(v == "no departure detected")))).reset_index()
    s["mcse"] = s.cov_sd / np.sqrt(s.n_reps)
    s["frac_inf_units"] = s.frac_inf_units / s.units
    s["oracle_q"] = [orc.get(c, {}).get(f"{lv}|{al}", np.nan) for c, lv, al in zip(s.cell, s.level, s.alpha,
                                                                                    strict=True)]
    s["width_over_oracle"] = s.width / (2 * s.oracle_q)
    s["core"] = s.cell.map(lambda c: cl[c]["core"])
    s["shared"] = s.cell.map(lambda c: cl[c]["shared"])
    s["n_groups"] = s.cell.map(lambda c: cl[c]["n_groups"])
    s["target"] = 1 - s.alpha
    s.to_csv(out / "e2_summary.csv", index=False)

    def below(df):
        return df[df.cov_mean < df.target - 2 * df.mcse]

    lv2 = ["unit", "group"]
    a_rows = s[(s.run == "A") & s.level.isin(lv2)]
    px = s[(s.run == "A") & (s.level == "pixel")]
    dr = a_rows[a_rows.method == "direct"]
    h2a_fail = pd.concat([below(px), below(dr)])
    h2b = below(s[(s.run == "B") & (s.level == "unit") & (s.method == "direct")])
    ind = s[(s.run == "A") & s.level.isin(lv2) & (s.method == "independent") & s.shared]
    h2c_fail = ind[ind.cov_mean > ind.target - 0.10]
    ex["cell_core"] = ex.cell.map(lambda c: cl[c]["core"] and cl[c]["n_groups"] == 100)
    sd = ex.groupby("cell").agg(se_boot_med=("se_boot", "median"), se_binom_med=("se_binom", "median"),
                                sd_emp=("cov_direct_unit_01", "std"), core100=("cell_core", "first"))
    sd["ratio_boot"] = sd.se_boot_med / sd.sd_emp
    sd["ratio_binom"] = sd.se_binom_med / sd.sd_emp
    sd.to_csv(out / "e2_se_ratio.csv")
    core100 = sd[sd.core100]
    h2d_share = float(np.mean((core100.ratio_boot >= 0.75) & (core100.ratio_boot <= 1.33)))
    h2e_fail = below(a_rows[a_rows.method == "direct_studentized"])
    # E3 (iii): bias, unit level, variogram_re: A (include) vs C (separate), base and bias cells
    h3c = {}
    for al in ALPHAS:
        gap = {}
        for cell in ("base", "bias"):
            for r in ("A", "C"):
                v = s[(s.cell == cell) & (s.run == r) & (s.alpha == al) & (s.level == "unit") &
                      (s.method == "variogram_re")].cov_mean.item()
                gap[(cell, r)] = abs(v - (1 - al))
        h3c[str(al)] = {"gap_bias_include": gap[("bias", "A")], "gap_bias_separate": gap[("bias", "C")],
                        "gap_base_include": gap[("base", "A")], "gap_base_separate": gap[("base", "C")],
                        "pass": bool(gap[("bias", "A")] - gap[("bias", "C")] >= 0.02 and
                                     abs(gap[("base", "C")] - gap[("base", "A")]) <= 0.01)}
    # E3 (iv): nested_re at the group level in cells with a group effect and >= 30 calibration groups
    ng = s[(s.run == "A") & (s.level == "group") & (s.method == "nested_re") & s.shared & (s.n_groups == 100)]
    h3d_fail = ng[(ng.cov_mean - ng.target).abs() > 0.02]
    fits = pd.concat([pd.read_parquet(p) for p in sorted((out / "parts").glob("*_fits.parquet"))],
                     ignore_index=True)
    fits.groupby(["cell", "run"]).mean(numeric_only=True).to_csv(out / "e2_fits_mean.csv")
    cols = ["cell", "run", "alpha", "level", "method", "cov_mean", "mcse"]
    summ = {
        "H2a_pass": bool(h2a_fail.empty), "H2a_failures": h2a_fail[cols].to_dict("records"),
        "H2b_cells_below": h2b[cols].to_dict("records"),
        "H2c_pass": bool(h2c_fail.empty), "H2c_failures": h2c_fail[cols].to_dict("records"),
        "H2d_share_in_range": h2d_share, "H2d_pass": bool(h2d_share >= 0.8),
        "H2d_ratio_boot_range": [float(core100.ratio_boot.min()), float(core100.ratio_boot.max())],
        "H2d_ratio_binom_range": [float(core100.ratio_binom.min()), float(core100.ratio_binom.max())],
        "H2e_pass": bool(h2e_fail.empty), "H2e_failures": h2e_fail[cols].to_dict("records"),
        "H3c": h3c, "H3c_pass": bool(all(v["pass"] for v in h3c.values())),
        "H3d_pass": bool(h3d_fail.empty), "H3d_failures": h3d_fail[cols].to_dict("records"),
        "n_rep_files": len(parts),
        "median_seconds_per_rep": float(ex.seconds.median()),
    }
    (out / "e2_criteria.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps({k: v for k, v in summ.items() if not k.endswith(("failures", "below"))}, indent=1,
                     default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/e2_factorial")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--cells", default=None, help="comma-separated cell indices (default: all)")
    ap.add_argument("--summarise", action="store_true")
    add_provenance_args(ap)
    a = ap.parse_args()
    if a.summarise:
        summarise_results(a)
    else:
        run(a)


if __name__ == "__main__":
    main()
