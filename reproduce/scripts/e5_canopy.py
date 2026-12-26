# SPDX-License-Identifier: MIT
"""E5 of PREREG_R1: the canopy height example (Hauts-de-France), with its robustness checks.

Stage ``footprints`` (needs geopandas; run with the E5 venv) recomputes the reference canopy top height of
every 10 m cell of pixels.parquet from the stored 0.5 m LiDAR windows with three footprints:
  F1  maximum in a disc of 12.5 m radius after 2.5 m max pooling (the submitted reference; checked to equal
      the stored ``ref``)
  F2  maximum of the 20 x 20 CHM pixels of the 10 m cell
  F3  95th percentile of the CHM pixels in the disc of 12.5 m radius
and flags cells whose 25 m footprint touches a Hansen GFC v1.12 loss pixel of 2020-2024 (``stable`` False).
Output: pixels_r1.parquet (adds ref_F1, ref_F2, ref_F3, stable, dep).

Stage ``analyse``: for the variants main (F1, all cells), stable (F1, stable cells), F2 and F3:
cross_calibrate with forests as sampling units, five forest folds, seeds 0-2, every alpha and construction;
for the main variant also v0.2.0 sampling (every compartment independent), flight-year strata, conditional
coverage by tertiles and region, the map's SD used four ways (S1-S4) and k dense compartments. Writes the H5
verdict as operationalised in PREREG_R1 section 9.

    venv/bin/python e5_canopy.py footprints --data data/canopy_fr --example ../pkg/examples/canopy_fr
    python e5_canopy.py analyse --data data/canopy_fr --out results/e5_canopy
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from r1common import add_provenance_args, provenance
from scipy.stats import norm

import scalecov as sc
from scalecov._validate import estimand_weights
from scalecov.conformal import InsufficientCalibrationWarning

ALPHAS = (0.2, 0.1, 0.05, 0.01)          # every alpha of M5 (PREREG_R1)
METHODS = list(sc.METHODS) + list(sc.EXTRA_METHODS)
LEVELS = ["compartment", "forest"]
COV = {"max_lag": 200.0, "bin_width": 10.0}
STRATA = {"2021-2022": ("2021", "2022"), "2023": ("2023",), "2024-2025": ("2024", "2025")}
REGIONS = {"R_A (Oise 60)": ("60",), "R_B (Pas-de-Calais 62)": ("62",), "R_C (Aisne, Nord, Somme)": ("02", "59", "80")}
HANSEN = "Hansen_GFC-2024-v1.12_lossyear_{}.tif"


# ------------------------------------------------------------------------------------------------ footprints
def stage_footprints(a):
    import geopandas as gpd
    import rasterio
    from pyproj import Transformer
    sys.path.insert(0, str(pathlib.Path(a.example).resolve()))
    from prepare import RADIUS, canopy_top_height, chm_box  # the example's own functions

    data = pathlib.Path(a.data).expanduser()
    px = pd.read_parquet(data / "pixels.parquet")
    sel = gpd.read_file(data / "compartments_selected.gpkg").set_index("compartment")
    dep = gpd.read_file(data / "forests.gpkg").drop_duplicates("iidtn_frt").set_index("iidtn_frt").cinse_dep
    r_px = round(RADIUS / 0.5)
    dy, dx = np.mgrid[-r_px:r_px + 1, -r_px:r_px + 1]
    disc = dx ** 2 + dy ** 2 <= r_px ** 2
    dy, dx = dy[disc], dx[disc]
    out = []
    for k, (comp, g) in enumerate(px.groupby("compartment", sort=True)):
        x0, _, _, y1 = chm_box(sel.loc[comp].geometry)
        with rasterio.open(data / "chm" / f"{comp}.tif") as r:
            chm = r.read(1).astype(float)
            nod = r.nodata
        chm[(chm <= -9998) | (chm == nod)] = np.nan
        chm = np.clip(chm, 0, None)
        top = canopy_top_height(chm)
        cx, cy = g.x.to_numpy(), g.y.to_numpy()
        f1 = top[((y1 - cy) / 2.5).astype(int), ((cx - x0) / 2.5).astype(int)]
        ic = np.rint((cx - x0 - 0.25) / 0.5).astype(int)          # CHM pixel whose centre is the cell centre
        ir = np.rint((y1 - 0.25 - cy) / 0.5).astype(int)
        o = np.arange(-10, 10)
        blk = chm[(ir[:, None] + o[None])[:, :, None], (ic[:, None] + o[None])[:, None, :]]
        f2 = np.where(np.isnan(blk).any(axis=(1, 2)), np.nan, np.nanmax(blk, axis=(1, 2)))
        dv = chm[ir[:, None] + dy[None], ic[:, None] + dx[None]]
        f3 = np.where(np.isnan(dv).any(axis=1), np.nan, np.nanpercentile(dv, 95, axis=1))
        out.append(pd.DataFrame({"compartment": comp, "x": cx, "y": cy, "ref_F1": f1, "ref_F2": f2, "ref_F3": f3}))
        if k % 100 == 0:
            print("compartment", k, flush=True)
    fp = pd.concat(out, ignore_index=True)
    d = px.merge(fp, on=["compartment", "x", "y"], how="left", validate="one_to_one")
    f1_ok = float(np.nanmax(np.abs(d.ref_F1 - d.ref)))
    # Hansen GFC v1.12 loss 2020-2024 (lossyear 20-24) within 12.5 m of the cell centre
    lon, lat = Transformer.from_crs(2154, 4326, always_xy=True).transform(d.x.to_numpy(), d.y.to_numpy())
    res = 0.00025
    lat_top, lat_bot = np.ceil((lat.max() + 0.01) / res) * res, np.floor((lat.min() - 0.01) / res) * res
    lon_l, lon_r = np.floor((lon.min() - 0.01) / res) * res, np.ceil((lon.max() + 0.01) / res) * res
    rows = []
    for tile, (t_top, t_bot) in (("60N_000E", (60.0, 50.0)), ("50N_000E", (50.0, 40.0))):
        top_, bot_ = min(lat_top, t_top), max(lat_bot, t_bot)
        if top_ <= bot_:
            continue
        with rasterio.open(pathlib.Path(a.hansen).expanduser() / HANSEN.format(tile)) as r:
            win = rasterio.windows.from_bounds(lon_l, bot_, lon_r, top_, r.transform).round_offsets().round_lengths()
            rows.append(r.read(1, window=win))
    loss = np.concatenate(rows, axis=0)
    loss = (loss >= 20) & (loss <= 24)
    r0 = np.floor((lat_top - lat) / res).astype(int)
    c0 = np.floor((lon - lon_l) / res).astype(int)
    mlat, mlon = 110574.0, 111320.0 * np.cos(np.deg2rad(lat))
    hit = np.zeros(len(d), bool)
    for drr in (-1, 0, 1):
        for dcc in (-1, 0, 1):
            rr, cc = r0 + drr, c0 + dcc
            p_top, p_bot = lat_top - rr * res, lat_top - (rr + 1) * res
            p_l, p_r = lon_l + cc * res, lon_l + (cc + 1) * res
            ddy = np.maximum.reduce([p_bot - lat, np.zeros_like(lat), lat - p_top]) * mlat
            ddx = np.maximum.reduce([p_l - lon, np.zeros_like(lon), lon - p_r]) * mlon
            hit |= loss[rr, cc] & (np.hypot(ddx, ddy) <= RADIUS)
    d["stable"] = ~hit
    d["dep"] = d.forest.map(dep).astype(str)
    d.to_parquet(data / "pixels_r1.parquet", index=False)
    meta = {"stage": "footprints", "max_abs_F1_minus_ref": f1_ok, "n_cells": len(d),
            "n_unstable": int(hit.sum()), "share_unstable": float(hit.mean()),
            "n_missing": {c: int(d[c].isna().sum()) for c in ("ref_F1", "ref_F2", "ref_F3")},
            "dep_counts": d.groupby("dep").forest.nunique().to_dict(), **provenance(a)}
    (data / "pixels_r1_meta.json").write_text(json.dumps(meta, indent=1, default=float))
    print(json.dumps(meta, indent=1, default=float))


# ------------------------------------------------------------------------------------------------ analysis
def forest_folds(px: pd.DataFrame, k: int, seed: int) -> pd.Series:
    """Whole forests to k folds: forests in random order (seed), each to the fold with the fewest pixels so far."""
    sizes = px.forest.value_counts().sort_index().sample(frac=1.0, random_state=seed)
    load, fold = np.zeros(k), {}
    for f, n in sizes.items():
        j = int(np.argmin(load))
        fold[f] = j
        load[j] += n
    return px.forest.map(fold)


def _iscore(err, h, alpha):
    return 2 * h + (2 / alpha) * np.maximum(np.abs(err) - h, 0.0)


def _wcov(t, covered, forest):
    """Estimand-weighted mean (forests equal, their units equal shares); NaN when no interval is finite."""
    if len(t) == 0:
        return np.nan
    ew = estimand_weights(pd.Series(forest).reset_index(drop=True))
    return float(np.sum(ew * np.asarray(covered, float)))


def _corr_sd(x, y, sd, cov, max_pixels=3200, seed=0):
    """sqrt of (1/N^2) sum_ij sd_i sd_j rho(h_ij), rho from the fitted covariance (S4)."""
    x, y, sd = np.asarray(x, float), np.asarray(y, float), np.asarray(sd, float)
    n = len(x)
    c0 = cov.nugget + cov.sill
    diag = float(np.sum(sd ** 2))
    if n > max_pixels:
        k = np.random.default_rng(seed).choice(n, max_pixels, replace=False)
        xs, ys, ss = x[k], y[k], sd[k]
    else:
        xs, ys, ss = x, y, sd
    num = den = 0.0
    for i in range(0, len(xs), 512):
        h = np.hypot(xs[i:i + 512, None] - xs[None], ys[i:i + 512, None] - ys[None])
        ww = ss[i:i + 512, None] * ss[None]
        r = np.arange(i, min(i + 512, len(xs)))
        rho = cov.sill * np.exp(-h / cov.range_) / c0
        ww2 = np.ones_like(ww)
        ww2[r - i, r] = 0.0
        num += float((ww * rho * ww2).sum())
        den += float(ww2.sum())
    off = num / den if den > 0 else 0.0          # mean of sd_i sd_j rho_ij over distinct pairs
    return float(np.sqrt(diag + (n * n - n) * off) / n)


def _pixel_units(t, alpha):
    """Per compartment: pixel coverage and interval score of +/- h (h may be infinite)."""
    fin = np.isfinite(t.h.to_numpy())
    e, h = np.abs(t.error.to_numpy()), t.h.to_numpy()
    t = t.assign(c=np.where(fin, e <= h, np.nan), s=np.where(fin, _iscore(e, h, alpha), np.nan))
    return t.groupby("compartment").agg(c=("c", "mean"), s=("s", "mean"), h=("h", "mean"), forest=("forest", "first"))


def _srow(alpha, level, method, t):
    """Estimand-weighted coverage, full width 2h and interval score over units with finite intervals, as summarise."""
    fin = t[np.isfinite(t.h)]
    if "c" not in fin:
        fin = fin.assign(c=np.abs(fin.e) <= fin.h, s=_iscore(fin.e, fin.h, alpha))
    out = {"alpha": alpha, "level": level, "method": method, "n_units": len(t), "n_infinite": int(len(t) - len(fin))}
    if len(fin) == 0:
        return {**out, "coverage": np.nan, "mean_width": np.nan, "interval_score": np.nan}
    ew = estimand_weights(pd.Series(fin.forest.to_numpy()))
    return {**out, "coverage": float(np.sum(ew * fin.c.astype(float).to_numpy())),
            "mean_width": float(np.sum(ew * 2 * fin.h.to_numpy())), "interval_score": float(np.sum(ew * fin.s.to_numpy()))}


def sd_methods(px, seed):
    """S1-S4: the map's own SD used as users would, and recalibrated. One row per alpha, level, method."""
    rows = []
    px = px.copy()
    px["fold"] = forest_folds(px, 5, seed)
    px["sd_s"] = px.sd.clip(lower=0.5)       # the SD is stored in whole metres; 0 -> half the storage step (S3)
    comp = px.groupby("compartment").agg(forest=("forest", "first"), err=("error", "mean"), n=("error", "size"),
                                         msd2=("sd", lambda s: float(np.mean(s ** 2))), msd=("sd", "mean"),
                                         fold=("fold", "first"))
    fst = px.groupby("forest").agg(err=("error", "mean"), n=("error", "size"),
                                   msd2=("sd", lambda s: float(np.mean(s ** 2))), msd=("sd", "mean"),
                                   fold=("fold", "first"))
    # S4: correlated propagation of the map SD, with the within-compartment correlation fitted per fold
    s4c = pd.Series(np.nan, index=comp.index)
    for k in sorted(px.fold.unique()):
        cal = px[px.fold != k]
        cov = sc.fit_within_unit_covariance(cal.error, cal.compartment, cal.x, cal.y, random_state=seed, **COV)
        for c, g in px[px.fold == k].groupby("compartment"):
            s4c[c] = _corr_sd(g.x, g.y, g.sd, cov, seed=seed)
        comp.loc[comp.fold != k, f"s4_cal_{k}"] = [_corr_sd(g.x, g.y, g.sd, cov, seed=seed)
                                                   for _, g in cal.groupby("compartment", sort=True)]
    comp["s4"] = s4c
    for alpha in ALPHAS:
        z = norm.ppf(1 - alpha / 2)
        # S1/S2 need no calibration: all units
        pxs = px.assign(h=z * px.sd.to_numpy())
        rows.append(_srow(alpha, "pixel", "S1_independent", _pixel_units(pxs, alpha)))
        for lvl, t in (("compartment", comp), ("forest", fst.assign(forest=fst.index))):
            for m, h in (("S1_independent", z * np.sqrt(t.msd2 / t.n)), ("S2_full", z * t.msd)):
                rows.append(_srow(alpha, lvl, m, t.assign(h=h, e=t.err)))
        # S3: |e|/sd recalibrated by HCP over forests (pixel level); S4: |mean e| / s4 by HCP over forests
        s3, s4, s4f = [], [], []
        for k in sorted(px.fold.unique()):
            cal, te = px[px.fold != k], px[px.fold == k]
            q = sc.conformal_quantile(np.abs(cal.error / cal.sd_s), alpha, groups=[cal.compartment, cal.forest],
                                      warn=False)
            s3.append(_pixel_units(te.assign(h=q * te.sd_s.to_numpy()), alpha))
            cc, ct = comp[comp.fold != k], comp[comp.fold == k]
            qc = sc.conformal_quantile(np.abs(cc.err) / cc[f"s4_cal_{k}"], alpha, groups=cc.forest, warn=False)
            s4.append(ct.assign(h=qc * ct.s4, e=ct.err))
            # forest level: s_f^2 = sum_u v_u^2 s_u^2 (compartments of a forest taken as independent)
            vf = {}
            for split, cmp in (("cal", cc.assign(s=cc[f"s4_cal_{k}"])), ("test", ct.assign(s=ct.s4))):
                g = cmp.assign(v2s2=(cmp.n ** 2) * cmp.s ** 2).groupby("forest")
                vf[split] = np.sqrt(g.v2s2.sum()) / g.n.sum()
            fc, ft = fst.loc[vf["cal"].index], fst.loc[vf["test"].index]
            qf = sc.conformal_quantile(np.abs(fc.err) / vf["cal"], alpha, warn=False)
            s4f.append(ft.assign(h=qf * vf["test"], e=ft.err, forest=ft.index))
        rows.append(_srow(alpha, "pixel", "S3_recalibrated", pd.concat(s3)))
        rows.append(_srow(alpha, "compartment", "S4_correlated_recalibrated", pd.concat(s4)))
        rows.append(_srow(alpha, "forest", "S4_correlated_recalibrated", pd.concat(s4f)))
    return pd.DataFrame(rows).assign(seed=seed)


def run_variant(name, px, seed, estimator, bias, extra):
    warnings.simplefilter("ignore", InsufficientCalibrationWarning)
    px = px.copy()
    px["fold"] = forest_folds(px, 5, seed)
    out = {}
    samplings = ["forest", None] if extra else ["forest"]
    for smp in samplings:
        res = sc.cross_calibrate(px, "fold", LEVELS, alphas=ALPHAS, methods=METHODS, sampling_level=smp,
                                 random_state=seed, covariance_kwargs={**COV, "estimator": estimator}, bias=bias)
        tag = {"variant": name, "seed": seed, "sampling": smp or "none"}
        out.setdefault("coverage", []).append(sc.summarise(res, n_boot=2000, random_state=seed).assign(**tag))
        out.setdefault("fits", []).append(res["fits"].assign(**tag))
        if smp == "forest":
            u = res["units"]
            out.setdefault("units", []).append(u.assign(**tag))
            out.setdefault("pixel_units", []).append(res["pixel_units"].assign(**tag))
    if extra:
        out["sd"] = [sd_methods(px, seed)]
        if seed == 0:
            kd = []
            for k in sorted(px.fold.unique()):
                cal, test = px[px.fold != k], px[px.fold == k]
                r = sc.k_dense_coverage(cal.error, cal.compartment, test.error, alpha=0.1, ks=(1, 2, 5, 10, 20),
                                        n_draws=200, random_state=seed)
                kd.append(r.assign(fold=k))
            out["k_dense"] = [pd.concat(kd).groupby("k").mean(numeric_only=True).drop(columns="fold").reset_index()]
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}


def stage_analyse(a):
    data, out = pathlib.Path(a.data).expanduser(), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    px0 = pd.read_parquet(data / "pixels_r1.parquet")
    variants = {"main": px0,
                "stable": px0[px0.stable],
                "F2": px0.assign(ref=px0.ref_F2).dropna(subset=["ref"]),
                "F3": px0.assign(ref=px0.ref_F3).dropna(subset=["ref"])}
    for v in ("F2", "F3"):
        variants[v] = variants[v].assign(error=variants[v].ref - variants[v].pred)
    t0 = time.time()
    jobs = [(n, s) for n in variants for s in (0, 1, 2)]
    res = {}
    with ProcessPoolExecutor(a.procs) as ex:
        futs = {ex.submit(run_variant, n, variants[n], s, a.estimator, a.bias, n == "main"): (n, s) for n, s in jobs}
        for f, (n, s) in futs.items():
            res[(n, s)] = f.result()
            print(n, s, "done", f"{time.time() - t0:.0f} s", flush=True)
    tabs = {}
    for r in res.values():
        for k, v in r.items():
            tabs.setdefault(k, []).append(v)
    tabs = {k: pd.concat(v, ignore_index=True) for k, v in tabs.items()}
    for k in ("coverage", "fits", "sd", "k_dense"):
        tabs[k].to_csv(out / f"{k}.csv", index=False)
    # flight-year strata and conditional coverage (main variant, units with forests as sampling units)
    u, pu = tabs["units"].query("variant == 'main'"), tabs["pixel_units"].query("variant == 'main'")
    fl = px0.groupby("compartment").flight.first().str[:4]
    stratum = fl.map({y: s for s, ys in STRATA.items() for y in ys})
    cs = px0.groupby("compartment").agg(n=("error", "size"), pred_mean=("pred", "mean"), res_sd=("error", "std"),
                                        dep=("dep", "first"), forest=("forest", "first"))
    cs["stratum"] = stratum
    cs["region"] = cs.dep.map({d: r for r, ds in REGIONS.items() for d in ds})
    for c in ("n", "pred_mean", "res_sd"):
        cs[f"{c}_tertile"] = pd.qcut(cs[c], 3, labels=["low", "mid", "high"]).astype(str)
    uc = u[u.level == "compartment"].join(cs[["stratum", "region", "n_tertile", "pred_mean_tertile",
                                              "res_sd_tertile"]], on="unit")
    puc = pu.join(cs[["stratum", "region"]], on="unit")
    strat = []
    for (seed, alpha, s), g in uc.groupby(["seed", "alpha", "stratum"]):
        for m, gm in g.groupby("method"):
            fin = gm[np.isfinite(gm.half_width)]
            strat.append({"seed": seed, "alpha": alpha, "stratum": s, "level": "compartment", "method": m,
                          "coverage": _wcov(fin, fin.covered.astype(float), fin.sampling_unit),
                          "n_units": len(gm), "n_forests": gm.sampling_unit.nunique(),
                          **_strat_boot(fin, seed, 1 - alpha)})
        gp = puc[(puc.seed == seed) & (puc.alpha == alpha) & (puc.stratum == s)]
        gp = gp[np.isfinite(gp.half_width)]
        strat.append({"seed": seed, "alpha": alpha, "stratum": s, "level": "pixel", "method": "pixel",
                      "coverage": _wcov(gp, gp.coverage, gp.sampling_unit), "n_units": len(gp),
                      "n_forests": gp.sampling_unit.nunique(),
                      **_strat_boot(gp.assign(covered=gp.coverage), seed, 1 - alpha)})
    # forest level within strata: forests whose compartments all lie in the stratum
    fs = cs.groupby("forest").stratum.agg(lambda s: s.iloc[0] if s.nunique() == 1 else "mixed")
    uf = u[u.level == "forest"].assign(stratum=lambda t: t.unit.map(fs))
    for (seed, alpha, s, m), g in uf.groupby(["seed", "alpha", "stratum", "method"]):
        fin = g[np.isfinite(g.half_width)]
        strat.append({"seed": seed, "alpha": alpha, "stratum": s, "level": "forest", "method": m,
                      "coverage": float(fin.covered.astype(float).mean()) if len(fin) else np.nan,
                      "n_units": len(g), "n_forests": len(g), **_strat_boot(fin, seed, 1 - alpha)})
    strat = pd.DataFrame(strat)
    strat.to_csv(out / "strata.csv", index=False)
    sd_tab = pd.DataFrame([{"stratum": s, "n_forests": int(px0[px0.compartment.isin(cs.index[cs.stratum == s])]
                                                           .forest.nunique()),
                            "n_compartments": int((cs.stratum == s).sum()),
                            "mean_error": float(px0[px0.compartment.isin(cs.index[cs.stratum == s])].error.mean()),
                            "rmse": float(np.sqrt(np.mean(px0[px0.compartment.isin(cs.index[cs.stratum == s])]
                                                          .error ** 2)))} for s in STRATA])
    sd_tab.to_csv(out / "strata_errors.csv", index=False)
    cond = []
    for by in ("n_tertile", "pred_mean_tertile", "res_sd_tertile", "region"):
        for (seed, alpha, m, lvl), g in uc[uc.method.isin(["direct", "direct_studentized"])].groupby(
                ["seed", "alpha", "method", by]):
            fin = g[np.isfinite(g.half_width)]
            cond.append({"by": by, "group": lvl, "seed": seed, "alpha": alpha, "method": m,
                         "coverage": _wcov(fin, fin.covered.astype(float), fin.sampling_unit),
                         "mean_width": float(fin.half_width.mean()), "n_units": len(g)})
    pd.DataFrame(cond).to_csv(out / "conditional.csv", index=False)
    # H5 (operationalised in PREREG_R1 section 9): alpha 0.1, every seed
    cov = tabs["coverage"]
    checks = []
    for v in ("stable", "F2", "F3"):
        c = cov[(cov.variant == v) & (cov.sampling == "forest") & (cov.alpha == 0.1)]
        checks += _h5_checks(c, v)
    for s in STRATA:
        c = strat[(strat.stratum == s) & (strat.alpha == 0.1)]
        checks += _h5_checks(c, f"stratum {s}")
    counted = [x for x in checks if x["assessed"]]
    h5 = {"checks": checks, "robust": bool(all(x["holds"] for x in counted)),
          "failing": [x for x in counted if not x["holds"]], "not_assessed": [x for x in checks if not x["assessed"]]}
    (out / "h5.json").write_text(json.dumps(h5, indent=1, default=float))
    summary = {"n_pixels": len(px0), "n_compartments": int(px0.compartment.nunique()),
               "n_forests": int(px0.forest.nunique()), "share_unstable": float(1 - px0.stable.mean()),
               "mean_error": float(px0.error.mean()), "rmse": float(np.sqrt(np.mean(px0.error ** 2))),
               "r2_within": sc.r2_within(px0.ref, px0.pred, px0.compartment),
               "r2_compartment_means": sc.r2_unit_means(px0.ref, px0.pred, px0.compartment),
               "kappa": sc.kappa(px0.error, px0.compartment, 0.1)["kappa"],
               "forests_by_region": cs.groupby("region").forest.nunique().to_dict(),
               "estimator": a.estimator, "bias": a.bias, **provenance(a), "seconds": round(time.time() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: h5[k] for k in ("robust", "failing", "not_assessed")}, indent=1, default=float))


def _strat_boot(fin, seed, nominal, n_boot=2000, min_clusters=10):
    """Percentile bootstrap over forests of the estimand-weighted coverage, with summarise()'s verdicts."""
    if len(fin) == 0:
        return {"boot_lo": np.nan, "boot_hi": np.nan, "verdict": "not assessed (no finite intervals)"}
    per = fin.assign(cv=fin.covered.astype(float)).groupby("sampling_unit").cv.mean().to_numpy()
    if len(per) < min_clusters:
        return {"boot_lo": np.nan, "boot_hi": np.nan,
                "verdict": "not assessed (fewer sampling units than min_clusters)"}
    rng = np.random.default_rng(seed)
    b = per[rng.integers(0, len(per), (n_boot, len(per)))].mean(axis=1)
    lo, hi = (float(v) for v in np.quantile(b, [0.025, 0.975]))
    verdict = ("under-coverage detected" if hi < nominal else "over-coverage detected" if lo > nominal
               else "no departure detected")
    return {"boot_lo": lo, "boot_hi": hi, "verdict": verdict}


H5_CHECKS = (("compartment", "independent", "under-coverage detected", "(a) under-covers, compartment"),
             ("forest", "independent", "under-coverage detected", "(a) under-covers, forest"),
             ("compartment", "variogram", "under-coverage detected", "(c) under-covers, compartment"),
             ("forest", "variogram", "under-coverage detected", "(c) under-covers, forest"),
             ("compartment", "direct", "no departure detected", "(e) no departure, compartment"),
             ("forest", "direct", "no departure detected", "(e) no departure, forest"),
             ("forest", "variogram_re", "under-coverage detected", "(d) under-covers, forest"))


def _h5_checks(c, name):
    """One record per check: verdicts of every seed; a check holds if every assessed seed gives the expected
    verdict; checks with no assessed seed (fewer than 10 forests) are reported and do not count."""
    out = []
    for lvl, m, want, label in H5_CHECKS:
        v = c[(c.level == lvl) & (c.method == m)].sort_values("seed").verdict.tolist()
        assessed = [x for x in v if not x.startswith("not assessed")]
        out.append({"variant": name, "check": label, "verdicts": v, "assessed": bool(assessed),
                    "holds": bool(assessed) and all(x == want for x in assessed)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("footprints", "analyse"))
    ap.add_argument("--data", default="data/canopy_fr")
    ap.add_argument("--example", default="../pkg/examples/canopy_fr")
    ap.add_argument("--hansen", default="data/hansen")
    ap.add_argument("--out", default="results/e5_canopy")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--estimator", default="semivariogram", choices=("semivariogram", "demean"))
    ap.add_argument("--bias", default="include", choices=("include", "separate"))
    add_provenance_args(ap)
    a = ap.parse_args()
    {"footprints": stage_footprints, "analyse": stage_analyse}[a.stage](a)


if __name__ == "__main__":
    main()
