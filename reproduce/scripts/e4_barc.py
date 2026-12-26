# SPDX-License-Identifier: MIT
"""E4 of PREREG_R1: the BARC example with nested cross-validation.

Stage ``oof`` fits the models (scalecov/examples/barc/model.py, nested residuals ``error_cal_<k>``) for:
  farm_s{0,1,2}     folds of whole farms, seeds 0-2 (main design)
  section_s{0,1,2}  folds of whole sections, seeds 0-2 (sensitivity only)
  year_s0           one fold per season (leave-one-year-out, farms are known)
  mp1_s0, mp5_s0    farm folds, seed 0, pixels with at least 1 or 5 harvester points (3 in the main design)
The 1-point table is rebuilt with prepare.py --min-points 1 and features.py from the stored cubes.

Stage ``analyse`` runs ScaleCov on every table, for both calibration schemes:
  nested  calibration residuals of fold k from models that never saw fold k (main scheme)
  leak    the ordinary out-of-fold residuals, as in the submitted version
and for the sampling unit of each design (farm for farm folds, section for section folds) and none (every
calibration unit taken as independent, as in v0.2.0). Every alpha and every construction. Outputs
coverage tables, per-farm results, k-dense coverage (nested), skill metrics, and the H4a contrast.

    python e4_barc.py oof --barc data/barc --model ../pkg/examples/barc --work results/e4_barc
    python e4_barc.py analyse --work results/e4_barc
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from r1common import add_provenance_args, provenance

import scalecov as sc
from scalecov.conformal import InsufficientCalibrationWarning

ALPHAS = (0.2, 0.1, 0.05, 0.01)          # every alpha of M5 (PREREG_R1)
METHODS = list(sc.METHODS) + list(sc.EXTRA_METHODS)
COV = {"max_lag": 200.0, "bin_width": 10.0}
CONFIGS = {
    **{f"farm_s{s}": {"fold_level": "farm", "seed": s, "k": 5, "features": "features.parquet"} for s in (0, 1, 2)},
    **{f"section_s{s}": {"fold_level": "section", "seed": s, "k": 5, "features": "features.parquet"} for s in (0, 1, 2)},
    "year_s0": {"fold_level": "year", "seed": 0, "k": 6, "features": "features.parquet"},
    "mp1_s0": {"fold_level": "farm", "seed": 0, "k": 5, "features": "features_min1.parquet"},
    "mp5_s0": {"fold_level": "farm", "seed": 0, "k": 5, "features": "features_min5.parquet"},
}


def _oof(name, cfg, barc, model_dir, work):
    dst = work / "oof" / f"{name}.parquet"
    if dst.exists():
        return name, "exists"
    t0 = time.time()
    tmp = dst.with_suffix(".tmp.parquet")
    subprocess.run([sys.executable, str(model_dir / "model.py"), "--features", str(barc / cfg["features"]),
                    "--out", str(tmp), "--fold-level", cfg["fold_level"], "--seed", str(cfg["seed"]),
                    "--k", str(cfg["k"]), "--nested"], check=True)
    tmp.rename(dst)
    return name, f"{time.time() - t0:.0f} s"


def stage_oof(a):
    barc, work, model_dir = pathlib.Path(a.barc).expanduser(), pathlib.Path(a.work), pathlib.Path(a.model)
    (work / "oof").mkdir(parents=True, exist_ok=True)
    f5 = barc / "features_min5.parquet"
    if not f5.exists():
        d = pd.read_parquet(barc / "features.parquet")
        d[d.n_points >= 5].to_parquet(f5, index=False)
    f1 = barc / "features_min1.parquet"
    if not f1.exists():
        d1 = barc / "min1"
        subprocess.run([sys.executable, str(model_dir / "prepare.py"), "--raw", str(barc / "raw"), "--out", str(d1),
                        "--min-points", "1"], check=True)
        subprocess.run([sys.executable, str(model_dir / "features.py"), "--data", str(d1), "--cubes", str(barc / "s2"),
                        "--out", str(f1)], check=True)
    with ProcessPoolExecutor(a.procs) as ex:
        for name, msg in ex.map(_oof, CONFIGS, CONFIGS.values(), *zip(*[(barc, model_dir, work)] * len(CONFIGS))):
            print(name, msg, flush=True)
    (work / "oof_meta.json").write_text(json.dumps({"configs": CONFIGS, **provenance(a)}, indent=1))


def _levels(cfg):
    if cfg["fold_level"] == "section":
        return ["record", "section_year"], ["section", None]
    if cfg["fold_level"] == "year":
        return ["record", "section_year", "farm_year"], [None]
    return ["record", "section_year", "farm_year"], ["farm", None]


def _summ(res, seed):
    s = sc.summarise(res, n_boot=2000, random_state=seed)
    return s


def _per_farm(res, dc):
    farm = dc.groupby("record").farm.first()
    u = res["units"].query("level == 'record'").copy()
    u["farm"] = u.unit.map(farm)
    pu = res["pixel_units"].copy()
    pu["farm"] = pu.unit.map(farm)
    a = u.groupby(["farm", "alpha", "method"]).agg(coverage=("covered", "mean"), width=("half_width", "mean"),
                                                   n_records=("unit", "nunique"), mean_error=("error", "mean"),
                                                   sd_error=("error", "std")).reset_index()
    b = pu.groupby(["farm", "alpha"]).agg(coverage=("coverage", "mean"), width=("half_width", "mean"),
                                          n_records=("unit", "nunique")).reset_index().assign(method="pixel")
    return pd.concat([a, b], ignore_index=True)


def _kdense(dc, nested):
    rows = []
    for k in sorted(dc.fold.unique()):
        cal, test = dc[dc.fold != k], dc[dc.fold == k]
        ce = cal[f"error_cal_{k}"] if nested else cal.error
        r = sc.k_dense_coverage(ce, cal.record, test.error, alpha=0.1, ks=(1, 2, 5, 10), n_draws=200)
        r["fold"] = k
        rows.append(r)
    return pd.concat(rows).groupby("k").mean(numeric_only=True).drop(columns="fold").reset_index()


def analyse_one(name, work, estimator, bias):
    cfg = CONFIGS[name]
    d = pd.read_parquet(work / "oof" / f"{name}.parquet")
    d["section_year"] = d.section + " " + d.year.astype(str)
    d["farm_year"] = d.farm + " " + d.year.astype(str)
    levels, samplings = _levels(cfg)
    warnings.simplefilter("ignore", InsufficientCalibrationWarning)
    cov_rows, farm_rows, kd_rows, fit_rows, skill = [], [], [], [], {}
    for crop, dc in d.groupby("crop"):
        for scheme in ("nested", "leak"):
            for smp in samplings:
                res = sc.cross_calibrate(dc, "fold", levels, alphas=ALPHAS, x="x", y="y", methods=METHODS,
                                         covariance_kwargs={**COV, "estimator": estimator}, sampling_level=smp,
                                         bias=bias, random_state=cfg["seed"],
                                         calibration_residual="error_cal_{fold}" if scheme == "nested" else None)
                tag = {"config": name, "crop": crop, "scheme": scheme, "sampling": smp or "none"}
                cov_rows.append(_summ(res, cfg["seed"]).assign(**tag))
                fit_rows.append(res["fits"].assign(**tag))
                if cfg["fold_level"] == "farm":
                    farm_rows.append(_per_farm(res, dc).assign(**tag))
            if cfg["fold_level"] == "farm":
                kd_rows.append(_kdense(dc, scheme == "nested").assign(config=name, crop=crop, scheme=scheme))
        bb = sc.block_bootstrap_r2_within(dc.yield_t_ha, dc.pred, dc.record, dc.section, n_boot=2000)
        skill[crop] = {"n_pixels": len(dc), "n_records": int(dc.record.nunique()),
                       "n_section_years": int(dc.section_year.nunique()), "n_farm_years": int(dc.farm_year.nunique()),
                       "n_farms": int(dc.farm.nunique()), "rmse_pixel": float(np.sqrt(np.mean(dc.error ** 2))),
                       "r2_within": bb["estimate"], "r2_within_lo": bb["lo"], "r2_within_hi": bb["hi"],
                       "rho_within": sc.rho_within(dc.yield_t_ha, dc.pred, dc.record),
                       "r2_record_means": sc.r2_unit_means(dc.yield_t_ha, dc.pred, dc.record),
                       "kappa": sc.kappa(dc.error, dc.record, 0.1)["kappa"]}
    cat = lambda r: pd.concat(r, ignore_index=True) if r else pd.DataFrame()
    return name, cat(cov_rows), cat(farm_rows), cat(kd_rows), cat(fit_rows), skill


def stage_analyse(a):
    work = pathlib.Path(a.work)
    out = work / f"analysis_{a.estimator}_{a.bias}"
    out.mkdir(parents=True, exist_ok=True)
    names = [n for n in CONFIGS if (work / "oof" / f"{n}.parquet").exists()]
    t0 = time.time()
    parts = {k: [] for k in ("coverage", "per_farm", "k_dense", "fits")}
    skill = {}
    with ProcessPoolExecutor(a.procs) as ex:
        futs = [ex.submit(analyse_one, n, work, a.estimator, a.bias) for n in names]
        for f in futs:
            name, c, pf, kd, fi, sk = f.result()
            for k, v in zip(parts, (c, pf, kd, fi), strict=True):
                parts[k].append(v)
            skill[name] = sk
            print(name, "analysed", flush=True)
    for k, v in parts.items():
        pd.concat(v, ignore_index=True).to_csv(out / f"{k}.csv", index=False)
    cov = pd.concat(parts["coverage"], ignore_index=True)
    # H4a: nested minus leak, field-season, alpha 0.1, every calibration unit independent (finite intervals),
    # pixel HCP and construction (e); mean over seeds 0-2 per crop
    h = cov[cov.config.str.startswith("farm_s") & (cov.sampling == "none") & (cov.alpha == 0.1)
            & (((cov.level == "pixel")) | ((cov.level == "record") & (cov.method == "direct")))]
    h = h.assign(what=np.where(h.level == "pixel", "pixel", "direct_record"))
    p = h.pivot_table(index=["crop", "what", "config"], columns="scheme", values="coverage").reset_index()
    p["delta"] = p.nested - p.leak
    m = p.groupby(["crop", "what"]).delta.mean()
    h4a = {"delta_by_seed": p.to_dict("records"), "delta_mean": {f"{c}/{w}": float(v) for (c, w), v in m.items()},
           "max_abs_delta_points": float(100 * m.abs().max()),
           "H4a_wording": "unchanged" if 100 * m.abs().max() <= 3 else "report_delta"}
    (out / "h4a.json").write_text(json.dumps(h4a, indent=1, default=float))
    (out / "skill.json").write_text(json.dumps(skill, indent=1, default=float))
    (out / "meta.json").write_text(json.dumps({"experiment": "E4 (PREREG_R1)", "estimator": a.estimator,
                                               "bias": a.bias, "alphas": ALPHAS, "methods": METHODS,
                                               "covariance": COV, **provenance(a),
                                               "seconds": round(time.time() - t0, 1)}, indent=1))
    print(json.dumps(h4a["delta_mean"], indent=1), h4a["H4a_wording"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("oof", "analyse"))
    ap.add_argument("--barc", default="data/barc")
    ap.add_argument("--model", default="../pkg/examples/barc")
    ap.add_argument("--work", default="results/e4_barc")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--estimator", default="semivariogram", choices=("semivariogram", "demean"))
    ap.add_argument("--bias", default="include", choices=("include", "separate"))
    add_provenance_args(ap)
    a = ap.parse_args()
    {"oof": stage_oof, "analyse": stage_analyse}[a.stage](a)


if __name__ == "__main__":
    main()
