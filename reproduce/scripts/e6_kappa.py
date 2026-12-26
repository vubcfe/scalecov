# SPDX-License-Identifier: MIT
"""E6 of PREREG_R1: transfer of kappa = q_pixel / q_unit.

``sim``: 36 cells (range {8, 30, 60, 120} m x unit {6x6, 12x12, 24x24} x sigma_unit/sigma_total {0, 0.3, 0.6};
sigma_total = 1, the rest of the variance 60 % spatial and 40 % nugget). In each of 20 repetitions every cell
gives a source map (300 units: kappa) and a target map (100 calibration units: q_unit; 100 test units: pixel
coverage). Matrix of pixel coverage when the kappa of cell s is used in cell t, alpha = 0.1. Descriptive.

``canopy``: three regions (R_A Oise 60, R_B Pas-de-Calais 62, R_C Aisne, Nord and Somme). For each target region:
five forest folds inside the region (seeds 0-2); q_unit by hierarchical conformal prediction on the compartment
mean errors of the calibration forests of the target (forests as sampling units); kappa from the two other
regions; pixel coverage on the test forests (forests equal, compartments equal shares), against the pixel
interval calibrated on the dense pixels of the target's calibration forests. Uncertainty of kappa: bootstrap
over source forests (1000 resamples), read through the coverage curve. H6.

``barc``: kappa from one crop, q_unit from the other crop's calibration records (nested residuals; records as
independent units because 4-5 calibration farms give infinite hierarchical quantiles at alpha 0.1), pixel
coverage on its test records; farm folds, seeds 0-2.

    python e6_kappa.py sim --out results/e6_kappa
    python e6_kappa.py canopy --data data/canopy_fr --out results/e6_kappa
    python e6_kappa.py barc --oof results/e4_barc/oof --out results/e6_kappa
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
from r1common import add_provenance_args, provenance, simulate_map

import scalecov as sc
from scalecov._validate import estimand_weights
from scalecov.conformal import InsufficientCalibrationWarning

ALPHA = 0.1
REGIONS = {"R_A": ("60",), "R_B": ("62",), "R_C": ("02", "59", "80")}


# ------------------------------------------------------------------------------------------------ simulation
def sim_cells():
    out = []
    for r, side, ratio in itertools.product((8.0, 30.0, 60.0, 120.0), (6, 12, 24), (0.0, 0.3, 0.6)):
        rest = 1 - ratio ** 2
        out.append({"name": f"r{int(r)}_s{side}_u{ratio:g}", "range_m": r, "side": side, "ratio": ratio,
                    "sigma_unit": ratio, "sigma_spatial": float(np.sqrt(0.6 * rest)),
                    "nugget": float(np.sqrt(0.4 * rest))})
    return out


def _sim(rng, c, n):
    return simulate_map(rng, n_groups=n, units_per_group=1, shape="equal", side=c["side"], sigma_group=0.0,
                        sigma_unit=c["sigma_unit"], sigma_spatial=c["sigma_spatial"], range_m=c["range_m"],
                        nugget=c["nugget"])


def sim_rep(rep):
    cl = sim_cells()
    rng = np.random.default_rng(np.random.SeedSequence((6, rep)))
    kap, tgt = [], []
    for c in cl:
        s = _sim(rng, c, 300)
        kap.append(sc.kappa(s.error, s.unit, ALPHA)["kappa"])
        cal, test = _sim(rng, c, 100), _sim(rng, c, 100)
        q_u = sc.unit_quantile(cal.error, cal.unit, ALPHA, warn=False)
        tgt.append((q_u, np.abs(test.error.to_numpy()), test.unit.to_numpy()))
    rows = []
    for i, ci in enumerate(cl):
        for j, cj in enumerate(cl):
            q_u, e, u = tgt[j]
            cov = pd.Series(e <= kap[i] * q_u).groupby(u).mean().mean()
            rows.append({"rep": rep, "source": ci["name"], "target": cj["name"], "kappa_source": kap[i],
                         "kappa_target": kap[j], "coverage": float(cov)})
    return rows


def stage_sim(a):
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(a.procs) as pool:
        rows = [r for rr in pool.map(sim_rep, range(a.reps)) for r in rr]
    t = pd.DataFrame(rows)
    t.to_csv(out / "sim_pairs.csv", index=False)
    m = t.groupby(["source", "target"]).coverage.mean().unstack()
    m.to_csv(out / "sim_matrix.csv")
    k = t.groupby("source").kappa_source.agg(["mean", "std"])
    k.to_csv(out / "sim_kappa.csv")
    within = t[t.source == t.target].coverage
    summ = {"experiment": "E6 sim (PREREG_R1)", "reps": a.reps, "alpha": ALPHA,
            "coverage_same_cell_mean": float(within.mean()),
            "coverage_offdiag_min": float(m.values[~np.eye(len(m), dtype=bool)].min()),
            "coverage_offdiag_max": float(m.values[~np.eye(len(m), dtype=bool)].max()),
            "share_offdiag_within_3pts": float((np.abs(m.values[~np.eye(len(m), dtype=bool)] - 0.9) <= 0.03).mean()),
            "kappa_range": [float(k["mean"].min()), float(k["mean"].max())],
            **provenance(a), "seconds": round(time.time() - t0, 1)}
    (out / "sim_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


# ------------------------------------------------------------------------------------------------ canopy
def forest_folds(forests: pd.Series, k: int, seed: int, weights: pd.Series) -> pd.Series:
    """Whole forests to k folds: forests in random order (seed), each to the fold with the fewest pixels so far."""
    sizes = weights.sort_index().sample(frac=1.0, random_state=seed)
    load, fold = np.zeros(k), {}
    for f, n in sizes.items():
        j = int(np.argmin(load))
        fold[f] = j
        load[j] += n
    return forests.map(fold)


def _pixel_cov(test, h):
    """Estimand-weighted pixel coverage of +/- h: forests equal, compartments equal shares."""
    pu = test.assign(c=np.abs(test.error) <= h).groupby("compartment").agg(c=("c", "mean"), f=("forest", "first"))
    return float(np.sum(estimand_weights(pu.f.reset_index(drop=True)) * pu.c.to_numpy()))


def _boot_kappa(src, n_boot, seed):
    rng = np.random.default_rng(seed)
    forests = src.forest.unique()
    groups = {f: g for f, g in src.groupby("forest")}
    ks = []
    for _ in range(n_boot):
        pick = rng.choice(forests, len(forests), replace=True)
        parts = [groups[f].assign(compartment=groups[f].compartment + f"#{i}") for i, f in enumerate(pick)]
        b = pd.concat(parts, ignore_index=True)
        ks.append(sc.kappa(b.error, b.compartment, ALPHA, random_state=int(rng.integers(1 << 30)))["kappa"])
    return np.asarray(ks)


def canopy_target(args):
    target, seed, px, n_boot = args
    warnings.simplefilter("ignore", InsufficientCalibrationWarning)
    deps = REGIONS[target]
    tg, src = px[px.dep.isin(deps)].copy(), px[~px.dep.isin(deps)]
    kap = sc.kappa(src.error, src.compartment, ALPHA)["kappa"]
    kb = _boot_kappa(src, n_boot, seed) if seed == 0 else None
    tg["fold"] = forest_folds(tg.forest, 5, seed, tg.forest.value_counts())
    rows = []
    for k in sorted(tg.fold.unique()):
        cal, test = tg[tg.fold != k], tg[tg.fold == k]
        cm = cal.groupby("compartment").agg(e=("error", "mean"), f=("forest", "first"))
        q_u = sc.conformal_quantile(np.abs(cm.e.to_numpy()), ALPHA, groups=cm.f.to_numpy(), warn=False)
        q_px = sc.conformal_quantile(np.abs(cal.error.to_numpy()), ALPHA,
                                     groups=[cal.compartment.to_numpy(), cal.forest.to_numpy()], warn=False)
        r = {"target": target, "seed": seed, "fold": k, "kappa_source": kap, "q_unit": q_u, "q_px_dense": q_px,
             "n_test_forests": test.forest.nunique(), "n_cal_forests": cal.forest.nunique(),
             "coverage_borrowed": _pixel_cov(test, kap * q_u), "coverage_dense": _pixel_cov(test, q_px),
             "kappa_target_dense": q_px / q_u}
        if kb is not None:
            lo, hi = np.quantile(kb, [0.025, 0.975])
            r.update(kappa_boot_lo=float(lo), kappa_boot_hi=float(hi),
                     coverage_at_kappa_lo=_pixel_cov(test, lo * q_u), coverage_at_kappa_hi=_pixel_cov(test, hi * q_u))
        rows.append(r)
    return rows


def stage_canopy(a):
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    px = pd.read_parquet(pathlib.Path(a.data).expanduser() / "pixels_r1.parquet",
                         columns=["forest", "compartment", "error", "dep"])
    t0 = time.time()
    jobs = [(t, s, px, a.n_boot) for t in REGIONS for s in (0, 1, 2)]
    with Pool(a.procs) as pool:
        rows = [r for rr in pool.map(canopy_target, jobs) for r in rr]
    t = pd.DataFrame(rows)
    t.to_csv(out / "canopy_folds.csv", index=False)
    # pool the test forests of the five folds: weight every fold by its number of test forests
    cols = ["coverage_borrowed", "coverage_dense", "kappa_source", "kappa_target_dense",
            "coverage_at_kappa_lo", "coverage_at_kappa_hi", "kappa_boot_lo", "kappa_boot_hi"]
    rows = []
    for (tgt, seed), d in t.groupby(["target", "seed"]):
        r = {"target": tgt, "seed": seed}
        for c in cols:
            if c in d and d[c].notna().all():
                r[c] = float(np.average(d[c], weights=d.n_test_forests))
        rows.append(r)
    agg = pd.DataFrame(rows)
    agg.to_csv(out / "canopy_summary.csv", index=False)
    by_t = agg.groupby("target").coverage_borrowed.mean()
    h6 = {"coverage_borrowed_mean_over_seeds": by_t.to_dict(),
          "H6_transferable": bool(((by_t >= 0.87) & (by_t <= 0.93)).all()),
          "forests_by_region": px.groupby(px.dep.map({d: r for r, ds in REGIONS.items() for d in ds}))
          .forest.nunique().to_dict(), "n_boot": a.n_boot, **provenance(a), "seconds": round(time.time() - t0, 1)}
    (out / "canopy_h6.json").write_text(json.dumps(h6, indent=1, default=float))
    print(agg.round(3).to_string(index=False))
    print(json.dumps(h6, indent=1, default=float))


# ------------------------------------------------------------------------------------------------ BARC
def stage_barc(a):
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in (0, 1, 2):
        d = pd.read_parquet(pathlib.Path(a.oof) / f"farm_s{seed}.parquet")
        for target, source in (("SOYBEAN", "CORN"), ("CORN", "SOYBEAN")):
            src, tg = d[d.crop == source], d[d.crop == target]
            kap = sc.kappa(src.error, src.record, ALPHA)["kappa"]
            for k in sorted(tg.fold.unique()):
                cal, test = tg[tg.fold != k], tg[tg.fold == k]
                ce = cal[f"error_cal_{k}"]
                q_u = sc.unit_quantile(ce, cal.record, ALPHA, warn=False)
                q_px = sc.PixelConformal().fit(ce.to_numpy(), cal.record.to_numpy()).quantile(ALPHA, warn=False)
                cu = test.assign(b=np.abs(test.error) <= kap * q_u, dn=np.abs(test.error) <= q_px).groupby("record")
                rows.append({"seed": seed, "target": target, "source": source, "fold": k, "kappa_source": kap,
                             "kappa_target_dense": q_px / q_u, "n_test_records": test.record.nunique(),
                             "coverage_borrowed": float(cu.b.mean().mean()),
                             "coverage_dense": float(cu.dn.mean().mean())})
    t = pd.DataFrame(rows)
    t.to_csv(out / "barc_folds.csv", index=False)
    s = pd.DataFrame([{"target": tgt, "seed": seed,
                       **{c: float(np.average(g[c], weights=g.n_test_records)) for c in
                          ("coverage_borrowed", "coverage_dense", "kappa_source", "kappa_target_dense")}}
                      for (tgt, seed), g in t.groupby(["target", "seed"])])
    s.to_csv(out / "barc_summary.csv", index=False)
    (out / "barc_meta.json").write_text(json.dumps(provenance(a), indent=1))
    print(s.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("sim", "canopy", "barc"))
    ap.add_argument("--out", default="results/e6_kappa")
    ap.add_argument("--data", default="data/canopy_fr")
    ap.add_argument("--oof", default="results/e4_barc/oof")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=1000)
    add_provenance_args(ap)
    a = ap.parse_args()
    {"sim": stage_sim, "canopy": stage_canopy, "barc": stage_barc}[a.stage](a)


if __name__ == "__main__":
    main()
