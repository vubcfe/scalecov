"""BARC coverage by scale without ScaleCov: MAPIE for conformal quantiles, pandas for aggregation, gstat (R) for the
within-unit covariance. Pixel, (a) independent, (c) variogram and (e) direct intervals for field-season and farm-year
means, five farm folds with nested calibration residuals, alpha = 0.1, every unit taken as independent.

    python workflow_mapie_gstat.py OOF.parquet OUT.csv RSCRIPT
"""
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from mapie.regression import SplitConformalRegressor
from scipy.stats import norm
from sklearn.base import BaseEstimator, RegressorMixin

ALPHA, MAX_LAG, BIN, MAX_PER_UNIT = 0.1, 200.0, 10.0, 300
R_FIT = r"""
suppressMessages({library(gstat); library(sp)})
a <- commandArgs(TRUE); d <- read.csv(a[1]); coordinates(d) <- ~x + y
v <- variogram(e ~ 1, d, cutoff = as.numeric(a[3]), width = as.numeric(a[4]))
f <- fit.variogram(v, vgm(var(d$e) * 0.7, "Exp", 20, var(d$e) * 0.3))
write.csv(data.frame(nugget = f$psill[f$model == "Nug"], sill = f$psill[f$model == "Exp"],
                     range = f$range[f$model == "Exp"]), a[2], row.names = FALSE)
"""


class Precomputed(BaseEstimator, RegressorMixin):
    """Lets MAPIE use predictions that were made elsewhere: X holds the prediction."""

    def fit(self, X, y):
        self.fitted_ = True
        return self

    def predict(self, X):
        return np.asarray(X)[:, 0]


def split_conformal(pred_cal, obs_cal, pred_test):
    m = SplitConformalRegressor(Precomputed().fit(None, None), confidence_level=1 - ALPHA, prefit=True)
    m.conformalize(np.c_[pred_cal], obs_cal)
    _, pis = m.predict_interval(np.c_[pred_test])
    return pis[:, 1, 0] - pred_test                        # half-widths


def gstat_fit(cal, rscript):
    """Exponential covariance of residuals demeaned in field-seasons, pairs from one field-season only."""
    rng = np.random.default_rng(0)
    parts = []
    for i, (_, g) in enumerate(cal.groupby("record")):
        g = g.sample(min(len(g), MAX_PER_UNIT), random_state=int(rng.integers(1 << 30)))
        parts.append(pd.DataFrame({"x": g.x - g.x.min() + i * 10 * MAX_LAG, "y": g.y - g.y.min(),
                                   "e": g.e - g.e.mean()}))
    with tempfile.TemporaryDirectory() as tmp:
        pd.concat(parts).to_csv(f"{tmp}/d.csv", index=False)
        pathlib.Path(f"{tmp}/fit.R").write_text(R_FIT)
        subprocess.run([rscript, f"{tmp}/fit.R", f"{tmp}/d.csv", f"{tmp}/f.csv", str(MAX_LAG), str(BIN)], check=True,
                       capture_output=True)
        return pd.read_csv(f"{tmp}/f.csv").iloc[0]


def var_of_mean(g, f):
    """Variance of the mean error over all pixels of a unit under the fitted covariance."""
    x, y = g.x.to_numpy(), g.y.to_numpy()
    h = np.hypot(x[:, None] - x[None], y[:, None] - y[None])
    c = f.sill * np.exp(-h / f.range) + np.where(h == 0, f.nugget, 0.0)
    return c.mean()


def main(oof, out, rscript):
    d = pd.read_parquet(oof)
    d["farm_year"] = d.farm + " " + d.year.astype(str)
    z = norm.ppf(1 - ALPHA / 2)
    rows = []
    for crop, dc in d.groupby("crop"):
        for k in sorted(dc.fold.unique()):
            cal, test = dc[dc.fold != k], dc[dc.fold == k]
            cal, test = cal.assign(e=cal[f"error_cal_{k}"]), test.assign(e=test.error)
            # pixel interval (MAPIE, pixels taken as exchangeable)
            hw_px = split_conformal((cal.yield_t_ha - cal.e).to_numpy(), cal.yield_t_ha.to_numpy(),
                                    test.pred.to_numpy())[0]
            test = test.assign(cov_px=np.abs(test.e) <= hw_px)
            f = gstat_fit(cal, rscript)
            rec = test.groupby("record").agg(e=("e", "mean"), n=("e", "size"), farm_year=("farm_year", "first"),
                                             cov_px=("cov_px", "mean"))
            rec["V"] = test.groupby("record").apply(var_of_mean, f=f, include_groups=False)
            cal_rec = cal.groupby("record").agg(e=("e", "mean"), farm_year=("farm_year", "first"))
            hw_rec = split_conformal(np.zeros(len(cal_rec)), cal_rec.e.to_numpy(), np.zeros(1))[0]
            rec["w"] = rec.n / rec.groupby("farm_year").n.transform("sum")
            fy = rec.assign(we=rec.w * rec.e, w2V=rec.w ** 2 * rec.V).groupby("farm_year").agg(
                e=("we", "sum"), n=("n", "sum"), V=("w2V", "sum"))
            cal_fy = cal.groupby("farm_year").e.mean()
            hw_fy = split_conformal(np.zeros(len(cal_fy)), cal_fy.to_numpy(), np.zeros(1))[0]
            for level, t, hw_e in (("record", rec, hw_rec), ("farm_year", fy, hw_fy)):
                for method, hw in (("independent", hw_px / np.sqrt(t.n)), ("variogram", z * np.sqrt(t.V)),
                                   ("direct", np.full(len(t), hw_e))):
                    rows.append(pd.DataFrame({"crop": crop, "fold": k, "level": level, "method": method,
                                              "unit": t.index, "half_width": hw, "covered": np.abs(t.e) <= hw}))
            rows.append(pd.DataFrame({"crop": crop, "fold": k, "level": "pixel", "method": "pixel",
                                      "unit": rec.index, "half_width": hw_px, "covered": rec.cov_px}))
    r = pd.concat(rows, ignore_index=True)
    r.groupby(["crop", "level", "method"]).agg(coverage=("covered", "mean"), mean_width=("half_width", "mean"),
                                               n_units=("unit", "size")).reset_index().to_csv(out, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:4])
