# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Cao Vu Bui and the scalecov contributors
"""Offline example: coverage tables of the BARC example from residuals shipped with the repository.

``data/barc_farm_s0.csv.gz`` holds the out-of-sample residuals of the BARC yield example (examples/barc,
seed 0, five folds of whole farms) with nested calibration residuals ``error_cal_<k>``: the residuals that
calibrate test fold k come from models that never saw fold k. The BARC archive is in the U.S. public domain.
No network access and no model fitting are needed. The script writes one coverage table per crop, for every
level, construction and alpha, with farms as sampling units; these are the BARC coverage tables of the
paper's Supplementary material. ``check.py`` compares them with ``reference/``.

    python examples/offline/run.py --out offline_out
    python examples/offline/check.py offline_out
"""
from __future__ import annotations

import argparse
import pathlib
import warnings

import pandas as pd

import scalecov as sc

HERE = pathlib.Path(__file__).resolve().parent
# exact float64 parsing: an option in pandas 2, the default (and the option deprecated) in pandas 3
EXACT = {"float_precision": "round_trip"} if int(pd.__version__.split(".")[0]) < 3 else {}
LEVELS = ["record", "section_year", "farm_year"]
ALPHAS = (0.2, 0.1, 0.05, 0.01)
METHODS = list(sc.METHODS) + list(sc.EXTRA_METHODS)
COV = {"max_lag": 200.0, "bin_width": 10.0}


def load(path: pathlib.Path = HERE / "data" / "barc_farm_s0.csv.gz") -> pd.DataFrame:
    d = pd.read_csv(path, **EXACT)
    d["section_year"] = d.section + " " + d.year.astype(str)
    d["farm_year"] = d.farm + " " + d.year.astype(str)
    return d


def tables(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    for crop, dc in d.groupby("crop"):
        with warnings.catch_warnings():
            # four or five calibration farms: intervals at 90 % and above are infinite, as they should be
            warnings.simplefilter("ignore", sc.InsufficientCalibrationWarning)
            res = sc.cross_calibrate(dc, "fold", LEVELS, alphas=ALPHAS, x="x", y="y", methods=METHODS,
                                     covariance_kwargs=COV, sampling_level="farm", random_state=0,
                                     calibration_residual="error_cal_{fold}")
        out[crop.lower()] = sc.summarise(res, n_boot=2000, random_state=0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="offline_out")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for crop, t in tables(load()).items():
        t.to_csv(out / f"coverage_{crop}.csv", index=False)
        show = t[(t.alpha == 0.2)][["level", "method", "coverage", "mean_width", "interval_score", "n_infinite"]]
        print(f"{crop}, 80 %:\n{show.round(3).to_string(index=False)}\n")


if __name__ == "__main__":
    main()
