"""BARC coverage by scale with ScaleCov: the same intervals as workflow_mapie_gstat.py.

    python workflow_scalecov.py OOF.parquet OUT.csv
"""
import sys

import pandas as pd

import scalecov as sc


def main(oof, out):
    d = pd.read_parquet(oof)
    d["farm_year"] = d.farm + " " + d.year.astype(str)
    tabs = []
    for crop, dc in d.groupby("crop"):
        res = sc.cross_calibrate(dc, "fold", ["record", "farm_year"], alphas=(0.1,),
                                 methods=["independent", "variogram", "direct"], calibration_residual="error_cal_{fold}",
                                 covariance_kwargs={"max_lag": 200.0, "bin_width": 10.0, "estimator": "demean"})
        tabs.append(sc.summarise(res).assign(crop=crop))
    pd.concat(tabs).to_csv(out, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:3])
