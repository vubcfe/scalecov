# SPDX-License-Identifier: MIT
"""E8 of PREREG_R1: run time and peak memory of cross_calibrate + summarise (R2.22).

Synthetic residuals (unit and group effects plus white noise; the covariance structure does not change the
cost) on square units. Every configuration runs in a fresh process, three times; the median wall time and the
largest peak resident set size are reported. Configurations:
  pixels    10^4, 10^5, 10^6, 10^7 pixels; units of 20 x 20 pixels, 3 units per group, 2 levels, 5 folds
  budget    pair budget 100, 400, 1600, 3200 at 10^6 pixels with units of 64 x 64 pixels
  levels    2, 3, 4 levels at 10^6 pixels
  folds     3, 5, 10 folds at 10^6 pixels
All seven constructions, alpha 0.2/0.1/0.05, sampling level = top level, 2000 bootstrap resamples. The wall time of
examples/quickstart.py (whole script, fresh process, three runs) is recorded as well.
"Linear in the number of pixels" is written only if the log-log slope of time on pixels is <= 1.2.

    python e8_benchmark.py --out results/e8_benchmark
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import resource
import statistics
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from r1common import add_provenance_args, provenance

CONFIGS = (
    [{"set": "pixels", "n_pixels": n, "side": 20, "levels": 2, "folds": 5, "budget": 3200}
     for n in (10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7)]
    + [{"set": "budget", "n_pixels": 10 ** 6, "side": 64, "levels": 2, "folds": 5, "budget": b}
       for b in (100, 400, 1600, 3200)]
    + [{"set": "levels", "n_pixels": 10 ** 6, "side": 20, "levels": lv, "folds": 5, "budget": 3200} for lv in (2, 3, 4)]
    + [{"set": "folds", "n_pixels": 10 ** 6, "side": 20, "levels": 2, "folds": k, "budget": 3200} for k in (3, 5, 10)]
)
LEVEL_NAMES = ["unit", "group", "region", "zone"]


def make_data(c, seed=0):
    rng = np.random.default_rng(seed)
    per = c["side"] ** 2
    n_units = max(round(c["n_pixels"] / per), 3 * c["folds"] * 3 ** (c["levels"] - 1))
    unit = np.repeat(np.arange(n_units), per)
    gx, gy = np.meshgrid(np.arange(c["side"]) * 10.0, np.arange(c["side"]) * 10.0)
    d = pd.DataFrame({"unit": unit, "x": np.tile(gx.ravel(), n_units), "y": np.tile(gy.ravel(), n_units)})
    e = rng.normal(0, 0.5, n_units)[unit] + rng.normal(0, 1.0, len(d))
    ids = np.arange(n_units)
    for lv in range(1, c["levels"]):
        ids = ids // 3
        d[LEVEL_NAMES[lv]] = ids[unit]
        e += rng.normal(0, 0.3, ids.max() + 1)[d[LEVEL_NAMES[lv]].to_numpy()]
    d["error"] = e
    top = LEVEL_NAMES[c["levels"] - 1]
    d["fold"] = d[top] % c["folds"]
    return d


def child(c):
    import warnings

    import scalecov as sc
    d = make_data(c)
    levels = LEVEL_NAMES[: c["levels"]]
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sc.cross_calibrate(d, "fold", levels, alphas=(0.2, 0.1, 0.05),
                                 methods=list(sc.METHODS) + list(sc.EXTRA_METHODS), sampling_level=levels[-1],
                                 covariance_kwargs={"max_lag": 100.0, "bin_width": 10.0}, pair_budget=c["budget"])
        sc.summarise(res, n_boot=2000)
    dt = time.perf_counter() - t0
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({"seconds": dt, "peak_rss_mb": rss_kb / 1024, "n_pixels_actual": len(d),
                      "n_units": int(d.unit.nunique())}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/e8_benchmark")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-n", type=int, default=10 ** 7, help="skip configurations with more pixels (smoke tests)")
    ap.add_argument("--quickstart", help="examples/quickstart.py of the package (default: next to the installed source)")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    add_provenance_args(ap)
    a = ap.parse_args()
    if a.child:
        child(json.loads(a.child))
        return
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    load_start = os.getloadavg()
    import scalecov
    qs = pathlib.Path(a.quickstart or pathlib.Path(scalecov.__file__).resolve().parents[2] / "examples" / "quickstart.py")
    qs_times = []
    for _ in range(a.repeats):
        t0 = time.perf_counter()
        subprocess.run([sys.executable, str(qs)], check=True, capture_output=True, env=dict(os.environ))
        qs_times.append(time.perf_counter() - t0)
    print(json.dumps({"quickstart_seconds": qs_times}), flush=True)
    rows = []
    for c in [c for c in CONFIGS if c["n_pixels"] <= a.max_n]:
        runs = []
        for _ in range(a.repeats):
            p = subprocess.run([sys.executable, __file__, "--child", json.dumps(c)], check=True, capture_output=True,
                               text=True, env=dict(os.environ))
            runs.append(json.loads(p.stdout.strip().splitlines()[-1]))
        rows.append({**c, "seconds_median": statistics.median(r["seconds"] for r in runs),
                     "seconds_all": [r["seconds"] for r in runs], "peak_rss_mb": max(r["peak_rss_mb"] for r in runs),
                     "n_pixels_actual": runs[0]["n_pixels_actual"], "n_units": runs[0]["n_units"]})
        print(json.dumps(rows[-1]), flush=True)
        pd.DataFrame(rows).to_csv(out / "benchmark.csv", index=False)
    t = pd.DataFrame(rows)
    px = t[t.set == "pixels"]
    if len(px) < 2:
        return
    slope = float(np.polyfit(np.log10(px.n_pixels_actual), np.log10(px.seconds_median), 1)[0])
    slope_mem = float(np.polyfit(np.log10(px.n_pixels_actual), np.log10(px.peak_rss_mb), 1)[0])
    cpu = "unknown"
    try:
        cpu = next(ln.split(":", 1)[1].strip() for ln in pathlib.Path("/proc/cpuinfo").read_text().splitlines()
                   if ln.startswith("model name"))
    except (OSError, StopIteration):
        pass
    summ = {"experiment": "E8 benchmark (PREREG_R1)", "quickstart_seconds_median": statistics.median(qs_times),
            "quickstart_seconds_all": qs_times, "loglog_slope_time": slope, "loglog_slope_memory": slope_mem,
            "linear_claim_allowed": slope <= 1.2, "machine": {"cpu": cpu, "cores": os.cpu_count(),
                                                             "platform": platform.platform(),
                                                             "cpus_used": sorted(os.sched_getaffinity(0)),
                                                             "load_average_at_start": load_start,
                                                             "load_average_at_end": os.getloadavg()},
            "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
            **provenance(a)}
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
