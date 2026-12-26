# SPDX-License-Identifier: MIT
"""E7 of PREREG_R1: the BARC workflow with MAPIE + pandas + gstat against ScaleCov (R2.1).

Runs scripts/e7/workflow_mapie_gstat.py and scripts/e7/workflow_scalecov.py three times each on the nested-CV
residuals of E4 (farm folds, seed 0), reports the median wall time, the lines of code a user writes (no blank
lines, comments or docstrings), the numbers of both at the equivalent constructions, and what the hand-made
workflow does not do. No pass/fail criterion.

    python e7_compare.py --oof results/e4_barc/oof/farm_s0.parquet --out results/e7_compare \
        --py-mapie venv/bin/python --rscript Rscript
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time
import tokenize

import pandas as pd
from r1common import add_provenance_args, provenance

HERE = pathlib.Path(__file__).resolve().parent / "e7"
# What the hand-made workflow does not do, checked against workflow_mapie_gstat.py (each item is absent there)
MISSING = [
    ("pixel quantile that accounts for correlated pixels of a unit (hierarchical conformal prediction); MAPIE treats "
     "every pixel as exchangeable"),
    "choice of the independent sampling unit and the matching target of coverage",
    "warning and counting of infinite intervals when calibration units are too few",
    "cluster bootstrap of coverage, verdicts and interval score",
    "input checks: nesting of levels, units or sampling units split across folds, duplicate pixels, missing values",
    "unit-random-effect, nested and studentized constructions (d), (d2), (e2)",
]


def loc(path: pathlib.Path) -> int:
    """Lines with code: no blank lines, comments or docstrings."""
    src = path.read_text()
    doc_lines = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(node) is not None:
            d = node.body[0]
            doc_lines.update(range(d.lineno, d.end_lineno + 1))
    code = set()
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type not in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                            tokenize.ENDMARKER):
            code.update(range(tok.start[0], tok.end[0] + 1))
    return len(code - doc_lines)


def timed(cmd, env):
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True, env=env, capture_output=True)
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--py-mapie", default=sys.executable)
    ap.add_argument("--rscript", default="Rscript")
    ap.add_argument("--repeats", type=int, default=3)
    add_provenance_args(ap)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    runs = {"mapie_gstat": [a.py_mapie, str(HERE / "workflow_mapie_gstat.py"), a.oof, str(out / "mapie_gstat.csv"),
                            a.rscript],
            "scalecov": [sys.executable, str(HERE / "workflow_scalecov.py"), a.oof, str(out / "scalecov.csv")]}
    times = {k: [timed(c, env) for _ in range(a.repeats)] for k, c in runs.items()}
    m = pd.read_csv(out / "mapie_gstat.csv")
    s = pd.read_csv(out / "scalecov.csv")
    s = s[s.alpha == 0.1].copy()
    s["method"] = s.method.fillna("pixel").where(s.level != "pixel", "pixel")
    s["mean_width"] = s.mean_width / 2                      # summarise reports the full width 2h
    m = m.rename(columns={"mean_width": "mean_half_width"})
    s = s.rename(columns={"mean_width": "mean_half_width"})
    j = m.merge(s[["crop", "level", "method", "coverage", "mean_half_width"]], on=["crop", "level", "method"],
                suffixes=("_mapie_gstat", "_scalecov"), how="left")
    j["coverage_diff"] = j.coverage_scalecov - j.coverage_mapie_gstat
    j["half_width_ratio"] = j.mean_half_width_scalecov / j.mean_half_width_mapie_gstat
    j.to_csv(out / "comparison.csv", index=False)
    ver = subprocess.run([a.py_mapie, "-c", "import mapie, sklearn, pandas, numpy; print(mapie.__version__, "
                          "sklearn.__version__, pandas.__version__, numpy.__version__)"],
                         capture_output=True, text=True).stdout.split()
    gstat = subprocess.run([a.rscript, "-e", "cat(as.character(packageVersion('gstat')))"],
                           capture_output=True, text=True).stdout.strip()
    summ = {"experiment": "E7 (PREREG_R1)", "lines_of_code": {"mapie_gstat": loc(HERE / "workflow_mapie_gstat.py"),
                                                             "scalecov": loc(HERE / "workflow_scalecov.py")},
            "seconds_median": {k: statistics.median(v) for k, v in times.items()}, "seconds_all": times,
            "missing_in_hand_workflow": MISSING,
            "versions_hand_workflow": dict(zip(["mapie", "scikit-learn", "pandas", "numpy"], ver)) | {"gstat": gstat},
            **provenance(a)}
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(j.round(3).to_string(index=False))
    print(json.dumps({k: summ[k] for k in ("lines_of_code", "seconds_median")}, indent=1))


if __name__ == "__main__":
    main()
