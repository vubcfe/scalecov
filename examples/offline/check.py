# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Cao Vu Bui and the scalecov contributors
"""Compare the output of run.py with the stored reference tables (relative tolerance 1e-9).

    python examples/offline/check.py offline_out
Exit status 0 if every table matches, 1 otherwise.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
# exact float64 parsing: an option in pandas 2, the default (and the option deprecated) in pandas 3
EXACT = {"float_precision": "round_trip"} if int(pd.__version__.split(".")[0]) < 3 else {}
RTOL = 1e-9


def compare(ref: pd.DataFrame, new: pd.DataFrame) -> list[str]:
    problems = []
    if list(ref.columns) != list(new.columns) or len(ref) != len(new):
        return [f"shape or columns differ: {ref.shape} vs {new.shape}"]
    for c in ref.columns:
        a, b = ref[c], new[c]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            ok = np.isclose(a.to_numpy(float), b.to_numpy(float), rtol=RTOL, atol=0.0, equal_nan=True)
        else:
            ok = ((a.isna() & b.isna()) | (a.astype(str) == b.astype(str))).to_numpy()   # missing = missing
        if not ok.all():
            i = int(np.argmin(ok))
            problems.append(f"column {c}: {int((~ok).sum())} rows differ, first at row {i}: {a.iloc[i]} vs {b.iloc[i]}")
    return problems


def main():
    new_dir = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "offline_out")
    refs = sorted((HERE / "reference").glob("coverage_*.csv"))
    if not refs:
        sys.exit("no reference tables found")
    failed = False
    for ref_file in refs:
        new_file = new_dir / ref_file.name
        if not new_file.exists():
            print(f"{ref_file.name}: missing in {new_dir}")
            failed = True
            continue
        problems = compare(pd.read_csv(ref_file, **EXACT),
                           pd.read_csv(new_file, **EXACT))
        print(f"{ref_file.name}: {'OK' if not problems else 'DIFFERS'}")
        for p in problems:
            print("  ", p)
        failed |= bool(problems)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
