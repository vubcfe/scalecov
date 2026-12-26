"""Spot check of E1 with the current package: recompute three cells (all blocks) and H1d; compare to e1_coverage.csv."""
import sys, itertools
import numpy as np, pandas as pd
sys.path.insert(0, "scripts")
import e1_hcp_check as e
from multiprocessing import Pool
cells = list(itertools.product(e.KS, e.SIZES, e.RHOS, e.DISTS)) if hasattr(e, "SIZES") else None
ref = pd.read_csv("results/e1_hcp/e1_coverage.csv")
pick = [0, 41, 89]
tasks = [(c, cells[c], b) for c in pick for b in range(e.REPS // e.BLOCK)]
with Pool(3) as p:
    out = p.map(e.run_block, tasks)
worst = 0.0
for c in pick:
    hits = {}
    for cell, h, _ in out:
        if cell == c:
            for k, v in h.items():
                hits[k] = hits.get(k, 0) + v
    for (m, a), v in hits.items():
        r = ref[(ref.cell == c) & (ref.method == m) & (np.isclose(ref.alpha, a))].coverage.iloc[0]
        worst = max(worst, abs(v / e.REPS - r))
print("cells", pick, "max |coverage diff|", worst, "H1d worst", e.check_h1d())
