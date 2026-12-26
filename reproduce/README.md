# Reproducing the analyses of the paper

This folder holds the scripts behind every number of the ScaleCov paper (SoftwareX, revision 1) and its Supplementary
material, and their summary results. The analysis plan, with its criteria, was fixed before the experiments were run;
the Supplementary material reports it, together with every change made after it was fixed.

```
reproduce/
├── requirements-reproduce.txt   versions used (Python 3.11.18, Linux)
├── scripts/                     experiment scripts E1-E8, shared helpers, table, number and figure builders
└── results/                     summary result files (CSV, JSON) of every experiment
```

Each result file records the commits of the package and of the scripts, the versions of Python, NumPy and pandas,
and the host. Large intermediate files are not included: the per-repetition parts of the simulations and the
out-of-fold residual tables of the BARC example (`examples/offline/data` holds those of seed 0).

## Set-up

```bash
python -m venv venv && . venv/bin/activate          # Python 3.11
pip install -r reproduce/requirements-reproduce.txt
pip install -e .
cd reproduce
export PYTHONPATH=scripts
```

## Experiments

| | Question (Supplementary section) | Command | Results |
|---|---|---|---|
| E1 | Hierarchical pixel quantile against the version 0.2 rule (S4) | `python scripts/e1_hcp_check.py --out results/e1_hcp --procs 8` | `results/e1_hcp` |
| E2 | Factorial simulation of every construction (S4) | `python scripts/e2_factorial.py --out results/e2_factorial --procs 8`, then `--summarise` | `results/e2_factorial` |
| E3 (i) | Subsampled pair sums for the variance of unit means (S5) | `python scripts/e3_covariance.py subsample --out results/e3_subsample`; post hoc budgets: `... --budgets 1600 3200 --out results/e3_subsample_posthoc` | `results/e3_subsample*` |
| E3 (ii) | Demeaning against the semivariogram estimator (S5) | `python scripts/e3_covariance.py estimator --out results/e3_estimator --procs 8`, then `summarise` | `results/e3_estimator` |
| E4 | BARC yield maps: nested cross-validation, farms as sampling units (S6) | `python scripts/e4_barc.py oof --barc DATA --model ../examples/barc`, then `analyse` | `results/e4_barc` |
| E5 | Canopy height map of Hauts-de-France (S7) | `python scripts/e5_canopy.py footprints --data DATA --example ../examples/canopy_fr`, then `analyse` | `results/e5_canopy` |
| E6 | Transfer of kappa (S8) | `python scripts/e6_kappa.py sim`, `canopy --data DATA`, `barc --oof results/e4_barc/oof` | `results/e6_kappa` |
| E7 | The BARC analysis written with MAPIE, pandas and gstat (S9) | `python scripts/e7_compare.py --oof results/e4_barc/oof/farm_s0.parquet --out results/e7_compare --rscript Rscript` | `results/e7_compare` |
| E8 | Run time and memory (S10) | `python scripts/e8_benchmark.py --out results/e8_benchmark` | `results/e8_benchmark` |

`DATA` is the data folder of the BARC or canopy example, filled by the download scripts of `examples/barc` and
`examples/canopy_fr`. E4 and E5 analyse the residuals with the semivariogram estimator by default
(`--estimator demean` gives the sensitivity analysis of S5). Simulations draw their random numbers from
`numpy.random.SeedSequence((experiment, cell, repetition))`; the real-data examples use seeds 0-2.

The builders `make_numbers_r1.py`, `make_supp_tables_r1.py` and `make_figures_r1.py` turn the result files into the
numbers, tables and figures of the paper; they expect the paper's folder layout (`results/` next to `paper/`) and are
included so that every reported value can be traced to its source.
