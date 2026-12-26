# E5 canopy: provenance notes

- 2026-12-26: in `analysis_*/conditional.csv` and `analysis_*/strata.csv`, cells in which no interval was finite
  had been stored with coverage 0.0. They now store NaN, as `scalecov.summarise` does. No other value changed
  (checked column by column against the previous commit); `scripts/e5_canopy.py` (`_wcov`) now returns NaN for an
  empty selection, so a rerun gives the same files. None of these cells is used in the manuscript or the
  Supplementary.
