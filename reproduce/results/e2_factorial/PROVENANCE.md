# E2 provenance

- Run on ait (ait-fuda), 2026-12-26 07:35-08:41 +0700, `scripts/e2_factorial.py --out results/e2_factorial --procs 8 --reps 200 --package-commit a6131fe --paper-commit 8e82c90`.
- The code executed is scalecov **a6131fe** (imported when the run started; worker processes forked from it).
  The package folder on ait was updated during the run (to the later commits used by E4 and E6), so
  `scalecov_src_sha256` in `run_meta.json` (d95b9985...) is the hash of the files at the end of the run
  (= package HEAD 2052b20 to 80cd3b4, identical `src/`), not of a6131fe (c3e8b371...).
- Check (2026-12-26 08:58): three repetitions (core_g30_unequal_shared_r60_lognormal rep 7, bias rep 3,
  three_level rep 11) recomputed with the HEAD package agree with the stored parts to 3.6e-15, with identical
  verdicts. The changes between a6131fe and HEAD (nested calibration residuals, pair budget 400 -> 3200 with
  block sums, per-unit covariance bins, warnings) do not change E2: every E2 unit has at most 400 pixels.
- Summary: `--summarise` run 2026-12-26 08:55 with the HEAD package (summarise only reads the parts).
- `parts/` (33,000 files, 304 MB) stays on ait: ~/vubc/scalecov_r1/paper/results/e2_factorial/parts.
