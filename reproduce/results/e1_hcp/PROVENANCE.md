# E1 (PREREG_R1): provenance

- Run on ait (ait-fuda), 2026-12-25 +0700, 40 processes, conda py311env (versions in summary.json).
- Code: scalecov commit 34afbc5 (src/scalecov/conformal.py sha256 ab95b1de…, also in summary.json);
  paper repo commit 90c9f7f (scripts/e1_hcp_check.py). ait has no git, so the commits were passed as arguments
  after checking that the scalecov working tree on kylan was clean.
- Identical coverage values to the two earlier runs from the uncommitted tree (same seeds, same conformal.py).
- Check against the released code (2026-12-26): conformal.py changed after this run (commit 812170d added pixel
  weights and the pooled-CDF option; sha256 fa4574c6… at package commit 80cd3b4). Cells 0, 41 and 89 (all 20,000
  repetitions) and H1d were recomputed on ait with the new file (scripts/checks/e1_spot.py): largest coverage
  difference 0.0, H1d worst difference 0.0. The reported E1 values therefore hold for the released code.
