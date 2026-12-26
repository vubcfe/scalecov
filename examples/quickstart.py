# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Cao Vu Bui and the scalecov contributors
"""Quickstart: intervals for pixels, units and groups on a simulated map with shared errors.

Run: python examples/quickstart.py   (a few seconds)
"""

import scalecov as sc

# 1. A map of 600 units (for example fields) in 200 groups (for example farms). Prediction errors have a
#    group effect, a unit effect, a spatially correlated part inside units and a nugget.
d = sc.simulate.nested_field(n_groups=200, units_per_group=3,
        unit_shape=(12, 12), sigma_group=0.4, sigma_unit=0.6,
        sigma_spatial=0.6, range_m=30.0, nugget=0.4, random_state=0)
d["fold"] = d.group % 5          # whole sampling units in each fold

# 2. Cross-fold calibration: every fold is evaluated with intervals calibrated on the other folds. Groups
#    were sampled independently and share an error, so they are the sampling level: pixel and direct
#    intervals then use hierarchical conformal prediction over groups, and coverage is bootstrapped over
#    groups. The five default constructions are METHODS; EXTRA_METHODS adds nested_re (d2) and
#    direct_studentized (e2).
res = sc.cross_calibrate(d, fold="fold", levels=["unit", "group"],
        sampling_level="group", alphas=(0.2, 0.1, 0.05),
        methods=sc.METHODS + sc.EXTRA_METHODS)    # all seven constructions
cols = ["level", "method", "alpha", "coverage", "mean_width", "interval_score", "n_infinite", "boot_lo", "boot_hi",
        "verdict"]
print(sc.summarise(res)[cols].round(3).to_string(index=False))

# 3. Only aggregates in the target region: borrow kappa or use a few dense units.
cal, test = d[d.fold != 0], d[d.fold == 0]
k = sc.kappa(cal.error, cal.unit, alpha=0.1)
# the unit-mean quantile needs only aggregates; in practice it comes from the target region's own
# aggregates, here from the calibration folds for simplicity
q_unit = sc.unit_quantile(cal.error, cal.unit, alpha=0.1)
print("\nkappa =", round(k["kappa"], 2))
print(sc.coverage_vs_kappa(test.error, q_unit, [0.5 * k["kappa"], k["kappa"], 2 * k["kappa"]]).round(3))
kd = sc.k_dense_coverage(cal.error, cal.unit, test.error, alpha=0.1, ks=(1, 5, 20), n_draws=100)
print(kd[["k", "hcp_coverage_mean", "hcp_frac_infinite", "pooled_coverage_mean", "pooled_lower_bound"]].round(3)
      .to_string(index=False))

# 4. Skill inside units, with a block-bootstrap interval over groups.
r = sc.block_bootstrap_r2_within(d.truth, d.pred, d.unit, d.group, n_boot=500)
print(f"\nwithin-unit R2 of the simulated prediction: {r['estimate']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]")
