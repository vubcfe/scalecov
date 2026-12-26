#!/usr/bin/env python3
"""Tables of the revised Supplementary material (paper/generated/table_s_*.tex), from the result files of PREREG_R1.

Numbers are typeset directly from the result files (no hand-typed values). A table whose results are missing is
written as a one-line note, so that the document still compiles.

    python3 -I scripts/make_supp_tables_r1.py
"""
from __future__ import annotations

import json
import math
from decimal import ROUND_HALF_UP, Decimal
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
GEN = ROOT / "paper" / "generated"
LABELS = {"conformal": "pixel interval", "independent": "(a) independent", "full": "(b) full correlation",
          "variogram": "(c) variogram", "variogram_re": "(d) variogram + RE", "nested_re": "(d2) nested RE",
          "direct": "(e) direct", "direct_studentized": "(e2) studentized direct"}
ORDER = ["conformal", "independent", "full", "variogram", "variogram_re", "nested_re", "direct", "direct_studentized"]


def fixed(v, dec):
    """v with dec decimals, rounded half up after removing floating-point noise (12 significant digits), so that exact
    ties such as 15/16 = 93.75 % print the same whatever the summation order of the installed pandas or NumPy."""
    v = float(v)
    if not math.isfinite(v):
        return f"{v:.{dec}f}"
    return str(Decimal(f"{v:.12g}").quantize(Decimal(1).scaleb(-dec), rounding=ROUND_HALF_UP))


def pct(x, dec=1):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else fixed(100 * x, dec)


def write(name, body: str):
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / f"table_s_{name}.tex").write_text(body + "\n", encoding="utf-8")
    print("wrote", f"table_s_{name}.tex")


def missing(name, what):
    write(name, rf"\paragraph{{Table pending}} {what}: results not available.")


def table(label, caption, colspec, header, rows, size=r"\footnotesize", sep=None):
    out = [r"\begin{table}[!htbp]", size] + ([rf"\setlength{{\tabcolsep}}{{{sep}}}"] if sep else []) + [ rf"\caption{{{caption}}}\label{{{label}}}", rf"\begin{{tabular}}{{{colspec}}}",
           r"\toprule", header + r" \\", r"\midrule"]
    rules = ("\\addlinespace", "\\midrule", "\\cmidrule")
    out += [r if r.startswith(rules) else r + r" \\" for r in rows]
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ E1
def t_e1():
    f = RES / "e1_hcp" / "e1_coverage.csv"
    if not f.exists():
        return missing("e1", "E1")
    t = pd.read_csv(f)
    rows = []
    for al in sorted(t.alpha.unique(), reverse=True):
        for K in sorted(t.K.unique()):
            q = t[(t.alpha == al) & (t.K == K)]
            h, o = q[q.method == "hcp"], q[q.method == "old"]
            if (h.frac_inf == 1).all():
                hc = "infinite"
            else:
                hc = f"{pct(h.coverage.min())}--{pct(h.coverage.max())}"
            ub = 1 - al + 2 / (K + 1)
            bound = pct(ub) if K >= (1 - al) / al and ub < 1 else "--"   # vacuous at or above 100 %
            rows.append(f"{pct(1 - al, 0)} & {K} & {hc} & {bound} & {pct(o.coverage.min())}--{pct(o.coverage.max())}")
        rows.append(r"\addlinespace")
    rows = rows[:-1]
    write("e1", table("tab:s-e1",
                      r"E1: coverage (\%) of a random pixel of a new unit, range over the 18 cells of each $K$ and "
                      r"nominal level (unit sizes, within-unit dependence, distributions); 20{,}000 repetitions per cell. "
                      r"Upper bound: $1-\alpha+2/(K+1)$, which applies for $\rho<1$ (--: infinite quantile or bound of 100\,\% or more).",
                      "@{}rrlrl@{}", r"Nominal & $K$ & Hierarchical (Eq.~1) & Upper bound & Version 0.2 rule", rows))


# ------------------------------------------------------------------------------------------------ E3 (i)
def t_e3i():
    a, b = RES / "e3_subsample" / "summary.json", RES / "e3_subsample_posthoc" / "summary.json"
    if not (a.exists() and b.exists()):
        return missing("e3i", "E3(i)")
    p = pd.DataFrame(json.loads(a.read_text())["p95_table"] + json.loads(b.read_text())["p95_table"])
    ranges = sorted(p.range.unique())
    rows = []
    for bud in sorted(p.budget.unique()):
        for n in sorted(p.n_target.unique()):
            q = p[(p.budget == bud) & (p.n_target == n)].set_index("range").abs_err
            mark = r"$^\dagger$" if bud > 800 else ""
            rows.append(f"{bud}{mark} & {n} & " + " & ".join(pct(q.get(r), 2) for r in ranges))
        rows.append(r"\addlinespace")
    rows = rows[:-1]
    write("e3i", table("tab:s-e3i",
                       r"E3(i): 95th percentile over ten seeds of the absolute relative error (\%) of $V_U$ computed on "
                       r"a random subsample of pixels, by budget, unit size and correlation range. Criterion: at most 2\,\% "
                       r"in every row and column. $^\dagger$Budgets added after the registered budgets failed (post hoc).",
                       "@{}rr" + "r" * len(ranges) + "@{}",
                       r"Budget & Pixels & " + " & ".join(f"{int(r)}\\,m" for r in ranges), rows))


def t_e3ii():
    a, b = RES / "e3_estimator" / "e3_vu.csv", RES / "e3_estimator" / "e3_coverage.csv"
    if not (a.exists() and b.exists()):
        return missing("e3ii", "E3(ii)")
    vu, cov = pd.read_csv(a), pd.read_csv(b)
    c = cov[cov.alpha == 0.1].pivot_table(index="cell", columns=["method", "estimator"], values="coverage")
    v = vu.pivot_table(index="cell", columns="estimator", values=["vu_med_abs", "unit_var"])
    effects = {"none": "none", "unit": "unit", "unit_group": "unit + group"}
    rows, last = [], None
    cells = sorted(vu.cell.unique(), key=lambda x: (int(x.split("_")[0][1:]), int(x.split("_")[1][1:]),
                                                     list(effects).index(x.split("_", 2)[2])))
    for cl in cells:
        rng, size, eff = cl.split("_", 2)
        if last is not None and rng != last:
            rows.append(r"\addlinespace")
        last = rng
        side = size[1:]
        rows.append(f"{rng[1:]} & {side}$\\times${side} & {effects[eff]} & "
                    + " & ".join(pct(v.loc[cl, ("vu_med_abs", e)]) for e in ("demean", "semivariogram")) + " & "
                    + " & ".join(f"{fixed(v.loc[cl, ('unit_var', e)], 2)}" for e in ("demean", "semivariogram")) + " & "
                    + " & ".join(pct(c.loc[cl, (m, e)]) for m in ("variogram", "variogram_re")
                                 for e in ("demean", "semivariogram")))
    hdr = (r"& & & \multicolumn{2}{c}{$|$rel.\ error $V_U|$ (\%)} & \multicolumn{2}{c}{$\hat\sigma_u^2$} & "
           r"\multicolumn{2}{c}{(c) cov.\ (\%)} & \multicolumn{2}{c}{(d) cov.\ (\%)} \\"
           r" \cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}"
           "\n" r"Range (m) & Unit & Shared effects & DM & SV & DM & SV & DM & SV & DM & SV")
    write("e3ii", table("tab:s-e3ii",
                        r"E3(ii): demeaning (DM) against the semivariogram estimator (SV), 100 repetitions per cell. "
                        r"Median absolute relative error of $V_U$ against its true value on the same geometry; mean "
                        r"estimated variance of the shared unit error $\hat\sigma_u^2$ (true value 0 without shared "
                        r"effects, 0.36 with a unit effect, 0.52 with unit and group effects); mean unit-level coverage "
                        r"of 90\,\% intervals of (c) and (d), groups as sampling units.",
                        "@{}rll" + "r" * 8 + "@{}", hdr, rows, sep="4pt"))


# ------------------------------------------------------------------------------------------------ E2
def t_e2():
    f = RES / "e2_factorial" / "e2_summary.csv"
    if not f.exists():
        return missing("e2", "E2")
    t = pd.read_csv(f)
    rows = []
    spec = [("A", "pixel", "conformal", "Pixel", "pixel interval")]
    for lv, name in (("unit", "Unit"), ("group", "Group")):
        for m in ORDER[1:]:
            spec.append(("A", lv, m, name, LABELS[m]))
    spec += [("B", "pixel", "conformal", "Pixel", r"pixel interval, units independent$^\ast$"),
             ("B", "unit", "direct", "Unit", r"(e) direct, units independent$^\ast$")]
    last = None
    for run, lv, m, lvname, mname in spec:
        if last is not None and lvname != last:
            rows.append(r"\addlinespace")
        last = lvname
        cells = []
        for al in (0.2, 0.1, 0.05):
            for sh in (True, False):
                q = t[(t.run == run) & (t.level == lv) & (t.method == m) & (t.alpha == al) & (t.shared == sh)]
                cells.append(f"{pct(q.cov_mean.min())}--{pct(q.cov_mean.max())}" if len(q) else "--")
        q = t[(t.run == run) & (t.level == lv) & (t.method == m) & (t.alpha == 0.1)]
        wo = q.width_over_oracle.median()
        rows.append(f"{lvname} & {mname} & " + " & ".join(cells) + f" & {'--' if pd.isna(wo) else f'{fixed(wo, 2)}'}")
    hdr = (r"Level & Construction & \multicolumn{2}{c}{80\,\%} & \multicolumn{2}{c}{90\,\%} & "
           r"\multicolumn{2}{c}{95\,\%} & Width/ \\ & & shared & none & shared & none & shared & none & oracle")
    write("e2", table("tab:s-e2",
                      r"E2: range over cells of the mean coverage (\%, 200 repetitions per cell) by level, construction "
                      r"and nominal level, in cells with shared group and unit effects (shared; 31 cells) and without "
                      r"(none; 24 cells); groups are the sampling units. Width/oracle: median over cells of the mean "
                      r"full width divided by twice the oracle half-width, at 90\,\%. $^\ast$Run B: every unit taken as "
                      r"an independent sampling unit, as in version~0.2.",
                      "@{}llrrrrrrr@{}", hdr, rows, size=r"\scriptsize", sep="3pt"))


def chosen():
    """Default settings chosen by H3b and H3c (results/defaults_r1.json), used for every real-data table."""
    f = RES / "defaults_r1.json"
    d = json.loads(f.read_text()) if f.exists() else {"estimator": "demean", "bias": "include"}
    return d["estimator"], d["bias"]


def cell(v, dec=1):
    return "inf" if v is None or (isinstance(v, float) and math.isnan(v)) else pct(v, dec)


# ------------------------------------------------------------------------------------------------ E4 BARC
def t_barc():
    est, bias = chosen()
    f = RES / "e4_barc" / f"analysis_{est}_{bias}" / "coverage.csv"
    if not f.exists():
        for n in ("barc_corn", "barc_soy"):
            missing(n, "E4")
        return
    c = pd.read_csv(f)
    base = c[c.config.str.startswith("farm_s") & (c.scheme == "nested") & (c.sampling == "farm")]
    for crop, tag, name in (("CORN", "barc_corn", "corn"), ("SOYBEAN", "barc_soy", "soybean")):
        b = base[base.crop == crop]
        s0 = b[b.config == "farm_s0"]
        rows, last = [], None
        spec = [("pixel", "conformal")] + [(lv, m) for lv in ("record", "section_year", "farm_year") for m in ORDER[1:]]
        lvname = {"pixel": "Pixel", "record": "Field-season", "section_year": "Section-year", "farm_year": "Farm-year"}
        for lv, m in spec:
            if last is not None and lv != last:
                rows.append(r"\addlinespace")
            last = lv
            q = s0[(s0.level == lv) & (s0.method == m)].set_index("alpha")
            covs = [cell(q.coverage.get(al)) for al in (0.2, 0.1, 0.05, 0.01)]
            w = q.mean_width.get(0.2)
            sc_ = q.interval_score.get(0.2)
            r = b[(b.level == lv) & (b.method == m) & (b.alpha == 0.2)].coverage
            rng = "--" if r.isna().any() else f"{pct(r.min())}--{pct(r.max())}"
            rows.append(f"{lvname[lv]} & {LABELS[m]} & " + " & ".join(covs)
                        + f" & {'inf' if pd.isna(w) else f'{fixed(w, 2)}'} & {'inf' if pd.isna(sc_) else f'{fixed(sc_, 2)}'} & {rng}")
        n = s0[(s0.level == "record") & (s0.alpha == 0.2)].n_units.iloc[0]
        hdr = (r"Level & Construction & 80\,\% & 90\,\% & 95\,\% & 99\,\% & Width & IS & Seeds 0--2 \\ "
               r"& & \multicolumn{4}{c}{coverage (\%), seed 0} & \multicolumn{2}{c}{80\,\%, t\,ha$^{-1}$} & 80\,\% (\%)")
        write(tag, table(f"tab:s-{tag.replace('_', '-')}",
                         rf"BARC, {name}: coverage by level, construction and nominal level, with five folds of whole "
                         rf"farms, farms as sampling units and nested calibration residuals ({n} field-seasons). inf: "
                         rf"infinite interval (too few calibration farms; excluded from coverage). Width: mean full "
                         rf"width; IS: mean interval score (Eq.~4 of the main text). Seed 0 is the table reproduced by "
                         rf"the offline example; the last column gives the range of 80\,\% coverage over seeds 0--2.",
                         "@{}llrrrrrrr@{}", hdr, rows, size=r"\scriptsize"))



def farm_name(f):
    """BARC farm codes: APU is an acronym, the other farms are named by direction or place."""
    return f if f == "APU" else f.capitalize()


def signed(x, dec=2):
    v = fixed(x, dec)
    return "$-$" + v[1:] if v.startswith("-") else v


def t_barc_sens():
    est, bias = chosen()
    d = RES / "e4_barc" / f"analysis_{est}_{bias}"
    if not (d / "coverage.csv").exists():
        return missing("barc_sens", "E4")
    c = pd.read_csv(d / "coverage.csv")
    configs = [("farm_s0", "nested", "none", "Farm folds (main design)"),
               ("farm_s0", "leak", "none", "Farm folds, earlier calibration residuals"),
               ("mp1_s0", "nested", "none", r"Farm folds, $\ge 1$ harvester point per cell"),
               ("mp5_s0", "nested", "none", r"Farm folds, $\ge 5$ harvester points per cell"),
               ("year_s0", "nested", "none", "Leave-one-year-out folds"),
               ("section_s0", "nested", "none", "Section folds"),
               ("section_s0", "nested", "section", "Section folds, sections as sampling units")]
    rows = []
    for crop in ("CORN", "SOYBEAN"):
        rows.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{crop.capitalize()}}}}}")
        for cfg, sch, samp, name in configs:
            q = c[(c.config == cfg) & (c.scheme == sch) & (c.sampling == samp) & (c.crop == crop)]
            if q.empty:
                continue
            vals = []
            for lv, m in (("pixel", "conformal"), ("record", "direct")):
                for al in (0.2, 0.1):
                    r = q[(q.level == lv) & (q.method == m) & (q.alpha == al)].iloc[0]
                    vals.append("inf" if r.n_infinite == r.n_units else pct(r.coverage))
            rows.append(rf"\quad {name} & " + " & ".join(vals))
    hdr = (r"Design & \multicolumn{2}{c}{Pixels} & \multicolumn{2}{c}{(e), field-seasons} \\ "
           r"& 80\,\% & 90\,\% & 80\,\% & 90\,\%")
    write("barc_sens", table("tab:s-barc-sens",
          r"BARC: coverage (\%) of pixel intervals and of direct intervals for field-season means under other "
          r"designs (seed 0). Unless stated, field-seasons are taken as independent sampling units, so that the "
          r"intervals are finite at 90\,\%; with farms as sampling units they are infinite (Tables~"
          r"\ref{tab:s-barc-corn} and~\ref{tab:s-barc-soy}). Earlier calibration residuals: residuals of the "
          r"calibration folds from models trained on all other folds, including the test fold, as in version~0.2 of "
          r"the example. Section folds are a sensitivity analysis with an easier target, because farms of the test "
          r"fold also appear in the calibration folds. inf: infinite interval.",
          "@{}lrrrr@{}", hdr, rows))


def t_barc_farm():
    est, bias = chosen()
    d = RES / "e4_barc" / f"analysis_{est}_{bias}"
    if not (d / "per_farm.csv").exists():
        return missing("barc_farm", "E4")
    f = pd.read_csv(d / "per_farm.csv")
    f = f[(f.config == "farm_s0") & (f.scheme == "nested") & (f.sampling == "farm") & (f.alpha == 0.2)]
    rows = []
    for crop in ("CORN", "SOYBEAN"):
        rows.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{crop.capitalize()}}}}}")
        q = f[f.crop == crop]
        for farm in sorted(q.farm.unique()):
            g = q[q.farm == farm].set_index("method")
            e = g.loc["direct"]
            rows.append(rf"\quad {farm_name(farm)} & {int(e.n_records)} & {signed(e.mean_error)} & {fixed(e.sd_error, 2)} & "
                        rf"{pct(g.loc['pixel'].coverage)} & {pct(e.coverage)} & "
                        rf"{fixed(2 * g.loc['pixel'].width, 2)} & {fixed(2 * e.width, 2)}")
    hdr = (r"Held-out farm & Field-seasons & Mean error & SD & \multicolumn{2}{c}{Coverage at 80\,\% (\%)} "
           r"& \multicolumn{2}{c}{Width at 80\,\% (t\,ha$^{-1}$)} \\ "
           r"& & \multicolumn{2}{c}{of field-season means (t\,ha$^{-1}$)} & pixels & (e) & pixels & (e)")
    write("barc_farm", table("tab:s-barc-farm",
          r"BARC: results for each farm when it is held out (five folds of whole farms, farms as sampling units, "
          r"nested calibration residuals, seed 0). Mean and SD of the field-season mean errors; coverage of the "
          r"pixel interval and of the direct interval (e) for field-season means at 80\,\%, the only level at which "
          r"they are finite, and their mean full widths.", "@{}lrrrrrrr@{}", hdr, rows))



VMARK = {"under-coverage detected": r"$^{-}$", "over-coverage detected": r"$^{+}$", "no departure detected": ""}


def t_canopy():
    est, bias = chosen()
    d = RES / "e5_canopy" / f"analysis_{est}_{bias}"
    if not (d / "coverage.csv").exists():
        return missing("canopy", "E5")
    c = pd.read_csv(d / "coverage.csv")
    c = c[(c.variant == "main") & (c.sampling == "forest")]
    s0 = c[c.seed == 0]
    rows, last = [], None
    spec = [("pixel", "conformal")] + [(lv, m) for lv in ("compartment", "forest") for m in ORDER[1:]]
    for lv, m in spec:
        if last is not None and lv != last:
            rows.append(r"\addlinespace")
        last = lv
        q = s0[(s0.level == lv) & (s0.method == m)].set_index("alpha")
        cells = []
        for al in (0.2, 0.1, 0.05, 0.01):
            r = q.loc[al]
            cells.append("inf" if r.n_infinite == r.n_units else pct(r.coverage) + VMARK.get(r.verdict, ""))
        r90 = q.loc[0.1]
        b = f"{pct(r90.boot_lo)}--{pct(r90.boot_hi)}" if not pd.isna(r90.boot_lo) else "--"
        rng = c[(c.level == lv) & (c.method == m) & (c.alpha == 0.1)].coverage
        rows.append(f"{lv.capitalize()} & {LABELS[m]} & " + " & ".join(cells)
                    + f" & {b} & {pct(rng.min())}--{pct(rng.max())} & {fixed(r90.mean_width, 2)} & {fixed(r90.interval_score, 2)}")
    hdr = (r"Level & Construction & 80\,\% & 90\,\% & 95\,\% & 99\,\% & Bootstrap & Seeds 0--2 & Width & IS \\ "
           r"& & \multicolumn{4}{c}{coverage (\%), seed 0} & \multicolumn{2}{c}{90\,\% (\%)} & \multicolumn{2}{c}{90\,\%, m}")
    write("canopy", table("tab:s-canopy",
          r"Canopy height map: coverage by level, construction and nominal level, with five folds of whole forests "
          rf"and forests as sampling units (\res{{e5}}{{data}}{{n_compartments}} compartments, "
          rf"\res{{e5}}{{data}}{{n_forests}} forests). $^{{-}}$: under-coverage detected; $^{{+}}$: over-coverage "
          r"detected (95\,\% cluster bootstrap over forests, 2000 resamples); no mark: no departure detected. inf: "
          r"infinite interval. Bootstrap: 95\,\% interval at 90\,\%, seed 0; seeds: range of coverage at 90\,\% over "
          r"three fold assignments; width: mean full width; IS: mean interval score.",
          "@{}llrrrrrrrr@{}", hdr, rows, size=r"\scriptsize"))


def t_canopy_h5():
    est, bias = chosen()
    d = RES / "e5_canopy" / f"analysis_{est}_{bias}"
    if not (d / "h5.json").exists():
        return missing("canopy_h5", "E5")
    h = json.loads((d / "h5.json").read_text())
    checks = ["(a) under-covers, compartment", "(a) under-covers, forest", "(c) under-covers, compartment",
              "(c) under-covers, forest", "(e) no departure, compartment", "(e) no departure, forest",
              "(d) under-covers, forest"]
    expect = {"(a)": "under-coverage detected", "(c)": "under-coverage detected", "(d)": "under-coverage detected",
              "(e)": "no departure detected"}
    # main design, from the coverage table
    c = pd.read_csv(d / "coverage.csv")
    c = c[(c.variant == "main") & (c.sampling == "forest") & (c.alpha == 0.1)]
    meth = {"(a)": "independent", "(c)": "variogram", "(d)": "variogram_re", "(e)": "direct"}
    main = []
    for ch in checks:
        k, lv = ch[:3], ch.split(", ")[1]
        v = c[(c.level == lv) & (c.method == meth[k])].verdict
        main.append(f"{int((v == expect[k]).sum())}/{len(v)}")
    rows = ["Main design & " + " & ".join(main)]
    names = {"stable": "Stable canopy", "F2": "Footprint F2", "F3": "Footprint F3"}
    for var in ("stable", "F2", "F3", "stratum 2021-2022", "stratum 2023", "stratum 2024-2025"):
        cc = {x["check"]: x for x in h["checks"] if x["variant"] == var}
        cells = []
        for ch in checks:
            x = cc[ch]
            if not x["assessed"]:
                cells.append("n.a.")
            else:
                cells.append(f"{sum(v == expect[ch[:3]] for v in x['verdicts'])}/{len(x['verdicts'])}")
        lab = names.get(var, var.replace("stratum ", "Flights ").replace("-", "--"))
        rows.append(f"{lab} & " + " & ".join(cells))
    hdr = (r"Variant & \multicolumn{2}{c}{(a) under-covers} & \multicolumn{2}{c}{(c) under-covers} & "
           r"\multicolumn{2}{c}{(e) no departure} & (d) under-covers \\ & compartment & forest & compartment & forest "
           r"& compartment & forest & forest")
    write("canopy_h5", table("tab:s-canopy-h5",
          r"Canopy height map, robustness check H5 at 90\,\%: number of seeds (fold assignments) in which each "
          r"conclusion of the main analysis holds, by variant. Stable canopy: cells near forest loss of 2020--2024 "
          r"removed. F2: maximum within the 10\,m cell; F3: 95th percentile within the 25\,m footprint. Flights: "
          r"forests by year of the LiDAR flight, calibrated on all forests. n.a.: fewer than 10 forests, not "
          r"assessed. H5 called the conclusions robust only if every assessed entry is 3/3.",
          "@{}lrrrrrrr@{}", hdr, rows, size=r"\scriptsize"))


def t_canopy_sd():
    est, bias = chosen()
    d = RES / "e5_canopy" / f"analysis_{est}_{bias}"
    if not (d / "sd.csv").exists():
        return missing("canopy_sd", "E5")
    sd = pd.read_csv(d / "sd.csv")
    sd = sd[sd.seed == 0]
    lab = {"S1_independent": "S1 independent", "S2_full": "S2 full correlation", "S3_recalibrated": "S3 recalibrated",
           "S4_correlated_recalibrated": "S4 correlated, recalibrated"}
    rows = []
    for m in lab:
        for lv in ("pixel", "compartment", "forest"):
            q = sd[(sd.method == m) & (sd.level == lv)].set_index("alpha")
            if q.empty:
                continue
            cells = ["inf" if q.loc[a].n_infinite == q.loc[a].n_units else pct(q.loc[a].coverage)
                     for a in (0.2, 0.1, 0.05, 0.01)]
            r = q.loc[0.1]
            w = "inf" if r.n_infinite == r.n_units else f"{fixed(r.mean_width, 2)} & {fixed(r.interval_score, 2)}"
            rows.append(f"{lab[m]} & {lv} & " + " & ".join(cells) + f" & {w}")
    hdr = (r"Use of the map's SD & Level & 80\,\% & 90\,\% & 95\,\% & 99\,\% & Width & IS \\ "
           r"& & \multicolumn{4}{c}{coverage (\%)} & \multicolumn{2}{c}{90\,\%, m}")
    write("canopy_sd", table("tab:s-canopy-sd",
          r"Canopy height map: intervals built from the map's own per-pixel standard deviation $s$ (seed 0). S1: "
          r"$\pm z s$ for pixels, and $\pm z\sqrt{\sum v^2 s^2}$ for means, as if pixel errors were independent; "
          r"S2: $\pm z\sum v s$, as if they were fully correlated; S3: scores $|e|/s$ calibrated by the "
          r"hierarchical quantile on the calibration forests; S4: the SD of a compartment mean computed with the "
          r"fitted within-compartment correlation, and its scale calibrated by conformal prediction on the "
          r"compartment means of the calibration forests. inf: infinite interval.",
          "@{}llrrrrrr@{}", hdr, rows, size=r"\scriptsize"))


def t_canopy_cond():
    est, bias = chosen()
    d = RES / "e5_canopy" / f"analysis_{est}_{bias}"
    if not (d / "conditional.csv").exists():
        return missing("canopy_cond", "E5")
    c = pd.read_csv(d / "conditional.csv")
    c = c[(c.seed == 0) & (c.alpha == 0.1)]
    byname = {"n_tertile": "Compartment size", "pred_mean_tertile": "Predicted mean height",
              "res_sd_tertile": "Residual SD in compartment", "region": "Region"}
    order = {"low": 0, "mid": 1, "high": 2}
    rows = []
    for by, name in byname.items():
        q = c[c.by == by]
        groups = sorted(q.group.unique(), key=lambda g: (order.get(g, 9), g))
        for i, g in enumerate(groups):
            e = q[(q.group == g) & (q.method == "direct")].iloc[0]
            e2 = q[(q.group == g) & (q.method == "direct_studentized")].iloc[0]
            gl = {"R_A": "Oise", "R_B": "Pas-de-Calais", "R_C": "Aisne, Nord, Somme"}.get(g.split(" (")[0], g)
            rows.append(f"{name if i == 0 else ''} & {gl} & {int(e.n_units)} & {pct(e.coverage)} & "
                        f"{fixed(2 * e.mean_width, 2)} & {pct(e2.coverage)} & {fixed(2 * e2.mean_width, 2)}")
    hdr = r"Subset & Group & Compartments & \multicolumn{2}{c}{(e)} & \multicolumn{2}{c}{(e2)} \\ & & & cov.\ (\%) & width (m) & cov.\ (\%) & width (m)"
    write("canopy_cond", table("tab:s-canopy-cond",
          r"Canopy height map: coverage and mean full width of 90\,\% intervals for compartment means by subset "
          r"(seed 0; descriptive, no criterion). Tertiles are computed over all compartments; compartment size is "
          r"the number of 10\,m cells.", "@{}llrrrrr@{}", hdr, rows, sep="4pt"))



def t_pending():
    """Tables of experiments still running are written as placeholders, so that the document compiles."""
    for name, what, f in (("e3ii", "E3(ii)", RES / "e3_estimator" / "summary.json"),
                          ("kappa", "E6", RES / "e6_kappa" / "canopy_summary.csv"),
                          ("e7", "E7", RES / "e7_compare" / "summary.json"),
                          ("bench", "E8", RES / "e8_benchmark" / "summary.json")):
        if not f.exists():
            missing(name, what)



def t_e7():
    f = RES / "e7_compare" / "comparison.csv"
    if not f.exists():
        return missing("e7", "E7")
    c = pd.read_csv(f)
    lv = {"pixel": "Pixel", "record": "Field-season", "farm_year": "Farm-year"}
    mt = {"pixel": "pixel interval", "independent": "(a) independent", "variogram": "(c) variogram",
          "direct": "(e) direct"}
    rows, last = [], None
    for crop in ("CORN", "SOYBEAN"):
        for level in ("pixel", "record", "farm_year"):
            for m in ("pixel", "independent", "variogram", "direct"):
                q = c[(c.crop == crop) & (c.level == level) & (c.method == m)]
                if q.empty:
                    continue
                r = q.iloc[0]
                if last is not None and crop != last:
                    rows.append(r"\addlinespace")
                last = crop
                rows.append(f"{crop.capitalize()} & {lv[level]} & {mt[m]} & {pct(r.coverage_mapie_gstat)} & "
                            f"{pct(r.coverage_scalecov)} & {fixed(r.mean_half_width_mapie_gstat, 3)} & "
                            f"{fixed(r.mean_half_width_scalecov, 3)} & {fixed(r.half_width_ratio, 2)}")
    hdr = (r"& & & \multicolumn{2}{c}{Coverage (\%)} & \multicolumn{2}{c}{Mean half-width (t\,ha$^{-1}$)} & \\"
           r" \cmidrule(lr){4-5}\cmidrule(lr){6-7}" "\n"
           r"Crop & Level & Construction & hand-made & ScaleCov & hand-made & ScaleCov & Ratio")
    write("e7", table("tab:s-e7",
                      r"E7: the BARC analysis written with MAPIE, pandas and gstat (hand-made) and with ScaleCov, "
                      r"at 90\,\%, five farm folds, nested calibration residuals, seed 0, every unit taken as "
                      r"independent. Ratio: ScaleCov half-width over hand-made half-width.",
                      "@{}lllrrrrr@{}", hdr, rows, size=r"\scriptsize", sep="4pt"))


def t_bench():
    f = RES / "e8_benchmark" / "benchmark.csv"
    if not f.exists():
        return missing("bench", "E8")
    b = pd.read_csv(f)
    names = {"pixels": "Pixels", "budget": "Pair budget", "levels": "Levels", "folds": "Folds"}
    rows, last = [], None
    for _, r in b.iterrows():
        if last is not None and r.set != last:
            rows.append(r"\addlinespace")
        last = r.set
        rows.append(f"{names[r.set]} & {int(r.n_pixels_actual):,} & {int(r.side)}$\\times${int(r.side)} & "
                    f"{int(r.levels)} & {int(r.folds)} & {int(r.budget):,} & {fixed(r.seconds_median, 1)} & "
                    f"{fixed(r.peak_rss_mb / 1024, 2)}".replace(",", "{,}"))
    hdr = r"Varied & Pixels & Unit & Levels & Folds & Pair budget & Time (s) & Peak memory (GB)"
    write("bench", table("tab:s-bench",
                         r"E8: wall time (median of three runs, fresh process each) and peak resident memory of "
                         r"\code{cross\_calibrate} followed by \code{summarise}: all seven constructions, $\alpha$ = "
                         r"0.2, 0.1 and 0.05, the top level as sampling level, 2000 bootstrap resamples.",
                         "@{}lrrrrrrr@{}", hdr, rows, size=r"\footnotesize", sep="4pt"))

def t_kappa():
    cs, bs = RES / "e6_kappa" / "canopy_summary.csv", RES / "e6_kappa" / "barc_summary.csv"
    if not (cs.exists() and bs.exists()):
        return missing("kappa", "E6")
    c, b = pd.read_csv(cs), pd.read_csv(bs)
    names = {"R_A": "Oise", "R_B": "Pas-de-Calais", "R_C": "Aisne, Nord, Somme", "CORN": "BARC corn",
             "SOYBEAN": "BARC soybean"}
    rows = []
    for d, src in ((c, "the other regions"), (b, "the other crop")):
        for tg, g in d.groupby("target", sort=True):
            s0 = g[g.seed == 0].iloc[0]
            boot = (f"{fixed(s0.kappa_boot_lo, 2)}--{fixed(s0.kappa_boot_hi, 2)} & {pct(s0.coverage_at_kappa_lo)}--"
                    f"{pct(s0.coverage_at_kappa_hi)}") if "kappa_boot_lo" in g and not pd.isna(s0.get("kappa_boot_lo")) \
                else "-- & --"
            rows.append(f"{names[tg]} & {src} & {fixed(g.kappa_source.mean(), 2)} & {fixed(g.kappa_target_dense.mean(), 2)} & "
                        f"{pct(g.coverage_borrowed.mean())} ({pct(g.coverage_borrowed.min())}--{pct(g.coverage_borrowed.max())}) & "
                        f"{pct(g.coverage_dense.mean())} ({pct(g.coverage_dense.min())}--{pct(g.coverage_dense.max())}) & {boot}")
    hdr = (r"Target & $\kappa$ from & $\kappa$ & $\kappa$ of target & \multicolumn{2}{c}{Pixel coverage at 90\,\% (\%)} "
           r"& $\kappa$, 95\,\% & Coverage at \\ & & borrowed & (dense) & borrowed $\kappa$ & own dense pixels & "
           r"bootstrap & its bounds (\%)")
    write("kappa", table("tab:s-kappa",
          r"Transfer of $\kappa$ (E6): pixel coverage at 90\,\% with $\kappa$ borrowed from the other regions of the "
          r"canopy example or from the other crop at BARC, against the pixel quantile calibrated on the target's own "
          r"dense pixels (means over seeds 0--2, range in brackets). Bootstrap over source forests (1000 resamples, "
          r"seed 0), with the coverage that the bounds of the $\kappa$ interval give in the target. At BARC "
          r"field-seasons are taken as independent sampling units.", "@{}llrrrrrr@{}", hdr, rows,
          size=r"\scriptsize", sep="3pt"))


STEPS = [t_pending, t_e1, t_e2, t_e3i, t_e3ii, t_barc, t_barc_sens, t_barc_farm, t_canopy, t_canopy_h5, t_canopy_sd, t_canopy_cond, t_kappa, t_e7, t_bench]

if __name__ == "__main__":
    for s in STEPS:
        s()
