#!/usr/bin/env python3
"""Figures of the revised manuscript (vector PDF in paper/figures/), from the result files of PREREG_R1.

fig_sim.pdf     E1 (old rule against hierarchical quantile) and E2 (coverage of every construction in 55 cells)
fig_canopy.pdf  E5: coverage by construction, level and nominal level, with the map's own SD used four ways
fig_barc.pdf    E4: coverage by construction, level and nominal level; infinite intervals marked
fig_kappa.pdf   E6 and k dense units: transfer of kappa (simulation, regions) and pixel coverage with k dense units

A figure whose results are missing is skipped with a message.
Colours: categorical slots 1-3 of the validated reference palette (blue, orange, aqua; all-pairs CVD-safe), text
in neutral inks, nominal levels as dashed neutral lines.

    ~/venvs/scalecov/bin/python scripts/make_figures_r1.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "paper" / "figures"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e5e0"
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False, "pdf.fonttype": 42,
                     "axes.titlesize": 7.5, "axes.titlecolor": INK, "lines.linewidth": 1.5})

LABELS = {"conformal": "pixel interval", "independent": "(a) independent", "full": "(b) full correlation",
          "variogram": "(c) variogram", "variogram_re": "(d) variogram + RE", "nested_re": "(d2) nested RE",
          "direct": "(e) direct", "direct_studentized": "(e2) studentized direct"}
SD_ROWS = ["S1_independent", "S2_full", "S3_recalibrated", "S4_correlated_recalibrated"]
LABELS.update({"S1_independent": "map SD, independent", "S2_full": "map SD, full correlation",
               "S3_recalibrated": "map SD, recalibrated", "S4_correlated_recalibrated": "map SD, correlated + recal."})
ORDER = ["independent", "full", "variogram", "variogram_re", "nested_re", "direct", "direct_studentized"]


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def nominal(ax, x, vertical=True):
    (ax.axvline if vertical else ax.axhline)(x, color=MUTED, ls="--", lw=0.8, zorder=1)


# ------------------------------------------------------------------------------------------- Fig. 2 simulation
def fig_sim():
    e1 = RES / "e1_hcp" / "e1_coverage.csv"
    e2 = RES / "e2_factorial" / "e2_summary.csv"
    if not (e1.exists() and e2.exists()):
        print("fig_sim: missing results", file=sys.stderr)
        return
    t = pd.read_csv(e1)
    s = t[(t.alpha == 0.1) & (t.rho == 1.0) & (t["size"] == "equal") & (t.dist == "gauss")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1, 2.1]})
    ks = sorted(s.K.unique())
    pos = {k: i for i, k in enumerate(ks)}                  # equally spaced categories
    old = s[s.method == "old"].sort_values("K")
    hcp = s[s.method == "hcp"].sort_values("K")
    a.plot(old.K.map(pos), 100 * old.coverage, "-o", color=S2, ms=4, label="version 0.2 rule")
    fin = hcp[hcp.frac_inf < 1]
    a.plot(fin.K.map(pos), 100 * fin.coverage, "-o", color=S1, ms=4, label="hierarchical (Eq. 1)")
    inf = hcp[hcp.frac_inf == 1]
    a.plot(inf.K.map(pos), [99.0] * len(inf), "^", color=S1, ms=5)
    a.annotate("infinite", (inf.K.map(pos).mean(), 97.6), color=INK, ha="center", va="top", fontsize=6.5)
    nominal(a, 90, vertical=False)
    a.set_xticks(range(len(ks)))
    a.set_xticklabels([str(k) for k in ks])
    a.set_xlim(-0.4, len(ks) - 0.6)
    a.set_ylim(80, 100)
    a.set_xlabel("calibration units $K$")
    a.set_ylabel("coverage of a pixel of a new unit (%)")
    a.set_title("(a) identical pixels in each unit, 90 %", loc="left")
    a.legend(loc="lower right", fontsize=6.5)

    d = pd.read_csv(e2)
    d = d[d.alpha == 0.1]
    rows = [("A", "pixel", "conformal", "pixel interval")]
    rows += [("A", None, m, LABELS[m]) for m in ORDER]
    rows += [("B", None, "direct", "(e) direct, units taken\nas independent (v0.2)")]
    y = np.arange(len(rows))[::-1]
    rng = np.random.default_rng(0)
    for yi, (run, lv, m, _) in zip(y, rows):
        for lev, col, off in (("unit", S1, 0.16), ("group", S2, -0.16)):
            if lv == "pixel":
                q = d[(d.run == run) & (d.level == "pixel")]
                col, off = INK, 0.0
            else:
                q = d[(d.run == run) & (d.level == lev) & (d.method == m)]
            if q.empty:
                continue
            jit = rng.uniform(-0.07, 0.07, len(q))
            b.plot(100 * q.cov_mean, yi + off + jit, "o", ms=2.6, color=col, alpha=0.75, mec="none",
                   label=None)
            if lv == "pixel":
                break
    b.plot([], [], "o", color=S1, ms=4, label="unit means")
    b.plot([], [], "o", color=S2, ms=4, label="group means")
    b.plot([], [], "o", color=INK, ms=4, label="pixels")
    nominal(b, 90)
    b.set_yticks(y)
    b.set_yticklabels([r[3] for r in rows])
    b.set_xlim(-2, 102)
    b.set_xlabel("mean coverage over 200 repetitions (%), one dot per cell")
    b.set_title("(b) factorial simulation, 55 cells, 90 %", loc="left")
    b.legend(loc="lower left", fontsize=6.5, ncol=3, bbox_to_anchor=(0.0, -0.32))
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig_sim.pdf")


# ------------------------------------------------------------------------------------------- shared panel helper
def chosen():
    """Default settings chosen by H3b and H3c (results/defaults_r1.json), used for every real-data figure."""
    f = RES / "defaults_r1.json"
    d = json.loads(f.read_text()) if f.exists() else {"estimator": "demean", "bias": "include"}
    return d["estimator"], d["bias"]


def coverage_grid(panels, levels: list[tuple[str, str, str]], extra_rows=None, height=3.3):
    """Small multiples: one panel per (data, alpha, title); rows = constructions; colour = level.

    data: rows with alpha, level, method, coverage (mean over seeds), lo, hi (range over seeds), share_infinite.
    A construction whose intervals are all infinite is written as 'inf' at the right edge."""
    methods = [("pixel", "conformal")] + [(None, m) for m in ORDER] + (extra_rows or [])
    fig, axes = plt.subplots(1, len(panels), figsize=(7.2, height), sharey=True)
    y = np.arange(len(methods))[::-1]
    offs = np.linspace(0.22, -0.22, len(levels)) if len(levels) > 1 else [0.0]
    xoffs = np.linspace(0.27, -0.27, len(levels) + 1)
    for ax, (cov, al, title) in zip(axes, panels):
        for yi, (lvp, m) in zip(y, methods):
            row_levels = list(zip(levels, offs))
            if lvp == "extra":
                row_levels = list(zip([("pixel", "pixels", INK)] + levels, xoffs))
            for (lv, name, col), off in row_levels:
                if lvp == "pixel":
                    q = cov[(cov.alpha == al) & (cov.level == "pixel")]
                    off, col = 0.0, INK
                elif lvp == "extra" and lv == "pixel":
                    q = cov[(cov.alpha == al) & (cov.level == "pixel") & (cov.method == m)]
                    col = INK
                else:
                    q = cov[(cov.alpha == al) & (cov.level == lv) & (cov.method == m)]
                if q.empty:
                    if lvp == "pixel":
                        break
                    continue
                r = q.iloc[0]
                if r.share_infinite >= 1:
                    ax.text(103, yi + off, "inf", color=col, fontsize=5.5, va="center", ha="left")
                else:
                    if not (pd.isna(r.lo) or pd.isna(r.hi)):
                        ax.hlines(yi + off, 100 * r.lo, 100 * r.hi, color=col, lw=1.0)
                    ax.plot(100 * r.coverage, yi + off, "o", ms=3.2, color=col, mec="white", mew=0.4)
                if lvp == "pixel":
                    break
        nominal(ax, 100 * (1 - al))
        ax.set_xlim(-2, 113)
        ax.set_xticks([0, 50, 100])
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABELS.get(m, m) for _, m in methods])
    if extra_rows:
        for ax in axes:
            ax.axhline(y[len(methods) - len(extra_rows) - 1] - 0.5, color=GRID, lw=0.8)
    for (lv, name, col) in levels:
        axes[0].plot([], [], "o", color=col, ms=4, label=name)
    axes[0].plot([], [], "o", color=INK, ms=4, label="pixels")
    fig.supxlabel("coverage (%)", fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=len(levels) + 1, fontsize=6.5,
               bbox_to_anchor=(0.55, 1.0))
    return fig


def seed_summary(c: pd.DataFrame, key: str, first) -> pd.DataFrame:
    """Coverage of the run with c[key] == first (seed 0) and the range over all seeds."""
    c = c.assign(share_infinite=c.n_infinite / c.n_units)
    k = ["alpha", "level", "method"]
    rng = c.groupby(k).agg(lo=("coverage", "min"), hi=("coverage", "max"),
                           share_infinite=("share_infinite", "max")).reset_index()
    return rng.merge(c[c[key] == first][k + ["coverage"]], on=k)


def fig_canopy():
    est, bias = chosen()
    d = RES / "e5_canopy" / f"analysis_{est}_{bias}"
    if not (d / "coverage.csv").exists():
        print("fig_canopy: missing results", file=sys.stderr)
        return
    c = pd.read_csv(d / "coverage.csv")
    c = c[(c.variant == "main") & (c.sampling == "forest")]
    sd = pd.read_csv(d / "sd.csv")
    # whiskers: 95 % cluster bootstrap over forests (seed 0), the basis of the verdicts; none for the map-SD rows
    main = c[c.seed == 0].assign(share_infinite=lambda d: d.n_infinite / d.n_units)
    main = main.rename(columns={"boot_lo": "lo", "boot_hi": "hi"})[
        ["alpha", "level", "method", "coverage", "lo", "hi", "share_infinite"]]
    s0 = sd[sd.seed == 0].assign(share_infinite=lambda d: d.n_infinite / d.n_units, lo=np.nan, hi=np.nan)
    agg = pd.concat([main, s0[main.columns]], ignore_index=True)
    extra = [("extra", m) for m in SD_ROWS]
    alphas = sorted(agg.alpha.unique(), reverse=True)
    fig = coverage_grid([(agg, a, f"{int(round(100 * (1 - a)))} %") for a in alphas],
                        [("compartment", "compartment means", S1), ("forest", "forest means", S2)],
                        extra_rows=extra, height=4.0)
    save(fig, "fig_canopy.pdf")


def fig_barc():
    est, bias = chosen()
    f = RES / "e4_barc" / f"analysis_{est}_{bias}" / "coverage.csv"
    if not f.exists():
        print("fig_barc: missing results", file=sys.stderr)
        return
    c = pd.read_csv(f)
    c = c[c.config.str.startswith("farm_s") & (c.scheme == "nested") & (c.sampling == "farm")]
    panels = []
    for crop in ("CORN", "SOYBEAN"):
        agg = seed_summary(c[c.crop == crop], "config", "farm_s0")
        for al in (0.2, 0.1):
            panels.append((agg, al, f"{crop.capitalize()}, {int(round(100 * (1 - al)))} %"))
    fig = coverage_grid(panels, [("record", "field-season", S1), ("section_year", "section-year", S2),
                                 ("farm_year", "farm-year", S3)])
    save(fig, "fig_barc.pdf")


def fig_kappa():
    """(a) pixel coverage with k dense calibration units; (b) kappa transfer in simulation; (c) real transfers."""
    est, bias = chosen()
    kd_barc = RES / "e4_barc" / f"analysis_{est}_{bias}" / "k_dense.csv"
    kd_can = RES / "e5_canopy" / f"analysis_{est}_{bias}" / "k_dense.csv"
    pairs = RES / "e6_kappa" / "sim_pairs.csv"
    if not (kd_barc.exists() and kd_can.exists() and pairs.exists()):
        print("fig_kappa: missing results", file=sys.stderr)
        return
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.1, 1.0, 1.0]})
    # (a) k dense units
    kb = pd.read_csv(kd_barc)
    kb = kb[(kb.config == "farm_s0") & (kb.scheme == "nested")]
    series = [(kb[kb.crop == "CORN"], "BARC corn", S1), (kb[kb.crop == "SOYBEAN"], "BARC soybean", S2),
              (pd.read_csv(kd_can), "canopy", S3)]
    ks = sorted(set().union(*[set(d.k) for d, _, _ in series]))
    xpos = {k: i for i, k in enumerate(ks)}
    a.axvspan(-0.5, xpos[10] - 0.5, color=GRID, alpha=0.6, lw=0, zorder=0)
    for off, (d, name, col) in zip((-0.12, 0.0, 0.12), series):
        x = np.array([xpos[k] for k in d.k]) + off
        a.vlines(x, 100 * d.pooled_coverage_p05, 100 * d.pooled_coverage_p95, color=col, lw=1.0)
        a.plot(x, 100 * d.pooled_coverage_mean, "o-", color=col, ms=3.5, mec="white", mew=0.4, lw=1.2, label=name)
        fin = d.hcp_frac_infinite < 1
        a.plot(x[fin.to_numpy()], 100 * d.hcp_coverage_mean[fin], "D", color=col, ms=3.5, mfc="white", mew=1.0)
    a.plot([], [], "o-", color=MUTED, ms=3.5, label="pooled, no correction")
    a.plot([], [], "D", color=MUTED, ms=3.5, mfc="white", label="hierarchical")
    nominal(a, 90, vertical=False)
    a.set_xticks(range(len(ks)))
    a.set_xticklabels([str(k) for k in ks])
    a.set_xlim(-0.5, len(ks) - 0.5)
    a.set_ylim(50, 101.5)
    a.set_xlabel("dense calibration units k")
    a.set_ylabel("pixel coverage at 90 % (%)")
    a.legend(fontsize=5.5, loc="lower right", handlelength=1.5)
    a.set_title("(a) calibration on k dense units", loc="left")
    # (b) simulation: transfers between settings
    t = pd.read_csv(pairs)
    m = t.groupby(["source", "target"]).coverage.mean().reset_index()
    off = m[m.source != m.target].coverage * 100
    same = m[m.source == m.target].coverage * 100
    bins = np.arange(10, 101, 2.5)
    b.hist([off, same], bins=bins, stacked=True, color=[S1, S2], edgecolor="white", linewidth=0.4,
           label=["other setting", "same setting"])
    nominal(b, 90)
    b.set_xlabel("pixel coverage at 90 % (%)")
    b.set_ylabel("pairs of settings")
    b.legend(fontsize=5.5, loc="upper left")
    b.set_title(r"(b) simulation: $\kappa$ from another setting", loc="left")
    # (c) real transfers
    rows = []
    cs = RES / "e6_kappa" / "canopy_summary.csv"
    if cs.exists():
        d = pd.read_csv(cs)
        names = {"R_A": "Oise", "R_B": "Pas-de-Calais", "R_C": "Aisne, Nord, Somme"}
        for tg, g in d.groupby("target", sort=True):
            rows.append((names.get(tg, tg), g))
    bs = RES / "e6_kappa" / "barc_summary.csv"
    if bs.exists():
        d = pd.read_csv(bs)
        for tg, lab in (("CORN", "BARC corn"), ("SOYBEAN", "BARC soybean")):
            rows.append((lab, d[d.target == tg]))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, g) in zip(y, rows):
        for col_name, col, dy in (("coverage_borrowed", S1, 0.12), ("coverage_dense", S2, -0.12)):
            v = 100 * g[col_name]
            c.hlines(yi + dy, v.min(), v.max(), color=col, lw=1.0)
            c.plot(100 * g[g.seed == 0][col_name], [yi + dy], "o", color=col, ms=3.5, mec="white", mew=0.4)
    c.plot([], [], "o", color=S1, ms=3.5, label=r"$\kappa$ borrowed")
    c.plot([], [], "o", color=S2, ms=3.5, label="own dense pixels")
    nominal(c, 90)
    c.set_yticks(y)
    c.set_yticklabels([r[0] for r in rows])
    c.grid(axis="y", visible=False)
    c.set_xlabel("pixel coverage at 90 % (%)")
    c.legend(fontsize=5.5, loc="upper left")
    c.set_title(r"(c) $\kappa$ from another region or crop", loc="left")
    fig.tight_layout()
    save(fig, "fig_kappa.pdf")


def fig_s_kappa_sim():
    """Supplementary: mean pixel coverage at 90 % for every ordered pair of simulated settings (E6)."""
    f = RES / "e6_kappa" / "sim_matrix.csv"
    if not f.exists():
        print("fig_s_kappa_sim: missing results", file=sys.stderr)
        return
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    m = pd.read_csv(f, index_col=0)

    def key(name):
        r, sz, u = name.split("_")
        return int(r[1:]), int(sz[1:]), float(u[1:])
    order = sorted(m.index, key=key)
    m = m.loc[order, order] * 100
    lab = [f"{key(n)[0]} m, {key(n)[1]}x{key(n)[1]}, {key(n)[2]:g}" for n in order]
    cmap = LinearSegmentedColormap.from_list("div", [S2, "#d9d8d3", S1])
    fig, ax = plt.subplots(figsize=(7.0, 6.4))
    im = ax.imshow(m.to_numpy(), cmap=cmap, norm=TwoSlopeNorm(vmin=10, vcenter=90, vmax=100), aspect="equal")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(lab, rotation=90, fontsize=5)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(lab, fontsize=5)
    ax.set_xlabel("target setting (range, unit size in pixels, SD of unit effect)")
    ax.set_ylabel(r"source of $\kappa$")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.6)
    cb.set_label("pixel coverage at 90 % (%)")
    fig.tight_layout()
    save(fig, "fig_s_kappa_sim.pdf")


def main():
    for f in (fig_sim, fig_canopy, fig_barc, fig_kappa, fig_s_kappa_sim):
        f()


if __name__ == "__main__":
    main()
