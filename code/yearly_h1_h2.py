#!/usr/bin/env python3
"""
yearly_h1_h2.py -- Yearly tests of the two final hypotheses.

H1  Leverage hides the true stress: small firms replaced bank debt with
    supplier / customer credit, so their total obligations did not fall
    even though debt / assets did.
H2  The hikes squeezed small firms' internal finances more than large
    firms' (interest eats more of profit, more firms near distress, weaker
    cash conversion, more money stuck in working capital, payouts cut).

Design (same years as the EDA / preliminary-analysis doc):
    Size      Small = FY2022 total assets below the sample median (file column
              `small`; 174 small, 175 large).  Robustness: bottom vs top third.
    Pre       FY2022 (base year, repo 4.00%)
    During    FY2023-FY2024 (six hikes in FY2023, then held)
    Sustained FY2025 (held at 6.50% until the Feb 2025 cut)
    Main regression FY2022-FY2025.  FY2019-20 only in the event study as the
    pre-COVID check; FY2021 (COVID) never in the main regression.
    Controls  FY2022 percentile rank of leverage, investment rate, cash flow /
              assets, operating margin, each x During and x Sustained.
    FE        firm + year;  SE clustered by firm.  No winsorizing.

Usage:  python yearly_h1_h2.py --data panel_annual.csv --out yearly_output
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from fe_tools import (C_LARGE, C_SMALL, INK2, SHADE_COVID, SHADE_DURING,  # noqa: E402
                      SHADE_SUST, cell, fit, safe_div, set_style, stars)

BASE_FY = 2022
SPLIT = "size"            # "size" (Small vs Large) or "debt" (High vs Low FY2022 debt)
T_LAB, C_LAB = "Small", "Large"
MIN_DEBT_SHARE = 0.01
CONTROLS = ["leverage", "invest_rate", "cash_flow", "op_margin"]

# (variable, label, hypothesis, what H predicts for Small x period)
H1_OUT = [
    ("leverage", "Leverage (debt / assets)", "H1", "reference: falls"),
    ("tl_ta", "Total liabilities / assets (debt + other liab.)", "H1", "no fall or rise"),
    ("ol_ta", "Other liabilities / assets", "H1", "rise"),
    ("ol_sales", "Other liabilities / sales", "H1", "rise"),
    ("debt_ol", "Debt / (debt + other liabilities)", "H1", "fall"),
    ("ln_ta", "ln(total assets)", "H1", "context"),
    ("ln_debt", "ln(borrowings)", "H1", "context"),
    ("ln_ol", "ln(other liabilities)", "H1", "rise faster"),
    ("src_debt", "New funding from debt / lagged assets", "H1", "fall"),
    ("src_ol", "New funding from other liab. / lagged assets", "H1", "rise"),
]
H2_OUT = [
    ("int_op", "Interest / operating profit", "H2", "rise"),
    ("cov_lt15", "Coverage < 1.5x (share of borrowers)", "H2", "rise"),
    ("int_debt", "Interest / lagged debt", "H2", "rise"),
    ("int_sales", "Interest / sales", "H2", "rise"),
    ("op_margin", "Operating margin", "H2", "fall"),
    ("cfo_conv", "CFO / operating profit (cash conversion)", "H2", "fall"),
    ("oa_sales", "Other assets / sales (working capital)", "H2", "rise"),
    ("div_ta", "Dividends / lagged assets", "H2", "fall"),
    ("paid_div", "Paid a dividend (0/1)", "H2", "fall"),
    ("payout_ta", "Net paid to lenders & shareholders / lagged assets", "H2", "fall"),
]
OUTCOMES = H1_OUT + H2_OUT
LAB = {v: l for v, l, _, _ in OUTCOMES}


# --------------------------------------------------------------------------
def lag(d, col):
    prev = d.groupby("firm")[col].shift(1)
    return prev.where(d.groupby("firm").fy.diff() == 1)


def build(path, split="size"):
    d = pd.read_csv(path).sort_values(["firm", "fy"]).reset_index(drop=True)
    d = d[d.small.notna()].copy()                       # size classifiable
    TA, B, OL = d.total_assets, d.borrowings, d.other_liabilities
    EC, R = d.equity_capital, d.reserves
    for c in ["total_assets", "borrowings", "other_liabilities", "fixed_assets",
              "cwip", "other_assets", "sales"]:
        d["lag_" + c] = lag(d, c)
    lTA = d.lag_total_assets

    # ---- H1 -------------------------------------------------------------
    d["leverage"] = safe_div(B, TA)
    d["tl_ta"] = safe_div(B + OL, TA)
    d["ol_ta"] = safe_div(OL, TA)
    d["ol_sales"] = safe_div(OL, d.sales)
    d["debt_ol"] = safe_div(B, B + OL)
    d["ln_ta"] = np.log(TA.where(TA > 0))
    d["ln_debt"] = np.log(B.where(B > 0))
    d["ln_ol"] = np.log(OL.where(OL > 0))
    d["src_debt"] = safe_div(B - d.lag_borrowings, lTA)
    d["src_ol"] = safe_div(OL - d.lag_other_liabilities, lTA)
    d["eq_ta"] = safe_div(EC + R, TA)

    # ---- H2 -------------------------------------------------------------
    op, I = d.operating_profit, d.interest
    borrower = safe_div(B, TA) >= MIN_DEBT_SHARE
    d["int_op"] = safe_div(I, op)                       # op profit > 0 only
    cov = safe_div(op, I)
    d["cov_lt15"] = np.where(borrower & (I > 0),
                             ((cov < 1.5) | (op <= 0)).astype(float), np.nan)
    d["int_debt"] = safe_div(I, d.lag_borrowings).where(
        safe_div(d.lag_borrowings, lTA) >= MIN_DEBT_SHARE)
    d["int_sales"] = safe_div(I, d.sales)
    d["op_margin"] = safe_div(op, d.sales)
    d["cfo_conv"] = safe_div(d.cash_from_operating_activity, op)
    d["oa_sales"] = safe_div(d.other_assets, d.sales)
    pay = d.dividend_payout / 100                       # file stores %
    pay = pay.clip(lower=0)
    d["div_ta"] = safe_div(pay * d.net_profit.clip(lower=0), lTA)
    d["paid_div"] = np.where(d.dividend_payout.notna(),
                             (d.dividend_payout > 0).astype(float), np.nan)
    d["payout_ta"] = safe_div(-d.cash_from_financing_activity, lTA)

    # ---- controls (FY2022 percentile ranks) -----------------------------
    d["invest_rate"] = safe_div(d.capex_proxy, d.lag_fixed_assets + d.lag_cwip)
    d["cash_flow"] = safe_div(d.net_profit + d.depreciation, lTA)
    b = d[d.fy == BASE_FY].set_index("firm")
    for c in CONTROLS:
        r = b[c].rank(pct=True)
        d["x_" + c] = d.firm.map(r).fillna(0.5)         # missing -> median
    s = d.pivot_table(index="firm", columns="fy", values="sales")
    cv = (s[2021] / s[2020].where(s[2020] > 0) - 1).rank(pct=True)
    d["x_covid"] = d.firm.map(cv).fillna(0.5)

    # ---- treatment / periods -------------------------------------------
    if split in ("debt", "debt_avg"):
        # treated = debt / assets above the sample median, measured in FY2022
        # ("debt") or as the FY2019-21 average ("debt_avg", which avoids
        # picking firms whose FY2022 debt was only temporarily high)
        if split == "debt":
            lev22 = d[d.fy == BASE_FY].set_index("firm").leverage
        else:
            lev22 = d[d.fy.between(2019, 2021)].groupby("firm").leverage.mean()
        d["small"] = d.firm.map((lev22 > lev22.median()).astype(int))
        q3 = lev22.rank(pct=True)
        # reuse the tercile slot: "small" = top third of debt (treated),
        # "large" = bottom third
        d["size_tercile"] = d.firm.map(q3.map(
            lambda v: "small" if v > 2 / 3 else ("large" if v <= 1 / 3 else "mid")))
        d = d[d.small.notna()].copy()
    d["small"] = d.small.astype(int)
    d["group"] = np.where(d.small == 1, "Small", "Large")
    d["during"] = d.fy.isin([2023, 2024]).astype(int)
    d["sust"] = (d.fy == 2025).astype(int)
    d["s_during"] = d.small * d.during
    d["s_sust"] = d.small * d.sust
    d["period"] = d.fy.map({2019: "pre-COVID", 2020: "pre-COVID", 2021: "COVID",
                            2022: "Pre", 2023: "During", 2024: "During",
                            2025: "Sustained"})
    d["t"] = d.fy
    d["sector_fy"] = d.sector.astype(str) + "_" + d.fy.astype(str)
    d["borrower22"] = d.firm.map(safe_div(b.borrowings, b.total_assets)
                                 >= MIN_DEBT_SHARE).fillna(False)
    d["tercile"] = d.size_tercile
    for xc in ["x_" + c for c in CONTROLS] + ["x_covid"]:
        d[xc + "_d"] = d[xc] * d.during
        d[xc + "_s"] = d[xc] * d.sust
    return d


def ctrl(names):
    return [f"x_{c}_{p}" for c in names for p in ("d", "s")]


# --------------------------------------------------------------------------
def did_tables(est, out):
    regs = ["s_during", "s_sust"]
    base = ctrl(CONTROLS)
    specs = {
        "(1) No controls": dict(extra=[]),
        "(2) Main: + FY22 controls x period": dict(extra=base),
        "(3) + COVID exposure x period": dict(extra=base + ctrl(["covid"])),
        "(4) Sector x year FE": dict(extra=base, fe=("firm", "sector_fy")),
    }
    rows, models = [], {}
    for v, lab, h, pred in OUTCOMES:
        for sname, kw in specs.items():
            m, dd = fit(est, v, regs, extra=kw["extra"],
                        fe=kw.get("fe", ("firm", "t")))
            models[(v, sname)] = m
            for r in regs:
                rows.append(dict(outcome=v, label=lab, hyp=h, spec=sname,
                                 term=r, coef=m.params[r], se=m.bse[r],
                                 p=m.pvalues[r], nobs=m.nobs, firms=m.G))
        # robustness on the main spec
        for rname, sub in [("Bottom vs top third", est[est.tercile != "mid"].assign(
                                small=lambda x: (x.tercile == "small").astype(int))),
                           ("Borrowers only (debt >= 1% TA in FY22)",
                            est[est.borrower22])]:
            sub = sub.copy()
            sub["s_during"] = sub.small * sub.during
            sub["s_sust"] = sub.small * sub.sust
            m, _ = fit(sub, v, regs, extra=base)
            models[(v, rname)] = m
            for r in regs:
                rows.append(dict(outcome=v, label=lab, hyp=h, spec=rname,
                                 term=r, coef=m.params[r], se=m.bse[r],
                                 p=m.pvalues[r], nobs=m.nobs, firms=m.G))
    res = pd.DataFrame(rows)
    res.to_csv(out / "tables" / "did_all_specs.csv", index=False)

    # main table (spec 2) + compact robustness table
    main = "(2) Main: + FY22 controls x period"
    for hname, block in [("H1", H1_OUT), ("H2", H2_OUT)]:
        md = [f"**{hname}: Small x During and Small x Sustained (main spec, "
              "base FY2022)**", "",
              "| Outcome | H predicts | Small x During | Small x Sustained | "
              "p(During = Sustained) | Obs (firms) |",
              "|---|---|---:|---:|---:|---:|"]
        for v, lab, _, pred in block:
            m = models[(v, main)]
            pe = _p_equal(m)
            md.append(f"| {lab} | {pred} | {cell(m, 's_during')} | "
                      f"{cell(m, 's_sust')} | {pe:.2f} | {m.nobs} ({m.G}) |")
        md += ["", "*Notes:* Firm + year FE; controls = FY2022 percentile rank of "
               "leverage, investment rate, cash flow/assets, operating margin, each "
               "x During and x Sustained. Firm-clustered SE in brackets. "
               "Ratios are fractions (0.01 = 1 percentage point); logs are "
               "approx. % changes. Raw data, no winsorizing. "
               "\\* p<0.10, \\*\\* p<0.05, \\*\\*\\* p<0.01. Ratios divided by sales "
               "(other liabilities/sales, other assets/sales, operating margin) and CFO/operating "
               "profit have extreme raw values for a few firms with tiny sales or profit, so their "
               "OLS estimates are noisy; read them with the median check (table_median_changes.md)."]
        (out / "tables" / f"table_{hname}_main.md").write_text("\n".join(md))

        rb = ["| Outcome | " + " | ".join(
            [s for s in specs] + ["Bottom vs top third",
                                  "Borrowers only (debt >= 1% TA in FY22)"])
              + " |", "|---|" + "---:|" * (len(specs) + 2)]
        for v, lab, _, _ in block:
            cells = []
            for s in list(specs) + ["Bottom vs top third",
                                    "Borrowers only (debt >= 1% TA in FY22)"]:
                m = models[(v, s)]
                cells.append(f"{m.params['s_during']:.3f}{stars(m.pvalues['s_during'])}"
                             f" / {m.params['s_sust']:.3f}{stars(m.pvalues['s_sust'])}")
            rb.append(f"| {lab} | " + " | ".join(cells) + " |")
        (out / "tables" / f"table_{hname}_robustness.md").write_text(
            f"**{hname} robustness: During / Sustained coefficients**\n\n"
            + "\n".join(rb))
    return res, models


def _p_equal(m):
    a, b = "s_during", "s_sust"
    diff = m.params[a] - m.params[b]
    var = m.V.loc[a, a] + m.V.loc[b, b] - 2 * m.V.loc[a, b]
    return float(2 * stats.t.sf(abs(diff) / np.sqrt(max(var, 1e-300)), m.G - 1))


def firm_level_median_test(d, out):
    """Outlier-proof check: each firm's change from FY2022 to its During
    average (and to FY2025); compare Small vs Large medians (Mann-Whitney)."""
    rows = []
    for v, lab, h, _ in OUTCOMES:
        p = d.pivot_table(index="firm", columns="fy", values=v)
        if BASE_FY not in p:
            continue
        g = d.groupby("firm").small.first()
        for name, cols in [("During", [2023, 2024]), ("Sustained", [2025])]:
            ch = (p[cols].mean(axis=1) - p[BASE_FY]).dropna()
            s, l = ch[g.reindex(ch.index) == 1], ch[g.reindex(ch.index) == 0]
            if len(s) < 10 or len(l) < 10:
                continue
            rows.append(dict(hyp=h, outcome=lab, period=name,
                             small_median_change=s.median(),
                             large_median_change=l.median(),
                             gap=s.median() - l.median(),
                             p_mannwhitney=stats.mannwhitneyu(s, l).pvalue,
                             n_small=len(s), n_large=len(l)))
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "firm_level_median_changes.csv", index=False)
    md = ["**Outlier-proof check: median change from FY2022, Small vs Large**", "",
          "| Hyp | Outcome | Period | Small median change | Large median change | "
          "Gap | p (Mann-Whitney) |", "|---|---|---|---:|---:|---:|---:|"]
    for _, r in t.iterrows():
        md.append(f"| {r.hyp} | {r.outcome} | {r.period} | "
                  f"{r.small_median_change:.3f} | {r.large_median_change:.3f} | "
                  f"{r.gap:.3f} | {r.p_mannwhitney:.3f} |")
    (out / "tables" / "table_median_changes.md").write_text("\n".join(md))
    return t


def event_study(d, out):
    """Small x year (base FY2022), firm + year FE, controls x year.
    FY2019-25; FY2019-20 = pre-COVID check, FY2021 = COVID."""
    d = d.copy()
    yrs = [y for y in sorted(d.fy.unique()) if y != BASE_FY]
    es = [f"s_{y}" for y in yrs]
    for y in yrs:
        d[f"s_{y}"] = d.small * (d.fy == y)
    xc = []
    for c in CONTROLS:
        for y in yrs:
            d[f"xc_{c}_{y}"] = d["x_" + c] * (d.fy == y)
            xc.append(f"xc_{c}_{y}")
    rows = []
    for v, lab, h, _ in OUTCOMES:
        m, _ = fit(d, v, [e for e in es], extra=xc)
        pre = [e for e in ("s_2019", "s_2020") if e in m.params
               and np.isfinite(m.bse.get(e, np.nan)) and m.bse[e] > 0]
        p_pre = m.wald(pre) if pre else np.nan
        for y in sorted(d.fy.unique()):
            r = f"s_{y}"
            rows.append(dict(outcome=v, label=lab, hyp=h, fy=y,
                             coef=0.0 if y == BASE_FY else m.params.get(r, np.nan),
                             se=0.0 if y == BASE_FY else m.bse.get(r, np.nan),
                             p=np.nan if y == BASE_FY else m.pvalues.get(r, np.nan),
                             p_pretrend_fy19_20=p_pre))
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "event_study_coefs.csv", index=False)
    return t


def medians(d, out):
    rows = []
    for v, lab, h, _ in OUTCOMES:
        agg = "mean" if v in ("cov_lt15", "paid_div") else "median"
        g = d.groupby(["group", "fy"])[v].agg(agg).unstack(0)
        for fy, r in g.iterrows():
            rows.append(dict(outcome=v, label=lab, hyp=h, fy=fy, stat=agg,
                             Small=r.get("Small"), Large=r.get("Large")))
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "medians_by_year.csv", index=False)
    # period table
    md = ["**Medians by group and period (shares for the 0/1 rows)**", "",
          "| Hyp | Outcome | Pre S | Pre L | During S | During L | Sust. S | Sust. L |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for v, lab, h, _ in OUTCOMES:
        agg = "mean" if v in ("cov_lt15", "paid_div") else "median"
        g = d[d.fy >= 2022].groupby(["period", "group"])[v].agg(agg)
        f = lambda p, s: f"{g.get((p, s), np.nan):.3f}"  # noqa: E731
        md.append(f"| {h} | {lab} | {f('Pre','Small')} | {f('Pre','Large')} | "
                  f"{f('During','Small')} | {f('During','Large')} | "
                  f"{f('Sustained','Small')} | {f('Sustained','Large')} |")
    (out / "tables" / "table_medians_by_period.md").write_text("\n".join(md))
    return t


def set_split(split):
    """Switch the whole module to the debt split: labels, and leverage
    dropped from the controls (it now defines the groups)."""
    global SPLIT, T_LAB, C_LAB, CONTROLS
    SPLIT = split
    if split in ("debt", "debt_avg"):
        T_LAB, C_LAB = "High debt", "Low debt"
        CONTROLS = ["invest_rate", "cash_flow", "op_margin"]


def relabel_tables(out):
    if SPLIT not in ("debt", "debt_avg"):
        return
    for f in (out / "tables").glob("*.md"):
        t = f.read_text()
        for a_, b_ in [("Small x", "High debt x"), ("on Small per", "on High debt per"), ("Small vs Large", "High debt vs Low debt"),
                       ("Small median", "High-debt median"), ("Large median", "Low-debt median"),
                       ("Bottom vs top third", "Top vs bottom third of FY22 debt"),
                       ("| Pre S | Pre L | During S | During L | Sust. S | Sust. L |",
                        "| Pre High | Pre Low | During High | During Low | Sust. High | Sust. Low |"),
                       ("leverage, investment rate", "investment rate")]:
            t = t.replace(a_, b_)
        f.write_text(t)
    for f in (out / "tables").glob("*.csv"):
        t = f.read_text().replace("Bottom vs top third", "Top vs bottom third of FY22 debt")
        f.write_text(t)


# --------------------------------------------------------------------------
def shade(ax):
    ax.axvspan(2020.5, 2021.5, color=SHADE_COVID, zorder=0, lw=0)
    ax.axvspan(2022.5, 2024.5, color=SHADE_DURING, zorder=0, lw=0)
    ax.axvspan(2024.5, 2025.5, color=SHADE_SUST, zorder=0, lw=0)


def fig_trends(med, keys, title, fname, out):
    n = len(keys)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(3.3 * ((n + 1) // 2), 5.6))
    for ax, v in zip(axes.flat, keys):
        t = med[med.outcome == v]
        shade(ax)
        ax.plot(t.fy, t.Small, color=C_SMALL, ls="-", marker="o", ms=4, label=T_LAB)
        ax.plot(t.fy, t.Large, color=C_LARGE, ls="--", marker="s", ms=4, label=C_LAB)
        stat = t.stat.iloc[0]
        ax.set_title(("Share: " if stat == "mean" else "Median: ") + LAB[v],
                     fontsize=9)
        ax.set_xticks(range(2019, 2026))
        ax.set_xticklabels([f"FY{str(y)[2:]}" for y in range(2019, 2026)],
                           fontsize=7.5)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].legend(loc="best", fontsize=8)
    axes.flat[0].text(2021, axes.flat[0].get_ylim()[1], "COVID", ha="center",
                      va="top", fontsize=7, color=INK2)
    fig.suptitle(title, fontsize=11)
    fig.text(0.5, -0.01, "Dark grey = COVID year FY2021; mid grey = During "
             "(FY2023-24, six repo hikes); light grey = Sustained high rate (FY2025). "
             "Raw data.", ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(out / "figures" / fname)
    plt.close(fig)


def fig_event(es, keys, title, fname, out):
    n = len(keys)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(3.3 * ((n + 1) // 2), 5.6))
    for ax, v in zip(axes.flat, keys):
        t = es[es.outcome == v]
        shade(ax)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.errorbar(t.fy, t.coef, yerr=1.96 * t.se, fmt="o", color=C_SMALL,
                    ms=5, capsize=3, lw=1.5)
        pp = t.p_pretrend_fy19_20.iloc[0]
        ax.set_title(f"{LAB[v]}\npre-COVID test p = {pp:.2f}", fontsize=8.5)
        ax.set_xticks(range(2019, 2026))
        ax.set_xticklabels([f"FY{str(y)[2:]}" for y in range(2019, 2026)],
                           fontsize=7.5)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.text(0.5, -0.01, f"{T_LAB} x year coefficient, base FY2022, 95% CI, "
             "firm + year FE, FY2022 controls x year, firm-clustered SE.",
             ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(out / "figures" / fname)
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="yearly_output")
    ap.add_argument("--split", choices=["size", "debt", "debt_avg"], default="size")
    a = ap.parse_args()
    set_split(a.split)
    out = Path(a.out)
    for s in ("tables", "figures", "data"):
        (out / s).mkdir(parents=True, exist_ok=True)
    set_style(plt)

    d = build(a.data, SPLIT)
    est = d[d.fy.between(2022, 2025)].copy()
    f22 = d[d.fy == 2022]
    print(f"Firms: {d.firm.nunique()} ({T_LAB} {int(f22.small.sum())}, "
          f"{C_LAB} {int((1 - f22.small).sum())}); main sample rows "
          f"{len(est)}")
    gap = safe_div((d.borrowings + d.other_liabilities + d.equity_capital
                    + d.reserves - d.total_assets).abs(), d.total_assets)
    print(f"Balance-sheet identity gap > 1% of TA: {(gap > .01).mean():.3%}")

    med = medians(d, out)
    res, models = did_tables(est, out)
    fl = firm_level_median_test(d, out)
    es = event_study(d, out)

    fig_trends(med, ["leverage", "tl_ta", "ol_ta", "ol_sales", "debt_ol",
                     "ln_ta"], "H1: Did leverage hide the true obligations?",
               "fig_H1_trends.png", out)
    fig_trends(med, ["int_op", "cov_lt15", "int_debt", "cfo_conv", "oa_sales",
                     "paid_div"], f"H2: Did {T_LAB.lower()} firms' internal finances weaken?",
               "fig_H2_trends.png", out)
    fig_event(es, ["leverage", "tl_ta", "ln_ta", "ln_ol"],
              f"H1 event study: {T_LAB} minus {C_LAB}, by year", "fig_H1_event.png", out)
    fig_event(es, ["int_op", "cov_lt15", "int_debt", "paid_div"],
              f"H2 event study: {T_LAB} minus {C_LAB}, by year", "fig_H2_event.png", out)

    keep = ["firm", "company", "sector", "fy", "small", "tercile", "period"] + \
        [v for v, *_ in OUTCOMES] + ["x_" + c for c in CONTROLS] + ["x_covid"]
    d[keep].to_csv(out / "data" / "yearly_analysis_dataset.csv", index=False)

    relabel_tables(out)
    main_ = "(2) Main: + FY22 controls x period"
    print(f"\nMain spec ({T_LAB} x During | {T_LAB} x Sustained):")
    for v, lab, h, pred in OUTCOMES:
        m = models[(v, main_)]
        print(f"  {h} {lab:52s} {cell(m, 's_during')}  |  {cell(m, 's_sust')}"
              f"   pre-p={es[es.outcome == v].p_pretrend_fy19_20.iloc[0]:.2f}")


if __name__ == "__main__":
    main()
