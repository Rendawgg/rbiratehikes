#!/usr/bin/env python3
"""
quarterly_h2.py -- Quarterly test of H2 (internal squeeze), plus a side-by-side
comparison with the yearly H2 results.

Quarterly file needed (one row per firm-quarter, Rs crore):
    firm            NSE symbol, same as `firm` in panel_annual.csv
    quarter_end     quarter-end date, e.g. 2022-06-30 (or "Jun 2022")
    sales, operating_profit, interest            -- required
    depreciation, net_profit                     -- optional
    borrowings                                   -- optional (reported only
                    every half-year; if missing, the script uses debt at the
                    end of the previous fiscal year from the annual file)

Indian fiscal quarters: Q1 = Apr-Jun, Q2 = Jul-Sep, Q3 = Oct-Dec, Q4 = Jan-Mar.
Same years as the yearly design:
    Pre       Q1-Q4 FY2022 (Apr 2021 - Mar 2022)       base quarter = Q4 FY2022
    During    Q1 FY2023 - Q4 FY2024 (8 quarters; first hike 4 May 2022)
    Sustained Q1-Q4 FY2025
    FY2019-20 quarters: pre-COVID check in the event study only;
    FY2021 quarters (COVID) never in the main regression.

Usage
    python quarterly_h2.py --annual panel_annual.csv --quarterly panel_quarterly.csv --out quarterly_output
    python quarterly_h2.py --annual panel_annual.csv --make-template template.csv
    python quarterly_h2.py --annual panel_annual.csv --selftest --out selftest_output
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

from fe_tools import (C_LARGE, C_SMALL, INK2, SHADE_COVID, SHADE_DURING,  # noqa: E402
                      SHADE_SUST, cell, fit, safe_div, set_style, stars)
import yearly_h1_h2 as Y  # noqa: E402

REPO_CHANGES = [
    ("2018-08-01", 6.50), ("2019-02-07", 6.25), ("2019-04-04", 6.00),
    ("2019-06-06", 5.75), ("2019-08-07", 5.40), ("2019-10-04", 5.15),
    ("2020-03-27", 4.40), ("2020-05-22", 4.00),
    ("2022-05-04", 4.40), ("2022-06-08", 4.90), ("2022-08-05", 5.40),
    ("2022-09-30", 5.90), ("2022-12-07", 6.25), ("2023-02-08", 6.50),
    ("2025-02-07", 6.25),
]
BASE_Q = (2022, 4)                         # Q4 FY2022 = Jan-Mar 2022
H2Q = [
    ("int_op", "Interest / operating profit", "rise"),
    ("cov_lt15", "Coverage < 1.5x (share of borrowers)", "rise"),
    ("int_debt", "Interest / debt carried in (annualised)", "rise"),
    ("int_sales", "Interest / sales", "rise"),
    ("op_margin", "Operating margin", "fall"),
]
LAB = {v: l for v, l, _ in H2Q}


# --------------------------------------------------------------------------
def repo_quarterly():
    idx = pd.date_range("2018-04-01", "2025-03-31", freq="D")
    s = pd.Series({pd.Timestamp(d): r for d, r in REPO_CHANGES})
    daily = s.reindex(s.index.union(idx)).ffill().reindex(idx)
    q = daily.groupby(daily.index.to_period("Q")).mean().rename("repo")
    q = q.to_frame().reset_index().rename(columns={"index": "cq"})
    q["d_repo"] = q.repo.diff().fillna(0)
    return q


def fiscal(qend: pd.Series):
    m, y = qend.dt.month, qend.dt.year
    fy = np.where(m <= 3, y, y + 1)
    fq = m.map({6: 1, 9: 2, 12: 3, 3: 4})
    return fy, fq


def load_quarterly(path):
    q = pd.read_csv(path)
    q.columns = [c.strip().lower() for c in q.columns]
    need = {"firm", "quarter_end", "sales", "operating_profit", "interest"}
    miss = need - set(q.columns)
    if miss:
        sys.exit(f"Quarterly file is missing columns: {sorted(miss)}")
    q["quarter_end"] = pd.to_datetime(q.quarter_end, errors="coerce") \
        + pd.offsets.MonthEnd(0)
    q = q[q.quarter_end.notna()].copy()
    q["fy"], q["fq"] = fiscal(q.quarter_end)
    q = q[q.fq.notna() & q.fy.between(2019, 2025)].copy()
    q["fq"] = q.fq.astype(int)
    for c in ["sales", "operating_profit", "interest", "depreciation",
              "net_profit", "borrowings"]:
        if c in q:
            q[c] = pd.to_numeric(q[c], errors="coerce")
    q = q.drop_duplicates(["firm", "fy", "fq"], keep="last")
    return q


def build_q(q, annual):
    a = annual
    # firm-level info from the annual file: size, controls, opening debt
    info = a[a.fy == 2022].set_index("firm")[
        ["small", "tercile", "sector"] + [f"x_{c}" for c in Y.CONTROLS]]
    opening = a[["firm", "fy", "borrowings", "total_assets"]].copy()
    opening["fy"] = opening.fy + 1                 # end of FY t-1 -> opens FY t
    opening = opening.rename(columns={"borrowings": "debt_open_a",
                                      "total_assets": "ta_open"})
    q = q.merge(info, left_on="firm", right_index=True, how="inner")
    q = q.merge(opening, on=["firm", "fy"], how="left")
    q = q.sort_values(["firm", "quarter_end"]).reset_index(drop=True)

    # debt carried into the quarter: last reported (half-yearly) borrowings
    # before the quarter, else debt at the previous fiscal year end
    if "borrowings" in q and q.borrowings.notna().any():
        q["debt_open"] = q.groupby("firm").borrowings.transform(
            lambda s: s.ffill().shift(1))
        q["debt_open"] = q.debt_open.fillna(q.debt_open_a)
    else:
        q["debt_open"] = q.debt_open_a
    borrower = safe_div(q.debt_open, q.ta_open) >= Y.MIN_DEBT_SHARE

    op, I = q.operating_profit, q.interest
    q["int_op"] = safe_div(I, op)
    cov = safe_div(op, I)
    q["cov_lt15"] = np.where(borrower & (I > 0),
                             ((cov < 1.5) | (op <= 0)).astype(float), np.nan)
    q["int_debt"] = safe_div(4 * I, q.debt_open).where(borrower)
    q["int_sales"] = safe_div(I, q.sales)
    q["op_margin"] = safe_div(op, q.sales)

    q["small"] = q.small.astype(int)
    q["group"] = np.where(q.small == 1, "Small", "Large")
    q["t"] = q.fy.astype(str) + "Q" + q.fq.astype(str)      # quarter FE id
    q["tidx"] = (q.fy - 2019) * 4 + q.fq - 1                 # 0 = Q1 FY19
    q["firm_fq"] = q.firm + "_" + q.fq.astype(str)          # seasonality FE
    q["during"] = q.fy.isin([2023, 2024]).astype(int)
    q["sust"] = (q.fy == 2025).astype(int)
    q["s_during"] = q.small * q.during
    q["s_sust"] = q.small * q.sust
    for c in Y.CONTROLS:
        q[f"x_{c}_d"] = q[f"x_{c}"] * q.during
        q[f"x_{c}_s"] = q[f"x_{c}"] * q.sust
    # repo, aligned to calendar quarter
    rq = repo_quarterly()
    q["cq"] = q.quarter_end.dt.to_period("Q")
    rq = rq.set_index("cq")
    for k in range(5):
        lagged = rq.d_repo.shift(k)
        q[f"dr{k}"] = q.cq.map(lagged)
        q[f"s_dr{k}"] = q.small * q[f"dr{k}"]
    q["repo"] = q.cq.map(rq.repo)
    return q


# --------------------------------------------------------------------------
def reconcile(q, raw_annual, out):
    """Do the four quarters add up to the annual figures?"""
    rows = []
    s = q.groupby(["firm", "fy"]).agg(n=("fq", "nunique"),
                                      sales=("sales", "sum"),
                                      operating_profit=("operating_profit", "sum"),
                                      interest=("interest", "sum"))
    s = s[s.n == 4].reset_index()
    m = s.merge(raw_annual[["firm", "fy", "sales", "operating_profit",
                            "interest"]], on=["firm", "fy"],
                suffixes=("_q", "_a"))
    for v in ["sales", "operating_profit", "interest"]:
        g = safe_div((m[v + "_q"] - m[v + "_a"]).abs(), m[v + "_a"].abs())
        rows.append(dict(variable=v, firm_years=int(g.notna().sum()),
                         median_abs_gap=g.median(),
                         share_gap_over_5pct=(g > .05).mean()))
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "reconciliation_quarters_vs_annual.csv",
             index=False)
    return t


def did(q, est, out, yearly_models):
    regs = ["s_during", "s_sust"]
    xc = Y.ctrl(Y.CONTROLS)
    specs = {
        "(A) Firm + quarter FE": dict(fe=("firm", "t")),
        "(B) + firm x fiscal-quarter FE (seasonality)": dict(fe=("firm_fq", "t")),
        "(C) Drop Q1 FY22 (Delta wave)": dict(fe=("firm", "t"), drop_q1=True),
        "(D) Bottom vs top third": dict(fe=("firm", "t"), terc=True),
    }
    rows, models = [], {}
    for v, lab, pred in H2Q:
        for sname, kw in specs.items():
            d = est
            if kw.get("drop_q1"):
                d = d[~((d.fy == 2022) & (d.fq == 1))]
            if kw.get("terc"):
                d = d[d.tercile != "mid"].copy()
                d["small"] = (d.tercile == "small").astype(int)
                d["s_during"] = d.small * d.during
                d["s_sust"] = d.small * d.sust
            m, _ = fit(d, v, regs, extra=xc, fe=kw["fe"])
            models[(v, sname)] = m
            for r in regs:
                rows.append(dict(outcome=v, spec=sname, term=r,
                                 coef=m.params[r], se=m.bse[r], p=m.pvalues[r],
                                 nobs=m.nobs, firms=m.G))
    pd.DataFrame(rows).to_csv(out / "tables" / "q_did_all_specs.csv",
                              index=False)
    md = ["**H2, quarterly: Small x During / Small x Sustained (base = FY2022 "
          "quarters)**", "", "| Outcome | H2 predicts | " +
          " | ".join(specs) + " | Obs (firms) |",
          "|---|---|" + "---:|" * len(specs) + "---:|"]
    for v, lab, pred in H2Q:
        cells = [f"{models[(v, s)].params['s_during']:.3f}"
                 f"{stars(models[(v, s)].pvalues['s_during'])} / "
                 f"{models[(v, s)].params['s_sust']:.3f}"
                 f"{stars(models[(v, s)].pvalues['s_sust'])}" for s in specs]
        m = models[(v, "(A) Firm + quarter FE")]
        md.append(f"| {lab} | {pred} | " + " | ".join(cells) +
                  f" | {m.nobs} ({m.G}) |")
    md += ["", "*Notes:* During / Sustained coefficients. All columns include "
           "FY2022 controls x period. Firm-clustered SE (full table in "
           "q_did_all_specs.csv). Interest/debt annualised (x4). "
           "\\* p<0.10, \\*\\* p<0.05, \\*\\*\\* p<0.01."]
    (out / "tables" / "table_H2_quarterly.md").write_text("\n".join(md))

    # yearly vs quarterly side by side (main specs)
    cmp_ = ["**H2: yearly vs quarterly (main specifications)**", "",
            "| Outcome | Yearly During | Quarterly During | Yearly Sustained | "
            "Quarterly Sustained |", "|---|---:|---:|---:|---:|"]
    for v, lab, _ in H2Q:
        ym = yearly_models.get(v)
        qm = models[(v, "(A) Firm + quarter FE")]
        cmp_.append(f"| {lab} | {cell(ym, 's_during') if ym else '--'} | "
                    f"{cell(qm, 's_during')} | "
                    f"{cell(ym, 's_sust') if ym else '--'} | "
                    f"{cell(qm, 's_sust')} |")
    cmp_ += ["", "*Notes:* Same base period (FY2022), same controls, same "
             "firms. Yearly: firm + year FE. Quarterly: firm + quarter FE. "
             "Yearly interest/debt uses last year's debt; quarterly uses debt "
             "carried into the quarter."]
    (out / "tables" / "table_H2_yearly_vs_quarterly.md").write_text(
        "\n".join(cmp_))
    return models


def event_study(q, out):
    d = q.copy()
    keys = sorted(d[["fy", "fq"]].drop_duplicates().itertuples(index=False))
    es = []
    for fy, fq in keys:
        if (fy, fq) == BASE_Q:
            continue
        n = f"e_{fy}_{fq}"
        d[n] = d.small * ((d.fy == fy) & (d.fq == fq))
        es.append(n)
    xc = []
    for c in Y.CONTROLS:
        for fy in sorted(d.fy.unique()):
            if fy == 2022:
                continue
            n = f"xq_{c}_{fy}"
            d[n] = d[f"x_{c}"] * (d.fy == fy)
            xc.append(n)
    rows = []
    for v, lab, _ in H2Q:
        m, _ = fit(d, v, es, extra=xc, fe=("firm", "t"))
        pre = [e for e in es if e.startswith(("e_2019", "e_2020"))
               and e in m.params and m.bse[e] > 0]
        p_pre = m.wald(pre) if pre else np.nan
        for fy, fq in keys:
            n = f"e_{fy}_{fq}"
            base = (fy, fq) == BASE_Q
            rows.append(dict(outcome=v, fy=fy, fq=fq,
                             coef=0.0 if base else m.params.get(n, np.nan),
                             se=0.0 if base else m.bse.get(n, np.nan),
                             p=np.nan if base else m.pvalues.get(n, np.nan),
                             p_pretrend=p_pre))
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "q_event_study.csv", index=False)
    return t


def repo_lags(est, out):
    regs = [f"s_dr{k}" for k in range(5)]
    xc = Y.ctrl(Y.CONTROLS)
    md = ["**H2, quarterly repo pass-through: extra effect on Small per 100 bp "
          "repo change, by lag (quarters)**", "",
          "| Outcome | lag 0 | lag 1 | lag 2 | lag 3 | lag 4 | Cumulative (sum) |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for v, lab, _ in H2Q:
        m, _ = fit(est, v, regs, extra=xc, fe=("firm", "t"))
        s, se, p = m.lincom(regs)
        md.append(f"| {lab} | " + " | ".join(cell(m, r) for r in regs) +
                  f" | {s:.3f}{stars(p)} ({se:.3f}) |")
    md += ["", "*Notes:* Small x (quarterly change in average repo rate, lag k). "
           "Firm + quarter FE (which absorb the repo path itself), FY2022 "
           "controls x period, FY2022-FY2025 quarters. The cumulative sum is the "
           "total extra pass-through to small firms over a year."]
    (out / "tables" / "table_H2_repo_lags.md").write_text("\n".join(md))


# --------------------------------------------------------------------------
def figs(q, es, out):
    x = lambda d: (d.fy - 2019) * 4 + d.fq - 1  # noqa: E731
    ticks = [(y - 2019) * 4 for y in range(2019, 2026)]
    tlab = [f"Q1\nFY{str(y)[2:]}" for y in range(2019, 2026)]

    def shade(ax):
        ax.axvspan(7.5, 13.5, color=SHADE_COVID, lw=0, zorder=0)   # Q4FY20-Q2FY22 waves
        ax.axvspan(15.5, 23.5, color=SHADE_DURING, lw=0, zorder=0)
        ax.axvspan(23.5, 27.5, color=SHADE_SUST, lw=0, zorder=0)

    keys = ["int_op", "cov_lt15", "int_debt", "op_margin"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for ax, v in zip(axes.flat, keys):
        agg = "mean" if v == "cov_lt15" else "median"
        g = q.groupby(["group", "fy", "fq"])[v].agg(agg).reset_index()
        shade(ax)
        for grp, col, ls, mk in [("Small", C_SMALL, "-", "o"),
                                 ("Large", C_LARGE, "--", "s")]:
            t = g[g.group == grp]
            ax.plot(x(t), t[v], color=col, ls=ls, marker=mk, ms=3,
                    label=Y.T_LAB if grp == "Small" else Y.C_LAB)
        ax.set_title(("Share: " if agg == "mean" else "Median: ") + LAB[v],
                     fontsize=9)
        ax.set_xticks(ticks)
        ax.set_xticklabels(tlab, fontsize=7)
        ax.set_xlim(-0.8, 27.8)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(f"H2, quarterly: medians, {Y.T_LAB} vs {Y.C_LAB}", fontsize=11)
    fig.text(0.5, -0.01, "Dark grey = COVID waves (Q4 FY20 - Q1 FY22); mid grey = "
             "During (Q1 FY23 - Q4 FY24); light grey = Sustained (FY25).",
             ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(out / "figures" / "fig_H2_quarterly_trends.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for ax, v in zip(axes.flat, keys):
        t = es[es.outcome == v]
        shade(ax)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.errorbar(x(t), t.coef, yerr=1.96 * t.se, fmt="o", ms=3.5,
                    color=C_SMALL, capsize=2, lw=1.2)
        ax.set_title(f"{LAB[v]}\npre-COVID test p = {t.p_pretrend.iloc[0]:.2f}",
                     fontsize=8.5)
        ax.set_xticks(ticks)
        ax.set_xticklabels(tlab, fontsize=7)
        ax.set_xlim(-0.8, 27.8)
    fig.suptitle(f"H2, quarterly event study: {Y.T_LAB} minus {Y.C_LAB} (base Q4 FY22)",
                 fontsize=11)
    fig.text(0.5, -0.01, "95% CI; firm + quarter FE; FY2022 controls x year; "
             "firm-clustered SE.", ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(out / "figures" / "fig_H2_quarterly_event.png")
    plt.close(fig)


# --------------------------------------------------------------------------
def make_template(annual, path):
    firms = annual[["firm", "company"]].drop_duplicates()
    qe = pd.date_range("2018-06-30", "2025-03-31", freq="QE")
    t = firms.merge(pd.DataFrame({"quarter_end": qe.strftime("%Y-%m-%d")}),
                    how="cross")
    for c in ["sales", "operating_profit", "interest", "depreciation",
              "net_profit", "borrowings"]:
        t[c] = np.nan
    t.to_csv(path, index=False)
    print(f"Template: {len(t)} rows ({firms.shape[0]} firms x {len(qe)} "
          f"quarters) -> {path}")


def synthetic(raw, seed=0):
    """SELF-TEST ONLY: split annual figures into quarters with noise and add
    a known +0.03 effect on small firms' interest/op-profit in During, to
    check the pipeline recovers it.  Never use for results."""
    rng = np.random.default_rng(seed)
    rows = []
    w = np.array([.23, .24, .25, .28])
    for r in raw.itertuples():
        if pd.isna(r.sales):
            continue
        for k in range(4):
            qe = pd.Timestamp(f"{r.fy - 1}-06-30") + pd.offsets.QuarterEnd(k)
            ww = w[k] * rng.uniform(.9, 1.1)
            op = r.operating_profit * ww
            I = r.interest * ww
            if r.small == 1 and r.fy in (2023, 2024) and op > 0:
                I = I + 0.03 * op
            rows.append(dict(firm=r.firm, quarter_end=qe.strftime("%Y-%m-%d"),
                             sales=r.sales * ww, operating_profit=op,
                             interest=I))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annual", required=True)
    ap.add_argument("--quarterly")
    ap.add_argument("--out", default="quarterly_output")
    ap.add_argument("--make-template")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--split", choices=["size", "debt", "debt_avg"], default="size")
    a = ap.parse_args()
    Y.set_split(a.split)

    annual = Y.build(a.annual, a.split)
    if a.make_template:
        make_template(annual, a.make_template)
        return
    out = Path(a.out)
    for s in ("tables", "figures", "data"):
        (out / s).mkdir(parents=True, exist_ok=True)
    set_style(plt)

    raw = pd.read_csv(a.annual)
    if a.selftest:
        tmp = out / "data" / "SYNTHETIC_selftest_quarters.csv"
        synthetic(raw[raw.small.notna()]).to_csv(tmp, index=False)
        qpath = tmp
        print("SELF-TEST on synthetic quarters (true effect on interest/op "
              "profit in During = +0.03 for small firms)")
    else:
        qpath = a.quarterly
    q = build_q(load_quarterly(qpath), annual)
    print(f"Quarterly panel: {len(q)} firm-quarters, {q.firm.nunique()} firms, "
          f"Q{q[q.tidx == q.tidx.min()].fq.iloc[0]} FY{q.fy.min()} to "
          f"Q{q[q.tidx == q.tidx.max()].fq.iloc[0]} FY{q.fy.max()}")
    cov = q.groupby("firm").t.nunique()
    print(f"Quarters per firm: median {cov.median():.0f}, min {cov.min()}")
    rec = reconcile(q, raw, out)
    print("\nQuarters vs annual (share of firm-years off by > 5%):")
    print(rec.round(3).to_string(index=False))

    est = q[q.fy.between(2022, 2025)].copy()
    yest = annual[annual.fy.between(2022, 2025)].copy()
    ym = {}
    for v, _, _ in H2Q:
        m, _ = fit(yest, v, ["s_during", "s_sust"], extra=Y.ctrl(Y.CONTROLS))
        ym[v] = m
    models = did(q, est, out, ym)
    es = event_study(q, out)
    repo_lags(est, out)
    figs(q, es, out)
    Y.relabel_tables(out)
    q.drop(columns=[c for c in q.columns if c.startswith(("x_", "s_dr", "dr"))
                    and c not in [f"x_{k}" for k in Y.CONTROLS]]) \
        .to_csv(out / "data" / "quarterly_analysis_dataset.csv", index=False)
    print(f"\nQuarterly main spec ({Y.T_LAB} x During | {Y.T_LAB} x Sustained):")
    for v, lab, _ in H2Q:
        m = models[(v, "(A) Firm + quarter FE")]
        print(f"  {lab:45s} {cell(m, 's_during')} | {cell(m, 's_sust')}")


if __name__ == "__main__":
    main()
